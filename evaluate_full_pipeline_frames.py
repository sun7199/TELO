"""Audit original -> VGSC -> IOCR frame corrections on the audio/no-vision set."""

import argparse
import csv
from dataclasses import asdict
import hashlib
import json
from pathlib import Path

import numpy as np

from evaluation import calculate_frame_metrics
from iocr import IOCRConfig, refine_scores


BASE = Path(__file__).resolve().parent
THRESHOLD = 0.5


def file_hash(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def save_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n',
                    encoding='utf-8')


def save_csv(path, rows):
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def transitions(gt, before, after):
    old, new = before >= THRESHOLD, after >= THRESHOLD
    positive, negative = gt == 1, gt == 0
    masks = {
        'FN_to_TP': positive & ~old & new,
        'FP_to_TN': negative & old & ~new,
        'TN_to_FP': negative & ~old & new,
        'TP_to_FN': positive & old & ~new,
    }
    counts = {key: int(mask.sum()) for key, mask in masks.items()}
    counts['corrected_frames'] = counts['FN_to_TP'] + counts['FP_to_TN']
    counts['new_error_frames'] = counts['TN_to_FP'] + counts['TP_to_FN']
    counts['net_corrected_frames'] = counts['corrected_frames'] - counts['new_error_frames']
    counts['errors_before'] = int((old != gt).sum())
    counts['errors_after'] = int((new != gt).sum())
    assert counts['errors_after'] == (counts['errors_before']
                                     - counts['corrected_frames'] + counts['new_error_frames'])
    assert counts['corrected_frames'] == int(((old != gt) & (new == gt)).sum())
    assert counts['new_error_frames'] == int(((old == gt) & (new != gt)).sum())
    assert sum(int(mask.sum()) for mask in masks.values()) == int((old != new).sum())
    return counts, masks


def verify_iocr(input_scores, output_scores, audit, config):
    """Independently reconstruct interval enhancement from direct slice means."""
    expected = input_scores.copy()
    last_right = -1
    for row in audit['merged_intervals']:
        left, right = row['interval']
        assert left > last_right
        last_right = right
        outer = np.r_[input_scores[max(0, left - config.context_margin):left],
                      input_scores[right:min(len(input_scores), right + config.context_margin)]]
        inner_mean = float(input_scores[left:right].mean())
        outer_mean = float(outer.mean()) if len(outer) else inner_mean
        gain = max(0.0, inner_mean - outer_mean)
        np.testing.assert_allclose(row['mu_in'], inner_mean, atol=1e-10, rtol=0)
        np.testing.assert_allclose(row['mu_out'], outer_mean, atol=1e-10, rtol=0)
        np.testing.assert_allclose(row['contrast_gain'], gain, atol=1e-10, rtol=0)
        expected[left:right] = np.clip(input_scores[left:right] + config.gamma * gain, 0, 1)
    np.testing.assert_allclose(output_scores, expected, atol=1e-10, rtol=0)
    assert (output_scores >= input_scores).all() and (output_scores <= 1).all()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path,
                        default=BASE / 'audio_without_vision_full_pipeline_results')
    args = parser.parse_args()
    if args.output_dir.exists():
        parser.error('Output directory exists; choose a new directory')
    vgsc_dir = BASE / 'vgsc_audio_without_vision_26_videos_results'
    score_dir = BASE / 'audio_without_vision_26videos_100frame_JSON'
    manifest = json.loads((vgsc_dir / 'summary.json').read_text())
    evaluation = json.loads((vgsc_dir / 'evaluation.json').read_text())
    assert manifest['status'] == 'completed'
    assert {key: manifest['config'][key] for key in ('k', 'tau', 'alpha')} == {
        'k': 5, 'tau': 1.0, 'alpha': 0.5}
    hashes = {**manifest['input_sha256'], **evaluation['gt_sha256']}
    for p in vgsc_dir.rglob('*'):
        if p.is_file():
            hashes[str(p.resolve())] = file_hash(p)
    for name in ('iocr.py', 'audio_without_vision_ids.txt'):
        hashes[str(BASE / name)] = file_hash(BASE / name)
    for path, expected_hash in hashes.items():
        assert file_hash(Path(path)) == expected_hash, path
    gt_by_id = {Path(path).stem: Path(path) for path in evaluation['gt_sha256']}
    actual_ids = {p.parent.name for p in score_dir.glob('*/*_scores.json')}
    requested_ids = set((BASE / 'audio_without_vision_ids.txt').read_text().splitlines())
    assert actual_ids == set(gt_by_id) and actual_ids <= requested_ids
    config = IOCRConfig()
    video_rows, changed_rows, interval_rows, outputs = [], [], [], []
    all_gt, all_raw, all_vgsc, all_final = [], [], [], []
    for vid in sorted(actual_ids):
        gt = np.loadtxt(gt_by_id[vid], dtype=np.int8, ndmin=1)
        source = json.loads((score_dir / vid / f'{vid}_scores.json').read_text())
        keys = sorted(source, key=int)
        endpoints = [int(k) for k in keys]
        raw = np.repeat([source[k] for k in keys], np.diff([0, *endpoints]))
        with np.load(vgsc_dir / 'features' / f'{vid}.npz', allow_pickle=False) as cache:
            np.testing.assert_array_equal(raw, cache['original_scores'])
        calibrated = np.loadtxt(vgsc_dir / 'frame_scores' / f'{vid}.txt', ndmin=1)
        with np.load(vgsc_dir / 'graphs' / f'{vid}.npz', allow_pickle=False) as graph:
            np.testing.assert_array_equal(calibrated, graph['calibrated_scores'])
        assert len(gt) == len(raw) == len(calibrated)
        assert set(np.unique(gt)) <= {0, 1}
        final, audit = refine_scores(calibrated, config)
        verify_iocr(calibrated, final, audit, config)
        counts, masks = transitions(gt, raw, final)
        video_rows.append({'video_id': vid, 'frames': len(gt), 'positive_frames': int(gt.sum()),
                           **counts, 'iocr_seed_count': len(audit['seeds']),
                           'iocr_changed_frames': int((np.abs(final - calibrated) > 1e-12).sum())})
        for kind, mask in masks.items():
            for i in np.flatnonzero(mask):
                changed_rows.append({'video_id': vid, 'frame_1based': int(i + 1),
                                     'transition': kind, 'gt': int(gt[i]),
                                     'raw_score': float(raw[i]), 'vgsc_score': float(calibrated[i]),
                                     'vgsc_iocr_score': float(final[i]),
                                     'raw_prediction': int(raw[i] >= THRESHOLD),
                                     'final_prediction': int(final[i] >= THRESHOLD)})
        interval_rows.append({'video_id': vid, **audit})
        outputs.append((vid, final))
        all_gt.append(gt); all_raw.append(raw); all_vgsc.append(calibrated); all_final.append(final)
    gt, raw, calibrated, final = map(np.concatenate, (all_gt, all_raw, all_vgsc, all_final))
    total, _ = transitions(gt, raw, final)
    step_counts, _ = transitions(gt, calibrated, final)
    for key, value in total.items():
        assert value == sum(row[key] for row in video_rows), key
    for stage, scores in [('before_vgsc', raw), ('after_vgsc', calibrated)]:
        current_metrics = calculate_frame_metrics(gt, scores)
        for key, value in current_metrics.items():
            np.testing.assert_allclose(value, evaluation[stage][key], atol=1e-12, rtol=0)
    for path, expected_hash in hashes.items():
        assert file_hash(Path(path)) == expected_hash, path
    (args.output_dir / 'frame_scores').mkdir(parents=True)
    for vid, values in outputs:
        (args.output_dir / 'frame_scores' / f'{vid}.txt').write_text(
            ''.join(f'{float(value)!r}\n' for value in values), encoding='utf-8')
    save_csv(args.output_dir / 'results.csv', [{'Method': 'VGSC + IOCR', **total}])
    save_csv(args.output_dir / 'per_video.csv', video_rows)
    save_csv(args.output_dir / 'changed_frames.csv', changed_rows)
    save_json(args.output_dir / 'iocr_intervals.json', interval_rows)
    summary = {
        'status': 'completed', 'method': 'VGSC + IOCR',
        'comparison': 'original uncalibrated scores -> VGSC -> IOCR',
        'requested_videos': len(requested_ids), 'num_videos': len(actual_ids),
        'missing_video_ids': sorted(requested_ids - actual_ids), 'num_frames': len(gt),
        'positive_frames': int(gt.sum()), 'negative_frames': int((gt == 0).sum()),
        'gt_fps': 30, 'threshold': THRESHOLD, 'prediction_rule': 'score >= threshold',
        'corrected_definition': 'wrong originally, correct after full pipeline (FN->TP + FP->TN)',
        'new_error_definition': 'correct originally, wrong after full pipeline (TN->FP + TP->FN)',
        'propagation_note': 'New errors are outcome transitions, not counts of cross-GT graph edges.',
        'vgsc_config': manifest['config'], 'encoder': manifest['encoder'],
        'iocr_config': asdict(config), 'iocr_margin_unit': 'original frame (m=3 frames)',
        'frame_counts': total,
        'iocr_stage_only_diagnostic': step_counts,
        'frame_metrics_original': calculate_frame_metrics(gt, raw),
        'frame_metrics_full_pipeline': calculate_frame_metrics(gt, final),
        'iocr_changed_frames': sum(row['iocr_changed_frames'] for row in video_rows),
        'iocr_videos_with_seeds': sum(row['iocr_seed_count'] > 0 for row in video_rows),
        'validation': {'independent_interval_enhancement_verified': True,
                       'per_video_counts_sum_to_pooled_counts': True,
                       'prediction_error_balance_verified': True,
                       'prior_raw_and_vgsc_metrics_reproduced': True,
                       'input_files_unchanged': len(hashes)},
        'input_sha256': hashes,
    }
    save_json(args.output_dir / 'summary.json', summary)
    np.savez_compressed(args.output_dir / 'aligned_frames.npz', gt=gt, original=raw,
                        vgsc=calibrated, vgsc_iocr=final,
                        video_ids=np.asarray([row['video_id'] for row in video_rows]),
                        lengths=np.asarray([row['frames'] for row in video_rows]))
    print(json.dumps({key: value for key, value in summary.items()
                      if key not in ('input_sha256', 'encoder')}, ensure_ascii=False, indent=2))
    print(f'Results: {args.output_dir.resolve()}')


if __name__ == '__main__':
    main()
