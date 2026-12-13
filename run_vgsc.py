"""Run frozen-CLIP VGSC on original videos plus existing score/explanation JSONs."""

import argparse
import csv
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import re
import sys
import time

import numpy as np

from vgsc import VGSCConfig, calibrate_scores
from vgsc_encoder import FrozenCLIPEncoder


BASE_DIR = Path(__file__).resolve().parent


def file_hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def save_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8")


def load_jobs(score_dir, video_dir=None):
    """Load only observed scores/explanations; GT is deliberately not an input."""
    manifest_path = score_dir / 'summary.json'
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
        if manifest.get('timeline') == 'sampled-1hz':
            raise ValueError('One-Hz evidence cannot be treated as frame endpoints; '
                             'use run_evidence --sampled-image-dir then run_telo --feature-dir')
        if manifest.get('status') != 'completed':
            raise ValueError('Evidence generation is incomplete')
    roots = [video_dir] if video_dir is not None else [BASE_DIR / "ideo", BASE_DIR / "video", BASE_DIR]
    jobs = []
    for score_path in sorted(score_dir.glob("*/*_scores.json")):
        video_id = score_path.parent.name
        if not re.fullmatch(r"[A-Za-z0-9_-]+", video_id) or score_path.name != f"{video_id}_scores.json":
            raise ValueError(f"Unexpected score path: {score_path}")
        explanation_path = score_path.with_name(f"{video_id}.json")
        scores = json.loads(score_path.read_text(encoding="utf-8"))
        explanations = json.loads(explanation_path.read_text(encoding="utf-8"))
        if not isinstance(scores, dict) or not scores or not isinstance(explanations, dict):
            raise ValueError(f"{video_id}: expected score/explanation JSON objects")
        if any(not key.isascii() or not key.isdigit() or int(key) <= 0 for key in scores):
            raise ValueError(f"{video_id}: score keys must be positive frame endpoints")
        if set(explanations) - {"id"} != set(scores):
            raise ValueError(f"{video_id}: explanation and score endpoints differ")
        keys = sorted(scores, key=int)
        endpoints = np.asarray([int(key) for key in keys], dtype=np.int64)
        lengths = np.diff(np.concatenate(([0], endpoints)))
        if (lengths <= 0).any():
            raise ValueError(f"{video_id}: duplicate numeric endpoints")
        if any(type(scores[key]) not in (int, float) for key in keys):
            raise ValueError(f"{video_id}: scores must be JSON numbers")
        values = np.asarray([scores[key] for key in keys], dtype=np.float64)
        if not np.isfinite(values).all() or ((values < 0) | (values > 1)).any():
            raise ValueError(f"{video_id}: scores must be finite and in [0,1]")
        texts = [explanations[key] for key in keys]
        if any(not isinstance(text, str) or not text.strip() for text in texts):
            raise ValueError(f"{video_id}: every window needs a nonempty explanation")
        paths = {path.resolve() for root in roots for path in root.glob(f"{video_id}.*")
                 if path.is_file() and path.suffix.lower() in (".mp4", ".mkv", ".avi", ".mov", ".webm")}
        if len(paths) != 1:
            raise ValueError(f"{video_id}: expected one video, found {len(paths)} under {roots}")
        video_path = paths.pop()
        jobs.append({
            "video_id": video_id, "video_path": video_path,
            "score_path": score_path.resolve(), "explanation_path": explanation_path.resolve(),
            "endpoints": endpoints, "texts": texts,
            "scores": np.repeat(values, lengths),
            "frame_to_explanation": np.repeat(np.arange(len(keys)), lengths),
            "input_sha256": {str(path.resolve()): file_hash(path)
                             for path in (video_path, score_path, explanation_path)},
        })
    if not jobs:
        raise ValueError(f"No score JSON files found under {score_dir}")
    return jobs


def evaluate_outputs(jobs, output_dir, gt_dir):
    """Post-hoc AP/AUC only. Called after all VGSC outputs have been produced."""
    from evaluation import calculate_frame_metrics

    by_id = {}
    for path in gt_dir.rglob("*.txt"):
        by_id.setdefault(path.stem, []).append(path)
    labels, raw, calibrated, source_hashes = [], [], [], {}
    for job in jobs:
        matches = by_id.get(job["video_id"], [])
        if len(matches) != 1:
            raise ValueError(f"Expected exactly one GT for {job['video_id']}")
        gt = np.asarray(matches[0].read_text().split(), dtype=float)
        score = np.loadtxt(output_dir / "frame_scores" / f"{job['video_id']}.txt", ndmin=1)
        if gt.shape != score.shape or score.shape != job["scores"].shape:
            raise ValueError(f"GT/score frame counts differ for {job['video_id']}")
        labels.append(gt)
        raw.append(job["scores"])
        calibrated.append(score)
        source_hashes[str(matches[0].resolve())] = file_hash(matches[0])
    labels, raw, calibrated = np.concatenate(labels), np.concatenate(raw), np.concatenate(calibrated)
    before = calculate_frame_metrics(labels, raw)
    after = calculate_frame_metrics(labels, calibrated)
    result = {"before_vgsc": before, "after_vgsc": after,
              "delta_percentage_points": {key: (after[key] - before[key]) * 100 for key in before},
              "num_videos": len(jobs), "num_frames": len(labels),
              "positive_frames": int(labels.sum()), "negative_frames": int((labels == 0).sum()),
              "sample_unit": "frame", "aggregation": "pool all frames from all selected videos",
              "gt_note": "Use existing annotation files without changing their prior 30-FPS conversion",
              "gt_sha256": source_hashes}
    save_json(output_dir / "evaluation.json", result)
    with (output_dir / "evaluation.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["Setting", "Frame AP", "Frame AUC"])
        writer.writerow(["Original", before["AP"], before["AUC"]])
        writer.writerow(["VGSC", after["AP"], after["AUC"]])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--score-dir", type=Path, default=BASE_DIR / "scores/hate")
    parser.add_argument("--video-dir", type=Path,
                        help="Default: locate video IDs in ideo/, video/, or the project root")
    parser.add_argument("--output-dir", type=Path, default=BASE_DIR / "vgsc_20_videos_results")
    parser.add_argument("--model", default="openai/clip-vit-base-patch32")
    parser.add_argument("--revision", help="Optional Hugging Face model revision")
    parser.add_argument("--allow-download", action="store_true",
                        help="Allow downloading model files; by default use cached/local weights only")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--query-batch-size", type=int, default=256)
    parser.add_argument("--long-text", choices=("chunk", "truncate", "error"), default="chunk")
    parser.add_argument("--k", type=int, default=3)
    parser.add_argument("--tau", type=float, default=1.0)
    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument("--evaluate", action="store_true", help="Evaluate AP/AUC after all calibration is complete")
    parser.add_argument("--gt-dir", type=Path, default=BASE_DIR / "annotations")
    args = parser.parse_args()
    try:
        config = VGSCConfig(args.k, args.tau, args.alpha, args.query_batch_size)
        if args.output_dir.exists() and any(args.output_dir.iterdir()):
            raise ValueError("Output directory is not empty; choose a new --output-dir")
        destination = args.output_dir.resolve()
        for source in (args.score_dir.resolve(), args.gt_dir.resolve()):
            if source == destination or source in destination.parents or destination in source.parents:
                raise ValueError("Output directory must be separate from score and GT inputs")
        jobs = load_jobs(args.score_dir, args.video_dir)
        import cv2
        for job in jobs:
            capture = cv2.VideoCapture(str(job["video_path"]))
            opened, frames = capture.isOpened(), int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
            capture.release()
            if not opened or frames != len(job["scores"]):
                raise ValueError(f"{job['video_id']}: video frames {frames} != JSON frames {len(job['scores'])}")
        encoder = FrozenCLIPEncoder(args.model, args.revision, args.device, args.batch_size,
                                    args.long_text, args.allow_download)
    except (ValueError, OSError, ImportError) as error:
        parser.error(str(error))

    started = time.perf_counter()
    for folder in ("features", "graphs", "frame_scores"):
        (args.output_dir / folder).mkdir(parents=True, exist_ok=True)
    import torch
    import transformers
    summary = {
        "status": "running", "config": asdict(config), "encoder": encoder.metadata,
        "versions": {"python": sys.version, "numpy": np.__version__, "torch": torch.__version__,
                     "transformers": transformers.__version__, "opencv": cv2.__version__},
        "num_videos": len(jobs), "num_frames": sum(len(job["scores"]) for job in jobs),
        "graph_scope": "each video separately; one node per original frame",
        "self_exclusion": "j != i only; other frames sharing the same window explanation remain eligible",
        "topk_ties": "ascending zero-based frame index",
        "identical_embedding_columns_canonicalized": True,
        "short_video_rule": "effective K = min(K,T-1); singleton preserves its original score",
        "window_mapping": "endpoint k covers zero-based frames [previous_endpoint,k)",
        "text_scope": "entire explanation including visual, audio and assessment text; id metadata excluded",
        "propagation_steps": 1, "uses_original_neighbor_scores": True,
        "uses_clip_learned_logit_scale": False, "gt_used_for_calibration": False,
        "input_sha256": {key: value for job in jobs for key, value in job["input_sha256"].items()},
        "videos": [],
    }
    save_json(args.output_dir / "summary.json", summary)
    for number, job in enumerate(jobs, 1):
        video_id = job["video_id"]
        print(f"[{number}/{len(jobs)}] {video_id}: encoding {len(job['scores'])} original frames", flush=True)
        text, text_audit = encoder.encode_texts(job["texts"])
        visual, video_info = encoder.encode_video(job["video_path"], len(job["scores"]))
        calibrated, graph = calibrate_scores(visual, text, job["scores"], config,
                                             job["frame_to_explanation"])
        np.savez_compressed(args.output_dir / "features" / f"{video_id}.npz",
                            image_features=visual, text_features=text,
                            frame_to_explanation=job["frame_to_explanation"],
                            window_endpoints=job["endpoints"], original_scores=job["scores"])
        np.savez_compressed(args.output_dir / "graphs" / f"{video_id}.npz",
                            calibrated_scores=calibrated, **graph)
        (args.output_dir / "frame_scores" / f"{video_id}.txt").write_text(
            "".join(f"{float(value)!r}\n" for value in calibrated), encoding="utf-8")
        own = job["frame_to_explanation"][:, None]
        selected = job["frame_to_explanation"][graph["neighbor_indices"]]
        row = {"video_id": video_id, "video_path": str(job["video_path"]), **video_info,
               "num_explanations": len(job["texts"]), "text_encoding": text_audit,
               "effective_k": graph["effective_k"],
               "changed_frames": int(np.count_nonzero(np.abs(calibrated - job["scores"]) > 1e-12)),
               "mean_absolute_score_change": float(np.abs(calibrated - job["scores"]).mean()),
               "same_window_neighbor_fraction": float((own == selected).mean()) if selected.size else 0.0}
        summary["videos"].append(row)
        save_json(args.output_dir / "summary.json", summary)
        print(f"  done; changed {row['changed_frames']} frames; decoded FPS={video_info['actual_fps']:.6g}", flush=True)
    if args.evaluate:
        result = evaluate_outputs(jobs, args.output_dir, args.gt_dir)
        print(f"Original: AP={result['before_vgsc']['AP']:.8f}, AUC={result['before_vgsc']['AUC']:.8f}")
        print(f"VGSC:     AP={result['after_vgsc']['AP']:.8f}, AUC={result['after_vgsc']['AUC']:.8f}")
    for path, expected in summary["input_sha256"].items():
        if file_hash(Path(path)) != expected:
            raise RuntimeError(f"Input changed during calibration: {path}")
    summary.update(status="completed", elapsed_seconds=time.perf_counter() - started,
                   original_inputs_unchanged=True)
    save_json(args.output_dir / "summary.json", summary)
    print(f"Completed -> {args.output_dir}")


if __name__ == "__main__":
    main()
