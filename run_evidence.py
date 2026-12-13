"""Generate appendix evidence from <video_id>/captions.json using a local VLM."""

import argparse
import json
import math
from pathlib import Path
import re

import numpy as np

from evidence import EvidenceModule, LocalMllamaGenerator, validate_captions
from run_vgsc import file_hash, save_json


def load_caption_jobs(caption_dir, timeline, durations=None, sampled_image_dir=None):
    jobs = []
    for path in sorted(caption_dir.glob('*/captions.json')):
        video_id = path.parent.name
        if not re.fullmatch(r'[A-Za-z0-9_-]+', video_id):
            raise ValueError(f'Unsafe video ID: {video_id}')
        content = path.read_bytes()
        captions = json.loads(content)
        if not isinstance(captions, dict) or not captions:
            raise ValueError(f'{path}: expected nonempty caption object')
        if any(not re.fullmatch(r'[1-9][0-9]*', key) for key in captions):
            raise ValueError(f'{path}: keys must be canonical positive integers')
        keys = sorted(captions, key=int)
        for value in captions.values():
            validate_captions(value)
        duration = None
        images = []
        if timeline == 'sampled-1hz':
            duration = (durations or {}).get(video_id)
            if (type(duration) not in (float, int) or not math.isfinite(duration) or duration <= 0):
                raise ValueError(f'{video_id}: a finite positive duration is required')
            if [int(key) for key in keys] != list(range(1, math.ceil(duration) + 1)):
                raise ValueError(f'{video_id}: one-Hz keys must be 1..ceil(duration), representing t=0,1,...')
            if sampled_image_dir is not None:
                for key in keys:
                    matches = [sampled_image_dir / video_id / f'{key}{suffix}'
                               for suffix in ('.jpg', '.jpeg', '.png')]
                    matches = [image for image in matches if image.is_file()]
                    if len(matches) != 1:
                        raise ValueError(f'{video_id}/{key}: require exactly one sampled JPG/PNG image')
                    images.append(matches[0])
        elif timeline != 'frame-endpoints' or sampled_image_dir is not None:
            raise ValueError('Sampled images require the sampled-1hz timeline')
        jobs.append({'video_id': video_id, 'path': path, 'keys': keys, 'captions': captions,
                     'duration_seconds': duration, 'images': images,
                     'input_sha256': {str(p.resolve()): file_hash(p) for p in [path, *images]}})
    if not jobs:
        raise ValueError('No <video_id>/captions.json files found')
    return jobs


def write_evidence(jobs, module, output_dir, timeline, backend_metadata):
    """Checkpoint complete videos; never invent a score after a parse failure."""
    if output_dir.exists() and any(output_dir.iterdir()):
        raise ValueError('Output directory must be new or empty')
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest = {'status': 'running', 'timeline': timeline, 'evidence': module.metadata,
                'backend': backend_metadata, 'input_sha256': {}, 'videos': [],
                'gt_used_for_scoring': False}
    save_json(output_dir / 'summary.json', manifest)
    for job in jobs:
        scores, explanations, summaries = {}, {}, {}
        for key in job['keys']:
            result = module.score(job['captions'][key])
            scores[key], explanations[key], summaries[key] = (
                result['score'], result['explanation'], result['summary'])
        for name, digest in job['input_sha256'].items():
            if file_hash(Path(name)) != digest:
                raise ValueError(f'Input changed during scoring: {name}')
        vid = job['video_id']
        folder = output_dir / vid
        folder.mkdir()
        save_json(folder / f'{vid}_scores.json', scores)
        save_json(folder / f'{vid}.json', explanations)
        save_json(folder / 'summaries.json', summaries)
        manifest['input_sha256'].update(job['input_sha256'])
        manifest['videos'].append({'video_id': vid, 'num_positions': len(scores),
                                   'duration_seconds': job['duration_seconds']})
        save_json(output_dir / 'summary.json', manifest)
    # Optional feature encoding is tracked separately by main().
    manifest['status'] = 'completed'
    save_json(output_dir / 'summary.json', manifest)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--caption-dir', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--dataset', choices=('mhc', 'hatemm'), required=True)
    parser.add_argument('--timeline', choices=('frame-endpoints', 'sampled-1hz'), required=True)
    parser.add_argument('--durations', type=Path, help='JSON {video_id: duration_seconds}; required for sampled-1hz')
    parser.add_argument('--sampled-image-dir', type=Path,
                        help='Optional one-Hz images <video_id>/<key>.jpg or .png; also produce feature caches')
    parser.add_argument('--clip-model', default='openai/clip-vit-base-patch32')
    parser.add_argument('--model', help='Local LLaMA-3.2-Vision Instruct checkpoint or Hugging Face ID')
    parser.add_argument('--revision')
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--max-new-tokens', type=int, default=512)
    parser.add_argument('--allow-download', action='store_true')
    parser.add_argument('--dry-run', action='store_true', help='Validate inputs without loading models or writing scores')
    args = parser.parse_args()
    try:
        if args.max_new_tokens < 1:
            raise ValueError('max-new-tokens must be positive')
        target = args.output_dir.resolve()
        for source in (args.caption_dir, args.sampled_image_dir, args.durations):
            if source is None:
                continue
            source = source.resolve()
            if target == source or source in target.parents or target in source.parents:
                raise ValueError('Output must be separate from all inputs')
        if target.exists() and (not target.is_dir() or any(target.iterdir())):
            raise ValueError('Output directory must be new or empty')
        if args.timeline == 'sampled-1hz' and args.durations is None:
            raise ValueError('sampled-1hz requires --durations')
        durations = json.loads(args.durations.read_text()) if args.durations else None
        if durations is not None and not isinstance(durations, dict):
            raise ValueError('Durations must be a JSON object')
        jobs = load_caption_jobs(args.caption_dir, args.timeline, durations, args.sampled_image_dir)
        if args.durations:
            for job in jobs:
                job['input_sha256'][str(args.durations.resolve())] = file_hash(args.durations)
        if args.dry_run:
            print(json.dumps({'validated_videos': len(jobs), 'positions': sum(len(j['keys']) for j in jobs),
                              'timeline': args.timeline, 'model_loaded': False, 'scores_generated': False}))
            return
        if not args.model:
            raise ValueError('--model is required for scoring; no substitute model is selected automatically')
        generate = LocalMllamaGenerator(args.model, args.revision, args.device,
                                        args.max_new_tokens, args.allow_download)
        module = EvidenceModule(generate, args.dataset)
        manifest = write_evidence(jobs, module, target, args.timeline, generate.metadata)
        if args.sampled_image_dir:
            from vgsc_encoder import FrozenCLIPEncoder
            manifest['feature_status'] = 'running'
            save_json(target / 'summary.json', manifest)
            # Release the scoring model before loading the image/text encoder.
            del module, generate
            encoder = FrozenCLIPEncoder(args.clip_model, device=args.device,
                                        allow_download=args.allow_download)
            (target / 'features').mkdir()
            for job in jobs:
                vid = job['video_id']
                scores = json.loads((target / vid / f'{vid}_scores.json').read_text())
                texts = json.loads((target / vid / f'{vid}.json').read_text())
                text_features, _ = encoder.encode_texts([texts[key] for key in job['keys']])
                visual = encoder.encode_images(job['images'])
                for name, digest in job['input_sha256'].items():
                    if file_hash(Path(name)) != digest:
                        raise ValueError(f'Input changed during encoding: {name}')
                np.savez_compressed(target / 'features' / f'{vid}.npz',
                                    image_features=visual, text_features=text_features,
                                    original_scores=[scores[key] for key in job['keys']],
                                    sampling_hz=1, duration_seconds=job['duration_seconds'])
            manifest.update(feature_status='completed', encoder=encoder.metadata)
            save_json(target / 'summary.json', manifest)
    except (ValueError, OSError, ImportError) as error:
        parser.error(str(error))
    print(f'Completed evidence for {len(jobs)} videos -> {target}')


if __name__ == '__main__':
    main()
