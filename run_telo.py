"""Run VGSC -> IOCR -> video prediction from run_vgsc.py feature caches."""

import argparse
from dataclasses import asdict
import math
import json
from pathlib import Path

import numpy as np

from iocr import IOCRConfig
from run_vgsc import file_hash, save_json
from telo import predict_video
from vgsc import VGSCConfig
from timeline import expand_seconds_to_frames


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--feature-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--k", type=int, default=3)
    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument("--query-batch-size", type=int, default=256)
    parser.add_argument("--th", type=float, default=0.7)
    parser.add_argument("--tl", type=float, default=0.3)
    parser.add_argument("--margin", type=int, default=3)
    parser.add_argument("--lambda", dest="context_weight", type=float, default=1.0)
    parser.add_argument("--epsilon", type=float, default=0.05)
    parser.add_argument("--gamma", type=float, default=0.5)
    parser.add_argument("--video-threshold", type=float, default=0.5)
    args = parser.parse_args()
    try:
        vgsc = VGSCConfig(k=args.k, alpha=args.alpha, query_batch_size=args.query_batch_size)
        iocr = IOCRConfig(args.th, args.tl, args.margin, args.context_weight, args.epsilon, args.gamma)
        if not math.isfinite(args.video_threshold) or not 0 <= args.video_threshold <= 1:
            raise ValueError("Video threshold must be finite and in [0, 1]")
        source, destination = args.feature_dir.resolve(), args.output_dir.resolve()
        if source == destination or source in destination.parents or destination in source.parents:
            raise ValueError("Feature and output directories must be separate and non-nested")
        if destination.exists() and (not destination.is_dir() or any(destination.iterdir())):
            raise ValueError("Output directory must be empty or new")
        paths = sorted(source.glob("*.npz"))
        if not paths:
            raise ValueError("No feature caches found")
        source_manifest = source.parent / 'summary.json'
        if source_manifest.exists():
            upstream = json.loads(source_manifest.read_text())
            if upstream.get('status') != 'completed' or upstream.get('feature_status', 'completed') != 'completed':
                raise ValueError('Upstream feature/evidence run is incomplete')
        # Check cache schemas before creating output. Never load pickled objects.
        for path in paths:
            with np.load(path, allow_pickle=False) as cache:
                required = {"image_features", "text_features", "original_scores"}
                if not required <= set(cache.files):
                    raise ValueError(f"{path}: missing {sorted(required - set(cache.files))}")
                if 'sampling_hz' in cache or 'duration_seconds' in cache:
                    if not {'sampling_hz', 'duration_seconds'} <= set(cache.files):
                        raise ValueError(f'{path}: sampling_hz and duration_seconds must be paired')
                    if cache['sampling_hz'].shape != () or float(cache['sampling_hz']) != 1:
                        raise ValueError(f'{path}: only explicit one-Hz sampled caches are supported')
                    if cache['duration_seconds'].shape != ():
                        raise ValueError(f'{path}: duration_seconds must be a scalar')
                    expand_seconds_to_frames(cache['original_scores'], float(cache['duration_seconds']))
        summary = {
            "status": "running", "vgsc_config": asdict(vgsc), "iocr_config": asdict(iocr),
            "video_threshold": args.video_threshold, "video_pooling": "max(final_scores)",
            "interval_convention": "zero-based [start, end)", "margin_unit": "input position",
            "empty_outer_context_mean": "mu_in (zero contrast gain)",
            "gt_used_for_inference": False, "input_sha256": {}, "videos": [],
            "evidence_source": "existing scores and frozen embeddings; no new VLM inference",
        }
        for folder in ("frame_scores", "sample_scores", "graphs", "intervals"):
            (destination / folder).mkdir(parents=True, exist_ok=True)
        save_json(destination / "summary.json", summary)
        for path in paths:
            checksum = file_hash(path)
            with np.load(path, allow_pickle=False) as cache:
                result = predict_video(
                    cache["image_features"], cache["text_features"], cache["original_scores"],
                    vgsc, iocr, cache["frame_to_explanation"] if "frame_to_explanation" in cache else None,
                    args.video_threshold)
                duration = float(cache['duration_seconds']) if 'sampling_hz' in cache else None
            if file_hash(path) != checksum:
                raise ValueError(f"Input changed during inference: {path}")
            summary["input_sha256"][str(path)] = checksum
            evaluation_scores = (expand_seconds_to_frames(result['final_scores'], duration)
                                 if duration is not None else result['final_scores'])
            np.savetxt(destination / "frame_scores" / f"{path.stem}.txt", evaluation_scores, fmt="%.17g")
            np.savetxt(destination / "sample_scores" / f"{path.stem}.txt", result['final_scores'], fmt="%.17g")
            np.savez_compressed(destination / "graphs" / path.name,
                                original_scores=result["original_scores"],
                                calibrated_scores=result["calibrated_scores"],
                                final_scores=result["final_scores"], **result["graph"])
            save_json(destination / "intervals" / f"{path.stem}.json", result["iocr"])
            summary["videos"].append({
                "video_id": path.stem, "num_positions": len(result["final_scores"]),
                "video_score": result["video_score"], "video_label": result["video_label"],
                "effective_k": result["graph"]["effective_k"],
                "iocr_changed_positions": result["iocr"]["num_changed_positions"],
                "timeline": "sampled-1hz" if duration is not None else "legacy-input-positions",
                "duration_seconds": duration, "num_evaluation_positions": len(evaluation_scores),
            })
            save_json(destination / "summary.json", summary)
        summary["status"] = "completed"
        save_json(destination / "summary.json", summary)
    except (ValueError, OSError, KeyError) as error:
        parser.error(str(error))
    print(f"Completed {len(paths)} videos -> {destination}")


if __name__ == "__main__":
    main()
