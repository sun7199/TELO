"""Report frame-level AP/AUC and video-level binary classification metrics.

Each input position is one evaluation sample. The current data has one sample
per second. Video GT is max(GT); video prediction is max(score) >= threshold.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import sklearn
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    precision_recall_fscore_support,
    roc_auc_score,
)


BASE_DIR = Path(__file__).resolve().parent


def load_pairs(gt_dir, score_dir, expected_length=97):
    """Align each video by relative path and retain video-level aggregates."""
    gt_files = {path.relative_to(gt_dir): path for path in gt_dir.rglob("*.txt")}
    score_files = {
        path.relative_to(score_dir): path for path in score_dir.rglob("*.txt")
    }
    if not gt_files:
        raise ValueError(f"No GT .txt files found in {gt_dir}")
    missing = sorted(gt_files.keys() - score_files.keys())
    extra = sorted(score_files.keys() - gt_files.keys())
    if missing or extra:
        raise ValueError(f"File mismatch: missing scores={missing}; extra scores={extra}")

    labels, scores, videos = [], [], []
    for relative in sorted(gt_files):
        gt = np.asarray(gt_files[relative].read_text().split(), dtype=float)
        score = np.asarray(score_files[relative].read_text().split(), dtype=float)
        if not gt.size or gt.size != score.size:
            raise ValueError(f"{relative}: GT/score lengths differ or are empty")
        if expected_length and gt.size != expected_length:
            raise ValueError(f"{relative}: expected {expected_length} values, got {gt.size}")
        try:
            gt, score = validate_arrays(gt, score)
        except ValueError as error:
            raise ValueError(f"{relative}: {error}") from error
        labels.append(gt.astype(np.int8))
        scores.append(score)
        videos.append({
            "file": relative.as_posix(),
            "samples": int(gt.size),
            "positive_samples": int(gt.sum()),
            "gt_label": int(gt.max()),
            "video_score": float(score.max()),
        })
    return np.concatenate(labels), np.concatenate(scores), videos


def validate_arrays(y_true, y_score):
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score, dtype=float)
    if y_true.ndim != 1 or y_score.shape != y_true.shape or not y_true.size:
        raise ValueError("GT and scores must be nonempty aligned 1-D arrays")
    if not np.isin(y_true, [0, 1]).all():
        raise ValueError("GT must contain only 0 or 1")
    if not np.isfinite(y_score).all() or ((y_score < 0) | (y_score > 1)).any():
        raise ValueError("Scores must be finite and within [0, 1]")
    return y_true, y_score


def calculate_frame_metrics(y_true, y_score):
    """Pool all positions; calculate AP and ROC-AUC using raw scores."""
    y_true, y_score = validate_arrays(y_true, y_score)
    if np.unique(y_true).size != 2:
        raise ValueError("Frame-level AUC requires both GT classes, 0 and 1")
    return {
        "AP": float(average_precision_score(y_true, y_score)),
        "AUC": float(roc_auc_score(y_true, y_score)),
    }


def calculate_video_metrics(video_true, video_score, threshold=0.5):
    """Give each video equal weight; H denotes GT class 1 (hate)."""
    video_true, video_score = validate_arrays(video_true, video_score)
    if not np.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("Threshold must be finite and within [0, 1]")
    prediction = (video_score >= threshold).astype(np.int8)
    precision, recall, f1, _ = precision_recall_fscore_support(
        video_true, prediction, labels=[0, 1], average=None, zero_division=0
    )
    return {
        "Acc (%)": float(accuracy_score(video_true, prediction) * 100),
        "M-F1 (%)": float(f1.mean() * 100),
        "F1(H) (%)": float(f1[1] * 100),
        "P(H) (%)": float(precision[1] * 100),
        "R(H) (%)": float(recall[1] * 100),
    }


def save_results(output_dir, results, videos):
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "metrics.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    summary = {
        "Frame AP": results["frame_level"]["AP"],
        "Frame AUC": results["frame_level"]["AUC"],
        **results["video_level"],
    }
    with (output_dir / "summary.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summary))
        writer.writeheader()
        writer.writerow(summary)
    with (output_dir / "video_predictions.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(videos[0]))
        writer.writeheader()
        writer.writerows(videos)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gt-dir", type=Path, default=BASE_DIR / "annotations")
    parser.add_argument("--score-dir", type=Path, default=BASE_DIR / "scores")
    parser.add_argument("--output-dir", type=Path, default=BASE_DIR / "evaluation_results")
    parser.add_argument("--threshold", type=float, default=0.5,
                        help="Video-level threshold applied to each video's maximum score.")
    parser.add_argument("--expected-length", type=int, default=97,
                        help="Expected positions per video; use 0 to allow variable lengths.")
    parser.add_argument("--sample-unit", choices=("second", "frame", "sample"), default="second",
                        help="Metadata label only; does not resample the input data.")
    args = parser.parse_args()
    if args.expected_length < 0:
        parser.error("--expected-length must be nonnegative")
    try:
        y_true, y_score, videos = load_pairs(args.gt_dir, args.score_dir, args.expected_length)
        frame_metrics = calculate_frame_metrics(y_true, y_score)
        video_metrics = calculate_video_metrics(
            [row["gt_label"] for row in videos],
            [row["video_score"] for row in videos],
            args.threshold,
        )
    except (ValueError, OSError) as error:
        parser.error(str(error))
    for video in videos:
        video["pred_label"] = int(video["video_score"] >= args.threshold)
    results = {
        "frame_level": frame_metrics,
        "video_level": video_metrics,
        "evaluation": {
            "num_videos": len(videos),
            "num_samples": len(y_true),
            "sample_unit": args.sample_unit,
            "frame_aggregation": "all aligned positions pooled across all videos",
            "video_gt_rule": "max(GT) == 1",
            "video_prediction_rule": "max(score) >= threshold",
            "video_threshold": args.threshold,
            "macro_f1_rule": "(F1(normal) + F1(hate)) / 2",
            "gt_dir": str(args.gt_dir.resolve()),
            "score_dir": str(args.score_dir.resolve()),
            "sklearn_version": sklearn.__version__,
        },
    }
    save_results(args.output_dir, results, videos)
    print(f"Videos: {len(videos)} | Samples: {len(y_true)} | Input unit: {args.sample_unit}")
    print("Frame level: " + " | ".join(f"{key}: {value:.6f}" for key, value in frame_metrics.items()))
    print("Video level: " + " | ".join(f"{key}: {value:.2f}" for key, value in video_metrics.items()))
    print(f"Video prediction: max(score) >= {args.threshold}")
    print(f"Results: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
