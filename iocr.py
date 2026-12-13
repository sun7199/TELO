"""Refine score intervals using IOCR; GT is used only by optional evaluation."""

import argparse
import csv
import hashlib
import json
import math
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np


BASE_DIR = Path(__file__).resolve().parent


@dataclass(frozen=True)
class IOCRConfig:
    seed_threshold: float = 0.7
    boundary_threshold: float = 0.3
    context_margin: int = 3
    context_weight: float = 1.0
    epsilon: float = 0.05
    gamma: float = 0.5

    def __post_init__(self):
        values = (self.seed_threshold, self.boundary_threshold,
                  self.context_weight, self.epsilon, self.gamma)
        if not all(math.isfinite(value) for value in values):
            raise ValueError("All IOCR parameters must be finite")
        if not 0 <= self.boundary_threshold <= self.seed_threshold <= 1:
            raise ValueError("Require 0 <= Tl <= Th <= 1")
        if type(self.context_margin) is not int or self.context_margin < 1:
            raise ValueError("Context margin m must be a positive integer")
        if min(self.context_weight, self.epsilon, self.gamma) < 0:
            raise ValueError("lambda, epsilon and gamma must be nonnegative")


def connected_components(mask):
    """Return maximal true runs as zero-based [start, end) intervals."""
    padded = np.concatenate(([False], np.asarray(mask, dtype=bool), [False]))
    changes = np.diff(padded.astype(np.int8))
    return list(zip(np.flatnonzero(changes == 1).tolist(),
                    np.flatnonzero(changes == -1).tolist()))


def merge_intervals(intervals):
    merged = []
    for left, right in sorted(intervals):
        if merged and left <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], right))
        else:
            merged.append((left, right))
    return merged


class OriginalSignal:
    """All interval statistics use this unchanged signal, never enhanced scores."""

    def __init__(self, scores, config):
        self.values = np.asarray(scores, dtype=float).copy()
        if self.values.ndim != 1 or self.values.size == 0:
            raise ValueError("Scores must be a nonempty 1-D sequence")
        if not np.isfinite(self.values).all() or ((self.values < 0) | (self.values > 1)).any():
            raise ValueError("Scores must be finite and within [0, 1]")
        self.config = config
        self.prefix = np.concatenate(([0.0], np.cumsum(self.values)))

    def means(self, interval):
        left, right = interval
        n = len(self.values)
        if not 0 <= left < right <= n:
            raise ValueError("Interval must be a nonempty subset of the signal")
        inner = (self.prefix[right] - self.prefix[left]) / (right - left)
        outer_left = max(0, left - self.config.context_margin)
        outer_right = min(n, right + self.config.context_margin)
        outer_count = left - outer_left + outer_right - right
        outer_sum = ((self.prefix[left] - self.prefix[outer_left])
                     + (self.prefix[outer_right] - self.prefix[right]))
        # CameraReady Eq. (12): no context means no contrast enhancement.
        outer = outer_sum / outer_count if outer_count else inner
        return float(inner), float(outer)

    def objective(self, interval):
        inner, outer = self.means(interval)
        return inner - self.config.context_weight * outer

    def refine(self, interval):
        left, right = interval
        objective = self.objective(interval)
        steps = []
        while True:
            candidates = []
            # Left is considered first. max() keeps the first on exact ties.
            for side, position, candidate in (
                ("left", left - 1, (left - 1, right)),
                ("right", right, (left, right + 1)),
            ):
                if not 0 <= position < len(self.values):
                    continue
                if self.values[position] < self.config.boundary_threshold:
                    continue
                candidate_objective = self.objective(candidate)
                if candidate_objective >= objective - self.config.epsilon:
                    candidates.append({
                        "side": side,
                        "added_position": position,
                        "added_score": float(self.values[position]),
                        "interval": candidate,
                        "previous_objective": objective,
                        "objective": candidate_objective,
                    })
            if not candidates:
                break
            chosen = max(candidates, key=lambda candidate: candidate["objective"])
            left, right = chosen["interval"]
            objective = chosen["objective"]
            steps.append(chosen)
        return (left, right), steps


def refine_scores(scores, config=None):
    """Return continuous IOCR scores plus an audit of seeds and expansions."""
    config = config or IOCRConfig()
    signal = OriginalSignal(scores, config)
    seeds = connected_components(signal.values >= config.seed_threshold)
    refinements = []
    for seed in seeds:
        refined, steps = signal.refine(seed)
        refinements.append({"seed": seed, "refined": refined, "steps": steps})
    merged = merge_intervals(row["refined"] for row in refinements)
    output = signal.values.copy()
    intervals = []
    for interval in merged:
        left, right = interval
        inner, outer = signal.means(interval)
        gain = max(0.0, inner - outer)  # Eq. (15) has no lambda factor.
        output[left:right] = np.clip(signal.values[left:right] + config.gamma * gain, 0, 1)
        intervals.append({
            "interval": interval, "mu_in": inner, "mu_out": outer,
            "contrast_gain": gain, "score_increment_before_clipping": config.gamma * gain,
        })
    details = {
        "seeds": seeds,
        "refinements": refinements,
        "merged_intervals": intervals,
        "num_changed_positions": int(np.count_nonzero(output != signal.values)),
    }
    return output, details


def run_evaluation(args):
    before_dir = args.report_dir / "before_evaluation"
    after_dir = args.report_dir / "after_evaluation"
    for scores, destination in ((args.score_dir, before_dir), (args.output_dir, after_dir)):
        subprocess.run([
            sys.executable, str(BASE_DIR / "evaluation.py"),
            "--gt-dir", str(args.gt_dir), "--score-dir", str(scores),
            "--output-dir", str(destination), "--threshold", str(args.video_threshold),
            "--expected-length", str(args.expected_length), "--sample-unit", args.sample_unit,
        ], check=True)
    before = json.loads((before_dir / "metrics.json").read_text())
    after = json.loads((after_dir / "metrics.json").read_text())
    with (args.report_dir / "comparison.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["Level", "Metric", "Before", "After", "Delta"])
        for level in ("frame_level", "video_level"):
            for name, value in before[level].items():
                updated = after[level][name]
                writer.writerow([level, name, value, updated, updated - value])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--score-dir", type=Path, default=BASE_DIR / "scores")
    parser.add_argument("--output-dir", type=Path, default=BASE_DIR / "scores_iocr")
    parser.add_argument("--report-dir", type=Path, default=BASE_DIR / "iocr_results")
    parser.add_argument("--th", type=float, default=0.7)
    parser.add_argument("--tl", type=float, default=0.3)
    parser.add_argument("--margin", type=int, default=3)
    parser.add_argument("--lambda", dest="context_weight", type=float, default=1.0)
    parser.add_argument("--epsilon", type=float, default=0.05)
    parser.add_argument("--gamma", type=float, default=0.5)
    parser.add_argument("--expected-length", type=int, default=97,
                        help="Use 0 to allow variable-length sequences.")
    parser.add_argument("--evaluate", action="store_true")
    parser.add_argument("--gt-dir", type=Path, default=BASE_DIR / "annotations")
    parser.add_argument("--video-threshold", type=float, default=0.5)
    parser.add_argument("--sample-unit", choices=("second", "frame", "sample"), default="second")
    args = parser.parse_args()
    try:
        config = IOCRConfig(args.th, args.tl, args.margin, args.context_weight, args.epsilon, args.gamma)
        if args.expected_length < 0:
            raise ValueError("--expected-length must be nonnegative")
        if not math.isfinite(args.video_threshold) or not 0 <= args.video_threshold <= 1:
            raise ValueError("--video-threshold must be within [0, 1]")
        destinations = [args.score_dir.resolve(), args.output_dir.resolve(), args.report_dir.resolve()]
        for index, first in enumerate(destinations):
            for second in destinations[index + 1:]:
                if first == second or first in second.parents or second in first.parents:
                    raise ValueError("Input, output and report directories must be separate, non-nested paths")
        paths = sorted(args.score_dir.rglob("*.txt"))
        if not paths:
            raise ValueError(f"No score files found in {args.score_dir}")
        if args.output_dir.exists() and any(args.output_dir.iterdir()):
            raise ValueError("Output directory is not empty; choose a new --output-dir")
        if args.report_dir.exists() and any(args.report_dir.iterdir()):
            raise ValueError("Report directory is not empty; choose a new --report-dir")

        # Process every input successfully before writing any output.
        processed = []
        audits = []
        for path in paths:
            content = path.read_bytes()
            tokens = content.decode("utf-8").split()
            original = np.asarray(tokens, dtype=float)
            if args.expected_length and len(original) != args.expected_length:
                raise ValueError(f"{path}: expected {args.expected_length} values")
            output, details = refine_scores(original, config)
            relative = path.relative_to(args.score_dir)
            if np.array_equal(original, output):
                output_content = content
            else:
                output_content = ("\n".join(
                    token if old == new else repr(float(new))
                    for token, old, new in zip(tokens, original, output)
                ) + "\n").encode("utf-8")
            processed.append((relative, output_content))
            audits.append({"file": relative.as_posix(), "num_positions": len(original),
                           "input_sha256": hashlib.sha256(content).hexdigest(), **details})
    except (ValueError, OSError) as error:
        parser.error(str(error))

    for relative, content in processed:
        destination = args.output_dir / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(content)
    args.report_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "parameters": asdict(config),
        "num_videos": len(audits),
        "videos_with_seeds": sum(bool(row["seeds"]) for row in audits),
        "videos_without_seeds": sum(not row["seeds"] for row in audits),
        "modified_videos": sum(row["num_changed_positions"] > 0 for row in audits),
        "modified_positions": sum(row["num_changed_positions"] for row in audits),
        "initial_intervals": sum(len(row["seeds"]) for row in audits),
        "final_intervals": sum(len(row["merged_intervals"]) for row in audits),
        "sample_unit": args.sample_unit,
        "interval_convention": "zero-based [start, end)",
        "empty_outer_context_mean": "mu_in (zero contrast gain)",
        "score_dir": str(args.score_dir.resolve()),
        "output_dir": str(args.output_dir.resolve()),
        "gt_used_for_refinement": False,
    }
    for name, value in (("summary.json", summary), ("intervals.json", audits)):
        (args.report_dir / name).write_text(
            json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if args.evaluate:
        run_evaluation(args)


if __name__ == "__main__":
    main()
