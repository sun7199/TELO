"""Check numerical edge cases and GT/score alignment."""

import tempfile
import unittest
from pathlib import Path

from evaluation import calculate_frame_metrics, calculate_video_metrics, load_pairs


class EvaluationTests(unittest.TestCase):
    def test_known_areas_use_raw_scores(self):
        metrics = calculate_frame_metrics([0, 0, 1, 1], [0.1, 0.4, 0.35, 0.8])
        self.assertEqual(set(metrics), {"AP", "AUC"})
        self.assertAlmostEqual(metrics["AUC"], 0.75)
        self.assertAlmostEqual(metrics["AP"], 5 / 6)

    def test_ties_and_threshold_equality(self):
        metrics = calculate_frame_metrics([0, 1], [0.5, 0.5])
        self.assertEqual(metrics["AUC"], 0.5)
        self.assertEqual(metrics["AP"], 0.5)
        video = calculate_video_metrics([0, 1], [0.5, 0.5])
        self.assertEqual(video["Acc (%)"], 50)
        self.assertEqual(video["P(H) (%)"], 50)
        self.assertEqual(video["R(H) (%)"], 100)

    def test_perfect_and_reversed_rankings(self):
        perfect = calculate_frame_metrics([0, 1], [0.1, 0.9])
        for name in ("AP", "AUC"):
            self.assertEqual(perfect[name], 1)
        reversed_metrics = calculate_frame_metrics([0, 1], [0.9, 0.1])
        self.assertEqual(reversed_metrics["AUC"], 0)
        video = calculate_video_metrics([0, 1], [0.1, 0.9])
        self.assertTrue(all(value == 100 for value in video.values()))

    def test_video_macro_f1_averages_both_classes(self):
        metrics = calculate_video_metrics([0, 0, 0, 1], [0.1, 0.1, 0.1, 0.1])
        self.assertEqual(metrics["Acc (%)"], 75)
        self.assertAlmostEqual(metrics["M-F1 (%)"], 100 * (6 / 7 + 0) / 2)
        for name in ("F1(H) (%)", "P(H) (%)", "R(H) (%)"):
            self.assertEqual(metrics[name], 0)

    def test_invalid_metric_inputs(self):
        for labels, scores in (
            ([0, 0], [0.1, 0.2]),
            ([0, 1], [0.1, float("nan")]),
        ):
            with self.subTest(labels=labels, scores=scores):
                with self.assertRaises(ValueError):
                    calculate_frame_metrics(labels, scores)
        with self.assertRaises(ValueError):
            calculate_video_metrics([0, 1], [0.1, 0.9], float("nan"))

    def test_loader_matches_relative_paths(self):
        with tempfile.TemporaryDirectory() as directory:
            gt, score = Path(directory) / "gt", Path(directory) / "score"
            gt.mkdir()
            score.mkdir()
            (gt / "b.txt").write_text("0\n1\n")
            (gt / "a.txt").write_text("1\n0\n")
            (score / "a.txt").write_text("0.9\n0.1\n")
            (score / "b.txt").write_text("0.2\n0.8\n")
            labels, scores, manifest = load_pairs(gt, score, expected_length=2)
            self.assertEqual(labels.tolist(), [1, 0, 0, 1])
            self.assertEqual(scores.tolist(), [0.9, 0.1, 0.2, 0.8])
            self.assertEqual(len(manifest), 2)
            self.assertEqual([row["gt_label"] for row in manifest], [1, 1])
            self.assertEqual([row["video_score"] for row in manifest], [0.9, 0.8])

    def test_loader_rejects_missing_extra_invalid_or_misaligned_data(self):
        cases = (
            ("0\n1\n", None, "a.txt"),
            ("0\n1\n", "0.1\n0.9\n", "other.txt"),
            ("0\n1\n", "0.1\n", "a.txt"),
            ("0\n2\n", "0.1\n0.9\n", "a.txt"),
            ("0\n1\n", "nan\n0.9\n", "a.txt"),
            ("0\n1\n", "0.1\n1.1\n", "a.txt"),
            ("0\n", "0.1\n", "a.txt"),
        )
        for gt_text, score_text, score_name in cases:
            with self.subTest(gt=gt_text, score=score_text, name=score_name):
                with tempfile.TemporaryDirectory() as directory:
                    gt, score = Path(directory) / "gt", Path(directory) / "score"
                    gt.mkdir()
                    score.mkdir()
                    (gt / "a.txt").write_text(gt_text)
                    if score_text is not None:
                        (score / score_name).write_text(score_text)
                    with self.assertRaises(ValueError):
                        load_pairs(gt, score, expected_length=2)


if __name__ == "__main__":
    unittest.main()
