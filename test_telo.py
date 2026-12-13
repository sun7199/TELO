"""Analytical and CLI regression checks for the complete post-evidence pipeline."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from iocr import IOCRConfig, OriginalSignal, refine_scores
from telo import predict_video
from vgsc import VGSCConfig


class TeloTests(unittest.TestCase):
    def test_analytical_pipeline_and_max_pooling(self):
        # Orthogonal features tie: each node selects the first other node.
        result = predict_video(np.eye(3), np.eye(3), [0.1, 0.9, 0.1],
                               VGSCConfig(k=1), IOCRConfig(seed_threshold=0.5))
        np.testing.assert_allclose(result['calibrated_scores'], [0.5, 0.5, 0.1])
        np.testing.assert_allclose(result['final_scores'], [0.7, 0.7, 0.1])
        self.assertAlmostEqual(result['video_score'], 0.7)
        self.assertEqual(result['video_label'], 1)
        self.assertEqual(result['iocr']['seeds'], [(0, 2)])

    def test_full_span_has_zero_gain_for_any_lambda(self):
        for weight in (0, 0.5, 1, 5):
            config = IOCRConfig(context_weight=weight)
            signal = OriginalSignal([0.8, 0.9], config)
            inner, outer = signal.means((0, 2))
            self.assertEqual(inner, outer)
            self.assertAlmostEqual(signal.objective((0, 2)), (1 - weight) * inner)
            output, audit = refine_scores([0.8, 0.9], config)
            np.testing.assert_array_equal(output, [0.8, 0.9])
            self.assertEqual(audit['merged_intervals'][0]['contrast_gain'], 0)

    def test_merged_intervals_boost_once_with_real_outer_context(self):
        values = np.array([0.1, 0.75, 0.5, 0.75, 0.1])
        result, audit = refine_scores(values, IOCRConfig(context_weight=0, epsilon=0.3, gamma=0.25))
        self.assertEqual([r['refined'] for r in audit['refinements']], [(1, 4), (1, 4)])
        self.assertEqual(len(audit['merged_intervals']), 1)
        expected = values.copy()
        expected[1:4] += 0.25 * (2 / 3 - 0.1)
        np.testing.assert_allclose(result, expected)

    def test_interval_statistics_against_direct_slices(self):
        rng = np.random.default_rng(27)
        for n in range(1, 16):
            values = rng.random(n)
            signal = OriginalSignal(values, IOCRConfig(context_margin=3))
            for left in range(n):
                for right in range(left + 1, n + 1):
                    outer = np.r_[values[max(0, left - 3):left], values[right:right + 3]]
                    inner_mean = values[left:right].mean()
                    np.testing.assert_allclose(signal.means((left, right)),
                                               [inner_mean, outer.mean() if outer.size else inner_mean],
                                               atol=1e-14)

    def test_invalid_video_threshold(self):
        for value in (float('nan'), -0.1, 1.1):
            with self.assertRaises(ValueError):
                predict_video(np.eye(2), np.eye(2), [0.1, 0.9], video_threshold=value)

    def test_cache_cli_and_overwrite_protection(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, output = root / 'features', root / 'output'
            source.mkdir()
            cache = source / 'example.npz'
            np.savez(cache, image_features=np.eye(3), text_features=np.eye(3),
                     original_scores=[0.1, 0.9, 0.1])
            before = cache.read_bytes()
            command = [sys.executable, str(Path(__file__).with_name('run_telo.py')),
                       '--feature-dir', str(source), '--output-dir', str(output),
                       '--k', '1', '--th', '0.5']
            subprocess.run(command, check=True, capture_output=True, text=True)
            summary = json.loads((output / 'summary.json').read_text())
            self.assertEqual(summary['status'], 'completed')
            self.assertFalse(summary['gt_used_for_inference'])
            np.testing.assert_allclose(np.loadtxt(output / 'frame_scores/example.txt'), [0.7, 0.7, 0.1])
            self.assertEqual(cache.read_bytes(), before)
            retry = subprocess.run(command, capture_output=True, text=True)
            self.assertNotEqual(retry.returncode, 0)
            self.assertIn('empty or new', retry.stderr)


if __name__ == '__main__':
    unittest.main()
