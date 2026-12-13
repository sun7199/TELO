"""Appendix evaluation alignment: one score/second -> uniform 30-fps grid."""

import math

import numpy as np


def expand_seconds_to_frames(scores, duration_seconds):
    values = np.asarray(scores, dtype=float)
    if not math.isfinite(duration_seconds) or duration_seconds <= 0:
        raise ValueError('Duration must be finite and positive')
    if (values.ndim != 1 or len(values) != math.ceil(duration_seconds)
            or not np.isfinite(values).all() or ((values < 0) | (values > 1)).any()):
        raise ValueError('Require ceil(duration_seconds) finite one-Hz scores in [0,1]')
    # Frame n has timestamp n/30; trim the final partial second to ceil(30 D).
    return np.repeat(values, 30)[:math.ceil(30 * duration_seconds)]
