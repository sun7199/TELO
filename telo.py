

import math

import numpy as np

from iocr import refine_scores
from vgsc import calibrate_scores


def predict_video(image_features, text_features, original_scores, vgsc_config=None,
                  iocr_config=None, frame_to_explanation=None, video_threshold=0.5):
  
    if not math.isfinite(video_threshold) or not 0 <= video_threshold <= 1:
        raise ValueError("Video threshold must be finite and in [0, 1]")
    calibrated, graph = calibrate_scores(
        image_features, text_features, original_scores, vgsc_config, frame_to_explanation)
    final, intervals = refine_scores(calibrated, iocr_config)
    video_score = float(np.max(final))
    return {
        "original_scores": np.asarray(original_scores, dtype=float).copy(),
        "calibrated_scores": calibrated,
        "final_scores": final,
        "graph": graph,
        "iocr": intervals,
        "video_score": video_score,
        "video_label": int(video_score >= video_threshold),
    }
