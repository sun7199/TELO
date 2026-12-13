"""Visual-Grounded Semantic Calibration, CameraReady equations (3)--(7).

This module consumes frozen image/text embeddings. It has no access to GT and
performs exactly one simultaneous propagation step using original scores.
"""

from dataclasses import dataclass
import math

import numpy as np


@dataclass(frozen=True)
class VGSCConfig:
    k: int = 3
    tau: float = 1.0
    alpha: float = 0.5
    query_batch_size: int = 256

    def __post_init__(self):
        if type(self.k) is not int or self.k < 1:
            raise ValueError("K must be a positive integer")
        if not math.isfinite(self.tau) or self.tau <= 0:
            raise ValueError("tau must be finite and positive")
        if not math.isfinite(self.alpha) or not 0 <= self.alpha <= 1:
            raise ValueError("alpha must be in [0, 1]")
        if type(self.query_batch_size) is not int or self.query_batch_size < 1:
            raise ValueError("Query batch size must be a positive integer")


def normalize_features(values):
    """L2 normalization for cosine relevance, with invalid embeddings rejected."""
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 2 or 0 in values.shape or not np.isfinite(values).all():
        raise ValueError("Embeddings must be a finite nonempty 2-D matrix")
    norms = np.linalg.norm(values, axis=1, keepdims=True)
    if (norms <= 0).any() or not np.isfinite(norms).all():
        raise ValueError("Embedding norms must be finite and nonzero")
    return values / norms


def calibrate_scores(image_features, text_features, original_scores,
                     config=None, frame_to_explanation=None):
    """Return calibrated scores and the auditable directed Top-K graph.

    image_features: [T,D], one original image embedding for every frame.
    text_features: [M,D], either one embedding per frame or one per input window.
    frame_to_explanation: [T] maps frame j to its explanation embedding. Repeated
      explanations are stored once, but all T frames remain separate graph nodes.
    The caller must invoke this independently for each video. Only j=i is
    excluded. Exact similarity ties are broken by ascending frame index.
    """
    config = config or VGSCConfig()
    visual = normalize_features(image_features)
    textual = normalize_features(text_features)
    scores = np.asarray(original_scores, dtype=np.float64)
    n = len(visual)
    if visual.shape[1] != textual.shape[1]:
        raise ValueError("Image and text projection dimensions must match")
    if scores.shape != (n,) or not np.isfinite(scores).all() or ((scores < 0) | (scores > 1)).any():
        raise ValueError("One finite score in [0,1] is required per image frame")
    if frame_to_explanation is None:
        if len(textual) != n:
            raise ValueError("Provide a frame mapping for window-level explanations")
        mapping = np.arange(n)
    else:
        mapping = np.asarray(frame_to_explanation)
        if (mapping.shape != (n,) or mapping.dtype.kind not in "iu"
                or (mapping < 0).any() or (mapping >= len(textual)).any()):
            raise ValueError("Invalid frame-to-explanation mapping")
    # Identical vectors must produce identical relevance, even when GEMM uses
    # different kernels for trailing columns. Deduplicate feature columns only;
    # every original frame remains a separate eligible graph node.
    unique_textual, explanation_to_unique = np.unique(textual, axis=0, return_inverse=True)
    frame_to_unique = explanation_to_unique[mapping]
    effective_k = min(config.k, n - 1)
    neighbors = np.empty((n, effective_k), dtype=np.int32)
    relevance = np.empty((n, effective_k), dtype=np.float64)
    weights = np.empty_like(relevance)
    propagated = scores.copy()
    for start in range(0, n, config.query_batch_size):
        if not effective_k:
            break  # No other frame exists; preserve its original score.
        stop = min(n, start + config.query_batch_size)
        # Eq. (3). Indexing expands identical window embeddings algebraically;
        # this is equivalent to materializing T separate explanation embeddings.
        similarities = np.clip(visual[start:stop] @ unique_textual.T, -1.0, 1.0)[:, frame_to_unique]
        similarities[np.arange(stop - start), np.arange(start, stop)] = -np.inf
        # Eq. (4), deterministic tie handling; self can never enter Top-K.
        selected = np.argsort(-similarities, axis=1, kind="stable")[:, :effective_k]
        r = np.take_along_axis(similarities, selected, axis=1)
        # Eq. (5) uses tau=1. Other values are an optional legacy extension.
        with np.errstate(over="ignore", under="ignore"):
            exponentials = np.exp((r - r.max(axis=1, keepdims=True)) * config.tau)
        w = exponentials / exponentials.sum(axis=1, keepdims=True)
        # Eq. (6): always read original neighbor scores, never updated outputs.
        propagated[start:stop] = (w * scores[selected]).sum(axis=1)
        neighbors[start:stop], relevance[start:stop], weights[start:stop] = selected, r, w
    # Eq. (7). Clipping only protects against last-bit floating-point roundoff.
    calibrated = np.clip(config.alpha * scores + (1 - config.alpha) * propagated, 0.0, 1.0)
    return calibrated, {
        "neighbor_indices": neighbors,
        "neighbor_relevance": relevance,
        "neighbor_weights": weights,
        "neighborhood_scores": propagated,
        "effective_k": effective_k,
    }
