"""Evaluation metrics for TriAnchor-ID experiments."""

import numpy as np


def l2_normalize(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Return L2-normalized vector."""
    x = np.asarray(x, dtype=np.float32)
    return x / max(float(np.linalg.norm(x)), eps)


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity between two embedding vectors."""
    a = l2_normalize(a)
    b = l2_normalize(b)
    return float(np.dot(a, b))


def identity_drift(a: np.ndarray, b: np.ndarray) -> float:
    """Identity drift defined as one minus cosine similarity."""
    return 1.0 - cosine_similarity(a, b)


def summarize_metric(values, confidence: float = 1.96):
    """Return mean, std, n, and approximate 95% confidence interval."""
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[~np.isnan(arr)]
    n = int(arr.size)
    if n == 0:
        return {"n": 0, "mean": np.nan, "std": np.nan, "ci95": np.nan}
    mean = float(arr.mean())
    std = float(arr.std(ddof=1)) if n > 1 else 0.0
    ci95 = float(confidence * std / np.sqrt(n)) if n > 1 else 0.0
    return {"n": n, "mean": mean, "std": std, "ci95": ci95}
