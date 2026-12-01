"""Deterministic Relative Position Matrix (Chen & Shi, Eqs. 1–4)."""
import numpy as np


def zscore(values):
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 1 or not values.size or not np.isfinite(values).all():
        raise ValueError("Expected a finite, nonempty one-dimensional series")
    constant = bool(np.all(values == values[0]))
    if constant:
        return np.zeros_like(values), constant
    centered = values - values.mean()
    return centered / values.std(), constant


def paa(values, k):
    """Average successive k-point blocks, including a shorter final block."""
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 1 or not values.size or not isinstance(k, (int, np.integer)) or k < 1:
        raise ValueError("Expected a nonempty one-dimensional series and positive integer k")
    starts = np.arange(0, values.size, k)
    lengths = np.diff(np.r_[starts, values.size])
    return np.add.reduceat(values, starts) / lengths


def position_matrix(segments):
    return segments[None, :] - segments[:, None]


def paper_grayscale(matrix):
    low, high = matrix.min(), matrix.max()
    if low == high:
        return np.full_like(matrix, 127.5, dtype=np.float64)
    return (matrix - low) / (high - low) * 255


def transform(values, k):
    standardized, constant = zscore(values)
    return position_matrix(paa(standardized, k)), constant
