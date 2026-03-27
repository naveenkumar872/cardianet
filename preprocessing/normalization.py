"""
Normalization module for ECG signals.
Standardizes signal amplitude across leads.
"""
import numpy as np


def zscore_normalize(signal: np.ndarray, axis: int = -1) -> np.ndarray:
    """
    Z-score normalization per lead.

    Args:
        signal: shape (num_leads, num_samples)
        axis: axis along which to normalize

    Returns:
        Normalized signal
    """
    mean = np.mean(signal, axis=axis, keepdims=True)
    std = np.std(signal, axis=axis, keepdims=True)
    std = np.where(std == 0, 1.0, std)  # avoid division by zero
    return (signal - mean) / std


def minmax_normalize(signal: np.ndarray, axis: int = -1) -> np.ndarray:
    """Min-max normalization to [0, 1] per lead."""
    min_val = np.min(signal, axis=axis, keepdims=True)
    max_val = np.max(signal, axis=axis, keepdims=True)
    range_val = max_val - min_val
    range_val = np.where(range_val == 0, 1.0, range_val)
    return (signal - min_val) / range_val


def normalize_ecg(signal: np.ndarray, method: str = "zscore") -> np.ndarray:
    """
    Normalize ECG signal.

    Args:
        signal: shape (num_leads, num_samples)
        method: 'zscore' or 'minmax'

    Returns:
        Normalized signal
    """
    if method == "zscore":
        return zscore_normalize(signal, axis=-1)
    elif method == "minmax":
        return minmax_normalize(signal, axis=-1)
    else:
        raise ValueError(f"Unknown normalization method: {method}")
