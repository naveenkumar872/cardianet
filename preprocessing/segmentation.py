"""
Segmentation module for ECG signals.
Creates fixed-length signal windows.
"""
import numpy as np


def segment_ecg(signal: np.ndarray, window_size: int,
                overlap: int = 0) -> np.ndarray:
    """
    Segment ECG signal into fixed-length windows.

    Args:
        signal: shape (num_leads, num_samples)
        window_size: number of samples per window
        overlap: number of overlapping samples between windows

    Returns:
        Array of shape (num_windows, num_leads, window_size)
    """
    num_leads, num_samples = signal.shape
    step = window_size - overlap

    if num_samples < window_size:
        # Pad with zeros if signal is shorter than window
        padded = np.zeros((num_leads, window_size), dtype=signal.dtype)
        padded[:, :num_samples] = signal
        return padded[np.newaxis, ...]

    num_windows = (num_samples - window_size) // step + 1
    segments = []
    for i in range(num_windows):
        start = i * step
        end = start + window_size
        segments.append(signal[:, start:end])

    return np.stack(segments, axis=0)
