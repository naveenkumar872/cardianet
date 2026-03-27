"""
Denoising module for ECG signals.
Applies bandpass filtering and powerline noise removal.
"""
import numpy as np
from scipy.signal import butter, filtfilt, iirnotch


def butter_bandpass(lowcut: float, highcut: float, fs: float, order: int = 4):
    nyq = 0.5 * fs
    low = lowcut / nyq
    high = highcut / nyq
    b, a = butter(order, [low, high], btype='band')
    return b, a


def bandpass_filter(signal: np.ndarray, lowcut: float, highcut: float,
                    fs: float, order: int = 4) -> np.ndarray:
    b, a = butter_bandpass(lowcut, highcut, fs, order)
    # signal shape: (num_leads, num_samples) or (num_samples,)
    if signal.ndim == 1:
        return filtfilt(b, a, signal)
    return np.apply_along_axis(lambda x: filtfilt(b, a, x), axis=1, arr=signal)


def notch_filter(signal: np.ndarray, freq: float, fs: float,
                 quality: float = 30.0) -> np.ndarray:
    b, a = iirnotch(freq, quality, fs)
    if signal.ndim == 1:
        return filtfilt(b, a, signal)
    return np.apply_along_axis(lambda x: filtfilt(b, a, x), axis=1, arr=signal)


def denoise_ecg(signal: np.ndarray, fs: float, lowcut: float = 0.5,
                highcut: float = 45.0, order: int = 4,
                powerline_freq: float = 50.0) -> np.ndarray:
    """
    Full denoising pipeline: notch filter (powerline) + bandpass filter.

    Args:
        signal: ECG signal array, shape (num_leads, num_samples)
        fs: Sampling frequency in Hz
        lowcut: Lower cutoff for bandpass
        highcut: Upper cutoff for bandpass
        order: Filter order
        powerline_freq: Powerline frequency for notch filter

    Returns:
        Denoised signal with same shape as input
    """
    # Remove powerline interference
    cleaned = notch_filter(signal, powerline_freq, fs)
    # Bandpass filter to remove baseline wander and high-freq noise
    cleaned = bandpass_filter(cleaned, lowcut, highcut, fs, order)
    return cleaned
