"""
Full preprocessing pipeline: Denoising → Normalization → Segmentation
"""
import numpy as np
from .denoising import denoise_ecg
from .normalization import normalize_ecg
from .segmentation import segment_ecg


class PreprocessingPipeline:
    def __init__(self, config: dict):
        self.config = config
        dn = config.get("denoising", {})
        self.lowcut = dn.get("lowcut", 0.5)
        self.highcut = dn.get("highcut", 45.0)
        self.order = dn.get("order", 4)
        self.powerline_freq = dn.get("powerline_freq", 50.0)

        nm = config.get("normalization", {})
        self.norm_method = nm.get("method", "zscore")

        sg = config.get("segmentation", {})
        self.window_size = sg.get("window_size", 5000)
        self.overlap = sg.get("overlap", 0)

    def __call__(self, signal: np.ndarray, fs: float) -> np.ndarray:
        """
        Process a single ECG recording.

        Args:
            signal: raw ECG, shape (num_leads, num_samples)
            fs: sampling frequency

        Returns:
            Preprocessed segments, shape (num_windows, num_leads, window_size)
        """
        # Step 1: Denoise
        signal = denoise_ecg(signal, fs, self.lowcut, self.highcut,
                             self.order, self.powerline_freq)

        # Step 2: Normalize
        signal = normalize_ecg(signal, method=self.norm_method)

        # Step 3: Segment
        segments = segment_ecg(signal, self.window_size, self.overlap)

        return segments
