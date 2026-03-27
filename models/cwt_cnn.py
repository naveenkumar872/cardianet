"""
CWT-CNN module for time-frequency analysis.
Uses Continuous Wavelet Transform (CWT) followed by a 2D CNN
to analyze frequency patterns in ECG signals.
Outputs a 256-dimensional frequency vector.
"""
import torch
import torch.nn as nn
import numpy as np


class CWTLayer(nn.Module):
    """
    Differentiable CWT layer using Morlet wavelets.
    Generates scalogram from 1D signal.
    """
    def __init__(self, num_scales: int = 64, seq_len: int = 5000, fs: float = 500.0):
        super().__init__()
        self.num_scales = num_scales
        self.fs = fs

        # Define scales (frequencies from ~1Hz to ~50Hz)
        scales = np.geomspace(2, fs / 4, num=num_scales)
        # Precompute Morlet wavelet filter bank in frequency domain
        freqs = np.fft.rfftfreq(seq_len, d=1.0 / fs)
        filter_bank = np.zeros((num_scales, len(freqs)))
        omega0 = 6.0  # Morlet wavelet central frequency
        for i, scale in enumerate(scales):
            normalized_freq = scale * freqs * 2 * np.pi / fs
            filter_bank[i] = np.exp(-0.5 * (normalized_freq - omega0) ** 2)

        self.register_buffer('filter_bank',
                             torch.tensor(filter_bank, dtype=torch.float32))
        self.seq_len = seq_len

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch, channels, seq_len)

        Returns:
            Scalogram: (batch, channels, num_scales, seq_len)
        """
        batch, channels, T = x.shape

        # Pad/trim to expected seq_len
        if T < self.seq_len:
            x = nn.functional.pad(x, (0, self.seq_len - T))
        elif T > self.seq_len:
            x = x[:, :, :self.seq_len]

        # FFT
        X_fft = torch.fft.rfft(x, dim=-1)  # (batch, channels, freq_bins)

        # Apply filter bank
        # filter_bank: (num_scales, freq_bins)
        # Broadcast: (batch, channels, 1, freq_bins) * (1, 1, num_scales, freq_bins)
        X_fft = X_fft.unsqueeze(2)  # (batch, channels, 1, freq_bins)
        fb = self.filter_bank.unsqueeze(0).unsqueeze(0)  # (1, 1, num_scales, freq_bins)
        filtered = X_fft * fb  # (batch, channels, num_scales, freq_bins)

        # Inverse FFT
        scalogram = torch.fft.irfft(filtered, n=self.seq_len, dim=-1)

        # Take magnitude
        scalogram = torch.abs(scalogram)

        return scalogram


class CWTCNN(nn.Module):
    """
    CWT-CNN for time-frequency feature extraction.
    Applies CWT to get scalograms, then uses a 2D CNN to extract features.
    """
    def __init__(self, num_leads: int = 12, num_scales: int = 64,
                 seq_len: int = 5000, fs: float = 500.0,
                 feature_dim: int = 256,
                 cnn_channels: list = None,
                 kernel_sizes: list = None,
                 dropout: float = 0.1):
        super().__init__()
        if cnn_channels is None:
            cnn_channels = [32, 64, 128]
        if kernel_sizes is None:
            kernel_sizes = [3, 3, 3]

        self.cwt = CWTLayer(num_scales, seq_len, fs)

        # 2D CNN on scalogram
        layers = []
        in_ch = num_leads
        for out_ch, ks in zip(cnn_channels, kernel_sizes):
            layers.extend([
                nn.Conv2d(in_ch, out_ch, ks, padding=ks // 2),
                nn.BatchNorm2d(out_ch),
                nn.GELU(),
                nn.MaxPool2d(2),
            ])
            in_ch = out_ch

        self.cnn = nn.Sequential(*layers)
        self.adaptive_pool = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(cnn_channels[-1], feature_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch, num_leads, num_samples)

        Returns:
            Frequency vector: (batch, feature_dim)
        """
        # CWT: get scalogram for each lead
        scalogram = self.cwt(x)  # (batch, num_leads, num_scales, seq_len)

        # 2D CNN on scalogram (treat leads as channels)
        features = self.cnn(scalogram)  # (batch, cnn_channels[-1], h, w)

        # Global average pooling
        features = self.adaptive_pool(features)  # (batch, cnn_channels[-1], 1, 1)
        features = features.flatten(1)  # (batch, cnn_channels[-1])

        features = self.dropout(features)
        return self.fc(features)
