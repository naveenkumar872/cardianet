"""
CNN-Transformer module for spatiotemporal dynamics.
Analyzes waveform morphology and rhythm patterns from 12-lead ECG.
Outputs a 256-dimensional waveform vector.
"""
import torch
import torch.nn as nn
import math


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 5000, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # (1, max_len, d_model)
        self.register_buffer('pe', pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, seq_len, d_model)
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)


class CNNBackbone(nn.Module):
    """Multi-scale 1D CNN for local feature extraction from ECG waveforms."""
    def __init__(self, in_channels: int, channels: list, kernel_sizes: list):
        super().__init__()
        layers = []
        for i, (out_ch, ks) in enumerate(zip(channels, kernel_sizes)):
            layers.append(nn.Conv1d(in_channels, out_ch, ks, padding=ks // 2))
            layers.append(nn.BatchNorm1d(out_ch))
            layers.append(nn.GELU())
            layers.append(nn.MaxPool1d(2))
            in_channels = out_ch
        self.backbone = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, leads, samples)
        return self.backbone(x)


class CNNTransformer(nn.Module):
    """
    CNN-Transformer for spatiotemporal feature extraction.

    CNN extracts local waveform features, Transformer captures
    long-range temporal dependencies.
    """
    def __init__(self, num_leads: int = 12, feature_dim: int = 256,
                 cnn_channels: list = None, kernel_sizes: list = None,
                 transformer_heads: int = 8, transformer_layers: int = 4,
                 dropout: float = 0.1):
        super().__init__()
        if cnn_channels is None:
            cnn_channels = [32, 64, 128]
        if kernel_sizes is None:
            kernel_sizes = [7, 5, 3]

        self.cnn = CNNBackbone(num_leads, cnn_channels, kernel_sizes)

        cnn_out_dim = cnn_channels[-1]
        self.proj = nn.Linear(cnn_out_dim, feature_dim)

        self.pos_encoder = PositionalEncoding(feature_dim, max_len=2500, dropout=dropout)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=feature_dim,
            nhead=transformer_heads,
            dim_feedforward=feature_dim * 4,
            dropout=dropout,
            activation='gelu',
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=transformer_layers)

        self.pool = nn.AdaptiveAvgPool1d(1)
        self.output_proj = nn.Linear(feature_dim, feature_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch, num_leads, num_samples)

        Returns:
            Waveform vector: (batch, feature_dim)
        """
        # CNN: extract local features
        cnn_out = self.cnn(x)  # (batch, cnn_channels[-1], seq_len')

        # Transpose for transformer: (batch, seq_len', cnn_out_dim) -> project
        cnn_out = cnn_out.transpose(1, 2)  # (batch, seq_len', cnn_channels[-1])
        cnn_out = self.proj(cnn_out)  # (batch, seq_len', feature_dim)

        # Positional encoding + Transformer
        cnn_out = self.pos_encoder(cnn_out)
        transformer_out = self.transformer(cnn_out)  # (batch, seq_len', feature_dim)

        # Global average pooling
        transformer_out = transformer_out.transpose(1, 2)  # (batch, feature_dim, seq_len')
        pooled = self.pool(transformer_out).squeeze(-1)  # (batch, feature_dim)

        return self.output_proj(pooled)
