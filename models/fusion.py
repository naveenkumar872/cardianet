"""
Attention-Based Fusion module.
Fuses four 256-dim feature vectors using cross-attention.
"""
import torch
import torch.nn as nn


class CrossAttentionFusion(nn.Module):
    """
    Fuses multiple feature vectors using multi-head cross-attention.

    Takes four 256-dim vectors (waveform, spatial, clinical, frequency),
    treats them as a sequence, and applies self-attention to produce
    a fused representation.
    """
    def __init__(self, feature_dim: int = 256, num_heads: int = 8,
                 dropout: float = 0.1):
        super().__init__()
        self.feature_dim = feature_dim

        # Learnable modality type embeddings
        self.modality_embeddings = nn.Parameter(
            torch.randn(4, feature_dim) * 0.02
        )

        # Cross-attention layer
        self.cross_attention = nn.MultiheadAttention(
            embed_dim=feature_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True
        )
        self.norm1 = nn.LayerNorm(feature_dim)

        # Feed-forward network after attention
        self.ffn = nn.Sequential(
            nn.Linear(feature_dim, feature_dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(feature_dim * 4, feature_dim),
            nn.Dropout(dropout),
        )
        self.norm2 = nn.LayerNorm(feature_dim)

        # Final projection to merge attended tokens
        self.output_proj = nn.Sequential(
            nn.Linear(feature_dim * 4, feature_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(feature_dim * 2, feature_dim),
        )

    def forward(self, waveform: torch.Tensor, spatial: torch.Tensor,
                clinical: torch.Tensor, frequency: torch.Tensor) -> torch.Tensor:
        """
        Args:
            waveform:  (batch, feature_dim) - from CNN-Transformer
            spatial:   (batch, feature_dim) - from GNN
            clinical:  (batch, feature_dim) - from Clinical Embedding
            frequency: (batch, feature_dim) - from CWT-CNN

        Returns:
            Fused feature vector: (batch, feature_dim)
        """
        # Stack as sequence: (batch, 4, feature_dim)
        tokens = torch.stack([waveform, spatial, clinical, frequency], dim=1)

        # Add modality embeddings
        tokens = tokens + self.modality_embeddings.unsqueeze(0)

        # Self-attention across modalities
        attended, _ = self.cross_attention(tokens, tokens, tokens)
        tokens = self.norm1(tokens + attended)

        # Feed-forward
        ff_out = self.ffn(tokens)
        tokens = self.norm2(tokens + ff_out)

        # Concatenate all attended tokens and project
        fused = tokens.reshape(tokens.size(0), -1)  # (batch, 4 * feature_dim)
        fused = self.output_proj(fused)  # (batch, feature_dim)

        return fused
