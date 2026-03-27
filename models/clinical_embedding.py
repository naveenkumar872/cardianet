"""
Clinical Feature Embedding module.
Embeds physiological features and clinical metrics into a 256-dim vector.
"""
import torch
import torch.nn as nn


class ClinicalEmbedding(nn.Module):
    """
    Embeds clinical/demographic features (age, sex, heart rate, etc.)
    into a dense representation.
    """
    def __init__(self, num_clinical_features: int = 6,
                 feature_dim: int = 256,
                 hidden_dims: list = None,
                 dropout: float = 0.2):
        super().__init__()
        if hidden_dims is None:
            hidden_dims = [64, 128]

        layers = []
        in_dim = num_clinical_features
        for h_dim in hidden_dims:
            layers.extend([
                nn.Linear(in_dim, h_dim),
                nn.LayerNorm(h_dim),
                nn.GELU(),
                nn.Dropout(dropout),
            ])
            in_dim = h_dim

        layers.append(nn.Linear(in_dim, feature_dim))
        self.network = nn.Sequential(*layers)

    def forward(self, clinical_features: torch.Tensor) -> torch.Tensor:
        """
        Args:
            clinical_features: (batch, num_clinical_features)
                Features: [age, sex, heart_rate, rr_interval, pr_interval, qrs_duration]

        Returns:
            Clinical vector: (batch, feature_dim)
        """
        return self.network(clinical_features)
