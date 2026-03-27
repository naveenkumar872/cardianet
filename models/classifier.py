"""
Uncertainty-Aware Classification Head using Evidential Deep Learning.
Uses Dirichlet distribution for uncertainty quantification.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class EvidentialClassifier(nn.Module):
    """
    Evidential Learning classification head.

    Predicts Dirichlet distribution parameters (evidence) instead of
    class probabilities. Enables uncertainty quantification.
    """
    def __init__(self, feature_dim: int = 256, num_classes: int = 5,
                 hidden_dim: int = 512, dropout: float = 0.3):
        super().__init__()
        self.num_classes = num_classes

        self.head = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, num_classes),
        )

    def forward(self, x: torch.Tensor) -> dict:
        """
        Args:
            x: fused feature vector (batch, feature_dim)

        Returns:
            Dictionary with:
                - evidence: (batch, num_classes) non-negative evidence
                - alpha: (batch, num_classes) Dirichlet parameters
                - probs: (batch, num_classes) predicted probabilities
                - uncertainty: (batch,) epistemic uncertainty
        """
        # Get evidence (must be non-negative)
        evidence = F.softplus(self.head(x))

        # Dirichlet parameters
        alpha = evidence + 1.0  # alpha_k = e_k + 1

        # Dirichlet strength
        S = alpha.sum(dim=-1, keepdim=True)  # (batch, 1)

        # Predicted probabilities (expected value of Dirichlet)
        probs = alpha / S

        # Epistemic uncertainty: num_classes / S
        uncertainty = self.num_classes / S.squeeze(-1)

        return {
            'evidence': evidence,
            'alpha': alpha,
            'probs': probs,
            'uncertainty': uncertainty,
        }


def evidential_loss(output: dict, targets: torch.Tensor,
                    kl_weight: float = 0.1, num_classes: int = 5) -> torch.Tensor:
    """
    Evidential deep learning loss = type II maximum likelihood + KL divergence.

    Args:
        output: dict from EvidentialClassifier
        targets: (batch,) class indices
        kl_weight: weight for KL divergence regularization
        num_classes: number of classes

    Returns:
        Total loss scalar
    """
    alpha = output['alpha']
    S = alpha.sum(dim=-1, keepdim=True)

    # One-hot encode targets
    one_hot = F.one_hot(targets, num_classes=num_classes).float()

    # Type II Maximum Likelihood loss (Bayes risk with squared error)
    mse = (one_hot - alpha / S) ** 2
    var = alpha * (S - alpha) / (S ** 2 * (S + 1))
    loss_mse = (mse + var).sum(dim=-1).mean()

    # KL divergence of Dirichlet from uniform prior
    alpha_tilde = one_hot + (1 - one_hot) * alpha
    S_tilde = alpha_tilde.sum(dim=-1, keepdim=True)

    kl = (
        torch.lgamma(S_tilde.squeeze(-1)) - torch.lgamma(torch.tensor(float(num_classes), device=alpha.device))
        - torch.lgamma(alpha_tilde).sum(dim=-1)
        + ((alpha_tilde - 1) * (torch.digamma(alpha_tilde) - torch.digamma(S_tilde))).sum(dim=-1)
    ).mean()

    return loss_mse + kl_weight * kl
