"""
Evaluation metrics for CardiaNet.
"""
import numpy as np
from sklearn.metrics import (
    accuracy_score, f1_score, roc_auc_score,
    average_precision_score, classification_report,
    confusion_matrix
)


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray,
                    y_probs: np.ndarray = None, class_names: list = None) -> dict:
    """
    Compute classification metrics.

    Args:
        y_true: ground truth labels (N,)
        y_pred: predicted labels (N,)
        y_probs: predicted probabilities (N, num_classes), optional
        class_names: list of class names

    Returns:
        Dictionary of metrics
    """
    metrics = {
        'accuracy': accuracy_score(y_true, y_pred),
        'f1_macro': f1_score(y_true, y_pred, average='macro', zero_division=0),
        'f1_weighted': f1_score(y_true, y_pred, average='weighted', zero_division=0),
    }

    if y_probs is not None:
        try:
            metrics['auroc_macro'] = roc_auc_score(
                y_true, y_probs, multi_class='ovr', average='macro'
            )
            metrics['auroc_weighted'] = roc_auc_score(
                y_true, y_probs, multi_class='ovr', average='weighted'
            )
        except ValueError:
            metrics['auroc_macro'] = 0.0
            metrics['auroc_weighted'] = 0.0

    if class_names is not None:
        metrics['classification_report'] = classification_report(
            y_true, y_pred, target_names=class_names, zero_division=0
        )

    metrics['confusion_matrix'] = confusion_matrix(y_true, y_pred)

    return metrics


def compute_uncertainty_metrics(uncertainties: np.ndarray,
                                y_true: np.ndarray,
                                y_pred: np.ndarray) -> dict:
    """
    Compute metrics related to uncertainty calibration.

    Args:
        uncertainties: epistemic uncertainty scores (N,)
        y_true: ground truth labels (N,)
        y_pred: predicted labels (N,)

    Returns:
        Dictionary with uncertainty-related metrics
    """
    correct = (y_true == y_pred)

    metrics = {
        'mean_uncertainty': float(np.mean(uncertainties)),
        'mean_uncertainty_correct': float(np.mean(uncertainties[correct])) if correct.any() else 0.0,
        'mean_uncertainty_incorrect': float(np.mean(uncertainties[~correct])) if (~correct).any() else 0.0,
    }

    # Uncertainty should be higher for incorrect predictions
    if correct.any() and (~correct).any():
        metrics['uncertainty_separation'] = (
            metrics['mean_uncertainty_incorrect'] - metrics['mean_uncertainty_correct']
        )
    else:
        metrics['uncertainty_separation'] = 0.0

    return metrics
