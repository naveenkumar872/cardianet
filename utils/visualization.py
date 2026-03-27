"""
Visualization utilities for CardiaNet.
"""
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Optional


def plot_ecg_signal(signal: np.ndarray, lead_names: list = None,
                    fs: float = 500.0, title: str = "12-Lead ECG",
                    save_path: str = None):
    """
    Plot 12-lead ECG signal.

    Args:
        signal: shape (num_leads, num_samples)
        lead_names: list of lead names
        fs: sampling frequency
        title: plot title
        save_path: path to save figure
    """
    if lead_names is None:
        lead_names = ["I", "II", "III", "aVR", "aVL", "aVF",
                      "V1", "V2", "V3", "V4", "V5", "V6"]

    num_leads = signal.shape[0]
    time = np.arange(signal.shape[1]) / fs

    fig, axes = plt.subplots(num_leads, 1, figsize=(14, 16), sharex=True)
    fig.suptitle(title, fontsize=14, fontweight='bold')

    for i in range(num_leads):
        axes[i].plot(time, signal[i], 'b-', linewidth=0.5)
        axes[i].set_ylabel(lead_names[i], rotation=0, labelpad=30)
        axes[i].grid(True, alpha=0.3)

    axes[-1].set_xlabel("Time (s)")
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


def plot_confusion_matrix(cm: np.ndarray, class_names: list,
                          title: str = "Confusion Matrix",
                          save_path: str = None):
    """Plot confusion matrix heatmap."""
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names, ax=ax)
    ax.set_xlabel('Predicted')
    ax.set_ylabel('True')
    ax.set_title(title)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


def plot_training_curves(train_losses: list, val_losses: list,
                         train_accs: list = None, val_accs: list = None,
                         save_path: str = None):
    """Plot training and validation loss/accuracy curves."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Loss
    axes[0].plot(train_losses, label='Train Loss')
    axes[0].plot(val_losses, label='Val Loss')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].set_title('Loss Curves')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Accuracy
    if train_accs and val_accs:
        axes[1].plot(train_accs, label='Train Acc')
        axes[1].plot(val_accs, label='Val Acc')
        axes[1].set_xlabel('Epoch')
        axes[1].set_ylabel('Accuracy')
        axes[1].set_title('Accuracy Curves')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


def plot_uncertainty_distribution(uncertainties: np.ndarray,
                                  correct_mask: np.ndarray,
                                  save_path: str = None):
    """Plot uncertainty distribution for correct vs incorrect predictions."""
    fig, ax = plt.subplots(figsize=(8, 5))

    ax.hist(uncertainties[correct_mask], bins=50, alpha=0.6,
            label='Correct', color='green', density=True)
    ax.hist(uncertainties[~correct_mask], bins=50, alpha=0.6,
            label='Incorrect', color='red', density=True)

    ax.set_xlabel('Uncertainty')
    ax.set_ylabel('Density')
    ax.set_title('Uncertainty Distribution')
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
