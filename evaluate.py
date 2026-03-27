"""
Evaluation script for CardiaNet.
"""
import os
import yaml
import torch
import numpy as np
import argparse
from torch.utils.data import DataLoader

from models.cardianet import CardiaNet
from models.classifier import evidential_loss
from utils.dataset import PTBXLDataset, get_ptbxl_splits, CLASS_NAMES
from utils.metrics import compute_metrics, compute_uncertainty_metrics
from utils.visualization import plot_confusion_matrix, plot_uncertainty_distribution


def main():
    parser = argparse.ArgumentParser(description="Evaluate CardiaNet")
    parser.add_argument('--config', type=str, default='config/config.yaml')
    parser.add_argument('--checkpoint', type=str, default='checkpoints/best_model.pt')
    args = parser.parse_args()

    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Load test data
    data_path = config['dataset']['path']
    preprocessed_path = config['dataset']['preprocessed_path']
    sampling_rate = config['dataset']['sampling_rate']

    _, _, test_df = get_ptbxl_splits(data_path, sampling_rate)
    test_dataset = PTBXLDataset(test_df, data_path, preprocessed_path,
                                 sampling_rate, use_preprocessed=True)
    test_loader = DataLoader(test_dataset, batch_size=config['training']['batch_size'],
                             shuffle=False, num_workers=4)

    # Load model
    model = CardiaNet(config).to(device)
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()

    print(f"Loaded checkpoint from epoch {checkpoint['epoch']}")
    print(f"Checkpoint Val F1: {checkpoint['val_f1']:.4f}")

    # Evaluate
    all_preds, all_labels, all_probs, all_uncertainties = [], [], [], []

    with torch.no_grad():
        for batch in test_loader:
            signals = batch['signal'].to(device)
            clinical = batch['clinical'].to(device)
            labels = batch['label']

            output = model(signals, clinical)

            all_preds.extend(output['probs'].argmax(dim=-1).cpu().numpy())
            all_labels.extend(labels.numpy())
            all_probs.append(output['probs'].cpu().numpy())
            all_uncertainties.extend(output['uncertainty'].cpu().numpy())

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    all_probs = np.concatenate(all_probs, axis=0)
    all_uncertainties = np.array(all_uncertainties)

    # Compute metrics
    metrics = compute_metrics(all_labels, all_preds, all_probs, CLASS_NAMES)
    unc_metrics = compute_uncertainty_metrics(all_uncertainties, all_labels, all_preds)

    # Print results
    print("\n" + "=" * 60)
    print("TEST RESULTS")
    print("=" * 60)
    print(f"Accuracy:       {metrics['accuracy']:.4f}")
    print(f"F1 (macro):     {metrics['f1_macro']:.4f}")
    print(f"F1 (weighted):  {metrics['f1_weighted']:.4f}")
    print(f"AUROC (macro):  {metrics.get('auroc_macro', 'N/A')}")
    print(f"\nUncertainty (correct):   {unc_metrics['mean_uncertainty_correct']:.4f}")
    print(f"Uncertainty (incorrect): {unc_metrics['mean_uncertainty_incorrect']:.4f}")
    print(f"Uncertainty separation:  {unc_metrics['uncertainty_separation']:.4f}")
    print(f"\n{metrics['classification_report']}")

    # Save visualizations
    results_dir = config['paths']['results']
    os.makedirs(results_dir, exist_ok=True)

    plot_confusion_matrix(
        metrics['confusion_matrix'], CLASS_NAMES,
        save_path=os.path.join(results_dir, 'confusion_matrix.png')
    )

    correct_mask = all_preds == all_labels
    plot_uncertainty_distribution(
        all_uncertainties, correct_mask,
        save_path=os.path.join(results_dir, 'uncertainty_distribution.png')
    )

    print(f"\nResults saved to {results_dir}/")


if __name__ == '__main__':
    main()
