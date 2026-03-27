"""
Training script for CardiaNet.
"""
import os
import yaml
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
import numpy as np
from tqdm import tqdm
import argparse

from models.cardianet import CardiaNet
from models.classifier import evidential_loss
from utils.dataset import PTBXLDataset, get_ptbxl_splits, CLASS_NAMES
from utils.metrics import compute_metrics, compute_uncertainty_metrics
from utils.visualization import plot_training_curves


def set_seed(seed: int):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    torch.backends.cudnn.deterministic = True


def train_one_epoch(model, dataloader, optimizer, device, kl_weight, num_classes):
    model.train()
    total_loss = 0.0
    all_preds = []
    all_labels = []

    for batch in tqdm(dataloader, desc="Training", leave=False):
        signals = batch['signal'].to(device)
        clinical = batch['clinical'].to(device)
        labels = batch['label'].to(device)

        optimizer.zero_grad()
        output = model(signals, clinical)
        loss = evidential_loss(output, labels, kl_weight=kl_weight,
                               num_classes=num_classes)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        total_loss += loss.item() * signals.size(0)
        preds = output['probs'].argmax(dim=-1).cpu().numpy()
        all_preds.extend(preds)
        all_labels.extend(labels.cpu().numpy())

    avg_loss = total_loss / len(dataloader.dataset)
    accuracy = np.mean(np.array(all_preds) == np.array(all_labels))
    return avg_loss, accuracy


@torch.no_grad()
def evaluate(model, dataloader, device, kl_weight, num_classes):
    model.eval()
    total_loss = 0.0
    all_preds = []
    all_labels = []
    all_probs = []
    all_uncertainties = []

    for batch in tqdm(dataloader, desc="Evaluating", leave=False):
        signals = batch['signal'].to(device)
        clinical = batch['clinical'].to(device)
        labels = batch['label'].to(device)

        output = model(signals, clinical)
        loss = evidential_loss(output, labels, kl_weight=kl_weight,
                               num_classes=num_classes)

        total_loss += loss.item() * signals.size(0)
        all_preds.extend(output['probs'].argmax(dim=-1).cpu().numpy())
        all_labels.extend(labels.cpu().numpy())
        all_probs.append(output['probs'].cpu().numpy())
        all_uncertainties.extend(output['uncertainty'].cpu().numpy())

    avg_loss = total_loss / len(dataloader.dataset)
    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    all_probs = np.concatenate(all_probs, axis=0)
    all_uncertainties = np.array(all_uncertainties)

    metrics = compute_metrics(all_labels, all_preds, all_probs, CLASS_NAMES)
    unc_metrics = compute_uncertainty_metrics(all_uncertainties, all_labels, all_preds)
    metrics.update(unc_metrics)
    metrics['loss'] = avg_loss

    return metrics


def main():
    parser = argparse.ArgumentParser(description="Train CardiaNet")
    parser.add_argument('--config', type=str, default='config/config.yaml',
                        help='Path to config file')
    args = parser.parse_args()

    # Load config
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)

    train_cfg = config['training']
    set_seed(train_cfg['seed'])

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Create output directories
    for d in [config['paths']['checkpoints'], config['paths']['logs'],
              config['paths']['results']]:
        os.makedirs(d, exist_ok=True)

    # Load data
    data_path = config['dataset']['path']
    preprocessed_path = config['dataset']['preprocessed_path']
    sampling_rate = config['dataset']['sampling_rate']

    print("Loading dataset splits...")
    train_df, val_df, test_df = get_ptbxl_splits(data_path, sampling_rate)
    print(f"Train: {len(train_df)}, Val: {len(val_df)}, Test: {len(test_df)}")

    train_dataset = PTBXLDataset(train_df, data_path, preprocessed_path,
                                  sampling_rate, use_preprocessed=True)
    val_dataset = PTBXLDataset(val_df, data_path, preprocessed_path,
                                sampling_rate, use_preprocessed=True)

    train_loader = DataLoader(train_dataset, batch_size=train_cfg['batch_size'],
                              shuffle=True, num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=train_cfg['batch_size'],
                            shuffle=False, num_workers=4, pin_memory=True)

    # Create model
    print("Creating CardiaNet model...")
    model = CardiaNet(config).to(device)
    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Trainable parameters: {num_params:,}")

    # Optimizer and scheduler
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=train_cfg['learning_rate'],
        weight_decay=train_cfg['weight_decay']
    )

    scheduler_cfg = train_cfg['scheduler']
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=scheduler_cfg['T_max'],
        eta_min=scheduler_cfg['eta_min']
    )

    # TensorBoard
    writer = SummaryWriter(config['paths']['logs'])

    # Training loop
    num_classes = config['model']['classifier']['num_classes']
    kl_weight = train_cfg['kl_weight']
    best_val_f1 = 0.0
    patience_counter = 0
    patience = train_cfg['early_stopping']['patience']

    train_losses, val_losses = [], []
    train_accs, val_accs = [], []

    print("Starting training...")
    for epoch in range(1, train_cfg['num_epochs'] + 1):
        print(f"\nEpoch {epoch}/{train_cfg['num_epochs']}")

        # Train
        train_loss, train_acc = train_one_epoch(
            model, train_loader, optimizer, device, kl_weight, num_classes
        )
        train_losses.append(train_loss)
        train_accs.append(train_acc)

        # Validate
        val_metrics = evaluate(model, val_loader, device, kl_weight, num_classes)
        val_loss = val_metrics['loss']
        val_acc = val_metrics['accuracy']
        val_f1 = val_metrics['f1_macro']
        val_losses.append(val_loss)
        val_accs.append(val_acc)

        # Logging
        print(f"  Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f}")
        print(f"  Val Loss:   {val_loss:.4f} | Val Acc:   {val_acc:.4f} | Val F1: {val_f1:.4f}")
        print(f"  Uncertainty - Correct: {val_metrics['mean_uncertainty_correct']:.4f} "
              f"| Incorrect: {val_metrics['mean_uncertainty_incorrect']:.4f}")

        writer.add_scalar('Loss/train', train_loss, epoch)
        writer.add_scalar('Loss/val', val_loss, epoch)
        writer.add_scalar('Accuracy/train', train_acc, epoch)
        writer.add_scalar('Accuracy/val', val_acc, epoch)
        writer.add_scalar('F1/val_macro', val_f1, epoch)
        writer.add_scalar('LR', optimizer.param_groups[0]['lr'], epoch)

        scheduler.step()

        # Save best model
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            patience_counter = 0
            ckpt_path = os.path.join(config['paths']['checkpoints'], 'best_model.pt')
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_f1': val_f1,
                'val_acc': val_acc,
                'config': config,
            }, ckpt_path)
            print(f"  >> Saved best model (F1: {val_f1:.4f})")
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"Early stopping after {epoch} epochs.")
                break

    writer.close()

    # Plot training curves
    plot_training_curves(
        train_losses, val_losses, train_accs, val_accs,
        save_path=os.path.join(config['paths']['results'], 'training_curves.png')
    )

    print(f"\nTraining complete. Best Val F1: {best_val_f1:.4f}")


if __name__ == '__main__':
    main()
