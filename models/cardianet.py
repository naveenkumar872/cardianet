"""
CardiaNet - Full model combining all modules.

Architecture:
    Input (12-lead ECG + clinical features)
      → Parallel Feature Extraction:
          CNN-Transformer → Waveform Vector (256-d)
          GNN → Spatial Vector (256-d)
          Clinical Embedding → Clinical Vector (256-d)
          CWT-CNN → Frequency Vector (256-d)
      → Attention-Based Fusion → Fused Feature Vector
      → Evidential Classification → Prediction + Uncertainty
"""
import torch
import torch.nn as nn

from .cnn_transformer import CNNTransformer
from .gnn import LeadGNN
from .clinical_embedding import ClinicalEmbedding
from .cwt_cnn import CWTCNN
from .fusion import CrossAttentionFusion
from .classifier import EvidentialClassifier


class CardiaNet(nn.Module):
    def __init__(self, config: dict):
        super().__init__()
        model_cfg = config.get("model", {})
        feature_dim = model_cfg.get("feature_dim", 256)
        ds_cfg = config.get("dataset", {})
        num_leads = ds_cfg.get("num_leads", 12)
        seq_len = ds_cfg.get("sampling_rate", 500) * ds_cfg.get("duration", 10)
        fs = ds_cfg.get("sampling_rate", 500)

        # --- Feature Extractors ---
        ct_cfg = model_cfg.get("cnn_transformer", {})
        self.cnn_transformer = CNNTransformer(
            num_leads=num_leads,
            feature_dim=feature_dim,
            cnn_channels=ct_cfg.get("cnn_channels", [32, 64, 128]),
            kernel_sizes=ct_cfg.get("kernel_sizes", [7, 5, 3]),
            transformer_heads=ct_cfg.get("transformer_heads", 8),
            transformer_layers=ct_cfg.get("transformer_layers", 4),
            dropout=ct_cfg.get("dropout", 0.1),
        )

        gnn_cfg = model_cfg.get("gnn", {})
        self.gnn = LeadGNN(
            input_dim=seq_len,
            hidden_channels=gnn_cfg.get("hidden_channels", 128),
            feature_dim=feature_dim,
            num_layers=gnn_cfg.get("num_layers", 3),
            num_leads=num_leads,
            dropout=gnn_cfg.get("dropout", 0.1),
        )

        ce_cfg = model_cfg.get("clinical_embedding", {})
        self.clinical_embedding = ClinicalEmbedding(
            num_clinical_features=ce_cfg.get("num_clinical_features", 6),
            feature_dim=feature_dim,
            hidden_dims=ce_cfg.get("hidden_dims", [64, 128]),
            dropout=ce_cfg.get("dropout", 0.2),
        )

        cwt_cfg = model_cfg.get("cwt_cnn", {})
        self.cwt_cnn = CWTCNN(
            num_leads=num_leads,
            num_scales=cwt_cfg.get("num_scales", 64),
            seq_len=seq_len,
            fs=float(fs),
            feature_dim=feature_dim,
            cnn_channels=cwt_cfg.get("cnn_channels", [32, 64, 128]),
            kernel_sizes=cwt_cfg.get("kernel_sizes", [3, 3, 3]),
            dropout=cwt_cfg.get("dropout", 0.1),
        )

        # --- Fusion ---
        fusion_cfg = model_cfg.get("fusion", {})
        self.fusion = CrossAttentionFusion(
            feature_dim=feature_dim,
            num_heads=fusion_cfg.get("num_heads", 8),
            dropout=fusion_cfg.get("dropout", 0.1),
        )

        # --- Classifier ---
        cls_cfg = model_cfg.get("classifier", {})
        self.classifier = EvidentialClassifier(
            feature_dim=feature_dim,
            num_classes=cls_cfg.get("num_classes", 5),
            hidden_dim=cls_cfg.get("hidden_dim", 512),
            dropout=cls_cfg.get("dropout", 0.3),
        )

    def forward(self, ecg_signal: torch.Tensor,
                clinical_features: torch.Tensor) -> dict:
        """
        Args:
            ecg_signal: (batch, 12, num_samples) - 12-lead ECG
            clinical_features: (batch, num_clinical_features)

        Returns:
            dict with prediction, confidence, uncertainty, and feature vectors
        """
        # Parallel feature extraction
        waveform_vec = self.cnn_transformer(ecg_signal)
        spatial_vec = self.gnn(ecg_signal)
        clinical_vec = self.clinical_embedding(clinical_features)
        frequency_vec = self.cwt_cnn(ecg_signal)

        # Attention-based fusion
        fused = self.fusion(waveform_vec, spatial_vec, clinical_vec, frequency_vec)

        # Uncertainty-aware classification
        output = self.classifier(fused)

        # Add feature vectors for interpretability
        output['waveform_features'] = waveform_vec
        output['spatial_features'] = spatial_vec
        output['clinical_features'] = clinical_vec
        output['frequency_features'] = frequency_vec
        output['fused_features'] = fused

        return output
