# CardiaNet - Multi-Modal ECG Classification with Uncertainty-Aware Prediction

A deep learning framework for 12-lead ECG classification using parallel multi-modal feature extraction, attention-based fusion, and evidential uncertainty quantification.

## Architecture

1. **Preprocessing**: Denoising → Normalization → Segmentation
2. **Parallel Feature Extraction**:
   - CNN-Transformer (Spatiotemporal Dynamics) → Waveform Vector (256-dim)
   - GNN (Spatial Dependencies / Inter-lead Correlations) → Spatial Vector (256-dim)
   - Clinical Feature Embedding → Clinical Vector (256-dim)
   - CWT-CNN (Time-Frequency Analysis) → Frequency Vector (256-dim)
3. **Attention-Based Fusion**: Cross-attention layer fusing four 256-dim vectors
4. **Uncertainty-Aware Classification**: Evidential learning head with uncertainty quantification
5. **Final Output**: Disease class prediction, confidence score, explainable report

## Dataset

PTB-XL: A large publicly available electrocardiography dataset
- 21,799 clinical 12-lead ECGs (10 seconds each)
- 500 Hz sampling rate
- Source: https://physionet.org/content/ptb-xl/1.0.3/

## Setup

```bash
# Create and activate virtual environment
python -m venv venv
venv\Scripts\activate  # Windows

# Install dependencies
pip install -r requirements.txt

# Download dataset
python scripts/download_dataset.py

# Preprocess data
python scripts/preprocess_data.py

# Train model
python train.py
```

## Project Structure

```
CardiaNet/
├── config/
│   └── config.yaml           # Training and model configuration
├── data/
│   ├── raw/                  # Raw PTB-XL dataset
│   └── preprocessed/         # Preprocessed ECG signals
├── models/
│   ├── __init__.py
│   ├── cnn_transformer.py    # Spatiotemporal feature extractor
│   ├── gnn.py                # Graph neural network for inter-lead correlation
│   ├── clinical_embedding.py # Clinical feature embedding
│   ├── cwt_cnn.py            # CWT-CNN frequency feature extractor
│   ├── fusion.py             # Attention-based fusion module
│   ├── classifier.py         # Evidential learning classification head
│   └── cardianet.py          # Full CardiaNet model
├── preprocessing/
│   ├── __init__.py
│   ├── denoising.py          # Signal denoising
│   ├── normalization.py      # Signal normalization
│   ├── segmentation.py       # Signal segmentation
│   └── pipeline.py           # Full preprocessing pipeline
├── utils/
│   ├── __init__.py
│   ├── dataset.py            # PyTorch dataset class
│   ├── metrics.py            # Evaluation metrics
│   └── visualization.py      # Plotting and visualization
├── scripts/
│   ├── download_dataset.py   # Dataset download script
│   └── preprocess_data.py    # Preprocessing script
├── train.py                  # Training script
├── evaluate.py               # Evaluation script
├── requirements.txt
└── README.md
```
