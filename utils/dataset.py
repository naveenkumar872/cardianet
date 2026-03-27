"""
PyTorch Dataset for PTB-XL ECG data.
"""
import os
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
import wfdb
import ast


# PTB-XL superclass mapping
SUPERCLASS_MAP = {
    'NORM': 0,   # Normal ECG
    'MI': 1,     # Myocardial Infarction
    'STTC': 2,   # ST/T Change
    'CD': 3,     # Conduction Disturbance
    'HYP': 4,    # Hypertrophy
}

CLASS_NAMES = ['NORM', 'MI', 'STTC', 'CD', 'HYP']


def load_ptbxl_metadata(data_path: str, sampling_rate: int = 500) -> pd.DataFrame:
    """Load and process PTB-XL metadata."""
    db_path = os.path.join(data_path, 'ptbxl_database.csv')
    df = pd.read_csv(db_path, index_col='ecg_id')

    # Parse SCP codes
    df.scp_codes = df.scp_codes.apply(lambda x: ast.literal_eval(x))

    # Load SCP statements for mapping to superclasses
    scp_path = os.path.join(data_path, 'scp_statements.csv')
    scp_df = pd.read_csv(scp_path, index_col=0)
    scp_df = scp_df[scp_df.diagnostic == 1]

    def get_superclass(scp_dict):
        """Map SCP codes to diagnostic superclasses."""
        labels = set()
        for key, confidence in scp_dict.items():
            if confidence >= 50.0 and key in scp_df.index:
                superclass = scp_df.loc[key].diagnostic_class
                if superclass in SUPERCLASS_MAP:
                    labels.add(superclass)
        return labels

    df['diagnostic_superclass'] = df.scp_codes.apply(get_superclass)

    # Filter to records with at least one superclass label
    df = df[df.diagnostic_superclass.apply(len) > 0]

    # Use the appropriate filename column for sampling rate
    if sampling_rate == 500:
        df['filename_col'] = df['filename_hr']
    else:
        df['filename_col'] = df['filename_lr']

    return df


class PTBXLDataset(Dataset):
    """
    PTB-XL dataset for multi-label ECG classification.
    Returns ECG signal, clinical features, and labels.
    """
    def __init__(self, metadata: pd.DataFrame, data_path: str,
                 preprocessed_path: str = None,
                 sampling_rate: int = 500,
                 use_preprocessed: bool = True):
        self.metadata = metadata.reset_index(drop=True)
        self.data_path = data_path
        self.preprocessed_path = preprocessed_path
        self.sampling_rate = sampling_rate
        self.use_preprocessed = use_preprocessed and preprocessed_path is not None

    def __len__(self):
        return len(self.metadata)

    def _load_raw_signal(self, idx: int) -> np.ndarray:
        """Load raw ECG signal from WFDB files."""
        row = self.metadata.iloc[idx]
        filepath = os.path.join(self.data_path, row['filename_col'])
        record = wfdb.rdrecord(filepath)
        signal = record.p_signal.T  # (num_leads, num_samples)
        return signal.astype(np.float32)

    def _load_preprocessed_signal(self, idx: int) -> np.ndarray:
        """Load preprocessed signal from .npy file."""
        ecg_id = self.metadata.iloc[idx].name if hasattr(self.metadata.iloc[idx], 'name') else idx
        filepath = os.path.join(self.preprocessed_path, f'ecg_{ecg_id}.npy')
        if os.path.exists(filepath):
            return np.load(filepath).astype(np.float32)
        return self._load_raw_signal(idx)

    def _get_clinical_features(self, idx: int) -> np.ndarray:
        """Extract clinical features from metadata."""
        row = self.metadata.iloc[idx]

        age = float(row.get('age', 50)) / 100.0  # normalize age
        sex = 1.0 if row.get('sex', 0) == 1 else 0.0

        # Derived features (placeholders - computed during preprocessing)
        heart_rate = float(row.get('heart_rate', 75)) / 200.0
        rr_interval = float(row.get('rr_interval', 0.8))
        pr_interval = float(row.get('pr_interval', 0.16))
        qrs_duration = float(row.get('qrs_duration', 0.1))

        features = np.array([age, sex, heart_rate, rr_interval,
                             pr_interval, qrs_duration], dtype=np.float32)
        # Replace NaN with 0
        features = np.nan_to_num(features, nan=0.0)
        return features

    def _get_label(self, idx: int) -> int:
        """Get primary superclass label."""
        row = self.metadata.iloc[idx]
        superclasses = row['diagnostic_superclass']

        # Priority: take the first matching label
        for cls_name in CLASS_NAMES:
            if cls_name in superclasses:
                return SUPERCLASS_MAP[cls_name]
        return 0  # default to NORM

    def _get_multi_label(self, idx: int) -> np.ndarray:
        """Get multi-label encoding."""
        row = self.metadata.iloc[idx]
        superclasses = row['diagnostic_superclass']
        label = np.zeros(len(CLASS_NAMES), dtype=np.float32)
        for cls_name in superclasses:
            if cls_name in SUPERCLASS_MAP:
                label[SUPERCLASS_MAP[cls_name]] = 1.0
        return label

    def __getitem__(self, idx: int):
        if self.use_preprocessed:
            signal = self._load_preprocessed_signal(idx)
        else:
            signal = self._load_raw_signal(idx)

        # Ensure correct shape (12, 5000)
        if signal.ndim == 3:
            signal = signal[0]  # take first window if segmented

        clinical = self._get_clinical_features(idx)
        label = self._get_label(idx)

        return {
            'signal': torch.tensor(signal, dtype=torch.float32),
            'clinical': torch.tensor(clinical, dtype=torch.float32),
            'label': torch.tensor(label, dtype=torch.long),
        }


def get_ptbxl_splits(data_path: str, sampling_rate: int = 500):
    """
    Get train/val/test splits following the official PTB-XL scheme.
    Uses strat_fold column: fold 1-8 = train, 9 = val, 10 = test.
    """
    metadata = load_ptbxl_metadata(data_path, sampling_rate)

    train_df = metadata[metadata.strat_fold <= 8]
    val_df = metadata[metadata.strat_fold == 9]
    test_df = metadata[metadata.strat_fold == 10]

    return train_df, val_df, test_df
