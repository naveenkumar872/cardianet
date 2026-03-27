"""
Preprocessing script for PTB-XL dataset.
Applies the full preprocessing pipeline and saves results to data/preprocessed/.
"""
import os
import sys
import yaml
import numpy as np
import pandas as pd
import wfdb
from tqdm import tqdm

# Add project root to path
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)

from preprocessing.pipeline import PreprocessingPipeline
from utils.dataset import load_ptbxl_metadata


def compute_heart_rate(signal: np.ndarray, fs: float) -> float:
    """Estimate heart rate from R-peak detection on Lead II."""
    from scipy.signal import find_peaks
    lead_ii = signal[1]  # Lead II
    # Simple R-peak detection
    distance = int(0.3 * fs)  # minimum 300ms between R-peaks
    height = np.mean(lead_ii) + 0.5 * np.std(lead_ii)
    peaks, _ = find_peaks(lead_ii, distance=distance, height=height)

    if len(peaks) < 2:
        return 75.0  # default

    rr_intervals = np.diff(peaks) / fs
    heart_rate = 60.0 / np.mean(rr_intervals)
    return float(np.clip(heart_rate, 30, 220))


def main():
    config_path = os.path.join(project_root, 'config', 'config.yaml')
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)

    data_path = os.path.join(project_root, config['dataset']['path'])
    preprocessed_dir = os.path.join(project_root, config['dataset']['preprocessed_path'])
    os.makedirs(preprocessed_dir, exist_ok=True)

    sampling_rate = config['dataset']['sampling_rate']

    print("Loading PTB-XL metadata...")
    metadata = load_ptbxl_metadata(data_path, sampling_rate)
    print(f"Found {len(metadata)} records")

    # Initialize preprocessing pipeline
    pipeline = PreprocessingPipeline(config['preprocessing'])

    # Clinical features to store alongside
    clinical_records = []

    print("Preprocessing ECG signals...")
    for idx in tqdm(range(len(metadata)), desc="Processing"):
        row = metadata.iloc[idx]
        ecg_id = metadata.index[idx]

        try:
            # Load raw signal
            filepath = os.path.join(data_path, row['filename_col'])
            record = wfdb.rdrecord(filepath)
            signal = record.p_signal.T  # (12, num_samples)
            signal = signal.astype(np.float32)

            # Apply preprocessing pipeline
            processed = pipeline(signal, sampling_rate)

            # Take first segment (full 10s for PTB-XL)
            if processed.ndim == 3:
                processed = processed[0]

            # Save preprocessed signal
            save_path = os.path.join(preprocessed_dir, f'ecg_{ecg_id}.npy')
            np.save(save_path, processed)

            # Compute clinical features from signal
            hr = compute_heart_rate(signal, sampling_rate)
            rr = 60.0 / hr if hr > 0 else 0.8

            clinical_records.append({
                'ecg_id': ecg_id,
                'age': row.get('age', 50),
                'sex': row.get('sex', 0),
                'heart_rate': hr,
                'rr_interval': rr,
                'pr_interval': 0.16,  # placeholder
                'qrs_duration': 0.1,  # placeholder
            })

        except Exception as e:
            print(f"Error processing ecg_id {ecg_id}: {e}")
            continue

    # Save clinical features
    clinical_df = pd.DataFrame(clinical_records)
    clinical_path = os.path.join(preprocessed_dir, 'clinical_features.csv')
    clinical_df.to_csv(clinical_path, index=False)

    print(f"\nPreprocessing complete!")
    print(f"Preprocessed signals saved to: {preprocessed_dir}")
    print(f"Clinical features saved to: {clinical_path}")
    print(f"Total records processed: {len(clinical_records)}")


if __name__ == '__main__':
    main()
