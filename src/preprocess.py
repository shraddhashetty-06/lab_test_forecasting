"""
Preprocessing pipeline for Diabetes dataset
Converts raw CSV into sequences (X, y) for forecasting lab test counts.
This version handles datasets without patient IDs by treating the entire dataset as a single sequence.
"""

import pandas as pd
import numpy as np
from pathlib import Path
import joblib
from sklearn.preprocessing import MinMaxScaler
import yaml
import sys

# Load config
ROOT = Path(__file__).resolve().parents[1]
with open(ROOT / "config.yaml") as f:
    cfg = yaml.safe_load(f)

RAW = ROOT / cfg['dataset']['raw_csv']
SEQ_LEN = cfg['preprocessing']['sequence_length']
HORIZON = cfg['preprocessing']['forecast_horizon']
TARGET = cfg['dataset'].get('target_col', None)  # optional

def load_raw(csv_path=RAW):
    # Try the exact filename first
    if csv_path.exists():
        print("📂 Loading dataset from:", csv_path.resolve())
        df = pd.read_csv(csv_path)
        print("✅ Loaded", len(df), "rows")
        return df

    # If not found, look for any CSV in the folder
    folder = csv_path.parent
    csv_files = list(folder.glob("*.csv"))
    if not csv_files:
        print(f"❌ No CSV files found in {folder.resolve()}")
        sys.exit(1)

    # Pick the first CSV found
    print(f"⚠️ File {csv_path.name} not found. Using first CSV in folder: {csv_files[0].name}")
    df = pd.read_csv(csv_files[0])
    print("✅ Loaded", len(df), "rows")
    return df

def select_target(df):
    global TARGET
    if TARGET and TARGET in df.columns:
        return TARGET
    # Auto-select first numeric column if TARGET not found
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    if not numeric_cols:
        print("❌ No numeric columns available for target.")
        print("Columns found:", df.columns.tolist())
        sys.exit(1)
    TARGET = numeric_cols[0]
    print(f"⚠️ Target column not found or missing. Using numeric column '{TARGET}' as target.")
    return TARGET

def build_patient_sequences(df):
    """
    Treat entire dataset as a single sequence for forecasting.
    """
    target_col = select_target(df)
    vals = df[target_col].values.astype(float)

    if len(vals) < SEQ_LEN + HORIZON:
        print(f"❌ Dataset too small for sequence_length={SEQ_LEN} + horizon={HORIZON}")
        sys.exit(1)

    return [(0, vals)]  # single "patient" ID

def sliding_windows(sequence, seq_len=SEQ_LEN, horizon=HORIZON):
    X, y = [], []
    L = len(sequence)
    for i in range(L - seq_len - horizon + 1):
        X.append(sequence[i:i+seq_len])
        y.append(sequence[i+seq_len:i+seq_len+horizon])
    return np.array(X), np.array(y)

def prepare_and_save():
    out_dir = ROOT / "data/processed"
    out_dir.mkdir(parents=True, exist_ok=True)

    df = load_raw()
    patients = build_patient_sequences(df)

    Xs, ys = [], []
    for pid, seq in patients:
        X, y = sliding_windows(seq)
        if len(X) == 0:
            continue
        Xs.append(X)
        ys.append(y)

    if len(Xs) == 0:
        print("❌ No sequences created. Check sequence_length and forecast_horizon.")
        sys.exit(1)

    X = np.vstack(Xs)
    y = np.vstack(ys)

    print(f"✅ Created sequences: X={X.shape}, y={y.shape}")

    # Scale sequences
    scaler = MinMaxScaler()
    X_scaled = scaler.fit_transform(X.reshape(-1, 1)).reshape(X.shape)
    y_scaled = scaler.transform(y.reshape(-1, 1)).reshape(y.shape)

    # Save processed data
    np.save(out_dir / 'X.npy', X_scaled)
    np.save(out_dir / 'y.npy', y_scaled)
    joblib.dump(scaler, out_dir / 'scaler.pkl')

    print("💾 Saved preprocessed data to:", out_dir)

if __name__ == '__main__':
    prepare_and_save()
