"""
Train deep learning models (LSTM, GRU, CNN-LSTM) for lab test forecasting.
"""

import numpy as np
from pathlib import Path
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import joblib
import yaml

# -------------------
# Load config
# -------------------
ROOT = Path(__file__).resolve().parents[1]
config_path = ROOT / "config.yaml"

with open(config_path) as f:
    cfg = yaml.safe_load(f)

# Dataset and preprocessing
DATA_DIR = ROOT / "data/processed"
MODEL_DIR = ROOT / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

SEQ_LEN = cfg.get('preprocessing', {}).get('sequence_length', 30)
HORIZON = cfg.get('preprocessing', {}).get('forecast_horizon', 7)
BATCH_SIZE = cfg.get('training', {}).get('batch_size', 128)
EPOCHS = cfg.get('training', {}).get('epochs', 8)
LR = cfg.get('training', {}).get('learning_rate', 0.001)
MODEL_CHOICE = cfg.get('training', {}).get('model', 'LSTM').upper()
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# -------------------
# Load preprocessed data
# -------------------
X = np.load(DATA_DIR / "X.npy")
y = np.load(DATA_DIR / "y.npy")

# Ensure 3D shape for sequence models: (samples, seq_len, features)
if X.ndim == 2:
    X = X[..., np.newaxis]  # add feature dim
if y.ndim == 2:
    y = y[..., np.newaxis]

print(f"✅ Loaded data: X={X.shape}, y={y.shape}")

X_tensor = torch.tensor(X, dtype=torch.float32)
y_tensor = torch.tensor(y, dtype=torch.float32)

dataset = TensorDataset(X_tensor, y_tensor)
train_size = int(0.8 * len(dataset))
val_size = len(dataset) - train_size
train_ds, val_ds = torch.utils.data.random_split(dataset, [train_size, val_size])

train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE)

# -------------------
# Define models
# -------------------
class LSTMForecaster(nn.Module):
    def __init__(self, input_size=1, hidden_size=64, num_layers=2, output_size=HORIZON):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        out, _ = self.lstm(x)
        out = out[:, -1, :]  # last timestep
        out = self.fc(out)
        return out

class GRUForecaster(nn.Module):
    def __init__(self, input_size=1, hidden_size=64, num_layers=2, output_size=HORIZON):
        super().__init__()
        self.gru = nn.GRU(input_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        out, _ = self.gru(x)
        out = out[:, -1, :]
        out = self.fc(out)
        return out

class CNNLSTMForecaster(nn.Module):
    def __init__(self, input_size=1, hidden_size=64, num_layers=1, output_size=HORIZON):
        super().__init__()
        self.conv1 = nn.Conv1d(in_channels=input_size, out_channels=16, kernel_size=3, padding=1)
        self.lstm = nn.LSTM(16, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        x = x.transpose(1, 2)  # (batch, features, seq_len)
        x = torch.relu(self.conv1(x))
        x = x.transpose(1, 2)  # (batch, seq_len, features)
        out, _ = self.lstm(x)
        out = out[:, -1, :]
        out = self.fc(out)
        return out

# Initialize chosen model
if MODEL_CHOICE == "LSTM":
    model = LSTMForecaster()
elif MODEL_CHOICE == "GRU":
    model = GRUForecaster()
elif MODEL_CHOICE == "CNN-LSTM":
    model = CNNLSTMForecaster()
else:
    raise ValueError("Invalid model choice in config.yaml")

model = model.to(DEVICE)
criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=LR)

# -------------------
# Training loop
# -------------------
best_val_loss = float('inf')

for epoch in range(1, EPOCHS + 1):
    model.train()
    train_loss = 0
    for xb, yb in train_loader:
        xb, yb = xb.to(DEVICE), yb.to(DEVICE)
        optimizer.zero_grad()
        pred = model(xb)
        loss = criterion(pred, yb.squeeze(-1))
        loss.backward()
        optimizer.step()
        train_loss += loss.item() * xb.size(0)

    train_loss /= len(train_loader.dataset)

    # Validation
    model.eval()
    val_loss = 0
    with torch.no_grad():
        for xb, yb in val_loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            pred = model(xb)
            loss = criterion(pred, yb.squeeze(-1))
            val_loss += loss.item() * xb.size(0)
    val_loss /= len(val_loader.dataset)

    print(f"Epoch {epoch}/{EPOCHS} - Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}")

    # Save best model
    if val_loss < best_val_loss:
        best_val_loss = val_loss
        torch.save(model.state_dict(), MODEL_DIR / f"{MODEL_CHOICE}_best.pth")

print(f"💾 Training completed. Best validation loss: {best_val_loss:.4f}")
print(f"Model saved at: {MODEL_DIR / f'{MODEL_CHOICE}_best.pth'}")
