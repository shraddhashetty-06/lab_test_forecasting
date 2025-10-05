"""
Streamlit app for Lab Test Forecasting
Visualizes historical lab test counts and forecasts using trained deep learning models.
"""

import streamlit as st
import numpy as np
import torch
import torch.nn as nn
import joblib
from pathlib import Path
import matplotlib.pyplot as plt

# -------------------
# Paths (robust)
# -------------------
ROOT = Path(__file__).resolve().parents[1]  # project root
DATA_DIR = ROOT / "data/processed"
MODEL_DIR = ROOT / "models"

SCALER_PATH = DATA_DIR / "scaler.pkl"
MODEL_PATH = MODEL_DIR / "LSTM_best.pth"  # change if using GRU or CNN-LSTM

# -------------------
# Load preprocessed data
# -------------------
try:
    scaler = joblib.load(SCALER_PATH)
    X = np.load(DATA_DIR / "X.npy")
    y = np.load(DATA_DIR / "y.npy")
except FileNotFoundError:
    st.error("Preprocessed data not found! Please run preprocess.py first.")
    st.stop()

SEQ_LEN = X.shape[1]
HORIZON = y.shape[1]

# Ensure 3D shape
if X.ndim == 2:
    X = X[..., np.newaxis]
if y.ndim == 2:
    y = y[..., np.newaxis]

# -------------------
# Define LSTM model
# -------------------
class LSTMForecaster(nn.Module):
    def __init__(self, input_size=1, hidden_size=64, num_layers=2, output_size=HORIZON):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        out, _ = self.lstm(x)
        out = out[:, -1, :]
        out = self.fc(out)
        return out

# -------------------
# Load trained model
# -------------------
device = "cuda" if torch.cuda.is_available() else "cpu"
model = LSTMForecaster()
try:
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
except FileNotFoundError:
    st.error(f"Trained model not found at {MODEL_PATH}. Please run train.py first.")
    st.stop()
model.to(device)
model.eval()

# -------------------
# Streamlit UI
# -------------------
st.set_page_config(page_title="Lab Test Forecasting", layout="wide")
st.title("📊 Lab Test Forecasting Dashboard")
st.markdown(
    """
This dashboard visualizes historical lab test counts (`num_lab_procedures`) and forecasts using a trained LSTM model.
"""
)

# Sidebar: choose sample index
sample_idx = st.sidebar.slider("Select Sample Index", 0, len(X)-1, 0)
X_sample = X[sample_idx:sample_idx+1]  # keep batch dimension
y_true = y[sample_idx].squeeze()

# Make prediction
with torch.no_grad():
    X_tensor = torch.tensor(X_sample, dtype=torch.float32).to(device)
    y_pred = model(X_tensor).cpu().numpy().squeeze()

# Inverse scale
y_true_unscaled = scaler.inverse_transform(y_true.reshape(-1,1)).squeeze()
y_pred_unscaled = scaler.inverse_transform(y_pred.reshape(-1,1)).squeeze()
history_unscaled = scaler.inverse_transform(X_sample[0]).squeeze()

# -------------------
# Plotting
# -------------------
st.subheader("Historical vs Forecasted Lab Test Counts")
fig, ax = plt.subplots(figsize=(10,4))
ax.plot(range(SEQ_LEN), history_unscaled, label="History", marker='o')
ax.plot(range(SEQ_LEN, SEQ_LEN+HORIZON), y_true_unscaled, label="Actual Future", marker='x')
ax.plot(range(SEQ_LEN, SEQ_LEN+HORIZON), y_pred_unscaled, label="Predicted", marker='o')
ax.set_xlabel("Timestep")
ax.set_ylabel("Num Lab Procedures")
ax.legend()
st.pyplot(fig)

# -------------------
# Optional: SHAP explainability
# -------------------
try:
    import shap
    st.subheader("SHAP Feature Importance (Past Timesteps)")
    explainer = shap.Explainer(model, torch.tensor(X_sample, dtype=torch.float32).to(device))
    shap_values = explainer(torch.tensor(X_sample, dtype=torch.float32).to(device))
    shap_values = shap_values.values[0].squeeze()  # first sample
    fig2, ax2 = plt.subplots(figsize=(10,4))
    ax2.bar(range(SEQ_LEN), shap_values)
    ax2.set_xlabel("Past Timesteps")
    ax2.set_ylabel("SHAP Value")
    st.pyplot(fig2)
except Exception as e:
    st.warning("SHAP not available or failed to run. Install shap to enable explainability.")
    st.text(str(e))
