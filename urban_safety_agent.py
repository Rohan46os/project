# =============================================================================
# Predictive Urban Safety Micro-Agent
# Data: NYC Open Data — Motor Vehicle Collisions
# Stack: Streamlit · Pandas · PyTorch · Scikit-learn
# =============================================================================

import streamlit as st
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler
from datetime import datetime

# ── Page Config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Urban Safety Micro-Agent",
    page_icon="🚦",
    layout="wide",
)

# ── Custom CSS for a polished dark-mode look ──────────────────────────────────
st.markdown("""
<style>
  @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

  html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

  /* Dark gradient background */
  .stApp {
    background: linear-gradient(135deg, #0f0f1a 0%, #1a1a2e 50%, #16213e 100%);
    color: #e2e8f0;
  }

  /* Sidebar */
  [data-testid="stSidebar"] {
    background: linear-gradient(180deg, #1e1e3a 0%, #16213e 100%);
    border-right: 1px solid rgba(99,102,241,0.3);
  }
  [data-testid="stSidebar"] * { color: #cbd5e1 !important; }

  /* Metric cards */
  [data-testid="metric-container"] {
    background: rgba(99,102,241,0.1);
    border: 1px solid rgba(99,102,241,0.3);
    border-radius: 12px;
    padding: 1rem;
    backdrop-filter: blur(10px);
  }

  /* Buttons */
  .stButton > button {
    background: linear-gradient(135deg, #6366f1, #8b5cf6);
    color: white;
    border: none;
    border-radius: 10px;
    padding: 0.6rem 2rem;
    font-weight: 600;
    font-size: 1rem;
    transition: all 0.3s ease;
    width: 100%;
  }
  .stButton > button:hover {
    transform: translateY(-2px);
    box-shadow: 0 8px 25px rgba(99,102,241,0.5);
  }

  /* Progress bar */
  .stProgress > div > div { background: linear-gradient(90deg, #6366f1, #8b5cf6); }

  /* Title glow */
  .hero-title {
    font-size: 2.8rem;
    font-weight: 700;
    background: linear-gradient(135deg, #818cf8, #c084fc, #38bdf8);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    text-align: center;
    margin-bottom: 0.2rem;
  }
  .hero-sub {
    text-align: center;
    color: #64748b;
    font-size: 1rem;
    margin-bottom: 2rem;
  }

  /* Risk gauge container */
  .gauge-wrapper {
    background: rgba(15,15,26,0.6);
    border: 1px solid rgba(99,102,241,0.25);
    border-radius: 16px;
    padding: 2rem;
    text-align: center;
    backdrop-filter: blur(12px);
  }
  .gauge-number {
    font-size: 5rem;
    font-weight: 700;
    line-height: 1;
  }
  .gauge-label { font-size: 1.1rem; color: #94a3b8; margin-top: 0.5rem; }

  /* Divider */
  hr { border-color: rgba(99,102,241,0.2); }
</style>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# STEP 1 — DATA PIPELINE (cached so it only runs once per session)
# ══════════════════════════════════════════════════════════════════════════════

NYC_URL = "https://data.cityofnewyork.us/resource/h9gi-nx95.json?$limit=5000"

@st.cache_data(show_spinner=False)
def load_and_prepare_data():
    """Fetch NYC crash data, clean it, engineer features, and return
    the scaled feature matrix X, label vector y, and the fitted scaler."""

    df = pd.read_json(NYC_URL)

    # ── Drop rows without GPS coordinates ─────────────────────────────────────
    df = df.dropna(subset=["latitude", "longitude"])
    df["latitude"]  = pd.to_numeric(df["latitude"],  errors="coerce")
    df["longitude"] = pd.to_numeric(df["longitude"], errors="coerce")
    df = df.dropna(subset=["latitude", "longitude"])

    df["hour"] = pd.to_datetime(df["crash_time"].astype(str), errors="coerce").dt.hour
    df = df.dropna(subset=["hour"])
    df["hour"] = df["hour"].astype(int)

    # ── Binary target: 1 if at least one person was injured ───────────────────
    df["number_of_persons_injured"] = pd.to_numeric(
        df.get("number_of_persons_injured", 0), errors="coerce"
    ).fillna(0)
    df["is_risky"] = (df["number_of_persons_injured"] > 0).astype(int)

    # ── Keep only the three feature columns ───────────────────────────────────
    features = df[["latitude", "longitude", "hour"]].values  # shape (N, 3)
    labels   = df["is_risky"].values                         # shape (N,)

    # ── StandardScaler so the NN converges quickly ────────────────────────────
    scaler  = StandardScaler()
    X_scaled = scaler.fit_transform(features)                # shape (N, 3)

    return X_scaled, labels, scaler, len(df)


# ══════════════════════════════════════════════════════════════════════════════
# STEP 2 — NEURAL NETWORK (PyTorch)
# ══════════════════════════════════════════════════════════════════════════════

class RiskNet(nn.Module):
    """Simple Feed-Forward Network for binary collision risk prediction.

    Architecture:
        Input  →  (batch, 3)          — [lat, lon, hour] normalised
        Linear →  (batch, 16) + ReLU
        Linear →  (batch, 8)  + ReLU
        Linear →  (batch, 1)  + Sigmoid  → probability in [0, 1]
    """
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(3, 16),   # 3 input features → 16 hidden neurons
            nn.ReLU(),
            nn.Linear(16, 8),   # 16 → 8 hidden neurons
            nn.ReLU(),
            nn.Linear(8, 1),    # 8 → 1 output neuron
            nn.Sigmoid(),       # squash to [0, 1] probability
        )

    def forward(self, x):
        # x: (batch_size, 3)  →  out: (batch_size, 1)
        return self.net(x)


@st.cache_resource(show_spinner=False)
def train_model(X_np, y_np):
    """Convert numpy arrays to tensors and train RiskNet for 100 epochs."""

    # ── Tensors ───────────────────────────────────────────────────────────────
    X = torch.tensor(X_np, dtype=torch.float32)        # (N, 3)
    y = torch.tensor(y_np, dtype=torch.float32).unsqueeze(1)  # (N, 1)

    model     = RiskNet()
    criterion = nn.BCELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    EPOCHS = 100
    model.train()
    for epoch in range(EPOCHS):
        optimizer.zero_grad()
        preds = model(X)           # forward pass → (N, 1)
        loss  = criterion(preds, y)
        loss.backward()            # compute gradients
        optimizer.step()           # update weights

    model.eval()
    return model


# ══════════════════════════════════════════════════════════════════════════════
# STEP 3 — STREAMLIT UI
# ══════════════════════════════════════════════════════════════════════════════

# ── Hero Header ───────────────────────────────────────────────────────────────
st.markdown('<div class="hero-title">🚦 Urban Safety Micro-Agent</div>', unsafe_allow_html=True)
st.markdown('<div class="hero-sub">Real-time NYC collision risk prediction · Powered by PyTorch</div>', unsafe_allow_html=True)
st.markdown("---")

# ── Load data & train ─────────────────────────────────────────────────────────
with st.spinner("⚡ Fetching NYC crash data & training neural network…"):
    X_scaled, labels, scaler, n_records = load_and_prepare_data()
    model = train_model(X_scaled, labels)

# ── Top-level metrics ─────────────────────────────────────────────────────────
risky_pct = labels.mean() * 100
col1, col2, col3 = st.columns(3)
col1.metric("📦 Crashes Loaded", f"{n_records:,}")
col2.metric("⚠️ Risky Incidents", f"{risky_pct:.1f}%")
col3.metric("🧠 Model", "Feed-Forward NN (3→16→8→1)")

st.markdown("---")

# ── Sidebar ── Trip Simulator ─────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🗺️ Trip Simulator")
    st.markdown("Adjust the parameters below to simulate a location and time, then click **Predict Risk**.")
    st.markdown("---")

    lat  = st.number_input("📍 Latitude",  value=40.7128, format="%.4f",
                           min_value=40.4774, max_value=40.9176,
                           help="NYC latitude range: ~40.48 – 40.92")
    lon  = st.number_input("📍 Longitude", value=-74.0060, format="%.4f",
                           min_value=-74.2591, max_value=-73.7004,
                           help="NYC longitude range: ~-74.26 – -73.70")
    hour = st.slider("🕐 Hour of the Day", min_value=0, max_value=23,
                     value=datetime.now().hour,
                     format="%d:00",
                     help="0 = midnight, 12 = noon, 23 = 11 PM")

    st.markdown("---")
    predict_btn = st.button("🔍 Predict Risk")

    st.markdown("---")
    st.markdown("**Model Architecture**")
    st.code(
        "Input(3) → Linear(16) → ReLU\n"
        "         → Linear(8)  → ReLU\n"
        "         → Linear(1)  → Sigmoid",
        language="text",
    )

# ── Main panel — results ──────────────────────────────────────────────────────
left, right = st.columns([1, 1], gap="large")

with left:
    st.subheader("📊 Dataset Overview")
    hour_dist = pd.Series(
        [X_scaled[i] for i in range(len(X_scaled))],
        name="scaled_hour"
    )
    # Show raw label distribution
    label_counts = pd.Series(labels).value_counts().rename({0: "Safe", 1: "Risky"})
    st.bar_chart(label_counts, color="#6366f1")
    st.caption("Distribution of safe vs risky NYC crashes in the training set")

with right:
    st.subheader("🎯 Risk Prediction")

    if predict_btn:
        # ── Scale the user inputs using the SAME scaler fitted on training data
        raw_input = np.array([[lat, lon, hour]], dtype=np.float32)  # shape (1, 3)
        scaled_input = scaler.transform(raw_input)                  # shape (1, 3)

        # ── Convert to tensor and run inference ──────────────────────────────
        input_tensor = torch.tensor(scaled_input, dtype=torch.float32)  # (1, 3)
        with torch.no_grad():
            risk_prob = model(input_tensor).item()  # scalar float in [0, 1]

        risk_pct = risk_prob * 100

        # ── Gauge display ─────────────────────────────────────────────────────
        color = "#ef4444" if risk_prob > 0.4 else "#22c55e"
        st.markdown(f"""
        <div class="gauge-wrapper">
            <div class="gauge-number" style="color:{color};">{risk_pct:.1f}%</div>
            <div class="gauge-label">Collision Risk Probability</div>
        </div>
        """, unsafe_allow_html=True)

        st.write("")  # vertical space

        # ── Progress bar as visual risk meter ─────────────────────────────────
        st.progress(min(int(risk_pct), 100))

        st.write("")

        # ── Actionable verdict ────────────────────────────────────────────────
        if risk_prob > 0.4:
            st.error(
                "🔴 **High Collision Risk** — Advise taking an alternate route "
                "or increasing following distance. Stay alert for pedestrians "
                "and cyclists in this area."
            )
        else:
            st.success(
                "🟢 **Low Collision Risk** — Conditions appear relatively safe. "
                "Continue your route and drive at posted speed limits."
            )

        # ── Details expander ──────────────────────────────────────────────────
        with st.expander("📋 Prediction Details"):
            st.markdown(f"""
| Parameter      | Value |
|:--------------|:------|
| Latitude       | `{lat}` |
| Longitude      | `{lon}` |
| Hour           | `{hour}:00` |
| Risk Score     | `{risk_prob:.4f}` |
| Threshold      | `0.40` |
| Verdict        | {"🔴 High Risk" if risk_prob > 0.4 else "🟢 Low Risk"} |
            """)
    else:
        st.info("👈 Configure trip parameters in the sidebar, then click **Predict Risk** to run the model.")

# ── Footer ────────────────────────────────────────────────────────────────────
st.markdown("---")
st.caption(
    "Data: NYC Open Data — Motor Vehicle Collisions (h9gi-nx95) · "
    "Model trained on-the-fly in the browser session · "
    "For demonstration purposes only."
)
