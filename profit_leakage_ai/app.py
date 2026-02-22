import streamlit as st
import pandas as pd
import numpy as np
import subprocess
import random
import networkx as nx
import matplotlib.pyplot as plt
import requests
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LogisticRegression
from scipy.stats import ks_2samp

st.set_page_config(layout="wide")
st.title("🧠 Industrial AI Decision Intelligence Platform")

# ============================================================
# FILE UPLOAD
# ============================================================

uploaded_file = st.file_uploader("Upload Industrial IoT CSV", type=["csv"])
if uploaded_file is None:
    st.stop()

df = pd.read_csv(uploaded_file)

# ============================================================
# ROBUST PREPROCESSING
# ============================================================

df["timestamp"] = pd.to_datetime(df["timestamp"])
df = df.sort_values(["machine_id", "timestamp"])

numeric_cols = [
    "energy_kwh",
    "utilization_percent",
    "downtime_flag",
    "revenue_per_hour",
    "cost_per_kwh"
]

for col in numeric_cols:
    df[col] = pd.to_numeric(df[col], errors="coerce")

df["energy_kwh"] = df.groupby("machine_id")["energy_kwh"].ffill()
df["energy_kwh"] = df.groupby("machine_id")["energy_kwh"].bfill()
df = df.dropna(subset=["energy_kwh"])

df["hour"] = df["timestamp"].dt.hour
df["day"] = df["timestamp"].dt.dayofweek

df["rolling_mean"] = df.groupby("machine_id")["energy_kwh"].transform(
    lambda x: x.rolling(24, min_periods=1).mean()
)

df["rolling_std"] = df.groupby("machine_id")["energy_kwh"].transform(
    lambda x: x.rolling(24, min_periods=1).std()
)

df["rolling_std"] = df["rolling_std"].fillna(0)
df["utilization_percent"] = df["utilization_percent"].fillna(
    df["utilization_percent"].median()
)

df = df.dropna()

features = ["utilization_percent", "hour", "day", "rolling_mean", "rolling_std"]

# ============================================================
# 1️⃣ ENERGY MODEL + UNCERTAINTY
# ============================================================

df["predicted_energy"] = 0
df["energy_uncertainty"] = 0

for machine in df["machine_id"].unique():
    subset = df[df["machine_id"] == machine]
    if len(subset) < 50:
        continue

    X = subset[features]
    y = subset["energy_kwh"]

    preds = []
    for _ in range(6):
        idx = np.random.choice(len(X), len(X), replace=True)
        model = RandomForestRegressor(n_estimators=60)
        model.fit(X.iloc[idx], y.iloc[idx])
        preds.append(model.predict(X))

    preds = np.array(preds)

    df.loc[df["machine_id"] == machine, "predicted_energy"] = preds.mean(axis=0)
    df.loc[df["machine_id"] == machine, "energy_uncertainty"] = preds.std(axis=0)

df["residual"] = df["energy_kwh"] - df["predicted_energy"]

# ============================================================
# 2️⃣ SURVIVAL-STYLE HAZARD MODEL
# ============================================================

df["failure_event"] = (df["downtime_flag"] == 1).astype(int)

hazard_model = LogisticRegression(max_iter=1000)
hazard_model.fit(df[features], df["failure_event"])
df["hazard_prob"] = hazard_model.predict_proba(df[features])[:, 1]

# ============================================================
# 3️⃣ GRAPH INTERDEPENDENCE MODEL
# ============================================================

machines = df["machine_id"].unique()
G = nx.Graph()

for m in machines:
    G.add_node(m)

for i in range(len(machines) - 1):
    G.add_edge(machines[i], machines[i + 1])

machine_residual = df.groupby("machine_id")["residual"].mean().to_dict()

propagated_risk = {}
for m in machines:
    neighbors = list(G.neighbors(m))
    neighbor_risk = sum(machine_residual.get(n, 0) for n in neighbors)
    propagated_risk[m] = machine_residual.get(m, 0) + 0.5 * neighbor_risk

# ============================================================
# 4️⃣ RL-INSPIRED MAINTENANCE PRIORITY
# ============================================================

Q_values = {m: 0 for m in machines}

for _ in range(300):
    m = random.choice(machines)
    reward = -machine_residual.get(m, 0)
    Q_values[m] += 0.1 * (reward - Q_values[m])

maintenance_priority = sorted(Q_values.items(), key=lambda x: x[1])

# ============================================================
# 5️⃣ FINANCIAL MODELING
# ============================================================

df["energy_loss"] = np.maximum(df["residual"], 0) * df["cost_per_kwh"]
df["downtime_loss"] = df["hazard_prob"] * df["revenue_per_hour"]
df["total_loss"] = df["energy_loss"] + df["downtime_loss"]

total_loss = df["total_loss"].sum()

days = (df["timestamp"].max() - df["timestamp"].min()).days + 1
annualized_loss = (total_loss / days) * 365

# ============================================================
# 6️⃣ MONTE CARLO FORECAST
# ============================================================

daily_losses = df.groupby(df["timestamp"].dt.date)["total_loss"].sum().values

mc_sim = []
for _ in range(400):
    sample = np.random.choice(daily_losses, size=30, replace=True)
    mc_sim.append(sample.sum())

mc_low, mc_mid, mc_high = np.percentile(mc_sim, [5, 50, 95])

# ============================================================
# 7️⃣ DRIFT DETECTION
# ============================================================

drift_flags = {}
for m in machines:
    subset = df[df["machine_id"] == m]
    first = subset["energy_kwh"].iloc[:len(subset)//2]
    second = subset["energy_kwh"].iloc[len(subset)//2:]
    ks_stat, p_val = ks_2samp(first, second)
    drift_flags[m] = p_val < 0.05

# ============================================================
# MAIN DASHBOARD
# ============================================================

col1, col2, col3 = st.columns(3)
col1.metric("Annualized Financial Risk", f"₹ {annualized_loss:,.0f}")
col2.metric("30-Day Median Risk", f"₹ {mc_mid:,.0f}")
col3.metric("Risk Range (5-95%)", f"₹ {mc_low:,.0f} - ₹ {mc_high:,.0f}")

st.subheader("Maintenance Priority (RL Learned)")
st.write(maintenance_priority)

st.subheader("Propagated Graph Risk")
st.write(propagated_risk)

st.subheader("Drift Detection")
st.write(drift_flags)

# Clean Uncertainty Band Plot
st.subheader("Energy Confidence Band (Sample Machine)")
sample_machine = machines[0]
subset = df[df["machine_id"] == sample_machine].tail(200)

fig, ax = plt.subplots(figsize=(8, 3))
ax.plot(subset["timestamp"], subset["predicted_energy"], linewidth=1)
ax.fill_between(
    subset["timestamp"],
    subset["predicted_energy"] - subset["energy_uncertainty"],
    subset["predicted_energy"] + subset["energy_uncertainty"],
    alpha=0.3
)
ax.tick_params(axis='x', rotation=45)
st.pyplot(fig)

# ============================================================
# 🤖 AI COPILOT (RIGHT SIDEBAR PANEL)
# ============================================================

st.sidebar.title("🤖 Industrial AI Copilot")

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

user_input = st.sidebar.text_input("Ask about risk, forecasting, maintenance...")

def ask_ollama(prompt):
    try:
        response = requests.post(
            "http://localhost:11434/api/generate",
            json={
                "model": "mistral",
                "prompt": prompt,
                "stream": False
            }
        )
        return response.json()["response"]
    except Exception as e:
        return f"Ollama API error: {str(e)}"

if user_input:

    context = f"""
    System Context:
    Annualized Loss: {annualized_loss}
    Monte Carlo Risk Band: {mc_low} to {mc_high}
    Drift Flags: {drift_flags}
    Maintenance Priority: {maintenance_priority}
    Graph Risk: {propagated_risk}
    """

    full_prompt = context + "\nUser Question: " + user_input

    response = ask_ollama(full_prompt)

    st.session_state.chat_history.append(("User", user_input))
    st.session_state.chat_history.append(("AI", response))

for role, message in st.session_state.chat_history:
    if role == "User":
        st.sidebar.markdown(f"**You:** {message}")
    else:
        st.sidebar.markdown(f"**AI:** {message}")