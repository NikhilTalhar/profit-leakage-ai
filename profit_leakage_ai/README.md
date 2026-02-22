# 🧠 Industrial AI Decision Intelligence Platform

An adaptive, research-grade Industrial AI system that converts operational IoT data into financial risk intelligence, maintenance optimization strategy, and executive-level decision support.

Built fully offline using Machine Learning + Monte Carlo Simulation + Graph Modeling + Reinforcement Learning concepts + Local LLM (Ollama).

---

## 🚨 Problem Statement

Industrial manufacturers lose millions annually due to:

- Hidden energy inefficiencies  
- Gradual machine degradation  
- Unplanned downtime  
- Cascading machine interdependencies  
- Drift in machine behavior over time  
- Poor maintenance prioritization  

Most organizations:
- Monitor dashboards  
- Detect anomalies  
- React after failure  

But they do **not**:

- Quantify uncertainty  
- Forecast financial risk probabilistically  
- Model failure hazard  
- Understand inter-machine propagation  
- Optimize capital allocation  
- Use AI to generate strategic recommendations  

This platform bridges that gap.

---

# 🎯 Objective

Transform raw industrial IoT data into:

- 💰 Financial Risk Intelligence  
- 📈 Probabilistic Forecasting  
- 🔍 Drift Detection  
- 🧠 Machine Interdependence Modeling  
- 🛠 Reinforcement-Inspired Maintenance Prioritization  
- 🤖 AI Strategic Copilot (Local LLM via Ollama)  

---

# 🏗 System Architecture

### 1️⃣ Energy Baseline Modeling
- RandomForestRegressor
- Bootstrap aggregation
- Per-machine modeling
- Generates prediction + uncertainty band

This captures expected operational energy behavior.

---

### 2️⃣ Survival-Style Hazard Modeling
- Logistic Regression
- Estimates probability of downtime (failure event)
- Converts operational signals into failure risk

Approximates hazard modeling for machine failure probability.

---

### 3️⃣ Financial Loss Engine
Transforms operational deviations into money:
Energy Loss = Positive Residual × Cost per kWh
Downtime Loss = Hazard Probability × Revenue per Hour
Total Loss = Energy Loss + Downtime Loss


Outputs:
- Annualized Financial Risk
- Loss breakdown per machine

---

### 4️⃣ Monte Carlo Forecasting
- Resamples daily loss distribution
- Generates 5th / 50th / 95th percentile projections
- Quantifies uncertainty in next 30-day financial exposure

This converts deterministic analytics into probabilistic risk intelligence.

---

### 5️⃣ Drift Detection
- Kolmogorov–Smirnov test
- Detects behavioral distribution shift between time segments

Identifies machines undergoing structural change.

---

### 6️⃣ Graph-Based Machine Interdependence
- NetworkX graph modeling
- Propagates residual risk to connected machines

Captures cascading operational impact.

---

### 7️⃣ Reinforcement-Inspired Maintenance Prioritization
- Q-value update simulation
- Learns which machines contribute most to financial degradation
- Outputs prioritized maintenance order

Approximates policy optimization for capital allocation.

---

### 8️⃣ AI Strategic Copilot (Ollama - Local LLM)
- Context-aware prompt generation
- Reads system state dynamically
- Answers executive-level questions
- Provides maintenance and risk strategy
- Fully offline (no external APIs)

Example questions:
- “Which machine should we prioritize?”
- “What is the capital risk if we delay maintenance?”
- “Explain the Monte Carlo band in business terms.”
- “What does drift imply operationally?”

---

# 📊 Key Outputs

- Annualized Financial Risk
- 30-Day Risk Range (Monte Carlo 5–95%)
- Machine Risk Ranking
- Drift Flags
- Interdependency Risk Map
- Energy Confidence Band Visualization
- AI Strategic Insights

---

# 🔬 Why This Is Research-Grade

Unlike typical ML dashboards, this platform includes:

- Bootstrap uncertainty modeling  
- Survival-style failure risk estimation  
- Probabilistic forecasting  
- Graph propagation modeling  
- Reinforcement-inspired prioritization  
- Statistical drift detection  
- AI reasoning layer  

It integrates multiple AI paradigms into one decision engine.

---

# 🛠 Tech Stack

- Python
- Streamlit
- Scikit-learn
- NetworkX
- NumPy / Pandas
- SciPy
- Matplotlib
- Ollama (Local LLM - Mistral)

All models run locally.

No cloud dependencies.

---

# 🚀 Installation

### 1️⃣ Clone Repo
git clone https://github.com/yourusername/industrial-ai-platform.git

cd industrial-ai-platform


### 2️⃣ Install Dependencies
pip install -r requirements.txt


### 3️⃣ Install Ollama

Download from:
https://ollama.com

Pull model:
ollama pull mistral


Ensure Ollama server is running:
ollama run mistral


### 4️⃣ Run App
streamlit run app.py or
python -m streamlit run app.py


---

# 📂 Required Dataset Schema

CSV must include:

- timestamp
- machine_id
- energy_kwh
- utilization_percent
- downtime_flag
- revenue_per_hour
- cost_per_kwh

---

# 💡 Example Use Cases

- Manufacturing plants
- Energy-intensive facilities
- Smart factories
- Industrial IoT analytics
- Operational risk modeling
- Maintenance capital planning

---

# 📈 Future Enhancements

- True Cox Proportional Hazard Model
- Bayesian energy modeling (PyMC)
- Reinforcement Learning policy optimization
- Graph Neural Networks
- Multi-plant benchmarking
- Automated board-ready PDF reporting
- Scenario stress testing engine

---

# 🧠 Author’s Perspective

This project demonstrates how multiple AI paradigms can be integrated into a unified financial decision intelligence system for industrial environments.

It moves beyond:
“Anomaly detection”

Toward:
“Capital allocation and operational risk strategy powered by AI.”

---

# 📜 License

MIT License

industrial-ai-platform/
│
├── app.py
├── requirements.txt
├── README.md
├── sample_data/
   └── synthetic_factory_data.csv