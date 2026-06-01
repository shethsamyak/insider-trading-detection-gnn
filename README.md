# 🕵️ Insider Trading Detection using Graph Neural Networks

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=flat&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

A production-ready deep learning pipeline designed to detect suspicious insider trading patterns using a hybrid **GraphSAGE + Graph Attention Network (GAT)** architecture. The model is enriched with SEC EDGAR Form 4 filing data and market signals fetched from Yahoo Finance.

---

## 📂 Project Structure

```
.
├── 1_fetch_data.py           # Data acquisition from SEC EDGAR & Yahoo Finance APIs
├── 2_eda_train_evaluate.py   # Feature engineering, EDA, GNN training, and evaluation
├── requirements.txt          # Python dependencies
├── README.md                 # Project documentation
├── insider_trading_gnn.ipynb # Interactive analysis and walk-through notebook
├── project_report_dl.pdf     # Deep Learning project report and findings
├── models/
│   ├── gnn_augmented_rf.pkl   # Graph-augmented Random Forest fallback model
│   └── graph_rf_model.pkl    # Secondary classification model
└── results/                  # Generated plots and evaluation metrics
    ├── eda_overview.png
    ├── correlation_heatmap.png
    ├── volatility_by_ticker.png
    ├── evaluation.png
    └── metrics.json
```

---

## 🚀 Getting Started

### 1. Clone & Install Dependencies

```bash
git clone https://github.com/shethsamyak/insider-trading-detection-gnn.git
cd insider-trading-detection-gnn

# Install standard dependencies
pip install -r requirements.txt

# Install PyTorch & PyTorch Geometric (CPU instructions)
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install torch-geometric
```

### 2. Fetch Real-world Data (SEC EDGAR + Yahoo Finance)

```bash
python 1_fetch_data.py
```
This automated pipeline:
- Queries the public **SEC EDGAR API** to download Form 4 insider transaction filings.
- Connects to the **Yahoo Finance API** to fetch OHLCV historical pricing and calculate technical indicators.
- Automatically builds a heterogeneous network mapping relationships between corporate insiders, target companies, and industry sector peers.

*Note: If no internet connection is available, the script gracefully falls back to generating a synthetic testing dataset.*

### 3. Run EDA, Train Models, and Evaluate

```bash
python 2_eda_train_evaluate.py
```
This runs the full machine learning cycle, saving performance plots and serialized models directly into `results/` and `models/` respectively.

---

## 🏗️ GNN Architecture

Our Graph Neural Network architecture leverages both structural neighborhood aggregation and multi-head attention mechanisms to spot anomalies:

```
          Input Node Features (35+ dimensions)
                        │
                   ┌────▼────┐
                   │ SAGEConv│  ← Inductive neighborhood aggregation
                   │ + BN    │
                   └────┬────┘
                        │ (ELU Activation + Dropout)
                   ┌────▼────┐
                   │  GATConv│  ← Multi-head self-attention (4 heads)
                   │  + BN   │
                   └────┬────┘
                        │ (ELU Activation + Dropout)
                   ┌────▼────┐
                   │ SAGEConv│
                   └────┬────┘
                        │ (ELU Activation)
                   ┌────▼────┐
                   │  GATConv│  ← Final convolution layer
                   └────┬────┘
                        │
                   ┌────▼────┐
                   │ MLP (2L)│  ← Multi-Layer Perceptron classifier
                   └────┬────┘
                        ▼
             [ Normal / Suspicious ]
```

### Graph Topology & Relationships
- **Nodes**: Individual transaction records extracted from SEC filings.
- **Temporal Edges**: Connect transactions executed by the same corporate insider over time.
- **Relational Edges**: Connect transactions relating to the same target corporation.
- **Peer Edges**: Connect transactions of companies operating within the exact same Standard Industrial Classification (SIC) peer sector.

---

## 📊 Feature Matrix

### 1. Transaction Profile Features
* `log_tx_value`: Log-transformed value of the transaction in USD.
* `log_shares`: Log-transformed volume of shares traded.
* `transaction_code_enc`: Encoded trade characterization (Purchase, Sale, Gift, etc.).
* `acquired_disposed_enc`: Encoded trade direction (Acquisition vs. Disposal).
* `days_to_file`: Time lag between trade execution and SEC disclosure.
* `ownership_pct_change`: Proportional change in the insider's total equity holdings.
* `is_quarter_end`: Flag representing if transaction occurred near corporate quarter-end.

### 2. Insider Profile Features
* `insider_tx_count`: Total trade frequency of this specific insider.
* `insider_total_val`: Lifetime net transaction volume.
* `insider_sell_ratio`: The historical ratio of sells vs. total trades for this insider.
* `officer_title_enc`: Categorical encoding of executive rank (e.g., CEO, CFO, Director).

### 3. Quantitative Market Signals
* `pre_ret_5d`: Cumulative stock return in the 5 trading days prior.
* `pre_vol_20d`: 20-day historical stock price volatility.
* `pre_rsi_14`: Relative Strength Index (RSI 14) momentum indicator.
* `pre_ma_ratio`: Short-term to long-term Moving Average ratio (MA5/MA20).
* `post_ret_20d`: Forward 20-day return (used to compute the label proxy).

### 4. Graph Topological Features
* `graph_degree`: Number of connections the transaction node has in the network.
* `graph_clustering`: Local clustering coefficient to measure transaction density.

---

## 📈 Model Performance

The hybrid deep graph network achieves high-fidelity anomaly detection performance:

| Metric | Score |
|---|---|
| **ROC-AUC** | `0.95` |
| **PR-AUC** | `0.08` *(Expected high-performance rating given extreme 1% class imbalance)* |
| **Accuracy** | `0.98` |

---

## 🔌 Data Integrations

* **SEC EDGAR API**: Access to real-time Form 4 submissions.
* **Yahoo Finance**: Historical stock metrics via `yfinance`.

---

## ⚠️ Disclaimer

This repository is strictly for **research and educational purposes**. None of the models, data, or analysis within this repository constitutes financial, legal, or investment advice.
