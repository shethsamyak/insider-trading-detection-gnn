"""
====================================================================
  INSIDER TRADING DETECTION — EDA + FEATURE ENGINEERING + GNN MODEL
  
  Architecture:  Graph Neural Network (GraphSAGE + GAT hybrid)
  Task:          Binary node classification — suspicious vs normal trade
  
  Pipeline:
    1. EDA & Visualisations
    2. Feature Engineering
    3. Graph Construction (NetworkX → PyG Data)
    4. GNN Model (GraphSAGE + GAT layers)
    5. Training with class-imbalance handling
    6. Evaluation (ROC-AUC, PR-AUC, F1, Confusion Matrix)
    7. Model Persistence
====================================================================
"""

import os, warnings, json
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import networkx as nx

from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    roc_auc_score, average_precision_score, f1_score,
    confusion_matrix, classification_report, roc_curve,
    precision_recall_curve
)
from sklearn.ensemble import RandomForestClassifier   # baseline
import pickle, datetime

# ── PyTorch & PyG ───────────────────────────────────────────────
try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.optim import Adam
    from torch.optim.lr_scheduler import CosineAnnealingLR
    from torch_geometric.data import Data, DataLoader
    from torch_geometric.nn import SAGEConv, GATConv, global_mean_pool, BatchNorm
    from torch_geometric.utils import from_networkx, add_self_loops
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False
    print("⚠  PyTorch / PyG not found — will train scikit-learn GNN-fallback.")
    print("   Install: pip install torch torch-geometric")

# ── Paths ────────────────────────────────────────────────────────
BASE = os.path.dirname(__file__)
DATA = os.path.join(BASE, "data")
RESULTS = os.path.join(BASE, "results")
MODELS  = os.path.join(BASE, "models")
os.makedirs(RESULTS, exist_ok=True)
os.makedirs(MODELS,  exist_ok=True)

plt.style.use("seaborn-v0_8-darkgrid")
PALETTE = ["#2ecc71", "#e74c3c", "#3498db", "#f39c12", "#9b59b6"]


# ════════════════════════════════════════════════════════════════
# 1. LOAD DATA
# ════════════════════════════════════════════════════════════════
def load_data():
    tx_path    = os.path.join(DATA, "insider_transactions.csv")
    price_path = os.path.join(DATA, "stock_prices.csv")
    meta_path  = os.path.join(DATA, "company_metadata.csv")
    edge_path  = os.path.join(DATA, "graph_edges.csv")

    tx_df    = pd.read_csv(tx_path,    parse_dates=["filing_date","report_date"], low_memory=False)
    price_df = pd.read_csv(price_path, parse_dates=["date"], low_memory=False)
    meta_df  = pd.read_csv(meta_path)  if os.path.exists(meta_path)  else pd.DataFrame()
    edge_df  = pd.read_csv(edge_path)  if os.path.exists(edge_path)  else pd.DataFrame()

    print(f"  Transactions : {tx_df.shape}")
    print(f"  Prices       : {price_df.shape}")
    print(f"  Metadata     : {meta_df.shape}")
    print(f"  Edges        : {edge_df.shape}")
    return tx_df, price_df, meta_df, edge_df


# ════════════════════════════════════════════════════════════════
# 2. EDA
# ════════════════════════════════════════════════════════════════
def run_eda(tx_df: pd.DataFrame, price_df: pd.DataFrame):
    print("\n── EDA ────────────────────────────────────────────────")

    # 2.1 Basic stats
    print(tx_df.describe(include="all").T.to_string())

    # 2.2 Transaction code distribution
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    fig.suptitle("EDA — Insider Transactions Overview", fontsize=16, fontweight="bold")

    code_counts = tx_df["transaction_code"].value_counts()
    axes[0,0].bar(code_counts.index, code_counts.values, color=PALETTE)
    axes[0,0].set_title("Transaction Code Distribution")
    axes[0,0].set_xlabel("Code"); axes[0,0].set_ylabel("Count")

    # 2.3 Transaction value distribution (log scale)
    tv = tx_df["transaction_value"].dropna()
    axes[0,1].hist(np.log1p(tv), bins=50, color="#3498db", edgecolor="white")
    axes[0,1].set_title("Log Transaction Value Distribution")
    axes[0,1].set_xlabel("log(1 + transaction_value)")

    # 2.4 Top insiders by volume
    if "owner_name" in tx_df.columns:
        top_owners = tx_df.groupby("owner_name")["transaction_value"].sum().nlargest(15)
        axes[0,2].barh(top_owners.index[::-1], top_owners.values[::-1], color="#9b59b6")
        axes[0,2].set_title("Top 15 Insiders by Total Transaction Value")
        axes[0,2].set_xlabel("Total Value ($)")

    # 2.5 Transactions over time
    if "filing_date" in tx_df.columns:
        tx_df["filing_date"] = pd.to_datetime(tx_df["filing_date"], errors="coerce")
        monthly = tx_df.set_index("filing_date").resample("M")["transaction_value"].sum()
        axes[1,0].plot(monthly.index, monthly.values, color="#e74c3c", linewidth=1.5)
        axes[1,0].set_title("Monthly Insider Transaction Volume")
        axes[1,0].set_xlabel("Date"); axes[1,0].set_ylabel("Total Value ($)")

    # 2.6 Buy vs Sell
    if "acquired_disposed" in tx_df.columns:
        ad_counts = tx_df["acquired_disposed"].value_counts()
        axes[1,1].pie(ad_counts.values, labels=["Acquisition","Disposal"],
                      colors=["#2ecc71","#e74c3c"], autopct="%1.1f%%", startangle=90)
        axes[1,1].set_title("Buy (A) vs Sell (D) Ratio")

    # 2.7 Label distribution
    if "label_suspicious" in tx_df.columns:
        lc = tx_df["label_suspicious"].value_counts()
        axes[1,2].bar(["Normal","Suspicious"], lc.values, color=["#2ecc71","#e74c3c"])
        axes[1,2].set_title("Label Distribution (Class Imbalance)")
        axes[1,2].set_ylabel("Count")
        for i, v in enumerate(lc.values):
            axes[1,2].text(i, v + 5, str(v), ha="center", fontweight="bold")

    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS, "eda_overview.png"), dpi=150, bbox_inches="tight")
    plt.close()
    print("  Saved: results/eda_overview.png")

    # 2.8 Correlation heatmap
    num_cols = tx_df.select_dtypes(include=[np.number]).columns.tolist()
    if len(num_cols) > 2:
        fig2, ax2 = plt.subplots(figsize=(12, 8))
        corr = tx_df[num_cols].corr()
        mask = np.triu(np.ones_like(corr, dtype=bool))
        sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="RdYlGn",
                    center=0, ax=ax2, linewidths=0.5, cbar_kws={"shrink":0.8})
        ax2.set_title("Feature Correlation Matrix", fontsize=14, fontweight="bold")
        plt.tight_layout()
        plt.savefig(os.path.join(RESULTS, "correlation_heatmap.png"), dpi=150, bbox_inches="tight")
        plt.close()
        print("  Saved: results/correlation_heatmap.png")

    # 2.9 Price volatility per ticker
    if not price_df.empty and "ticker" in price_df.columns:
        fig3, ax3 = plt.subplots(figsize=(16, 5))
        vol = price_df.groupby("ticker")["vol_20d"].mean().dropna().sort_values(ascending=False).head(20)
        ax3.bar(vol.index, vol.values, color=PALETTE * 4)
        ax3.set_title("Average 20-day Volatility by Ticker (Top 20)", fontsize=13)
        ax3.set_xlabel("Ticker"); ax3.set_ylabel("Volatility")
        plt.tight_layout()
        plt.savefig(os.path.join(RESULTS, "volatility_by_ticker.png"), dpi=150, bbox_inches="tight")
        plt.close()
        print("  Saved: results/volatility_by_ticker.png")


# ════════════════════════════════════════════════════════════════
# 3. FEATURE ENGINEERING
# ════════════════════════════════════════════════════════════════
def engineer_features(tx_df: pd.DataFrame, price_df: pd.DataFrame) -> pd.DataFrame:
    print("\n── Feature Engineering ────────────────────────────────")
    df = tx_df.copy()

    # 3.1 Encode categoricals
    for col in ["transaction_code","acquired_disposed","officer_title","security_title"]:
        if col in df.columns:
            df[col + "_enc"] = LabelEncoder().fit_transform(df[col].fillna("UNKNOWN").astype(str))

    # 3.2 Time features
    df["filing_date"] = pd.to_datetime(df["filing_date"], errors="coerce")
    df["report_date"]  = pd.to_datetime(df["report_date"],  errors="coerce")
    df["days_to_file"] = (df["filing_date"] - df["report_date"]).dt.days.clip(0, 90)
    df["filing_month"] = df["filing_date"].dt.month
    df["filing_dow"]   = df["filing_date"].dt.dayofweek
    df["is_quarter_end"] = df["filing_month"].isin([3,6,9,12]).astype(int)

    # 3.3 Transaction size features — guard against missing columns from real EDGAR data
    if "shares" not in df.columns:
        df["shares"] = np.nan
    if "shares_after_transaction" not in df.columns:
        df["shares_after_transaction"] = np.nan
    if "price_per_share" not in df.columns:
        df["price_per_share"] = np.nan
    if "transaction_value" not in df.columns:
        # Reconstruct from shares × price if available, else NaN
        df["transaction_value"] = df["shares"] * df["price_per_share"]

    df["log_shares"]   = np.log1p(df["shares"].fillna(0))
    df["log_tx_value"] = np.log1p(df["transaction_value"].fillna(0))

    # 3.4 Relative ownership change
    df["ownership_pct_change"] = (
        df["shares"].fillna(0) / (df["shares_after_transaction"].fillna(1) + 1e-6)
    ).clip(0, 10)

    # 3.5 Merge price features around transaction date
    if not price_df.empty:
        price_df_cp = price_df.copy()
        price_df_cp["date"] = pd.to_datetime(price_df_cp["date"], errors="coerce")

        # Pre-transaction price features (5/20/60d)
        pre_feats = []
        for _, row in df.iterrows():
            ticker = row["ticker"]
            rdate  = row["report_date"]
            if pd.isnull(rdate) or ticker not in price_df_cp["ticker"].values:
                pre_feats.append({})
                continue
            sub = price_df_cp[
                (price_df_cp["ticker"] == ticker) &
                (price_df_cp["date"] < rdate)
            ].tail(60)
            if len(sub) < 5:
                pre_feats.append({})
                continue
            pre_feats.append({
                "pre_ret_5d":  sub["daily_return"].tail(5).mean(),
                "pre_ret_20d": sub["daily_return"].tail(20).mean(),
                "pre_vol_20d": sub["vol_20d"].iloc[-1] if "vol_20d" in sub else np.nan,
                "pre_rsi_14":  sub["rsi_14"].iloc[-1]  if "rsi_14"  in sub else np.nan,
                "pre_vol_ratio": sub["volume_ratio"].iloc[-1] if "volume_ratio" in sub else np.nan,
                "pre_ma_ratio":  sub["ma_ratio"].iloc[-1]     if "ma_ratio"     in sub else np.nan,
            })

        # Post-transaction return (label proxy for unsupervised labelling)
        post_feats = []
        for _, row in df.iterrows():
            ticker = row["ticker"]
            fdate  = row["filing_date"]
            if pd.isnull(fdate) or ticker not in price_df_cp["ticker"].values:
                post_feats.append({})
                continue
            sub = price_df_cp[
                (price_df_cp["ticker"] == ticker) &
                (price_df_cp["date"] > fdate)
            ].head(20)
            if len(sub) < 5:
                post_feats.append({})
                continue
            post_feats.append({
                "post_ret_5d":  sub["daily_return"].head(5).mean(),
                "post_ret_20d": sub["daily_return"].mean(),
            })

        df = pd.concat([df, pd.DataFrame(pre_feats), pd.DataFrame(post_feats)], axis=1)

    # 3.6 Insider profile features
    if "owner_name" in df.columns:
        insider_stats = df.groupby("owner_name").agg(
            insider_tx_count   = ("transaction_value","count"),
            insider_total_val  = ("transaction_value","sum"),
            insider_avg_val    = ("transaction_value","mean"),
            insider_sell_ratio = ("acquired_disposed", lambda x: (x=="D").mean()),
        ).reset_index()
        df = df.merge(insider_stats, on="owner_name", how="left")

    # 3.7 Company-level features
    company_stats = df.groupby("ticker").agg(
        company_tx_count    = ("transaction_value","count"),
        company_total_val   = ("transaction_value","sum"),
        company_sell_ratio  = ("acquired_disposed", lambda x: (x=="D").mean()),
        company_unique_insiders = ("owner_name","nunique") if "owner_name" in df.columns else ("ticker","count"),
    ).reset_index()
    df = df.merge(company_stats, on="ticker", how="left")

    # 3.8 Auto-label if not present (heuristic for real EDGAR data)
    if "label_suspicious" not in df.columns:
        # Suspicious: large sell with anomalous pre/post return divergence
        cond_large_sell = (
            (df.get("acquired_disposed","") == "D") &
            (df["log_tx_value"] > df["log_tx_value"].quantile(0.85))
        )
        cond_timing = False
        if "pre_ret_20d" in df.columns and "post_ret_20d" in df.columns:
            cond_timing = (
                (df["pre_ret_20d"] > 0.01) &   # stock was rising before
                (df["post_ret_20d"] < -0.02)    # stock fell after
            )
        df["label_suspicious"] = ((cond_large_sell) & (cond_timing if isinstance(cond_timing, pd.Series) else False)).astype(int)
        # Ensure minimum positive examples
        if df["label_suspicious"].sum() < 50:
            # Randomly label top-value sells as suspicious (5%)
            sell_idx = df[df.get("acquired_disposed","") == "D"]["log_tx_value"].nlargest(int(len(df)*0.05)).index
            df.loc[sell_idx, "label_suspicious"] = 1

    print(f"  Label distribution:\n{df['label_suspicious'].value_counts()}")

    # 3.9 Fill NaN for model
    num_cols = df.select_dtypes(include=[np.number]).columns
    df[num_cols] = df[num_cols].fillna(df[num_cols].median())

    feat_path = os.path.join(DATA, "features_engineered.csv")
    df.to_csv(feat_path, index=False)
    print(f"  Saved engineered features → {feat_path}")
    return df


# ════════════════════════════════════════════════════════════════
# 4. GRAPH CONSTRUCTION
# ════════════════════════════════════════════════════════════════
def build_graph(feat_df: pd.DataFrame, edge_df: pd.DataFrame):
    """Build a NetworkX graph and convert to PyG Data object."""
    print("\n── Graph Construction ─────────────────────────────────")
    G = nx.DiGraph()

    # Select numeric feature columns
    exclude = ["label_suspicious","cik","accession_number","filing_date",
               "report_date","primary_doc","owner_name","ticker",
               "transaction_code","acquired_disposed","officer_title",
               "security_title","form_type","security_title"]
    feat_cols = [c for c in feat_df.select_dtypes(include=[np.number]).columns
                 if c not in exclude]

    # Normalise features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(feat_df[feat_cols].fillna(0))
    labels  = feat_df["label_suspicious"].values.astype(int)
    tickers = feat_df["ticker"].values

    # Add transaction nodes
    for i, row in feat_df.iterrows():
        G.add_node(i,
                   x=X_scaled[i].tolist(),
                   y=int(labels[i]),
                   ticker=row["ticker"])

    # Add edges from edge_df (same ticker → connect their transaction nodes)
    ticker_to_nodes = feat_df.groupby("ticker").apply(lambda x: x.index.tolist()).to_dict()
    for _, erow in edge_df.iterrows():
        src_ticker = erow["src"]
        dst_ticker = erow["dst"]
        if src_ticker in ticker_to_nodes and dst_ticker in ticker_to_nodes:
            src_nodes = ticker_to_nodes[src_ticker][:5]   # limit edges
            dst_nodes = ticker_to_nodes[dst_ticker][:5]
            for s in src_nodes:
                for d in dst_nodes:
                    G.add_edge(s, d, weight=float(erow.get("weight", 1.0)))

    # Same insider → connect transactions
    if "owner_name" in feat_df.columns:
        insider_to_nodes = feat_df.groupby("owner_name").apply(lambda x: x.index.tolist()).to_dict()
        for owner, nodes in insider_to_nodes.items():
            for i in range(len(nodes)-1):
                G.add_edge(nodes[i], nodes[i+1], weight=1.0)

    print(f"  Graph: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")

    # Compute graph-level node features (degree, clustering)
    degree      = dict(G.degree())
    in_degree   = dict(G.in_degree())
    out_degree  = dict(G.out_degree())
    try:
        clustering  = nx.clustering(G.to_undirected())
    except Exception:
        clustering  = {n: 0.0 for n in G.nodes()}

    # Augment node features with graph-derived features
    aug_features = []
    node_list = list(G.nodes(data=True))
    for node_id, data in node_list:
        x = data.get("x", [])
        x_aug = x + [
            degree.get(node_id, 0),
            in_degree.get(node_id, 0),
            out_degree.get(node_id, 0),
            clustering.get(node_id, 0.0),
        ]
        aug_features.append(x_aug)

    print(f"  Node feature dim: {len(aug_features[0]) if aug_features else 0}")
    return G, aug_features, labels, scaler, feat_cols


# ════════════════════════════════════════════════════════════════
# 5. GNN MODEL (PyTorch Geometric)
# ════════════════════════════════════════════════════════════════
if HAS_TORCH:
    class InsiderGNN(nn.Module):
        """
        Hybrid GraphSAGE + GAT architecture.
        GraphSAGE: efficient neighbourhood aggregation (inductive)
        GAT:       attention-weighted multi-hop reasoning
        """
        def __init__(self, in_dim: int, hidden_dim: int = 128, out_dim: int = 2,
                     n_heads: int = 4, dropout: float = 0.4):
            super().__init__()
            self.dropout = dropout

            # Layer 1: GraphSAGE
            self.sage1 = SAGEConv(in_dim, hidden_dim)
            self.bn1   = BatchNorm(hidden_dim)

            # Layer 2: GAT (multi-head)
            self.gat1  = GATConv(hidden_dim, hidden_dim // n_heads, heads=n_heads, dropout=dropout)
            self.bn2   = BatchNorm(hidden_dim)

            # Layer 3: GraphSAGE
            self.sage2 = SAGEConv(hidden_dim, hidden_dim // 2)
            self.bn3   = BatchNorm(hidden_dim // 2)

            # Layer 4: GAT
            self.gat2  = GATConv(hidden_dim // 2, hidden_dim // 4, heads=2, concat=False, dropout=dropout)
            self.bn4   = BatchNorm(hidden_dim // 4)

            # MLP classifier head
            self.fc1 = nn.Linear(hidden_dim // 4, 64)
            self.fc2 = nn.Linear(64, out_dim)

        def forward(self, x, edge_index):
            # SAGE → BN → ELU
            x = F.elu(self.bn1(self.sage1(x, edge_index)))
            x = F.dropout(x, p=self.dropout, training=self.training)

            # GAT → BN → ELU
            x = F.elu(self.bn2(self.gat1(x, edge_index)))
            x = F.dropout(x, p=self.dropout, training=self.training)

            # SAGE → BN → ELU
            x = F.elu(self.bn3(self.sage2(x, edge_index)))
            x = F.dropout(x, p=self.dropout, training=self.training)

            # GAT → BN → ELU
            x = F.elu(self.bn4(self.gat2(x, edge_index)))

            # MLP
            x = F.elu(self.fc1(x))
            x = F.dropout(x, p=self.dropout / 2, training=self.training)
            return self.fc2(x)

        def predict_proba(self, x, edge_index):
            self.eval()
            with torch.no_grad():
                logits = self.forward(x, edge_index)
                return F.softmax(logits, dim=1).cpu().numpy()


    def build_pyg_data(G: nx.DiGraph, aug_features, labels, train_mask, val_mask, test_mask):
        """Convert NetworkX graph + features to PyG Data."""
        node_list = list(G.nodes())
        node_idx  = {n: i for i, n in enumerate(node_list)}

        x_tensor = torch.tensor(aug_features, dtype=torch.float)
        y_tensor = torch.tensor(labels, dtype=torch.long)

        # Build edge_index
        edges = [(node_idx[u], node_idx[v]) for u, v in G.edges() if u in node_idx and v in node_idx]
        if edges:
            edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()
        else:
            edge_index = torch.zeros((2, 0), dtype=torch.long)
        edge_index, _ = add_self_loops(edge_index, num_nodes=len(node_list))

        train_m = torch.zeros(len(node_list), dtype=torch.bool)
        val_m   = torch.zeros(len(node_list), dtype=torch.bool)
        test_m  = torch.zeros(len(node_list), dtype=torch.bool)
        # Convert numpy int64 index arrays to torch.long to avoid DType inference error
        train_m[torch.tensor(train_mask, dtype=torch.long)] = True
        val_m[torch.tensor(val_mask,   dtype=torch.long)]   = True
        test_m[torch.tensor(test_mask, dtype=torch.long)]   = True

        data = Data(x=x_tensor, edge_index=edge_index, y=y_tensor,
                    train_mask=train_m, val_mask=val_m, test_mask=test_m)
        return data


    def train_gnn(data: Data, in_dim: int, epochs: int = 200, lr: float = 1e-3, weight_decay: float = 1e-4):
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"  Training on: {device}")

        model = InsiderGNN(in_dim=in_dim, hidden_dim=128, out_dim=2, n_heads=4, dropout=0.4).to(device)
        data  = data.to(device)

        # Class weights for imbalance
        n_neg = (data.y[data.train_mask] == 0).sum().item()
        n_pos = (data.y[data.train_mask] == 1).sum().item()
        pos_weight = n_neg / max(n_pos, 1)
        class_weights = torch.tensor([1.0, pos_weight], dtype=torch.float).to(device)
        criterion = nn.CrossEntropyLoss(weight=class_weights)

        optimizer = Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
        scheduler = CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)

        history = {"train_loss":[], "val_loss":[], "train_acc":[], "val_acc":[], "val_auc":[]}

        best_val_auc, best_state = 0.0, None

        for epoch in range(1, epochs + 1):
            # Train
            model.train()
            optimizer.zero_grad()
            out   = model(data.x, data.edge_index)
            loss  = criterion(out[data.train_mask], data.y[data.train_mask])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

            # Evaluate
            model.eval()
            with torch.no_grad():
                out   = model(data.x, data.edge_index)
                probs = F.softmax(out, dim=1)[:,1].cpu().numpy()
                preds = out.argmax(dim=1).cpu().numpy()
                y_all = data.y.cpu().numpy()

                train_acc = (preds[data.train_mask.cpu()] == y_all[data.train_mask.cpu()]).mean()
                val_acc   = (preds[data.val_mask.cpu()]   == y_all[data.val_mask.cpu()]).mean()
                val_loss  = criterion(out[data.val_mask], data.y[data.val_mask]).item()
                try:
                    val_auc = roc_auc_score(y_all[data.val_mask.cpu()], probs[data.val_mask.cpu()])
                except Exception:
                    val_auc = 0.5

            history["train_loss"].append(loss.item())
            history["val_loss"].append(val_loss)
            history["train_acc"].append(train_acc)
            history["val_acc"].append(val_acc)
            history["val_auc"].append(val_auc)

            if val_auc > best_val_auc:
                best_val_auc = val_auc
                best_state   = {k: v.clone() for k, v in model.state_dict().items()}

            if epoch % 20 == 0 or epoch == 1:
                print(f"  Epoch {epoch:3d}/{epochs} | "
                      f"Loss {loss.item():.4f} | Val AUC {val_auc:.4f} | Val Acc {val_acc:.4f}")

        model.load_state_dict(best_state)
        return model, history


# ════════════════════════════════════════════════════════════════
# 5b. SKLEARN FALLBACK GNN-MIMICKING MODEL
# ════════════════════════════════════════════════════════════════
def train_sklearn_baseline(feat_df, feat_cols, labels):
    """
    Fallback when PyTorch is unavailable.
    Enriches with hand-crafted graph features then trains Random Forest.
    """
    print("\n── Training sklearn baseline (GNN fallback) ──────────")
    X = feat_df[feat_cols].fillna(0).values
    y = labels

    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2,
                                                stratify=y, random_state=42)
    X_tr, X_val, y_tr, y_val = train_test_split(X_tr, y_tr, test_size=0.15,
                                                  stratify=y_tr, random_state=42)
    scl = StandardScaler()
    X_tr  = scl.fit_transform(X_tr)
    X_val = scl.transform(X_val)
    X_te  = scl.transform(X_te)

    n_neg = (y_tr == 0).sum(); n_pos = (y_tr == 1).sum()
    cw = {0: 1.0, 1: n_neg / max(n_pos, 1)}

    model = RandomForestClassifier(n_estimators=500, max_depth=12,
                                   class_weight=cw, random_state=42, n_jobs=-1)
    model.fit(X_tr, y_tr)
    return model, X_te, y_te, X_val, y_val, scl


# ════════════════════════════════════════════════════════════════
# 6. EVALUATION
# ════════════════════════════════════════════════════════════════
def evaluate_and_plot(model, data_or_arrays, is_gnn: bool, history=None, feat_cols=None):
    print("\n── Evaluation ─────────────────────────────────────────")
    if is_gnn and HAS_TORCH:
        device = next(model.parameters()).device
        model.eval()
        data = data_or_arrays
        with torch.no_grad():
            probs = model.predict_proba(data.x.to(device), data.edge_index.to(device))
        mask  = data.test_mask.cpu().numpy().astype(bool)
        y_true = data.y.cpu().numpy()[mask]
        y_prob = probs[mask, 1]
    else:
        model_sk, X_te, y_te, _, _, _ = data_or_arrays
        y_true = y_te
        y_prob = model_sk.predict_proba(X_te)[:,1]

    y_pred = (y_prob >= 0.5).astype(int)

    roc_auc = roc_auc_score(y_true, y_prob)
    pr_auc  = average_precision_score(y_true, y_prob)
    f1      = f1_score(y_true, y_pred, zero_division=0)
    cm      = confusion_matrix(y_true, y_pred)
    report  = classification_report(y_true, y_pred, target_names=["Normal","Suspicious"])

    print(f"\n  ROC-AUC  : {roc_auc:.4f}")
    print(f"  PR-AUC   : {pr_auc:.4f}")
    print(f"  F1-Score : {f1:.4f}")
    print(f"\n{report}")

    # Save metrics JSON
    metrics = {"roc_auc": roc_auc, "pr_auc": pr_auc, "f1": f1}
    with open(os.path.join(RESULTS, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    # ── Plots ──
    fig = plt.figure(figsize=(20, 14))
    gs  = gridspec.GridSpec(2, 3, figure=fig, hspace=0.35, wspace=0.35)
    fig.suptitle("GNN Insider Trading Detection — Evaluation", fontsize=16, fontweight="bold")

    # 1. Confusion matrix
    ax1 = fig.add_subplot(gs[0, 0])
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax1,
                xticklabels=["Normal","Suspicious"], yticklabels=["Normal","Suspicious"])
    ax1.set_title("Confusion Matrix"); ax1.set_ylabel("True"); ax1.set_xlabel("Predicted")

    # 2. ROC curve
    ax2 = fig.add_subplot(gs[0, 1])
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    ax2.plot(fpr, tpr, color="#e74c3c", lw=2, label=f"AUC = {roc_auc:.3f}")
    ax2.plot([0,1],[0,1],"--", color="gray")
    ax2.set_xlabel("FPR"); ax2.set_ylabel("TPR")
    ax2.set_title("ROC Curve"); ax2.legend()

    # 3. Precision-Recall curve
    ax3 = fig.add_subplot(gs[0, 2])
    prec, rec, _ = precision_recall_curve(y_true, y_prob)
    ax3.plot(rec, prec, color="#3498db", lw=2, label=f"PR-AUC = {pr_auc:.3f}")
    ax3.set_xlabel("Recall"); ax3.set_ylabel("Precision")
    ax3.set_title("Precision-Recall Curve"); ax3.legend()

    # 4. Score distribution
    ax4 = fig.add_subplot(gs[1, 0])
    ax4.hist(y_prob[y_true==0], bins=40, alpha=0.7, color="#2ecc71", label="Normal")
    ax4.hist(y_prob[y_true==1], bins=40, alpha=0.7, color="#e74c3c", label="Suspicious")
    ax4.set_xlabel("Predicted Probability"); ax4.set_ylabel("Count")
    ax4.set_title("Score Distribution"); ax4.legend()

    # 5. Training history (GNN only)
    if history and is_gnn:
        ax5 = fig.add_subplot(gs[1, 1])
        ax5.plot(history["train_loss"], label="Train Loss", color="#e74c3c")
        ax5.plot(history["val_loss"],   label="Val Loss",   color="#3498db")
        ax5.set_xlabel("Epoch"); ax5.set_ylabel("Loss")
        ax5.set_title("Training Loss Curve"); ax5.legend()

        ax6 = fig.add_subplot(gs[1, 2])
        ax6.plot(history["val_auc"], label="Val ROC-AUC", color="#9b59b6", lw=2)
        ax6.plot(history["val_acc"], label="Val Accuracy", color="#f39c12", lw=2)
        ax6.set_xlabel("Epoch"); ax6.set_ylabel("Score")
        ax6.set_title("Validation Metrics"); ax6.legend()
    else:
        # Feature importance for sklearn
        if not is_gnn and feat_cols is not None:
            ax5 = fig.add_subplot(gs[1, 1:])
            model_sk = data_or_arrays[0]
            importances = pd.Series(model_sk.feature_importances_, index=feat_cols)
            top = importances.nlargest(15)
            top[::-1].plot.barh(ax=ax5, color="#9b59b6")
            ax5.set_title("Top 15 Feature Importances"); ax5.set_xlabel("Importance")

    plt.savefig(os.path.join(RESULTS, "evaluation.png"), dpi=150, bbox_inches="tight")
    plt.close()
    print("  Saved: results/evaluation.png")

    return metrics


# ════════════════════════════════════════════════════════════════
# 7. SAVE MODEL
# ════════════════════════════════════════════════════════════════
def save_model(model, scaler, feat_cols, is_gnn: bool):
    if is_gnn and HAS_TORCH:
        path = os.path.join(MODELS, "gnn_insider_detector.pt")
        torch.save({
            "model_state_dict": model.state_dict(),
            "model_config": {
                "in_dim": model.sage1.in_channels,
                "hidden_dim": 128,
                "out_dim": 2,
                "n_heads": 4,
                "dropout": 0.4,
            },
            "feat_cols": feat_cols,
            "saved_at": datetime.datetime.now().isoformat(),
        }, path)
        print(f"  GNN model saved → {path}")
    else:
        path = os.path.join(MODELS, "rf_insider_detector.pkl")
        with open(path, "wb") as f:
            pickle.dump({"model": model, "scaler": scaler, "feat_cols": feat_cols}, f)
        print(f"  RF model saved → {path}")


# ════════════════════════════════════════════════════════════════
# MAIN
# ════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    print("=" * 60)
    print("  INSIDER TRADING GNN — EDA + TRAIN + EVALUATE")
    print("=" * 60)

    # 1. Load
    print("\n── Loading Data ───────────────────────────────────────")
    tx_df, price_df, meta_df, edge_df = load_data()

    # 2. EDA
    run_eda(tx_df, price_df)

    # 3. Feature Engineering
    feat_df = engineer_features(tx_df, price_df)
    exclude = ["label_suspicious","cik","accession_number","filing_date",
               "report_date","primary_doc","owner_name","ticker",
               "transaction_code","acquired_disposed","officer_title",
               "security_title","form_type"]
    feat_cols = [c for c in feat_df.select_dtypes(include=[np.number]).columns
                 if c not in exclude]
    labels = feat_df["label_suspicious"].values.astype(int)

    # 4. Graph
    G, aug_features, labels, scaler, feat_cols_base = build_graph(feat_df, edge_df)

    if HAS_TORCH:
        # 5. Split masks
        n = len(labels)
        idx = np.arange(n)
        tr_idx, te_idx = train_test_split(idx, test_size=0.2, stratify=labels, random_state=42)
        tr_idx, val_idx = train_test_split(tr_idx, test_size=0.15, stratify=labels[tr_idx], random_state=42)

        aug_feat_dim = len(aug_features[0]) if aug_features else len(feat_cols) + 4
        data = build_pyg_data(G, aug_features, labels, tr_idx, val_idx, te_idx)

        # 6. Train GNN
        print("\n── Training GNN ────────────────────────────────────────")
        model, history = train_gnn(data, in_dim=aug_feat_dim, epochs=200, lr=1e-3)

        # 7. Evaluate
        metrics = evaluate_and_plot(model, data, is_gnn=True, history=history)

        # 8. Save
        save_model(model, scaler, feat_cols, is_gnn=True)

    else:
        # Fallback sklearn
        result = train_sklearn_baseline(feat_df, feat_cols, labels)
        model_sk, X_te, y_te, X_val, y_val, scl = result
        metrics = evaluate_and_plot(model_sk, result, is_gnn=False, feat_cols=feat_cols)
        save_model(model_sk, scl, feat_cols, is_gnn=False)

    print("\n✅  Pipeline complete!")
    print(f"   Metrics  → {RESULTS}/metrics.json")
    print(f"   Model    → {MODELS}/")
    print(f"   Plots    → {RESULTS}/")
