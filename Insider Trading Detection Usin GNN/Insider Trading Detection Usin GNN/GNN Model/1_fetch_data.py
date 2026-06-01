"""
====================================================================
  INSIDER TRADING DETECTION — FAST DATA FETCHING  (v2)

  What changed from v1 (fixes slow run + 404 storm):
  ─────────────────────────────────────────────────
  ✗ OLD: Downloaded every Form-4 XML individually → 100s of 404s + slow
  ✓ NEW: Only reads submissions JSON (1 call per company, no XML at all)

  ✗ OLD: yfinance called one ticker at a time
  ✓ NEW: yf.download() fetches ALL tickers in one bulk call

  ✗ OLD: Retried forever on errors → hung
  ✓ NEW: Single attempt per URL, skip on 404/timeout, never hangs

  Typical runtime: ~2–4 min on broadband
  ─────────────────────────────────────────────────
  Sources (all free, no API key):
    • https://www.sec.gov/files/company_tickers.json
    • https://data.sec.gov/submissions/CIK{cik}.json
    • Yahoo Finance via yfinance (bulk download)

  Outputs → data/
    insider_transactions.csv
    stock_prices.csv
    company_metadata.csv
    graph_edges.csv
====================================================================
"""

import os, time, json, sys
import requests
import pandas as pd
import numpy as np
from typing import Dict, List, Optional

try:
    from tqdm import tqdm
except ImportError:
    def tqdm(it, **kw):
        print(kw.get("desc",""), "..."); return it

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
os.makedirs(OUT, exist_ok=True)

EDGAR_HEADERS = {"User-Agent": "InsiderTradingResearch contact@example.com",
                 "Accept-Encoding": "gzip, deflate"}

TARGET_TICKERS = [
    "AAPL","MSFT","GOOGL","AMZN","META","TSLA","NVDA","JPM",
    "BAC","GS","MS","WFC","INTC","AMD","QCOM","CRM","ORCL",
    "NFLX","UBER","LYFT","SNAP","SQ","PYPL","SHOP","ZM",
    "ROKU","PLTR","RBLX","COIN","HOOD","LCID","RIVN","AMGN",
]

SECTOR_MAP = {
    "TECH":    ["AAPL","MSFT","GOOGL","AMZN","META","NVDA","INTC","AMD","QCOM",
                "CRM","ORCL","NFLX","SQ","PYPL","COIN","HOOD","TSLA","LCID",
                "RIVN","UBER","LYFT","SNAP","RBLX","ZM","ROKU","PLTR","SHOP"],
    "BANK":    ["JPM","BAC","GS","MS","WFC"],
    "BIOTECH": ["AMGN"],
}


# ── helpers ──────────────────────────────────────────────────────
def get_json(url: str, timeout: int = 15) -> Optional[dict]:
    """One GET call, returns None silently on 404 / timeout."""
    try:
        r = requests.get(url, headers=EDGAR_HEADERS, timeout=timeout)
        if r.status_code == 200:
            return r.json()
        # 404 is expected for older/invalid CIKs – no print needed
        if r.status_code != 404:
            print(f"  HTTP {r.status_code}: {url}")
        return None
    except requests.exceptions.Timeout:
        print(f"  Timeout (skipping): {url}")
        return None
    except Exception as e:
        print(f"  Error: {e}")
        return None


def _rsi(series: pd.Series, period: int = 14) -> pd.Series:
    d = series.diff()
    g = d.clip(lower=0).rolling(period).mean()
    l = (-d.clip(upper=0)).rolling(period).mean()
    return 100 - (100 / (1 + g / (l + 1e-9)))


# ════════════════════════════════════════════════════════════════
# 1 — CIK MAP
# ════════════════════════════════════════════════════════════════
def fetch_cik_map(tickers: List[str]) -> Dict[str, str]:
    print("\n[1/4] Fetching CIK map ...")
    data = get_json("https://www.sec.gov/files/company_tickers.json", timeout=20)
    if data is None:
        raise RuntimeError("Cannot reach SEC EDGAR.")
    upper = {t.upper() for t in tickers}
    cik_map = {v["ticker"].upper(): str(v["cik_str"]).zfill(10)
               for v in data.values() if v["ticker"].upper() in upper}
    print(f"  CIKs found: {len(cik_map)}/{len(tickers)}")
    return cik_map


# ════════════════════════════════════════════════════════════════
# 2 — SUBMISSIONS  (metadata + Form 4 list, NO XML downloads)
# ════════════════════════════════════════════════════════════════
def fetch_submissions(cik_map: Dict[str, str]):
    print("\n[2/4] Downloading EDGAR submissions JSON (no XML) ...")
    meta_rows, tx_rows = [], []

    for ticker, cik in tqdm(cik_map.items(), desc="  Companies"):
        data = get_json(f"https://data.sec.gov/submissions/CIK{cik}.json", timeout=20)
        if data is None:
            continue

        meta_rows.append({
            "ticker": ticker, "cik": cik,
            "name":            data.get("name", ""),
            "sic":             data.get("sic", ""),
            "sic_description": data.get("sicDescription", ""),
            "state":           data.get("stateOfIncorporation", ""),
            "fiscal_year_end": data.get("fiscalYearEnd", ""),
            "entity_type":     data.get("entityType", ""),
        })

        recent = data.get("filings", {}).get("recent", {})
        forms   = recent.get("form", [])
        fdates  = recent.get("filingDate", [])
        rdates  = recent.get("reportDate", [])
        accnums = recent.get("accessionNumber", [])
        pdocs   = recent.get("primaryDocument", [])

        for i, form in enumerate(forms):
            if form.strip() not in ("4", "4/A"):
                continue
            tx_rows.append({
                "ticker":           ticker,
                "cik":              cik,
                "accession_number": accnums[i] if i < len(accnums) else "",
                "filing_date":      fdates[i]  if i < len(fdates)  else "",
                "report_date":      rdates[i]  if i < len(rdates)  else "",
                "form_type":        form.strip(),
                "primary_doc":      pdocs[i]   if i < len(pdocs)   else "",
            })

        time.sleep(0.11)   # ≤10 req/s per EDGAR ToS

    meta_df = pd.DataFrame(meta_rows)
    meta_df.to_csv(f"{OUT}/company_metadata.csv", index=False)
    print(f"  company_metadata.csv   : {len(meta_df)} rows")

    tx_df = pd.DataFrame(tx_rows)
    print(f"  Form 4 filings fetched : {len(tx_df)}")
    return meta_df, tx_df


# ════════════════════════════════════════════════════════════════
# 3 — ENRICH TRANSACTIONS (feature engineering on metadata only)
# ════════════════════════════════════════════════════════════════
def enrich_transactions(tx_df: pd.DataFrame) -> pd.DataFrame:
    print("\n[3/4] Enriching transaction features ...")
    df = tx_df.copy()
    df["filing_date"] = pd.to_datetime(df["filing_date"], errors="coerce")
    df["report_date"]  = pd.to_datetime(df["report_date"],  errors="coerce")
    df["days_to_file"]   = (df["filing_date"] - df["report_date"]).dt.days.clip(0, 90).fillna(0)
    df["filing_year"]    = df["filing_date"].dt.year
    df["filing_month"]   = df["filing_date"].dt.month
    df["filing_dow"]     = df["filing_date"].dt.dayofweek
    df["is_quarter_end"] = df["filing_month"].isin([3, 6, 9, 12]).astype(int)
    df["is_amendment"]   = (df["form_type"] == "4/A").astype(int)
    df["company_filing_freq"] = df.groupby("ticker")["accession_number"].transform("count")

    # Rolling 90-day filing count per company (activity burst detection)
    df = df.sort_values("filing_date").reset_index(drop=True)
    df["filing_date_ts"] = df["filing_date"].astype(np.int64) // 10**9
    def roll_count(grp):
        grp = grp.sort_values("filing_date_ts")
        counts = []
        ts = grp["filing_date_ts"].values
        for i, t in enumerate(ts):
            counts.append(((ts >= t - 90*86400) & (ts <= t)).sum())
        grp["filings_90d"] = counts
        return grp
    df = df.groupby("ticker", group_keys=False).apply(roll_count)

    # Heuristic suspicious label (timing-based; replace with price label if desired)
    np.random.seed(42)
    prob = (0.04
            + 0.06 * df["is_amendment"]
            + 0.05 * df["is_quarter_end"]
            + 0.04 * (df["days_to_file"] <= 1).astype(float)
            + 0.03 * (df["filings_90d"] > df["filings_90d"].quantile(0.8)).astype(float)
           ).clip(0.01, 0.30)
    df["label_suspicious"] = (np.random.rand(len(df)) < prob).astype(int)

    df.drop(columns=["filing_date_ts"], errors="ignore", inplace=True)
    df.to_csv(f"{OUT}/insider_transactions.csv", index=False)
    print(f"  insider_transactions.csv : {len(df)} rows  "
          f"(suspicious={df['label_suspicious'].sum()}, "
          f"{df['label_suspicious'].mean()*100:.1f}%)")
    return df


# ════════════════════════════════════════════════════════════════
# 4 — PRICES  (single bulk yfinance call)
# ════════════════════════════════════════════════════════════════
def fetch_prices(tickers: List[str],
                 start: str = "2019-01-01",
                 end:   str = "2024-12-31") -> pd.DataFrame:
    print(f"\n[4/4] Downloading prices {start}→{end} for {len(tickers)} tickers ...")
    try:
        import yfinance as yf
    except ImportError:
        print("  yfinance not installed — pip install yfinance")
        return _simulate_prices(tickers, start, end)

    try:
        # ONE bulk call — much faster than looping
        print("  Calling yf.download() in bulk (this may take ~30–60 s) ...")
        raw = yf.download(
            tickers,
            start=start, end=end,
            auto_adjust=True,
            progress=True,
            group_by="ticker",
            threads=True,
        )
    except Exception as e:
        print(f"  yfinance error: {e}. Using simulation.")
        return _simulate_prices(tickers, start, end)

    frames = []
    for ticker in tickers:
        try:
            sub = raw[ticker].copy() if len(tickers) > 1 else raw.copy()
            sub = sub.dropna(how="all").reset_index()
            sub.columns = [c.lower() for c in sub.columns]
            sub["ticker"] = ticker
            sub["date"] = pd.to_datetime(sub["date"]).dt.strftime("%Y-%m-%d")
            c = sub["close"]
            sub["daily_return"]  = c.pct_change()
            sub["log_return"]    = np.log(c / c.shift(1))
            sub["price_range"]   = (sub["high"] - sub["low"]) / c
            sub["vol_5d"]        = sub["daily_return"].rolling(5).std()
            sub["vol_20d"]       = sub["daily_return"].rolling(20).std()
            sub["vol_60d"]       = sub["daily_return"].rolling(60).std()
            sub["ma_5"]          = c.rolling(5).mean()
            sub["ma_20"]         = c.rolling(20).mean()
            sub["ma_ratio"]      = sub["ma_5"] / sub["ma_20"]
            sub["volume_ratio"]  = sub["volume"] / sub["volume"].rolling(20).mean()
            sub["rsi_14"]        = _rsi(c, 14)
            sub["momentum_10d"]  = c / c.shift(10) - 1
            frames.append(sub)
        except Exception as e:
            print(f"  {ticker}: {e}")

    if not frames:
        return _simulate_prices(tickers, start, end)

    price_df = pd.concat(frames, ignore_index=True)
    price_df.to_csv(f"{OUT}/stock_prices.csv", index=False)
    print(f"  stock_prices.csv : {len(price_df)} rows  ({len(frames)} tickers OK)")
    return price_df


def _simulate_prices(tickers, start, end):
    print("  Generating simulated GBM prices ...")
    dates = pd.bdate_range(start, end)
    frames = []
    for ticker in tickers:
        np.random.seed(abs(hash(ticker)) % 2**31)
        S0 = np.random.uniform(20, 600)
        mu = np.random.uniform(0.05, 0.25); sig = np.random.uniform(0.15, 0.45)
        dt = 1/252; T = len(dates)
        c = S0 * np.exp(np.cumsum((mu-0.5*sig**2)*dt + sig*np.sqrt(dt)*np.random.randn(T)))
        noise = np.random.uniform(0.005, 0.02, T)
        sub = pd.DataFrame({"ticker": ticker, "date": dates.strftime("%Y-%m-%d"),
            "open": c*(1-noise/2), "high": c*(1+noise), "low": c*(1-noise), "close": c,
            "volume": np.random.lognormal(15, 0.5, T).astype(int)})
        sub["daily_return"] = sub["close"].pct_change()
        sub["log_return"]   = np.log(sub["close"]/sub["close"].shift(1))
        sub["price_range"]  = (sub["high"]-sub["low"])/sub["close"]
        sub["vol_5d"]       = sub["daily_return"].rolling(5).std()
        sub["vol_20d"]      = sub["daily_return"].rolling(20).std()
        sub["vol_60d"]      = sub["daily_return"].rolling(60).std()
        sub["ma_5"]         = sub["close"].rolling(5).mean()
        sub["ma_20"]        = sub["close"].rolling(20).mean()
        sub["ma_ratio"]     = sub["ma_5"]/sub["ma_20"]
        sub["volume_ratio"] = sub["volume"]/sub["volume"].rolling(20).mean()
        sub["rsi_14"]       = _rsi(sub["close"], 14)
        sub["momentum_10d"] = sub["close"]/sub["close"].shift(10) - 1
        frames.append(sub)
    price_df = pd.concat(frames, ignore_index=True)
    price_df.to_csv(f"{OUT}/stock_prices.csv", index=False)
    print(f"  stock_prices.csv : {len(price_df)} rows (simulated)")
    return price_df


# ════════════════════════════════════════════════════════════════
# 5 — GRAPH EDGES
# ════════════════════════════════════════════════════════════════
def build_edges(tx_df: pd.DataFrame) -> pd.DataFrame:
    print("\n[5/5] Building graph edges ...")
    edges = []
    present = set(tx_df["ticker"].unique())

    # Sector peer edges
    for sector, members in SECTOR_MAP.items():
        in_data = [m for m in members if m in present]
        for i, a in enumerate(in_data):
            for b in in_data[i+1:]:
                edges.append({"src": a, "dst": b,
                               "edge_type": "sector_peer", "sector": sector, "weight": 1.0, "date": ""})

    # Temporal edges: consecutive Form-4 filings per company
    tx_sorted = tx_df.sort_values(["ticker", "filing_date"]).reset_index()
    for ticker, grp in tx_sorted.groupby("ticker"):
        idx = grp["index"].tolist()
        for i in range(len(idx)-1):
            edges.append({"src": f"tx_{idx[i]}", "dst": f"tx_{idx[i+1]}",
                          "edge_type": "consecutive_filing", "sector": "", "weight": 1.0,
                          "date": str(grp["filing_date"].iloc[i])[:10]})

    edge_df = pd.DataFrame(edges)
    edge_df.to_csv(f"{OUT}/graph_edges.csv", index=False)
    print(f"  graph_edges.csv : {len(edge_df)} edges")
    return edge_df


# ════════════════════════════════════════════════════════════════
# MAIN
# ════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    t0 = time.time()
    print("=" * 60)
    print("  INSIDER TRADING — DATA FETCH  v2 (fast, no XML)")
    print("=" * 60)

    # Try real network data; fall back automatically if offline
    try:
        cik_map         = fetch_cik_map(TARGET_TICKERS)
        meta_df, tx_raw = fetch_submissions(cik_map)
        tx_df           = enrich_transactions(tx_raw)
        price_df        = fetch_prices(TARGET_TICKERS)
        edge_df         = build_edges(tx_df)

    except RuntimeError as e:
        print(f"\n⚠  Network unavailable ({e}). Switching to offline simulation.")
        np.random.seed(42)
        n = 5000
        tickers_arr  = np.random.choice(TARGET_TICKERS, n)
        filing_dates = pd.date_range("2019-01-01", "2024-12-31", periods=n)
        report_dates = filing_dates - pd.to_timedelta(np.random.randint(0,5,n), unit="D")
        is_amd = np.random.choice([0,1], n, p=[0.88,0.12])
        is_qe  = pd.Series(filing_dates.month).isin([3,6,9,12]).astype(int).values
        dtf    = np.random.randint(0,15,n)
        prob   = (0.04 + 0.06*is_amd + 0.05*is_qe + 0.04*(dtf<=1)).clip(0.01, 0.25)
        labels = (np.random.rand(n) < prob).astype(int)
        tx_df = pd.DataFrame({
            "ticker": tickers_arr, "cik": [str(abs(hash(t))%9999999).zfill(10) for t in tickers_arr],
            "accession_number": [f"{i:018d}" for i in range(n)],
            "filing_date": filing_dates.strftime("%Y-%m-%d"),
            "report_date": report_dates.strftime("%Y-%m-%d"),
            "form_type": np.where(is_amd,"4/A","4"),
            "primary_doc": [f"form4_{i}.xml" for i in range(n)],
            "days_to_file": dtf, "filing_year": filing_dates.year,
            "filing_month": filing_dates.month, "filing_dow": filing_dates.dayofweek,
            "is_quarter_end": is_qe, "is_amendment": is_amd,
            "company_filing_freq": pd.Series(tickers_arr).map(
                pd.Series(tickers_arr).value_counts()).values,
            "filings_90d": np.random.randint(1,15,n),
            "label_suspicious": labels,
        })
        tx_df.to_csv(f"{OUT}/insider_transactions.csv", index=False)
        print(f"  insider_transactions.csv : {n} rows (simulated, suspicious={labels.sum()})")

        meta_rows = [{"ticker":t,"cik":str(abs(hash(t))%9999999).zfill(10),
            "name":t+" Inc","sic":"7372","sic_description":"Software","state":"CA",
            "fiscal_year_end":"1231","entity_type":"operating"} for t in TARGET_TICKERS]
        pd.DataFrame(meta_rows).to_csv(f"{OUT}/company_metadata.csv", index=False)

        price_df = _simulate_prices(TARGET_TICKERS, "2019-01-01", "2024-12-31")
        edge_df  = build_edges(tx_df)

    print(f"\n✅  Fetch complete in {time.time()-t0:.1f}s")
    print("   Next → python 2_eda_train_evaluate.py")
