"""Universe, dates, and research hyperparameters."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_CACHE = ROOT / "data" / "cache"
OUTPUTS = ROOT / "outputs"

# Databento: EQUS.MINI has daily OHLCV from 2023-03-28 (longer than EQUS.SUMMARY).
DATASET = "EQUS.MINI"
SCHEMA = "ohlcv-1d"
START = "2023-04-03"
# End is exclusive-ish in practice; leave open and clip to last available bar.
END = "2026-11-28"

# Liquid large-cap US names (S&P 100–style). Fixed list avoids look-ahead from
# reconstituting the index with future membership.
UNIVERSE: list[str] = [
    "AAPL", "ABBV", "ABT", "ACN", "ADBE", "AIG", "AMD", "AMGN", "AMT", "AMZN",
    "AVGO", "AXP", "BA", "BAC", "BK", "BKNG", "BLK", "BMY", "C",
    "CAT", "CHTR", "CMCSA", "COF", "COP", "COST", "CRM", "CSCO", "CVS", "CVX",
    "DE", "DHR", "DIS", "DOW", "DUK", "EMR", "F", "FDX", "GD", "GE",
    "GILD", "GM", "GOOG", "GOOGL", "GS", "HD", "HON", "IBM", "INTC", "INTU",
    "ISRG", "JNJ", "JPM", "KO", "LIN", "LLY", "LMT", "LOW", "MA", "MCD",
    "MDLZ", "MDT", "MET", "META", "MMM", "MO", "MRK", "MS", "MSFT", "NEE",
    "NFLX", "NKE", "NVDA", "ORCL", "PEP", "PFE", "PG", "PM", "PYPL", "QCOM",
    "RTX", "SBUX", "SCHW", "SO", "SPG", "T", "TGT", "TMO", "TMUS", "TSLA",
    "TXN", "UNH", "UNP", "UPS", "USB", "V", "VZ", "WFC", "WMT", "XOM",
]

# Label / validation — monthly-style CS book (cuts turnover vs daily churn)
HORIZON_DAYS = 21  # predict r_{t+1:t+H}
PURGE_DAYS = 21
EMBARGO_DAYS = 5
MIN_TRAIN_DAYS = 126  # ~6 months
TEST_STEP_DAYS = 21  # ~1 month OOS per fold
REBALANCE_EVERY = 21  # form L/S every H days (match horizon)

# Portfolio construction
TOP_FRAC = 0.15
COST_BPS_DEFAULT = 10.0
COST_BPS_GRID = (5.0, 10.0, 15.0, 25.0)

# LightGBM (shallow — cross-section regularisation via depth + subsample)
LGBM_PARAMS = {
    "n_estimators": 120,
    "max_depth": 4,
    "learning_rate": 0.05,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "min_child_samples": 40,
    "reg_lambda": 1.0,
    "random_state": 0,
    "verbosity": -1,
}

FEATURE_COLS = [
    "ret_1d",
    "ret_5d",
    "ret_21d",
    "ret_63d",
    "mom_21_63",
    "vol_21",
    "vol_63",
    "vol_ratio",
    "amihud_21",
    "dollar_vol_z_21",
    "range_pct_21",
    "close_to_high_21",
    "rsi_14",
    "skew_21",
]
