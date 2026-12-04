"""Price/volume cross-sectional features + forward return labels."""

from __future__ import annotations

import numpy as np
import pandas as pd

from config import FEATURE_COLS, HORIZON_DAYS


def _rsi(close: pd.Series, window: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1.0 / window, min_periods=window, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / window, min_periods=window, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    return 100.0 - (100.0 / (1.0 + rs))


def build_symbol_features(g: pd.DataFrame, horizon: int = HORIZON_DAYS) -> pd.DataFrame:
    """Per-symbol feature engineering. Input sorted by date."""
    g = g.sort_values("date").copy()
    c = g["close"]
    h = g["high"]
    lo = g["low"]
    v = g["volume"]
    dollar = c * v

    ret = c.pct_change()
    g["ret_1d"] = ret
    g["ret_5d"] = c.pct_change(5)
    g["ret_21d"] = c.pct_change(21)
    g["ret_63d"] = c.pct_change(63)
    g["mom_21_63"] = g["ret_63d"] - g["ret_21d"]
    g["vol_21"] = ret.rolling(21, min_periods=15).std()
    g["vol_63"] = ret.rolling(63, min_periods=40).std()
    g["vol_ratio"] = g["vol_21"] / g["vol_63"].replace(0.0, np.nan)

    # Amihud illiquidity proxy: mean(|r| / dollar volume)
    g["amihud_21"] = (ret.abs() / dollar.replace(0.0, np.nan)).rolling(21, min_periods=15).mean()

    dv_mean = dollar.rolling(21, min_periods=15).mean()
    dv_std = dollar.rolling(21, min_periods=15).std()
    g["dollar_vol_z_21"] = (dollar - dv_mean) / dv_std.replace(0.0, np.nan)

    rng = (h - lo) / c.replace(0.0, np.nan)
    g["range_pct_21"] = rng.rolling(21, min_periods=15).mean()
    g["close_to_high_21"] = ((c - lo) / (h - lo).replace(0.0, np.nan)).rolling(
        21, min_periods=15
    ).mean()
    g["rsi_14"] = _rsi(c, 14)
    g["skew_21"] = ret.rolling(21, min_periods=15).skew()

    # Forward return over horizon (label). Uses future closes — purged in CV.
    g["ret_fwd"] = c.shift(-horizon) / c - 1.0
    return g


def cross_section_rank(panel: pd.DataFrame, cols: list[str] | None = None) -> pd.DataFrame:
    """
    Cross-sectional rank-normalize features each day into [-1, 1].
    Reduces scale differences across names; standard for CS alpha models.
    """
    cols = cols or FEATURE_COLS
    out = panel.copy()
    for col in cols:
        out[col] = out.groupby("date")[col].rank(pct=True) * 2.0 - 1.0
    return out


def build_panel(prices: pd.DataFrame, horizon: int = HORIZON_DAYS) -> pd.DataFrame:
    """Long OHLCV → ranked feature panel with forward labels."""
    parts = [
        build_symbol_features(g, horizon=horizon)
        for _, g in prices.groupby("symbol", sort=False)
    ]
    panel = pd.concat(parts, ignore_index=True)
    panel = panel.dropna(subset=FEATURE_COLS + ["ret_fwd"])
    panel = cross_section_rank(panel, FEATURE_COLS)
    # Drop days with too few names (thin cross-section)
    n_per_day = panel.groupby("date")["symbol"].transform("count")
    panel = panel.loc[n_per_day >= 40].copy()
    panel = panel.sort_values(["date", "symbol"]).reset_index(drop=True)
    return panel
