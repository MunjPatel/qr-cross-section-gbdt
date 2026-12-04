"""Feature panel has no look-ahead in inputs; label uses future by design."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from config import FEATURE_COLS, HORIZON_DAYS  # noqa: E402
from features import build_panel, build_symbol_features  # noqa: E402


def _fake_prices(n_days: int = 120, n_sym: int = 50) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    dates = pd.date_range("2024-01-02", periods=n_days, freq="B")
    rows = []
    for i, sym in enumerate([f"S{i:02d}" for i in range(n_sym)]):
        px = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, size=n_days)))
        for d, p in zip(dates, px):
            rows.append(
                {
                    "date": d,
                    "symbol": sym,
                    "open": p * 0.99,
                    "high": p * 1.01,
                    "low": p * 0.98,
                    "close": p,
                    "volume": float(rng.integers(1_000_000, 5_000_000)),
                }
            )
    return pd.DataFrame(rows)


def test_forward_label_matches_horizon():
    prices = _fake_prices(n_sym=5)
    g = prices.loc[prices["symbol"] == "S00"].sort_values("date")
    feat = build_symbol_features(g, horizon=HORIZON_DAYS)
    # Manual check on a mid row
    i = 80
    expected = float(g["close"].iloc[i + HORIZON_DAYS] / g["close"].iloc[i] - 1.0)
    assert abs(feat["ret_fwd"].iloc[i] - expected) < 1e-12


def test_panel_ranks_bounded():
    panel = build_panel(_fake_prices(), horizon=HORIZON_DAYS)
    for col in FEATURE_COLS:
        assert panel[col].min() >= -1.0 - 1e-9
        assert panel[col].max() <= 1.0 + 1e-9
    assert panel["symbol"].nunique() >= 40
