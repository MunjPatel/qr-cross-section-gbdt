"""Purged train mask must not leak labels into the test window."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from research import purged_train_mask  # noqa: E402


def test_purge_excludes_overlap_window():
    dates = pd.Series(pd.date_range("2024-01-02", periods=40, freq="B"))
    test_start = dates.iloc[20]
    test_end = dates.iloc[25]
    mask = purged_train_mask(dates, test_start, test_end, purge_days=5, embargo_days=5)
    # Last allowed train date is strictly before test_start - 5 calendar days
    assert dates[mask].max() < test_start - pd.Timedelta(days=5)
    assert not mask[20]  # test start not in train


def test_purge_keeps_early_history():
    dates = pd.Series(pd.date_range("2024-01-02", periods=60, freq="B"))
    test_start = dates.iloc[40]
    test_end = dates.iloc[50]
    mask = purged_train_mask(dates, test_start, test_end, purge_days=5, embargo_days=5)
    assert mask[:30].all()
