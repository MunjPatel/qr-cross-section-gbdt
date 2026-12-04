"""End-to-end: Databento download → features → purged WF LGBM → memo."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from config import (  # noqa: E402
    COST_BPS_DEFAULT,
    DATASET,
    EMBARGO_DAYS,
    FEATURE_COLS,
    HORIZON_DAYS,
    OUTPUTS,
    PURGE_DAYS,
    SCHEMA,
    START,
    TOP_FRAC,
)
from data import load_prices  # noqa: E402
from features import build_panel  # noqa: E402
from research import run_research  # noqa: E402


def main() -> None:
    out = OUTPUTS
    out.mkdir(parents=True, exist_ok=True)

    print("Loading Databento EQUS.MINI daily bars...")
    prices = load_prices(force=False)
    print(
        f"Prices: {len(prices):,} rows | {prices['symbol'].nunique()} symbols | "
        f"{prices['date'].min().date()} → {prices['date'].max().date()}"
    )

    panel_path = out / "panel.parquet"
    if panel_path.exists():
        print("Loading cached feature panel...")
        panel = pd.read_parquet(panel_path)
        panel["date"] = pd.to_datetime(panel["date"])
    else:
        print("Building cross-sectional features...")
        panel = build_panel(prices, horizon=HORIZON_DAYS)
        panel.to_parquet(panel_path, index=False)
    print(
        f"Panel: {len(panel):,} rows | {panel['symbol'].nunique()} symbols | "
        f"{panel['date'].nunique()} days"
    )

    print("Walk-forward Ridge vs LightGBM (purged + embargo)...")
    res = run_research(panel, cost_bps=COST_BPS_DEFAULT)

    res["summary"].to_csv(out / "model_summary.csv", index=False)
    res["folds"].to_csv(out / "fold_metrics.csv", index=False)
    res["long_short"].to_csv(out / "long_short_returns.csv", index=False)
    res["cost_sensitivity"].to_csv(out / "cost_sensitivity.csv", index=False)
    res["preds_ridge"].to_csv(out / "preds_ridge.csv", index=False)
    res["preds_lgbm"].to_csv(out / "preds_lgbm.csv", index=False)
    if "feature_importance" in res:
        res["feature_importance"].to_csv(out / "feature_importance.csv", index=False)

    summary = res["summary"].set_index("model")
    lgbm = summary.loc["lgbm"]
    ridge = summary.loc["ridge"]
    cost = res["cost_sensitivity"].set_index("cost_bps")

    # Rolling IC series from LGBM preds
    pred = res["preds_lgbm"]
    ic_rows = []
    for d, g in pred.groupby("date"):
        from research import rank_ic

        ic_rows.append({"date": d, "rank_ic": rank_ic(g["ret_fwd"].values, g["y_pred"].values)})
    ic_df = pd.DataFrame(ic_rows).sort_values("date")
    ic_df["ic_21d"] = ic_df["rank_ic"].rolling(21, min_periods=10).mean()
    ic_df.to_csv(out / "rolling_ic.csv", index=False)

    meta = {
        "dataset": DATASET,
        "schema": SCHEMA,
        "start": START,
        "horizon_days": HORIZON_DAYS,
        "top_frac": TOP_FRAC,
        "cost_bps_default": COST_BPS_DEFAULT,
        "n_rows": int(len(panel)),
        "n_symbols": int(panel["symbol"].nunique()),
        "n_days": int(panel["date"].nunique()),
        "features": FEATURE_COLS,
        "lgbm_sharpe_net": float(lgbm["sharpe_net"]),
        "ridge_sharpe_net": float(ridge["sharpe_net"]),
        "lgbm_minus_ridge_sharpe": float(lgbm["sharpe_net"] - ridge["sharpe_net"]),
        "lgbm_mean_rank_ic": float(lgbm["mean_rank_ic"]),
        "lgbm_t_stat": float(lgbm["t_stat"]),
        "lgbm_max_drawdown": float(lgbm["max_drawdown"]),
        "sharpe_at_25bps": float(cost.loc[25.0, "sharpe_net"]) if 25.0 in cost.index else None,
        "date_min": str(panel["date"].min().date()),
        "date_max": str(panel["date"].max().date()),
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    pd.Series(meta).to_csv(out / "summary.csv")

    memo = f"""# Research Memo — Cross-Sectional GBDT Equity Long/Short

## Hypothesis
Gu–Kelly–Xiu (2020) show nonlinear ML extracts cross-sectional return predictability that linear models miss.
Here: **stock-level** daily price/volume features → LightGBM scores → equal-weight long/short, judged **net of costs** under purged walk-forward (not random K-fold).

## Data
- **Vendor / dataset:** Databento `{DATASET}` (`{SCHEMA}`)
- **Universe:** fixed ~100 liquid US large-caps (S&P 100–style list; no look-ahead reconstitution)
- **Sample:** {meta['date_min']} → {meta['date_max']} ({meta['n_days']} sessions, {meta['n_symbols']} names after filters)
- **Label:** {HORIZON_DAYS}-day forward return
- **Features (CS rank each day):** momentum, reversal, realized vol, Amihud, dollar-volume z, range, RSI, skew

## Method
- Models: Ridge (linear baseline) vs shallow LightGBM
- Validation: expanding walk-forward, purge={PURGE_DAYS}d + embargo={EMBARGO_DAYS}d (AFML Ch.7 spirit)
- Portfolio: top/bottom {int(TOP_FRAC*100)}% by predicted return, rebalance every {HORIZON_DAYS} sessions
- Costs: {COST_BPS_DEFAULT:.0f} bps one-way on turnover (plus sensitivity 5–25 bps)

## Results (net of {COST_BPS_DEFAULT:.0f} bps)
| Model | Mean Rank IC | OOS R² | LS Sharpe | t-stat | Max DD | Avg turnover |
|-------|--------------|--------|-----------|--------|--------|--------------|
"""
    for model in ("ridge", "lgbm"):
        r = summary.loc[model]
        memo += (
            f"| {model} | {r['mean_rank_ic']:.4f} | {r['mean_oos_r2']:.4f} | "
            f"{r['sharpe_net']:.3f} | {r['t_stat']:.2f} | {r['max_drawdown']:.3f} | "
            f"{r['avg_turnover']:.3f} |\n"
        )

    memo += "\n### Cost sensitivity (LightGBM)\n"
    memo += "| Cost (bps) | Sharpe net | t-stat | Avg turnover |\n|------------|------------|--------|--------------|\n"
    for bps, r in cost.iterrows():
        memo += (
            f"| {bps:.0f} | {r['sharpe_net']:.3f} | {r['t_stat']:.2f} | {r['avg_turnover']:.3f} |\n"
        )

    memo += f"""
## Interpretation
- LGBM − Ridge Sharpe (net {COST_BPS_DEFAULT:.0f} bps): **{meta['lgbm_minus_ridge_sharpe']:.3f}**
- Mean OOS rank IC (LGBM): **{meta['lgbm_mean_rank_ic']:.4f}**
- HLZ lens: with two model families + a feature kitchen, treat t ≲ 3 as exploratory, not a “discovery.”

Price/volume-only features are a hard bar; any edge that survives 10–25 bps is the claim worth discussing in interview.

## Limitations
- EQUS.MINI history starts ~2023-03 — short sample; few independent folds
- No fundamentals / short interest / earnings — pure technical cross-section
- Fixed universe ≠ point-in-time index membership; survivorship mild (mega-cap list) but real
- Hyperparameters fixed (no inner purged CV) for reproducibility/speed
- Databento consolidated mini bars ≠ full NBBO microstructure

## Sources
- Gu, Kelly & Xiu (2020), RFS — Empirical Asset Pricing via Machine Learning
- López de Prado (2018), AFML Ch.7 — Purged / embargoed CV
- Harvey, Liu & Zhu (2016) — multiple-testing hurdle
- Databento EQUS.MINI documentation — US equity consolidated mini
"""
    (out / "RESEARCH_MEMO.md").write_text(memo, encoding="utf-8")

    print("QR1 cross-section GBDT complete →", out)
    print(res["summary"].to_string(index=False))
    print("\nCost sensitivity:")
    print(res["cost_sensitivity"].to_string(index=False))


if __name__ == "__main__":
    main()
