"""Purged walk-forward LightGBM + cost-aware long/short translation."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from config import (
    COST_BPS_DEFAULT,
    COST_BPS_GRID,
    EMBARGO_DAYS,
    FEATURE_COLS,
    HORIZON_DAYS,
    LGBM_PARAMS,
    MIN_TRAIN_DAYS,
    PURGE_DAYS,
    REBALANCE_EVERY,
    TEST_STEP_DAYS,
    TOP_FRAC,
)


@dataclass
class FoldResult:
    fold_start: pd.Timestamp
    fold_end: pd.Timestamp
    model: str
    oos_r2: float
    rank_ic: float
    n: int


def rank_ic(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    if len(y_true) < 8:
        return float("nan")
    if np.nanstd(y_pred) < 1e-12 or np.nanstd(y_true) < 1e-12:
        return float("nan")
    a = pd.Series(y_true).rank()
    b = pd.Series(y_pred).rank()
    c = float(a.corr(b))
    return c if np.isfinite(c) else float("nan")


def oos_r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    if ss_tot <= 0:
        return float("nan")
    return 1.0 - ss_res / ss_tot


def purged_train_mask(
    dates: pd.Series,
    test_start: pd.Timestamp,
    test_end: pd.Timestamp,
    purge_days: int = PURGE_DAYS,
    embargo_days: int = EMBARGO_DAYS,
) -> np.ndarray:
    """
    AFML Ch.7 spirit for a H-day label:
    observation at t uses y = r_{t+1:t+H}. It overlaps the test window if
    [t+1, t+H] intersects [test_start, test_end]. Practical rule: keep only
    dates with t + H < test_start (purge), and do not use dates in
    (test_end, test_end + embargo] as train either (embargo after fold).
    Expanding: train = dates < test_start - purge_days.
    """
    cutoff = test_start - pd.Timedelta(days=purge_days)
    return (dates < cutoff).values


def _fit_predict(model_name: str, X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray) -> np.ndarray:
    scaler = StandardScaler()
    Xt = scaler.fit_transform(X_tr)
    Xs = scaler.transform(X_te)
    if model_name == "ridge":
        m = Ridge(alpha=1.0, random_state=0)
        m.fit(Xt, y_tr)
        return m.predict(Xs)
    if model_name == "lgbm":
        import lightgbm as lgb

        m = lgb.LGBMRegressor(**LGBM_PARAMS)
        m.fit(Xt, y_tr)
        return m.predict(Xs)
    raise ValueError(model_name)


def walk_forward_predict(
    panel: pd.DataFrame,
    model_name: str,
    feature_cols: list[str] | None = None,
    min_train_days: int = MIN_TRAIN_DAYS,
    test_step_days: int = TEST_STEP_DAYS,
    purge_days: int = PURGE_DAYS,
    embargo_days: int = EMBARGO_DAYS,
) -> tuple[pd.DataFrame, list[FoldResult], pd.DataFrame | None]:
    """
    Expanding walk-forward on trading days.
    Returns preds, fold metrics, and (for lgbm) mean absolute feature importance.
    """
    feature_cols = feature_cols or FEATURE_COLS
    panel = panel.sort_values(["date", "symbol"]).copy()
    dates = np.array(sorted(panel["date"].unique()))
    if len(dates) <= min_train_days + test_step_days:
        raise ValueError("Not enough history for walk-forward")

    # Map calendar index → position
    start_i = min_train_days
    preds: list[pd.DataFrame] = []
    folds: list[FoldResult] = []
    importances: list[pd.Series] = []

    i = start_i
    while i < len(dates):
        test_end_i = min(i + test_step_days - 1, len(dates) - 1)
        test_start = pd.Timestamp(dates[i])
        test_end = pd.Timestamp(dates[test_end_i])
        test_set = set(dates[i : test_end_i + 1])

        feat_ok = panel[feature_cols].notna().all(axis=1).values
        y_ok = panel["ret_fwd"].notna().values
        train_mask = purged_train_mask(
            panel["date"], test_start, test_end, purge_days, embargo_days
        )
        train = panel.loc[train_mask & feat_ok & y_ok]
        test = panel.loc[panel["date"].isin(test_set) & feat_ok & y_ok]

        if len(train) < 2000 or len(test) < 50:
            i += test_step_days
            continue

        X_tr = train[feature_cols].values.astype(float)
        y_tr = train["ret_fwd"].values.astype(float)
        X_te = test[feature_cols].values.astype(float)
        y_te = test["ret_fwd"].values.astype(float)

        if model_name == "lgbm":
            import lightgbm as lgb
            from sklearn.preprocessing import StandardScaler as SS

            scaler = SS()
            Xt = pd.DataFrame(scaler.fit_transform(X_tr), columns=feature_cols)
            Xs = pd.DataFrame(scaler.transform(X_te), columns=feature_cols)
            m = lgb.LGBMRegressor(**LGBM_PARAMS)
            m.fit(Xt, y_tr)
            y_hat = m.predict(Xs)
            importances.append(pd.Series(m.feature_importances_, index=feature_cols))
        else:
            y_hat = _fit_predict(model_name, X_tr, y_tr, X_te)

        part = test[["date", "symbol", "ret_fwd"]].copy()
        part["y_pred"] = y_hat
        part["model"] = model_name
        preds.append(part)

        ics = [
            rank_ic(g["ret_fwd"].values, g["y_pred"].values)
            for _, g in part.groupby("date")
        ]
        folds.append(
            FoldResult(
                fold_start=test_start,
                fold_end=test_end,
                model=model_name,
                oos_r2=oos_r2(y_te, y_hat),
                rank_ic=float(np.nanmean(ics)) if np.isfinite(np.asarray(ics)).any() else float("nan"),
                n=len(test),
            )
        )
        i += test_step_days

    if not preds:
        raise ValueError(f"No folds for {model_name}")

    imp_df = None
    if importances:
        imp_df = pd.concat(importances, axis=1).mean(axis=1).rename("importance").reset_index()
        imp_df.columns = ["feature", "importance"]
        imp_df = imp_df.sort_values("importance", ascending=False)

    return pd.concat(preds, ignore_index=True), folds, imp_df


def form_long_short(
    preds: pd.DataFrame,
    cost_bps: float = COST_BPS_DEFAULT,
    top_frac: float = TOP_FRAC,
    rebalance_every: int = REBALANCE_EVERY,
    horizon: int = HORIZON_DAYS,
) -> pd.DataFrame:
    """
    Equal-weight long top / short bottom of predicted forward returns.
    Rebalance every `rebalance_every` trading days; hold for `horizon` days
    using the label already aligned as ret_fwd at signal date.
    """
    dates = np.array(sorted(preds["date"].unique()))
    rebal_dates = set(dates[::rebalance_every])
    rows = []
    prev_w: dict[str, float] = {}

    for d, g in preds.groupby("date"):
        if d not in rebal_dates:
            continue
        g = g.dropna(subset=["y_pred", "ret_fwd"])
        n = len(g)
        if n < 20:
            continue
        k = max(2, int(n * top_frac))
        g = g.sort_values("y_pred")
        short = g.head(k)
        long = g.tail(k)
        weights = {s: 0.0 for s in g["symbol"]}
        for s in long["symbol"]:
            weights[s] = 1.0 / k
        for s in short["symbol"]:
            weights[s] = -1.0 / k

        # Gross: equal-weight long mean minus short mean of forward returns
        gross = float(long["ret_fwd"].mean() - short["ret_fwd"].mean())
        all_s = set(weights) | set(prev_w)
        # One-way turnover (AFML-style half L1); L/S book is ~2 notional
        turnover = 0.5 * sum(abs(weights.get(s, 0.0) - prev_w.get(s, 0.0)) for s in all_s)
        cost = turnover * (cost_bps / 10000.0)
        rows.append(
            {
                "date": d,
                "gross": gross,
                "net": gross - cost,
                "turnover": turnover,
                "n": n,
                "k": k,
                "horizon": horizon,
            }
        )
        prev_w = weights

    return pd.DataFrame(rows).sort_values("date").reset_index(drop=True)


def summarize_ls(ls: pd.DataFrame, periods_per_year: float = 252.0 / REBALANCE_EVERY) -> dict:
    net = ls["net"]
    mu = float(net.mean())
    sd = float(net.std(ddof=1)) if len(net) > 1 else float("nan")
    sharpe = (mu / sd) * np.sqrt(periods_per_year) if sd and sd > 0 else float("nan")
    t_stat = mu / (sd / np.sqrt(len(net))) if sd and sd > 0 else float("nan")
    wealth = (1.0 + net).cumprod()
    peak = wealth.cummax()
    max_dd = float((wealth / peak - 1.0).min()) if len(wealth) else float("nan")
    return {
        "n_rebalances": len(ls),
        "ann_mean_net": mu * periods_per_year,
        "sharpe_net": sharpe,
        "t_stat": t_stat,
        "avg_turnover": float(ls["turnover"].mean()) if len(ls) else float("nan"),
        "max_drawdown": max_dd,
        "hit_rate": float((net > 0).mean()) if len(ls) else float("nan"),
    }


def run_research(panel: pd.DataFrame, cost_bps: float = COST_BPS_DEFAULT) -> dict:
    """Ridge baseline vs LightGBM; cost grid on LGBM book."""
    results = {}
    fold_rows = []
    ls_rows = []
    summary_rows = []

    for model in ("ridge", "lgbm"):
        pred, folds, imp = walk_forward_predict(panel, model)
        results[f"preds_{model}"] = pred
        if imp is not None:
            results["feature_importance"] = imp
        for f in folds:
            fold_rows.append(
                {
                    "fold_start": f.fold_start,
                    "fold_end": f.fold_end,
                    "model": model,
                    "oos_r2": f.oos_r2,
                    "rank_ic": f.rank_ic,
                    "n": f.n,
                }
            )
        ls = form_long_short(pred, cost_bps=cost_bps)
        ls["model"] = model
        ls["cost_bps"] = cost_bps
        ls_rows.append(ls)
        stats = summarize_ls(ls)
        ics = np.array([f.rank_ic for f in folds], dtype=float)
        r2s = np.array([f.oos_r2 for f in folds], dtype=float)
        summary_rows.append(
            {
                "model": model,
                "cost_bps": cost_bps,
                "mean_rank_ic": float(np.nanmean(ics)) if np.isfinite(ics).any() else float("nan"),
                "mean_oos_r2": float(np.nanmean(r2s)) if np.isfinite(r2s).any() else float("nan"),
                **stats,
            }
        )

    # Cost sensitivity on LGBM only
    lgbm_pred = results["preds_lgbm"]
    cost_rows = []
    for bps in COST_BPS_GRID:
        ls = form_long_short(lgbm_pred, cost_bps=bps)
        stats = summarize_ls(ls)
        cost_rows.append({"model": "lgbm", "cost_bps": bps, **stats})
        if bps != cost_bps:
            ls = ls.copy()
            ls["model"] = "lgbm"
            ls["cost_bps"] = bps
            ls_rows.append(ls)

    results["folds"] = pd.DataFrame(fold_rows)
    results["long_short"] = pd.concat(ls_rows, ignore_index=True)
    results["summary"] = pd.DataFrame(summary_rows)
    results["cost_sensitivity"] = pd.DataFrame(cost_rows)
    return results
