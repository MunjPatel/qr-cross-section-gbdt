from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))  # local shared/ for standalone + Streamlit Cloud
from shared.plot_theme import COLORS, apply_plotly_theme  # noqa: E402

st.set_page_config(page_title="Cross-Section GBDT L/S", layout="wide")
st.markdown(
    f"<style>.stApp {{ background-color: {COLORS['bg']}; color: {COLORS['text']}; }}</style>",
    unsafe_allow_html=True,
)
st.title("Cross-Sectional GBDT Equity Long/Short")
st.caption("Databento EQUS.MINI · purged walk-forward · net of transaction costs")

out = ROOT / "outputs"
if not (out / "meta.json").exists():
    st.warning("Run `python 11_qr_cross_section_gbdt/scripts/run_mvp.py` first.")
    st.stop()

meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))
summary = pd.read_csv(out / "model_summary.csv")
folds = pd.read_csv(out / "fold_metrics.csv", parse_dates=["fold_start", "fold_end"])
ls = pd.read_csv(out / "long_short_returns.csv", parse_dates=["date"])
cost = pd.read_csv(out / "cost_sensitivity.csv")
ic = pd.read_csv(out / "rolling_ic.csv", parse_dates=["date"])
imp_path = out / "feature_importance.csv"
imp = pd.read_csv(imp_path) if imp_path.exists() else None

c1, c2, c3, c4 = st.columns(4)
c1.metric("LGBM Sharpe (net 10 bps)", f"{meta['lgbm_sharpe_net']:.2f}")
c2.metric("LGBM − Ridge Sharpe", f"{meta['lgbm_minus_ridge_sharpe']:.2f}")
c3.metric("Mean Rank IC", f"{meta['lgbm_mean_rank_ic']:.3f}")
c4.metric("Names / Days", f"{meta['n_symbols']} / {meta['n_days']}")

tab1, tab2, tab3, tab4 = st.tabs(
    ["Performance", "Walk-forward IC", "Costs & Features", "Memo"]
)

with tab1:
    default_cost = float(meta["cost_bps_default"])
    ls0 = ls.loc[ls["cost_bps"] == default_cost].copy()
    fig = px.bar(summary, x="model", y="sharpe_net", title=f"Net Sharpe ({default_cost:.0f} bps)")
    apply_plotly_theme(fig)
    st.plotly_chart(fig, use_container_width=True)

    curves = []
    for model, g in ls0.groupby("model"):
        g = g.sort_values("date")
        curves.append(
            pd.DataFrame(
                {
                    "date": g["date"],
                    "model": model,
                    "wealth": (1 + g["net"]).cumprod(),
                }
            )
        )
    cum = pd.concat(curves, ignore_index=True)
    fig2 = px.line(cum, x="date", y="wealth", color="model", title="Cumulative net wealth")
    apply_plotly_theme(fig2)
    st.plotly_chart(fig2, use_container_width=True)
    st.dataframe(summary, use_container_width=True)

with tab2:
    fig = px.line(ic, x="date", y=["rank_ic", "ic_21d"], title="Daily rank IC + 21d mean")
    apply_plotly_theme(fig)
    st.plotly_chart(fig, use_container_width=True)
    fig = px.line(
        folds,
        x="fold_start",
        y="rank_ic",
        color="model",
        markers=True,
        title="Fold-level mean rank IC",
    )
    apply_plotly_theme(fig)
    st.plotly_chart(fig, use_container_width=True)

with tab3:
    fig = px.line(
        cost,
        x="cost_bps",
        y="sharpe_net",
        markers=True,
        title="LightGBM Sharpe vs one-way cost (bps)",
    )
    apply_plotly_theme(fig)
    st.plotly_chart(fig, use_container_width=True)
    st.dataframe(cost, use_container_width=True)
    if imp is not None:
        fig = px.bar(imp, x="feature", y="importance", title="Mean LightGBM feature importance")
        apply_plotly_theme(fig)
        st.plotly_chart(fig, use_container_width=True)

with tab4:
    st.markdown((out / "RESEARCH_MEMO.md").read_text(encoding="utf-8"))
