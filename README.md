# Cross-Sectional GBDT Equity Long/Short

Stock-level cross-sectional alpha on Databento `EQUS.MINI` daily bars: price/volume features → purged walk-forward LightGBM vs Ridge → equal-weight long/short **net of 5–25 bps** costs.

## Quick start

```bash
pip install -r requirements.txt
cp .env.example .env   # set DATABENTO_API_KEY
python scripts/run_mvp.py
streamlit run app/dashboard.py
pytest tests -q
```

## Live demo

[https://qr-cross-section-gbdt.streamlit.app/](https://qr-cross-section-gbdt.streamlit.app/)
`.env` and `data/cache/` are gitignored. Committed files under `outputs/` power the demo if you have not re-run locally.

Read `outputs/RESEARCH_MEMO.md` for OOS rank IC, Sharpe, and the cost curve.

## Design snapshot

| Piece | Choice |
|-------|--------|
| Data | Databento `EQUS.MINI` `ohlcv-1d` |
| Universe | Fixed ~100 US large-caps |
| Label | 21-day forward return |
| Models | Ridge vs shallow LightGBM |
| CV | Expanding walk-forward + purge/embargo |
| Book | Top/bottom 15%, 21d rebalance, cost grid |

## Sources

- Gu, Kelly & Xiu (2020); López de Prado AFML Ch.7; Harvey, Liu & Zhu (2016); Databento EQUS.MINI
