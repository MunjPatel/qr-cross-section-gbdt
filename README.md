# Cross-Sectional GBDT Equity Long/Short

**Role:** Quantitative Researcher  
**Sources:** Gu–Kelly–Xiu (2020); López de Prado AFML Ch.7; Harvey–Liu–Zhu (2016); Databento EQUS.MINI

Stock-level cross-sectional alpha: daily price/volume features → purged walk-forward LightGBM → equal-weight long/short **net of 5–25 bps** costs. Real Databento bars (not toy synthetic prices).

## Setup

```bash
cd portfolio/projects
.venv\Scripts\activate
pip install -r quantitative-researcher/11_qr_cross_section_gbdt/requirements.txt
copy quantitative-researcher\11_qr_cross_section_gbdt\.env.example quantitative-researcher\11_qr_cross_section_gbdt\.env
# edit .env → DATABENTO_API_KEY=...
```

## Reproduce

```bash
python quantitative-researcher/11_qr_cross_section_gbdt/scripts/run_mvp.py
streamlit run quantitative-researcher/11_qr_cross_section_gbdt/app/dashboard.py
pytest quantitative-researcher/11_qr_cross_section_gbdt/tests -q
```

Read `outputs/RESEARCH_MEMO.md` first. Never commit `.env` or `data/cache/`.

## Design snapshot

| Piece | Choice |
|-------|--------|
| Data | Databento `EQUS.MINI` `ohlcv-1d` from 2023-04 |
| Universe | Fixed ~100 US large-caps |
| Label | 21-day forward return |
| Models | Ridge vs shallow LightGBM |
| CV | Expanding WF + purge/embargo |
| Book | Top/bottom 15%, 21d rebalance, cost grid |

## Interview notes

See `INTERVIEW.md`.


## GitHub / Streamlit

Repo: `https://github.com/MunjPatel/qr-cross-section-gbdt`

```bash
pip install -r requirements.txt
python scripts/run_mvp.py
streamlit run app/dashboard.py
pytest tests -q
```

Streamlit Cloud: main file `app/dashboard.py`. Dashboard reads `outputs/` artifacts
(committed for demo). Re-run MVP locally to refresh; never commit `.env`.
