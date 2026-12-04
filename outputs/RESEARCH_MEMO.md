# Research Memo — Cross-Sectional GBDT Equity Long/Short

## Hypothesis
Gu–Kelly–Xiu (2020) show nonlinear ML extracts cross-sectional return predictability that linear models miss.
Here: **stock-level** daily price/volume features → LightGBM scores → equal-weight long/short, judged **net of costs** under purged walk-forward (not random K-fold).

## Data
- **Vendor / dataset:** Databento `EQUS.MINI` (`ohlcv-1d`)
- **Universe:** fixed ~100 liquid US large-caps (S&P 100–style list; no look-ahead reconstitution)
- **Sample:** 2023-07-05 → 2026-10-28 (834 sessions, 100 names after filters)
- **Label:** 21-day forward return
- **Features (CS rank each day):** momentum, reversal, realized vol, Amihud, dollar-volume z, range, RSI, skew

## Method
- Models: Ridge (linear baseline) vs shallow LightGBM
- Validation: expanding walk-forward, purge=21d + embargo=5d (AFML Ch.7 spirit)
- Portfolio: top/bottom 15% by predicted return, rebalance every 21 sessions
- Costs: 10 bps one-way on turnover (plus sensitivity 5–25 bps)

## Results (net of 10 bps)
| Model | Mean Rank IC | OOS R² | LS Sharpe | t-stat | Max DD | Avg turnover |
|-------|--------------|--------|-----------|--------|--------|--------------|
| ridge | -0.0059 | -0.0943 | -0.316 | -0.53 | -0.274 | 1.338 |
| lgbm | 0.0166 | -0.1368 | -0.282 | -0.47 | -0.271 | 1.319 |

### Cost sensitivity (LightGBM)
| Cost (bps) | Sharpe net | t-stat | Avg turnover |
|------------|------------|--------|--------------|
| 5 | -0.237 | -0.40 | 1.319 |
| 10 | -0.282 | -0.47 | 1.319 |
| 15 | -0.326 | -0.55 | 1.319 |
| 25 | -0.415 | -0.70 | 1.319 |

## Interpretation
- LGBM − Ridge Sharpe (net 10 bps): **0.034**
- Mean OOS rank IC (LGBM): **0.0166**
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
