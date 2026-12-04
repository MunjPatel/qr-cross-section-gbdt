# Interview talking points — Cross-Section GBDT L/S

## 30-second pitch
I built a stock-level cross-sectional long/short on Databento US equity daily bars. Features are pure price/volume (momentum, vol, Amihud, dollar-volume z). I score with a shallow LightGBM under purged walk-forward, translate to top/bottom 15% equal-weight books held ~21 days, and report Sharpe **after** 10–25 bps — not paper-gross. LGBM IC is positive vs Ridge; costs still eat the book — that’s the honest punchline.

## Why this design
- **GKX lesson:** nonlinear models can beat kitchen-sink linear on cross-section predictability; Ridge is the linear control.
- **AFML lesson:** random K-fold leaks when labels overlap; purge + embargo around each OOS fold.
- **Recruiter / HF filter:** OOS Sharpe after costs on real vendor data beats “IC table with no book.”

## Questions I expect
1. **Why only ~3 years?** EQUS.MINI starts 2023-03. I chose longer history over EQUS.SUMMARY (2024-07). Short sample → fewer folds; I say so in the memo.
2. **Why no fundamentals?** Isolates a technical CS signal and keeps the pipeline PIT-clean without WRDS. Easy extension: merge Compustat with publication lags.
3. **Turnover / capacity?** Avg turnover is in `cost_sensitivity.csv`. At 25 bps the Sharpe drop is the capacity stress test.
4. **Multiple testing?** Two models + one feature set — HLZ t≳3 before calling discovery. I treat this as craftsmanship evidence, not a published factor.

## What I would do next
- Inner purged CV for LGBM depth / leaves
- Industry-neutral L/S and beta-neutral book
- Point-in-time index membership + earnings calendars
- Intraday delay assumption (signal at close → trade next open)
