# Meridian

A student-built trading research desk: a 3D website, TradingView indicators and strategies, and Python tools. Every idea gets tested with data before any money is risked on it, and the ideas that fail are written up too.

## The site (`site/`)

| Page | What it does |
|---|---|
| `index.html` | Home page with a floating 3D terminal, the apps, and the research results. |
| `lab.html` | **3D Backtest Lab.** Candles in 3D with SMA, EMA, Bollinger, RSI and volume. Backtests four rule-based strategies plus a nearest-neighbour "AI" signal on real Apple and Bitcoin data, or on any stock CSV you load. Signals fill at the next open, and results are split into the first 70% and a last-30% out-of-sample test. |
| `desk.html` | **Desk.** A live 3D globe of which exchanges are open (in Brisbane time), an automatic close note, a futures risk planner, a risk-of-ruin Monte Carlo, a Black-Scholes pricer, historical value at risk, and a blind "trade the history" replay game. |

To run it locally, serve the folder (the pages load JSON files):

```bash
cd site && python3 -m http.server 8000
```

Then open http://localhost:8000. Built with plain HTML/JS and three.js. No build step.

`site/experiments/` holds the first three 3D prototypes the site grew out of.

## TradingView scripts (`pine/`, Pine Script v6)

| File | Type | What it does |
|---|---|---|
| `toolkit/toolkit_lite.pine` | Indicator | Main toolkit: Asia/London/NY highs and lows, multi-timeframe FVGs, CHoCH, estimated absorption, and a wickless-candle tester with stats. Fits the free plan's limits. |
| `toolkit/toolkit_full.pine` | Indicator | Larger version with an HVN/LVN volume profile. |
| `indicators/session_highs_lows.pine` | Indicator | Session highs and lows for Asia, London and New York. |
| `indicators/fvg_sweeps_choch.pine` | Indicator | Fair value gaps, liquidity sweeps and changes of character. |
| `indicators/hvn_lvn_absorption.pine` | Indicator | Session volume profile with estimated absorption. |
| `indicators/regime_lab.pine` | Indicator | Regime-shift detector: Wasserstein-2 distance, variance ratio, Hurst exponent, OU half-life. |
| `indicators/amd_ifvg_ny_open.pine` | Indicator | Accumulation / manipulation / distribution around the NY open. |
| `strategies/asia_sweep_bos_fvg.pine` | Strategy | Asia high/low sweep, then 1-minute break of structure, then FVG entry on MNQ. Capped stops, news blackout. |
| `strategies/noise_band_momentum.pine` | Strategy | Intraday noise-band momentum on NQ, with selectable sessions. |
| `studies/hour_drift_study.pine` | Study | Average move, hit rate and t-stat for every hour of the day. |

## Research results so far

| Idea | Result |
|---|---|
| Noise-band momentum (NY session) | +$1,086 over 35 trades, profit factor 1.68. Promising, but the sample is too small to trust. |
| Wickless candles | Rejected. −0.20R per signal over 147 signals, and the effect flipped under a robustness check. |
| European-open drift | Rejected. +5.1 pts in the 02:00 NY hour, t = 1.5. Not significant, consistent with the effect fading. |
| Asia sweep → BOS → FVG | 2 trades so far, not enough to judge. A Python backtest on tick data is next. |
| Nearest-neighbour "AI" signal | No edge. Right on 50% of 1,272 Bitcoin calls, while price rose 52% of the time anyway. |

## Python (`python/orderflow/`)

A live order-flow chart built from Binance trade data. See its [README](python/orderflow/README.md).

---

For learning and research only, not financial advice. None of this code places orders.
