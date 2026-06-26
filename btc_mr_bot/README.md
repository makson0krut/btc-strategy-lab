# BTC/USDT mean-reversion bot — Stage 1 (research + anti-overfitting)

A structurally OPPOSITE hypothesis to the trend-pullback bot (which had negative
edge): fade range over-extensions back to the mean. Order is strict:
**backtest -> paper -> live**. Live is hard-disabled and never the default.

## Layout
```
btc_mr_bot/
  config.py              # MR params + SplitConfig (train/val/test, walk-forward)
  data/loader.py         # ccxt download+cache (paginated), synthetic, resample
  indicators/core.py     # EMA, ATR, ADX, session VWAP, vol MA, Bollinger, RSI
  strategy/signals.py    # PURE MR signals + breakout protection + moving target
  risk/manager.py        # sizing, leverage reject, daily kill switches, cooldown
  backtest/engine.py     # moving-mean target exits, stop-first, time-stop, costs
  backtest/metrics.py    # expectancy, profit factor, BREAKEVEN WIN RATE, R:R
  backtest/validation.py # train/val/test split + walk-forward (OOS-only verdict)
  execution/base.py      # backtest/paper/live abstraction (live disabled)
  notify/alerts.py       # alert stubs
  run_backtest.py        # Stage 1 CLI
```

## Run
Engine + validation self-test on synthetic data (proves machinery, NOT edge):
```
python -m btc_mr_bot.run_backtest --synthetic --days 180
```
Real data (run locally — needs exchange access). 5m is downloaded directly:
```
python -m btc_mr_bot.run_backtest --download --since 2024-01-01 --until 2024-06-01
# or
python -m btc_mr_bot.run_backtest --csv your_btc_5m.csv
```
NOTE: if you re-download a different range, clear the cache: `rm -rf .cache`

## How the anti-overfitting tests read
- TRAIN/VALIDATION/TEST: same fixed default params on three chronological slices.
  If it only works on train, that's a red flag. `win_rate_edge` = actual minus
  breakeven win rate; it must be POSITIVE to have an edge.
- WALK-FORWARD: a small 9-combo grid, calibrated on each in-sample window, then
  judged ONLY on the next unseen window — and only deployed there if the in-sample
  edge was positive. The **POOLED OUT-OF-SAMPLE** block is the real verdict.

## Honest verdict rule
If the pooled out-of-sample expectancy is <= 0 after costs, the strategy has no
edge. That is a valid, expected outcome — stop, don't keep turning knobs.

## Safety (built in from the start)
Trade-only API key from env (no withdrawal), hard ceilings on leverage / position
/ daily loss, mandatory stop + time-stop on every trade, global kill-switch
interface, live gated behind mode=LIVE AND an explicit confirmation flag.
