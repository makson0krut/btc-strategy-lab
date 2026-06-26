# BTC/USDT bot — Stage 1 (research & backtest)

Strict order: **backtest -> paper -> live**. Live is hard-disabled and never the default.

## Layout
```
btc_bot/
  config.py            # all parameters (StrategyConfig/RiskConfig/CostConfig/...)
  data/loader.py       # ccxt download + cache, synthetic generator, causal 1m<->5m merge
  indicators/core.py   # EMA, ATR, ADX (Wilder), session VWAP, volume MA
  strategy/signals.py  # PURE signal function (the 7-condition spec)
  risk/manager.py      # sizing, leverage reject, daily kill switches, cooldown
  backtest/engine.py   # bar loop, costs, intrabar stop/target/time-stop
  backtest/metrics.py  # expectancy, profit factor, drawdown, distributions
  execution/base.py    # backtest/paper/live abstraction (live disabled)
  notify/alerts.py     # alert stubs (Telegram/email wired in Stage 2)
  run_backtest.py      # Stage 1 CLI
```

## Run
Engine self-test on synthetic data (validates plumbing, NOT edge):
```
python -m btc_bot.run_backtest --synthetic --days 60
```
Real data (run locally — needs exchange access):
```
python -m btc_bot.run_backtest --download --since 2024-01-01 --until 2024-04-01
# or
python -m btc_bot.run_backtest --csv your_btc_1m.csv
```

## Safety (built in from the start)
- Trade-only API key from env (`BTC_BOT_API_KEY`), never withdrawal-capable, never in code.
- Hard ceilings: max leverage, max position notional, daily loss limit.
- Mandatory stop on every trade + time-stop against stuck positions.
- Global kill switch interface (`ExecutionLayer.flatten_all`).
- Live requires `mode=LIVE` AND an explicit `i_understand_real_money=True`.

## Honest note
This repo only proves whether an edge exists *after costs*. If the real-data
backtest is flat or negative, that is a valid, expected result — stop here.
