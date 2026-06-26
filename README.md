# BTC/USDT Strategy Lab

A small, honest backtesting lab for BTC/USDT perpetual-futures strategies. The
point of this repo is **methodology, not profit**: realistic cost modelling, no
look-ahead, and built-in defenses against overfitting (train/validation/test
split + walk-forward). Two structurally opposite hypotheses were tested here —
and **both were rejected** because they showed negative edge after costs.

> **This is research/educational code, not financial advice. Both strategies lost
> money in backtests. See [DISCLAIMER.md](DISCLAIMER.md).**

## Results (honest)

| Strategy | Idea | Test/OOS expectancy per trade (after costs) | Profit factor | Verdict |
|---|---|---|---|---|
| `btc_bot` | Trend-pullback (1m entries, 5m trend) | ≈ −0.90 USDT | ~0.24 | No edge — rejected |
| `btc_mr_bot` | Mean reversion (fade stretch on 5m) | ≈ −2.25 USDT (test); walk-forward deployed **0** windows | ~0.15 | No edge — rejected |

Two opposite simple ideas both failing after fees is the expected base rate on a
hyper-liquid pair with taker costs. The repo documents *why*, transparently.

## What's inside

- `btc_bot/` — trend-pullback strategy (Stage 1: data, indicators, strategy,
  risk, backtester with metrics).
- `btc_mr_bot/` — mean-reversion strategy, adds **train/validation/test split**
  and a **walk-forward** harness that only "deploys" a window if the in-sample
  edge was positive.

Each package has its own README with details. Both share the same design: pure
strategy + risk modules reused across backtest/paper/live, costs (fee + slippage)
on every fill, signal on bar *t* fills at the open of *t+1*, and mandatory
stop + time-stop on every trade.

## Quickstart

```bash
python3 -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# engine self-tests on synthetic data (validate the machinery, NOT edge):
python -m btc_bot.run_backtest --synthetic --days 60
python -m btc_mr_bot.run_backtest --synthetic --days 180

# real data (needs exchange access; 5m is downloaded directly for the MR bot):
python -m btc_mr_bot.run_backtest --download --since 2024-01-01 --until 2024-06-01
```
If you re-download a different date range, clear the cache first: `rm -rf .cache`.

## Safety model

- Trade-only API keys (withdrawals disabled), read from environment variables,
  never hard-coded.
- Hard ceilings: max leverage, max position notional, daily loss limit.
- Every position carries a stop-loss and a time-stop.
- A global kill-switch interface (`ExecutionLayer.flatten_all`).
- Live trading is unfinished and disabled by default; it requires `mode=LIVE`
  **and** an explicit confirmation flag.

## Status

Stage 1 (research/backtest) only. Because both backtests were negative, the
project does **not** proceed to paper or live trading. That is the intended,
disciplined outcome — the harness did its job by keeping a losing bot out of the
market.

## License

MIT — see [LICENSE](LICENSE). Replace `<YOUR NAME>` with your name.
