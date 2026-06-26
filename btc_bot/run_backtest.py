"""Stage 1 entry point: build data -> signals -> backtest -> metrics.

Usage:
  # engine self-test on synthetic data (PROVES PLUMBING, NOT EDGE):
  python -m btc_bot.run_backtest --synthetic --days 60

  # real data (run locally; needs exchange access via ccxt):
  python -m btc_bot.run_backtest --csv data_btc_1m.csv
  python -m btc_bot.run_backtest --download --since 2024-01-01 --until 2024-04-01

This script NEVER touches live trading.
"""
from __future__ import annotations

import argparse
import logging

import pandas as pd

from .config import BotConfig, Mode
from .data import loader
from .strategy.signals import generate_signals
from .backtest.engine import run_backtest
from .backtest.metrics import print_report

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")


def load_1m(args, cfg: BotConfig) -> pd.DataFrame:
    if args.synthetic:
        return loader.generate_synthetic_1m(n_bars=args.days * 24 * 60, seed=args.seed)
    if args.csv:
        return loader.load_csv(args.csv)
    if args.download:
        since = int(pd.Timestamp(args.since, tz="UTC").timestamp() * 1000)
        until = int(pd.Timestamp(args.until, tz="UTC").timestamp() * 1000)
        return loader.load_ohlcv(cfg, "1m", since, until)
    raise SystemExit("Choose one data source: --synthetic | --csv PATH | --download")


def main() -> None:
    p = argparse.ArgumentParser(description="BTC/USDT bot — Stage 1 backtest")
    p.add_argument("--synthetic", action="store_true", help="synthetic engine self-test")
    p.add_argument("--days", type=int, default=60)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--csv", type=str, default=None)
    p.add_argument("--download", action="store_true")
    p.add_argument("--since", type=str, default="2024-01-01")
    p.add_argument("--until", type=str, default="2024-04-01")
    args = p.parse_args()

    cfg = BotConfig(mode=Mode.BACKTEST)
    df1 = load_1m(args, cfg)
    logging.info("loaded %d 1m bars (%s -> %s)", len(df1), df1.index[0], df1.index[-1])

    dataset = loader.build_dataset(df1, cfg)
    signals = generate_signals(dataset, cfg)
    trades, equity = run_backtest(signals, cfg)
    metrics = print_report(trades, equity, cfg)

    if not trades.empty:
        cols = ["direction", "entry_time", "entry_price", "exit_time", "exit_price",
                "exit_reason", "bars_held", "leverage", "pnl_usdt", "pnl_r", "equity_after"]
        trades[cols].to_csv("backtest_trades.csv", index=False)
        equity.to_csv("backtest_equity.csv")
        logging.info("wrote backtest_trades.csv and backtest_equity.csv")

    if args.synthetic:
        logging.warning(
            "SYNTHETIC DATA: these numbers validate the engine only. "
            "They say NOTHING about real profitability. Re-run on real data."
        )


if __name__ == "__main__":
    main()
