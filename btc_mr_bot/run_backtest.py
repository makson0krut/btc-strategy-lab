"""Stage 1 entry point for the mean-reversion bot.

Reports metrics SEPARATELY for train / validation / test and runs walk-forward.

Usage:
  # engine + validation self-test on synthetic data (PLUMBING, not edge):
  python -m btc_mr_bot.run_backtest --synthetic --days 180

  # real data (run locally; needs exchange access):
  python -m btc_mr_bot.run_backtest --download --since 2024-01-01 --until 2024-06-01
  python -m btc_mr_bot.run_backtest --csv your_btc_5m.csv

Never touches live trading.
"""
from __future__ import annotations

import argparse
import logging

import pandas as pd

from .config import BotConfig, Mode
from .data import loader
from .backtest.validation import split_report, walk_forward
from .backtest.metrics import print_metrics

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")


def load_5m(args, cfg: BotConfig) -> pd.DataFrame:
    if args.synthetic:
        df1 = loader.generate_synthetic_1m(n_bars=args.days * 24 * 60, seed=args.seed)
        return loader.resample_1m_to_5m(df1)
    if args.csv:
        return loader.load_csv(args.csv)
    if args.download:
        since = int(pd.Timestamp(args.since, tz="UTC").timestamp() * 1000)
        until = int(pd.Timestamp(args.until, tz="UTC").timestamp() * 1000)
        return loader.load_ohlcv(cfg, cfg.strat.timeframe, since, until)
    raise SystemExit("Choose a data source: --synthetic | --csv PATH | --download")


def main() -> None:
    p = argparse.ArgumentParser(description="BTC/USDT mean-reversion — Stage 1")
    p.add_argument("--synthetic", action="store_true")
    p.add_argument("--days", type=int, default=180)
    p.add_argument("--seed", type=int, default=11)
    p.add_argument("--csv", type=str, default=None)
    p.add_argument("--download", action="store_true")
    p.add_argument("--since", type=str, default="2024-01-01")
    p.add_argument("--until", type=str, default="2024-06-01")
    p.add_argument("--no-walkforward", action="store_true")
    args = p.parse_args()

    cfg = BotConfig(mode=Mode.BACKTEST)
    df5 = load_5m(args, cfg)
    logging.info("loaded %d %s bars (%s -> %s)",
                 len(df5), cfg.strat.timeframe, df5.index[0], df5.index[-1])

    # ---- (1) fixed default params, judged on each split separately ----
    print("\n" + "=" * 64)
    print("TRAIN / VALIDATION / TEST  (fixed default params, no tuning)")
    print("=" * 64)
    rep = split_report(df5, cfg)
    for name in ("train", "validation", "test"):
        print_metrics(name, rep[name])

    # ---- (2) walk-forward: calibrate in-sample, judge out-of-sample ----
    if not args.no_walkforward:
        print("\n" + "=" * 64)
        print("WALK-FORWARD  (small grid; OOS-only verdict)")
        print("=" * 64)
        pooled, windows = walk_forward(df5, cfg)
        if not windows.empty:
            print(windows.to_string(index=False))
            windows.to_csv("walkforward_windows.csv", index=False)
        print_metrics("POOLED OUT-OF-SAMPLE", pooled)

    if args.synthetic:
        logging.warning(
            "SYNTHETIC DATA: validates the machinery only (split, walk-forward, "
            "no leakage). It says NOTHING about real profitability."
        )


if __name__ == "__main__":
    main()
