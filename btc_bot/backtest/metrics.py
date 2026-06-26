"""Backtest metrics.

The number that matters most for the "do we have an edge?" question is
**expectancy per trade after costs**. Everything else is context.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..config import BotConfig


def max_drawdown(equity: pd.Series) -> tuple[float, float]:
    """Return (max_drawdown_pct, max_drawdown_abs) from a realized equity curve."""
    running_max = equity.cummax()
    drawdown_abs = equity - running_max
    dd_abs = float(drawdown_abs.min()) if len(equity) else 0.0
    dd_pct = float((drawdown_abs / running_max).min()) if len(equity) else 0.0
    return dd_pct, dd_abs


def compute_metrics(trades: pd.DataFrame, equity: pd.Series, cfg: BotConfig) -> dict:
    if trades.empty:
        return {"num_trades": 0, "note": "no trades generated"}

    wins = trades[trades["pnl_usdt"] > 0]
    losses = trades[trades["pnl_usdt"] <= 0]
    n = len(trades)
    win_rate = len(wins) / n
    avg_win = float(wins["pnl_usdt"].mean()) if len(wins) else 0.0
    avg_loss = float(losses["pnl_usdt"].mean()) if len(losses) else 0.0
    expectancy_usdt = float(trades["pnl_usdt"].mean())
    expectancy_r = float(trades["pnl_r"].mean())
    gross_profit = float(wins["pnl_usdt"].sum())
    gross_loss = float(-losses["pnl_usdt"].sum())
    profit_factor = gross_profit / gross_loss if gross_loss > 0 else np.inf
    dd_pct, dd_abs = max_drawdown(equity)
    total_return = float(equity.iloc[-1] / cfg.initial_equity - 1.0)
    total_fees = float(trades["fees_usdt"].sum())

    return {
        "num_trades": n,
        "win_rate": round(win_rate, 4),
        "avg_win_usdt": round(avg_win, 4),
        "avg_loss_usdt": round(avg_loss, 4),
        "expectancy_usdt_per_trade": round(expectancy_usdt, 4),
        "expectancy_r_per_trade": round(expectancy_r, 4),
        "profit_factor": round(profit_factor, 3),
        "max_drawdown_pct": round(dd_pct, 4),
        "max_drawdown_abs": round(dd_abs, 2),
        "total_return_pct": round(total_return, 4),
        "final_equity": round(float(equity.iloc[-1]), 2),
        "total_fees_usdt": round(total_fees, 2),
        "exit_reason_counts": trades["exit_reason"].value_counts().to_dict(),
    }


def distribution_by_hour(trades: pd.DataFrame) -> pd.DataFrame:
    if trades.empty:
        return pd.DataFrame()
    t = trades.copy()
    t["hour"] = pd.to_datetime(t["entry_time"]).dt.hour
    return t.groupby("hour")["pnl_usdt"].agg(["count", "sum", "mean"]).round(4)


def distribution_by_dow(trades: pd.DataFrame) -> pd.DataFrame:
    if trades.empty:
        return pd.DataFrame()
    t = trades.copy()
    t["dow"] = pd.to_datetime(t["entry_time"]).dt.day_name()
    return t.groupby("dow")["pnl_usdt"].agg(["count", "sum", "mean"]).round(4)


def print_report(trades: pd.DataFrame, equity: pd.Series, cfg: BotConfig) -> dict:
    m = compute_metrics(trades, equity, cfg)
    print("=" * 60)
    print("BACKTEST METRICS")
    print("=" * 60)
    for k, v in m.items():
        print(f"{k:>28}: {v}")
    if not trades.empty:
        print("\nPnL by entry hour (UTC):")
        print(distribution_by_hour(trades).to_string())
        print("\nPnL by day of week:")
        print(distribution_by_dow(trades).to_string())
    return m
