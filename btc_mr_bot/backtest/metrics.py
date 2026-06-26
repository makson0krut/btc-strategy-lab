"""Backtest metrics.

For mean reversion the key sanity check is BREAKEVEN WIN RATE: with a small target
and a wider stop (R:R < 1), you need a high win rate just to break even. We report
the required rate next to the actual one so the comparison is unavoidable.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..config import BotConfig


def max_drawdown(equity: pd.Series) -> tuple[float, float]:
    if len(equity) == 0:
        return 0.0, 0.0
    running_max = equity.cummax()
    dd = equity - running_max
    return float((dd / running_max).min()), float(dd.min())


def compute_metrics(trades: pd.DataFrame, equity: pd.Series, cfg: BotConfig) -> dict:
    if trades is None or trades.empty:
        return {"num_trades": 0, "note": "no trades"}

    wins = trades[trades["pnl_usdt"] > 0]
    losses = trades[trades["pnl_usdt"] <= 0]
    n = len(trades)
    win_rate = len(wins) / n
    avg_win = float(wins["pnl_usdt"].mean()) if len(wins) else 0.0
    avg_loss = float(losses["pnl_usdt"].mean()) if len(losses) else 0.0  # negative
    gross_profit = float(wins["pnl_usdt"].sum())
    gross_loss = float(-losses["pnl_usdt"].sum())
    pf = gross_profit / gross_loss if gross_loss > 0 else np.inf

    # breakeven win rate given the ACTUAL realised win/loss sizes
    denom = avg_win + abs(avg_loss)
    breakeven_wr = abs(avg_loss) / denom if denom > 0 else np.nan
    dd_pct, dd_abs = max_drawdown(equity)

    return {
        "num_trades": n,
        "win_rate": round(win_rate, 4),
        "breakeven_win_rate": round(breakeven_wr, 4),
        "win_rate_edge": round(win_rate - breakeven_wr, 4),  # >0 means an edge
        "avg_win_usdt": round(avg_win, 4),
        "avg_loss_usdt": round(avg_loss, 4),
        "avg_rr": round(avg_win / abs(avg_loss), 3) if avg_loss else np.nan,
        "expectancy_usdt_per_trade": round(float(trades["pnl_usdt"].mean()), 4),
        "expectancy_r_per_trade": round(float(trades["pnl_r"].mean()), 4),
        "profit_factor": round(pf, 3),
        "max_drawdown_pct": round(dd_pct, 4),
        "final_equity": round(float(equity.iloc[-1]), 2),
        "total_fees_usdt": round(float(trades["fees_usdt"].sum()), 2),
        "exit_reason_counts": trades["exit_reason"].value_counts().to_dict(),
    }


def print_metrics(name: str, m: dict) -> None:
    print(f"\n----- {name} -----")
    for k, v in m.items():
        print(f"{k:>28}: {v}")
