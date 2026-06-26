"""Backtest engine for the mean-reversion strategy.

Differences from a fixed-R engine:
  * The TARGET is the mean and it MOVES. While in a position, the exit level at
    bar i is the mean as of the last CLOSED bar (mean_target[i-1]) -> causal.
  * Therefore R:R is variable (usually < 1): a small target, a wider stop.
Everything else matches the disciplined rules: signal on bar i-1 fills at open[i],
slippage+fee on every fill, and if a bar hits both stop and target, stop wins.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np
import pandas as pd

from ..config import BotConfig
from ..risk.manager import RiskManager


@dataclass
class Trade:
    direction: str
    entry_time: pd.Timestamp
    entry_price: float
    qty_btc: float
    notional_usdt: float
    leverage: float
    stop: float
    exit_time: pd.Timestamp
    exit_price: float
    exit_reason: str            # "target" / "stop" / "time_stop"
    bars_held: int
    fees_usdt: float
    pnl_usdt: float
    pnl_r: float
    equity_after: float


def _slip(price: float, slip: float, *, is_buy: bool) -> float:
    return price * (1.0 + slip) if is_buy else price * (1.0 - slip)


def run_backtest(
    df: pd.DataFrame,
    cfg: BotConfig,
    initial_equity: float | None = None,
) -> tuple[pd.DataFrame, pd.Series]:
    """Simulate. Returns (trades_df, realized equity curve)."""
    rm = RiskManager(cfg=cfg)
    equity = cfg.initial_equity if initial_equity is None else initial_equity
    fee, slip = cfg.cost.fee_per_side, cfg.cost.slippage_pct

    o = df["open"].to_numpy()
    h = df["high"].to_numpy()
    low = df["low"].to_numpy()
    cl = df["close"].to_numpy()
    long_sig = df["long_entry"].to_numpy()
    short_sig = df["short_entry"].to_numpy()
    long_stop_a = df["long_stop"].to_numpy()
    short_stop_a = df["short_stop"].to_numpy()
    mean_a = df["mean_target"].to_numpy()
    idx = df.index

    trades: list[Trade] = []
    eq_t = [idx[0]]
    eq_v = [equity]

    in_pos = False
    direction = ""
    entry_price = stop = qty = notional = lev = risk_unit = 0.0
    entry_time = None
    bars_held = 0
    entry_fee = 0.0

    for i in range(1, len(df)):
        ts = idx[i]

        if in_pos:
            bars_held += 1
            level = mean_a[i - 1]            # causal moving target
            exit_price = None
            reason = ""

            if direction == "long":
                if low[i] <= stop:                       # stop first (pessimistic)
                    exit_price = _slip(stop, slip, is_buy=False); reason = "stop"
                elif not np.isnan(level) and h[i] >= level:
                    fill = max(o[i], level)              # gap-through -> fill at open
                    exit_price = _slip(fill, slip, is_buy=False); reason = "target"
            else:  # short
                if h[i] >= stop:
                    exit_price = _slip(stop, slip, is_buy=True); reason = "stop"
                elif not np.isnan(level) and low[i] <= level:
                    fill = min(o[i], level)
                    exit_price = _slip(fill, slip, is_buy=True); reason = "target"

            if exit_price is None and bars_held >= cfg.strat.max_hold_bars:
                exit_price = _slip(cl[i], slip, is_buy=(direction == "short"))
                reason = "time_stop"

            if exit_price is not None:
                exit_fee = exit_price * qty * fee
                gross = ((exit_price - entry_price) if direction == "long"
                         else (entry_price - exit_price)) * qty
                fees_total = entry_fee + exit_fee
                pnl = gross - fees_total
                equity += pnl
                pnl_r = pnl / (risk_unit * qty) if risk_unit * qty else 0.0
                rm.register_close(ts, pnl)
                trades.append(Trade(
                    direction, entry_time, entry_price, qty, notional, lev, stop,
                    ts, exit_price, reason, bars_held, fees_total, pnl, pnl_r, equity,
                ))
                eq_t.append(ts); eq_v.append(equity)
                in_pos = False

        if not in_pos:
            want_long = bool(long_sig[i - 1]) and cfg.strat.allow_long
            want_short = bool(short_sig[i - 1]) and cfg.strat.allow_short
            if want_long or want_short:
                ok, _ = rm.can_trade(ts, equity)
                if not ok:
                    continue
                direction = "long" if want_long else "short"
                raw_stop = long_stop_a[i - 1] if want_long else short_stop_a[i - 1]
                if np.isnan(raw_stop):
                    continue
                entry_price = _slip(o[i], slip, is_buy=(direction == "long"))
                stop = raw_stop
                dec = rm.size(equity, entry_price, stop)
                if not dec.ok:
                    continue
                qty, notional, lev = dec.qty_btc, dec.notional_usdt, dec.leverage
                risk_unit = abs(entry_price - stop)
                entry_fee = entry_price * qty * fee
                entry_time = ts
                bars_held = 0
                rm.register_open(ts)
                in_pos = True

    trades_df = pd.DataFrame([asdict(t) for t in trades])
    equity_curve = pd.Series(eq_v, index=pd.DatetimeIndex(eq_t), name="equity")
    return trades_df, equity_curve
