"""Backtest engine.

Bar-by-bar simulation. The golden rules:
  * A signal computed on bar t-1 (which closes at the open of bar t) is filled at
    the OPEN of bar t. No same-bar entries -> no look-ahead.
  * Every fill pays slippage (adverse) + taker fee.
  * If a single bar's range covers BOTH stop and target, assume the stop fills
    first. This is the pessimistic, defensible assumption for OHLC data.
  * Risk gates (kill switches, sizing, leverage) run exactly as they would live.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np
import pandas as pd

from ..config import BotConfig
from ..risk.manager import RiskManager


@dataclass
class Trade:
    direction: str          # "long" / "short"
    entry_time: pd.Timestamp
    entry_price: float
    qty_btc: float
    notional_usdt: float
    leverage: float
    stop: float
    target: float
    exit_time: pd.Timestamp
    exit_price: float
    exit_reason: str        # "target" / "stop" / "time_stop"
    bars_held: int
    fees_usdt: float
    pnl_usdt: float
    pnl_r: float            # PnL in units of initial risk (R)
    equity_after: float


def _apply_slip(price: float, slippage: float, *, is_buy: bool) -> float:
    """Adverse slippage: buys fill higher, sells fill lower."""
    return price * (1.0 + slippage) if is_buy else price * (1.0 - slippage)


def run_backtest(df_signals: pd.DataFrame, cfg: BotConfig) -> tuple[pd.DataFrame, pd.Series]:
    """Run the simulation.

    Returns (trades_df, equity_curve). equity_curve is realized equity stamped at
    each trade-close time plus the starting point.
    """
    rm = RiskManager(cfg=cfg)
    equity = cfg.initial_equity
    fee = cfg.cost.fee_per_side
    slip = cfg.cost.slippage_pct

    trades: list[Trade] = []
    eq_times = [df_signals.index[0]]
    eq_values = [equity]

    in_pos = False
    direction = ""
    entry_price = stop = target = 0.0
    qty = notional = lev = 0.0
    entry_time = None
    bars_held = 0
    entry_fee = 0.0
    risk_per_unit = 0.0  # |entry-stop|, for R accounting

    # iterate by position so we can look at the *previous* row for the signal
    opens = df_signals["open"].to_numpy()
    highs = df_signals["high"].to_numpy()
    lows = df_signals["low"].to_numpy()
    closes = df_signals["close"].to_numpy()
    long_sig = df_signals["long_entry"].to_numpy()
    short_sig = df_signals["short_entry"].to_numpy()
    long_stop_arr = df_signals["long_stop"].to_numpy()
    short_stop_arr = df_signals["short_stop"].to_numpy()
    index = df_signals.index

    for i in range(1, len(df_signals)):
        ts = index[i]

        # ---------------- manage an open position on THIS bar ----------------
        if in_pos:
            bars_held += 1
            hi, lo = highs[i], lows[i]
            exit_price = None
            exit_reason = ""

            if direction == "long":
                hit_stop = lo <= stop
                hit_tgt = hi >= target
                if hit_stop:  # pessimistic: stop first
                    exit_price = _apply_slip(stop, slip, is_buy=False)
                    exit_reason = "stop"
                elif hit_tgt:
                    exit_price = _apply_slip(target, slip, is_buy=False)
                    exit_reason = "target"
            else:  # short
                hit_stop = hi >= stop
                hit_tgt = lo <= target
                if hit_stop:
                    exit_price = _apply_slip(stop, slip, is_buy=True)
                    exit_reason = "stop"
                elif hit_tgt:
                    exit_price = _apply_slip(target, slip, is_buy=True)
                    exit_reason = "target"

            # time-stop: close at this bar's close if neither level hit in time
            if exit_price is None and bars_held >= cfg.strat.max_hold_bars:
                is_buy_to_close = direction == "short"
                exit_price = _apply_slip(closes[i], slip, is_buy=is_buy_to_close)
                exit_reason = "time_stop"

            if exit_price is not None:
                exit_fee = exit_price * qty * fee
                if direction == "long":
                    gross = (exit_price - entry_price) * qty
                else:
                    gross = (entry_price - exit_price) * qty
                fees_total = entry_fee + exit_fee
                pnl = gross - fees_total
                equity += pnl
                pnl_r = pnl / (risk_per_unit * qty) if risk_per_unit * qty else 0.0

                rm.register_close(ts, pnl)
                trades.append(Trade(
                    direction=direction, entry_time=entry_time, entry_price=entry_price,
                    qty_btc=qty, notional_usdt=notional, leverage=lev, stop=stop,
                    target=target, exit_time=ts, exit_price=exit_price,
                    exit_reason=exit_reason, bars_held=bars_held, fees_usdt=fees_total,
                    pnl_usdt=pnl, pnl_r=pnl_r, equity_after=equity,
                ))
                eq_times.append(ts)
                eq_values.append(equity)
                in_pos = False

        # ---------------- look for a new entry (act on bar i-1's signal) -----
        if not in_pos:
            want_long = bool(long_sig[i - 1]) and cfg.strat.allow_long
            want_short = bool(short_sig[i - 1]) and cfg.strat.allow_short
            if want_long or want_short:
                ok, _reason = rm.can_trade(ts, equity)
                if ok:
                    direction = "long" if want_long else "short"
                    raw_open = opens[i]
                    is_buy = direction == "long"
                    entry_price = _apply_slip(raw_open, slip, is_buy=is_buy)
                    raw_stop = long_stop_arr[i - 1] if want_long else short_stop_arr[i - 1]
                    if np.isnan(raw_stop):
                        continue
                    stop = raw_stop
                    decision = rm.size(equity, entry_price, stop)
                    if decision.ok:
                        qty = decision.qty_btc
                        notional = decision.notional_usdt
                        lev = decision.leverage
                        risk_per_unit = abs(entry_price - stop)
                        if direction == "long":
                            target = entry_price + cfg.strat.r_mult * risk_per_unit
                        else:
                            target = entry_price - cfg.strat.r_mult * risk_per_unit
                        entry_fee = entry_price * qty * fee
                        entry_time = ts
                        bars_held = 0
                        rm.register_open(ts)
                        in_pos = True

    trades_df = pd.DataFrame([asdict(t) for t in trades])
    equity_curve = pd.Series(eq_values, index=pd.DatetimeIndex(eq_times), name="equity")
    return trades_df, equity_curve
