"""Risk management and kill switches.

Stateful but exchange-agnostic: the backtest feeds it simulated fills, live would
feed it real ones, and the rules are identical. Sizing converts a fixed fractional
risk into a notional, then *rejects* anything that needs too much leverage.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime

from ..config import BotConfig


@dataclass
class SizeDecision:
    """Result of a sizing request. `ok=False` means: do not take this trade."""
    ok: bool
    reason: str = ""
    qty_btc: float = 0.0
    notional_usdt: float = 0.0
    leverage: float = 0.0


@dataclass
class RiskManager:
    cfg: BotConfig
    # --- per-day state, reset on UTC date change ---
    _day: object | None = None
    day_start_equity: float = 0.0
    day_realized_pnl: float = 0.0
    trades_today: int = 0
    consec_losses: int = 0
    cooldown_until: datetime | None = None
    halted_today: bool = False
    _init_equity_set: bool = field(default=False, repr=False)

    # ------------------------------------------------------------------ #
    def _roll_day(self, ts: datetime, equity: float) -> None:
        day = ts.date()
        if self._day != day:
            self._day = day
            self.day_start_equity = equity
            self.day_realized_pnl = 0.0
            self.trades_today = 0
            self.consec_losses = 0
            self.cooldown_until = None
            self.halted_today = False

    # ------------------------------------------------------------------ #
    def can_trade(self, ts: datetime, equity: float) -> tuple[bool, str]:
        """Gate checked before every potential entry."""
        self._roll_day(ts, equity)
        r = self.cfg.risk
        if ts.hour not in r.active_hours_utc:
            return False, "outside_active_hours"
        if self.halted_today:
            return False, "daily_loss_limit_hit"
        if self.trades_today >= r.max_trades_per_day:
            return False, "max_trades_per_day"
        if self.cooldown_until is not None and ts < self.cooldown_until:
            return False, "cooldown"
        # daily loss limit (fraction of the equity the day started with)
        if self.day_start_equity > 0:
            day_ret = self.day_realized_pnl / self.day_start_equity
            if day_ret <= r.daily_loss_limit:
                self.halted_today = True
                return False, "daily_loss_limit_hit"
        return True, "ok"

    # ------------------------------------------------------------------ #
    def size(self, equity: float, entry: float, stop: float) -> SizeDecision:
        """Fixed-fractional sizing with leverage and min-order guards.

        risk_amount = equity * risk_pct
        stop_dist_pct = |entry - stop| / entry
        notional = risk_amount / stop_dist_pct      (so a stop-out loses ~risk_pct)
        leverage = notional / equity
        """
        r = self.cfg.risk
        m = self.cfg.market
        stop_dist_pct = abs(entry - stop) / entry
        if stop_dist_pct <= 0:
            return SizeDecision(False, "zero_stop_distance")

        risk_amount = equity * r.risk_pct
        notional = risk_amount / stop_dist_pct
        notional = min(notional, r.max_position_notional_usdt)  # hard ceiling
        leverage = notional / equity if equity > 0 else math.inf
        if leverage > r.max_leverage:
            return SizeDecision(False, "leverage_exceeded", leverage=leverage)

        qty = notional / entry
        # round DOWN to the exchange step, then enforce the minimum
        qty = math.floor(qty / m.qty_step_btc) * m.qty_step_btc
        if qty < m.min_order_qty_btc:
            return SizeDecision(False, "below_min_order_qty")

        notional = qty * entry
        return SizeDecision(True, "ok", qty_btc=qty, notional_usdt=notional, leverage=leverage)

    # ------------------------------------------------------------------ #
    def register_open(self, ts: datetime) -> None:
        self.trades_today += 1

    def register_close(self, ts: datetime, pnl_usdt: float) -> None:
        """Update streaks and trip the cooldown after a losing run."""
        self.day_realized_pnl += pnl_usdt
        if pnl_usdt < 0:
            self.consec_losses += 1
            if self.consec_losses >= self.cfg.risk.max_consec_losses:
                from datetime import timedelta
                self.cooldown_until = ts + timedelta(minutes=self.cfg.risk.cooldown_min)
                self.consec_losses = 0
        else:
            self.consec_losses = 0
