"""Central configuration for the BTC/USDT bot.

Every tunable lives here so the *same* objects can be reused by the backtest,
paper and live layers. Nothing in strategy/ or risk/ should hold magic numbers.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


class Mode(str, Enum):
    """Execution mode. LIVE is never the default and must be requested explicitly."""
    BACKTEST = "backtest"
    PAPER = "paper"
    LIVE = "live"


@dataclass(frozen=True)
class StrategyConfig:
    """Pure strategy parameters (start values from the spec)."""
    # --- EMAs / trend ---
    ema_fast: int = 9
    ema_slow: int = 21
    slope_lookback: int = 5          # EMA_SLOW must be above its value N bars ago

    # --- regime filters ---
    adx_len: int = 14
    adx_min: float = 20.0
    use_ema_sep_filter: bool = False  # optional flat-filter to A/B test
    min_ema_sep_pct: float = 0.0005   # |emaF-emaS|/close

    # --- pullback (1m) ---
    vol_ma_len: int = 20
    calm_atr_mult: float = 1.0        # bar range < ATR * this => "calm"
    atr_len: int = 14

    # --- entry trigger (1m) ---
    close_pos_min: float = 0.6        # (close-low)/(high-low) for a long

    # --- exits ---
    swing_lookback: int = 5           # stop = swing low (long) / swing high (short)
    stop_buffer_pct: float = 0.001    # widen the stop a touch past the swing
    r_mult: float = 1.5               # target = entry + R_MULT * risk
    max_hold_bars: int = 15           # time-stop (mandatory for scalping)

    # --- optional exit management (off by default; flag to compare) ---
    use_partial_tp: bool = False      # take 50% at 1.0R, BE the rest, trail on EMA_FAST

    # --- direction toggles ---
    allow_long: bool = True
    allow_short: bool = True


@dataclass(frozen=True)
class RiskConfig:
    """Position sizing, leverage and daily kill switches."""
    risk_pct: float = 0.005           # 0.5% of equity risked per trade
    max_leverage: float = 5.0         # reject trade if implied leverage exceeds this
    daily_loss_limit: float = -0.02   # stop for the UTC day at -2%
    max_trades_per_day: int = 10
    max_consec_losses: int = 3
    cooldown_min: int = 30            # pause after a consecutive-loss streak
    active_hours_utc: tuple[int, ...] = tuple(range(24))  # all hours by default
    # hard ceilings (belt-and-suspenders, independent of risk_pct math)
    max_position_notional_usdt: float = 50_000.0


@dataclass(frozen=True)
class CostConfig:
    """Trading frictions. Without these a backtest is fiction."""
    fee_per_side: float = 0.0005      # taker, applied on entry AND exit
    slippage_pct: float = 0.0002      # adverse price move per fill
    funding: float = 0.0              # per-8h; keep 0 for short holds, wired in anyway


@dataclass(frozen=True)
class MarketConfig:
    """Exchange / instrument specifics used for sizing checks."""
    symbol: str = "BTC/USDT:USDT"     # ccxt perpetual unified symbol
    exchange: str = "binanceusdm"
    min_order_qty_btc: float = 0.001  # exchange min order; sub-min trades are skipped
    qty_step_btc: float = 0.001       # quantity rounding step


@dataclass(frozen=True)
class BotConfig:
    """Top-level container passed everywhere."""
    mode: Mode = Mode.BACKTEST
    initial_equity: float = 1_000.0
    strat: StrategyConfig = field(default_factory=StrategyConfig)
    risk: RiskConfig = field(default_factory=RiskConfig)
    cost: CostConfig = field(default_factory=CostConfig)
    market: MarketConfig = field(default_factory=MarketConfig)


def default_config() -> BotConfig:
    return BotConfig()
