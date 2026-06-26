"""Configuration for the BTC/USDT mean-reversion bot.

Same dataclass pattern as before so strategy/risk reuse across backtest/paper/live.
Parameters are calibrated ONLY on the train split (see backtest/validation.py).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


class Mode(str, Enum):
    BACKTEST = "backtest"
    PAPER = "paper"
    LIVE = "live"


class TargetKind(str, Enum):
    """Which 'mean' the trade exits into."""
    VWAP = "vwap"
    BB_MID = "bb_mid"        # middle Bollinger band = SMA(BB_LEN)
    EMA_BB = "ema_bb"        # EMA(BB_LEN)
    NEAREST = "nearest"      # whichever of the three is closest to entry


@dataclass(frozen=True)
class StrategyConfig:
    """Mean-reversion (fade-the-stretch) parameters. Start values from the spec."""
    timeframe: str = "5m"            # working timeframe for entries

    # --- regime: must be a RANGE, not a trend (opposite of the old strategy) ---
    adx_len: int = 14
    adx_max: float = 25.0            # only fade when ADX below this
    use_flat_filter: bool = False    # optional: require EMA(50) slope ~ 0
    ema_flat_len: int = 50
    slope_lookback: int = 5
    flat_slope_max_pct: float = 0.0008  # |slope|/close threshold for "flat"

    # --- stretch from the mean ---
    bb_len: int = 20
    bb_std: float = 2.0
    rsi_len: int = 2
    rsi_oversold: float = 10.0
    rsi_overbought: float = 90.0

    # --- breakout protection (do NOT fade a real breakout) ---
    vol_ma_len: int = 20
    breakout_vol_mult: float = 2.5   # stretch-bar volume above VOL_MA*this => skip
    adx_rise_lookback: int = 5
    adx_rise_min: float = 5.0        # ADX rising by >= this over lookback => skip

    # --- entry trigger (reversal confirmation) ---
    entry_arm_bars: int = 3          # stretch must have occurred within this many bars

    # --- exit ---
    target_kind: TargetKind = TargetKind.VWAP
    swing_lookback: int = 5
    stop_buffer_pct: float = 0.001
    max_hold_bars: int = 12          # time-stop if the reversion never comes
    atr_len: int = 14

    # --- direction toggles ---
    allow_long: bool = True
    allow_short: bool = True


@dataclass(frozen=True)
class RiskConfig:
    risk_pct: float = 0.005
    max_leverage: float = 5.0
    daily_loss_limit: float = -0.02
    max_trades_per_day: int = 10
    max_consec_losses: int = 3
    cooldown_min: int = 30
    active_hours_utc: tuple[int, ...] = tuple(range(24))
    max_position_notional_usdt: float = 50_000.0


@dataclass(frozen=True)
class CostConfig:
    fee_per_side: float = 0.0005
    slippage_pct: float = 0.0002
    funding: float = 0.0


@dataclass(frozen=True)
class MarketConfig:
    symbol: str = "BTC/USDT:USDT"
    exchange: str = "binanceusdm"
    min_order_qty_btc: float = 0.001
    qty_step_btc: float = 0.001


@dataclass(frozen=True)
class SplitConfig:
    """Anti-overfitting controls."""
    train_frac: float = 0.60         # chronological 60/20/20 split
    val_frac: float = 0.20
    # test_frac is the remainder (0.20)
    wf_train_bars: int = 8000        # walk-forward in-sample window (bars)
    wf_test_bars: int = 2000         # walk-forward out-of-sample window (bars)
    wf_step_bars: int = 2000         # roll forward by this many bars
    min_trades_for_calib: int = 20   # ignore param sets with too few train trades


@dataclass(frozen=True)
class BotConfig:
    mode: Mode = Mode.BACKTEST
    initial_equity: float = 1_000.0
    strat: StrategyConfig = field(default_factory=StrategyConfig)
    risk: RiskConfig = field(default_factory=RiskConfig)
    cost: CostConfig = field(default_factory=CostConfig)
    market: MarketConfig = field(default_factory=MarketConfig)
    split: SplitConfig = field(default_factory=SplitConfig)


def default_config() -> BotConfig:
    return BotConfig()
