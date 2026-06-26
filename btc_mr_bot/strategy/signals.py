"""Mean-reversion strategy.

`attach_indicators` computes everything causally on the working-timeframe frame.
`generate_signals` is a pure function: indicator columns in -> entry/stop/target out.

Logic (long = fade oversold; short mirrored):
  1. Regime is a RANGE: ADX < ADX_MAX (optionally EMA(50) flat).
  2. Stretch: close < lower Bollinger band AND RSI < oversold.
  3. Breakout protection: skip if the stretch bar has a volume spike OR ADX is
     rising sharply (likely a real breakdown, not a range over-extension).
  4. Reversal trigger: price snaps back above the lower band, or prints a higher
     close after a down-run. Entry fills at the NEXT bar's open.
  5. Stop: just beyond the recent swing low.
  6. Target: the mean itself (VWAP / BB-mid / EMA(BB_LEN)), handled in the engine
     as a MOVING target -> expect high win rate but R:R < 1.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..config import BotConfig, TargetKind
from ..indicators import core as ind


def attach_indicators(df: pd.DataFrame, cfg: BotConfig) -> pd.DataFrame:
    """Add all indicator columns to a working-timeframe OHLCV frame (causal)."""
    s = cfg.strat
    out = df.copy()
    out["bb_mid"], out["bb_upper"], out["bb_lower"] = ind.bollinger(
        out["close"], s.bb_len, s.bb_std
    )
    out["rsi"] = ind.rsi(out["close"], s.rsi_len)
    out["adx"] = ind.adx(out["high"], out["low"], out["close"], s.adx_len)
    out["adx_prev"] = out["adx"].shift(s.adx_rise_lookback)
    out["vwap"] = ind.session_vwap(out)
    out["ema_bb"] = ind.ema(out["close"], s.bb_len)
    out["ema_flat"] = ind.ema(out["close"], s.ema_flat_len)
    out["ema_flat_slope"] = ind.slope_pct(out["ema_flat"], s.slope_lookback, out["close"])
    out["vol_ma"] = ind.volume_ma(out["volume"], s.vol_ma_len)
    out["swing_low"] = out["low"].rolling(s.swing_lookback, min_periods=s.swing_lookback).min()
    out["swing_high"] = out["high"].rolling(s.swing_lookback, min_periods=s.swing_lookback).max()
    return out


def _mean_target(df: pd.DataFrame, kind: TargetKind) -> pd.Series:
    """Per-bar mean level used as the (moving) exit target."""
    if kind is TargetKind.VWAP:
        return df["vwap"]
    if kind is TargetKind.BB_MID:
        return df["bb_mid"]
    if kind is TargetKind.EMA_BB:
        return df["ema_bb"]
    # NEAREST: pick the closest of the three to the current close
    candidates = df[["vwap", "bb_mid", "ema_bb"]]
    dist = candidates.sub(df["close"], axis=0).abs()
    chosen_col = dist.idxmin(axis=1)
    return pd.Series(
        [df.at[i, c] if isinstance(c, str) else np.nan for i, c in chosen_col.items()],
        index=df.index,
    )


def generate_signals(df_ind: pd.DataFrame, cfg: BotConfig) -> pd.DataFrame:
    s = cfg.strat
    c, o = df_ind["close"], df_ind["open"]

    # ---- Condition 1: range regime ----
    range_ok = df_ind["adx"] < s.adx_max
    if s.use_flat_filter:
        range_ok = range_ok & (df_ind["ema_flat_slope"].abs() <= s.flat_slope_max_pct)

    # ---- Condition 3: breakout protection (applies to the stretch bar) ----
    vol_spike = df_ind["volume"] > df_ind["vol_ma"] * s.breakout_vol_mult
    adx_rising = (df_ind["adx"] - df_ind["adx_prev"]) >= s.adx_rise_min
    breakout_block = vol_spike | adx_rising

    # ---- Condition 2: stretch from the mean ----
    stretch_long = (c < df_ind["bb_lower"]) & (df_ind["rsi"] < s.rsi_oversold)
    stretch_short = (c > df_ind["bb_upper"]) & (df_ind["rsi"] > s.rsi_overbought)
    valid_long = (stretch_long & ~breakout_block & range_ok).fillna(False)
    valid_short = (stretch_short & ~breakout_block & range_ok).fillna(False)

    # "armed": a valid stretch happened within the last entry_arm_bars (excl. current)
    armed_long = valid_long.shift(1).rolling(s.entry_arm_bars, min_periods=1).max().fillna(0) > 0
    armed_short = valid_short.shift(1).rolling(s.entry_arm_bars, min_periods=1).max().fillna(0) > 0

    # ---- Condition 4: reversal trigger ----
    reclaim_long = (c > df_ind["bb_lower"]) & (c.shift(1) <= df_ind["bb_lower"].shift(1))
    bounce_long = (c > c.shift(1)) & (c.shift(1) < c.shift(2))
    reclaim_short = (c < df_ind["bb_upper"]) & (c.shift(1) >= df_ind["bb_upper"].shift(1))
    drop_short = (c < c.shift(1)) & (c.shift(1) > c.shift(2))

    long_entry = armed_long & (reclaim_long | bounce_long)
    short_entry = armed_short & (reclaim_short | drop_short)
    if not s.allow_long:
        long_entry &= False
    if not s.allow_short:
        short_entry &= False

    # ---- Condition 5: stops (known at signal time) ----
    long_stop = df_ind["swing_low"] * (1.0 - s.stop_buffer_pct)
    short_stop = df_ind["swing_high"] * (1.0 + s.stop_buffer_pct)

    out = df_ind.copy()
    out["long_entry"] = long_entry.fillna(False)
    out["short_entry"] = short_entry.fillna(False)
    out["long_stop"] = long_stop
    out["short_stop"] = short_stop
    out["mean_target"] = _mean_target(df_ind, s.target_kind)
    return out


def build_signals(df_raw: pd.DataFrame, cfg: BotConfig) -> pd.DataFrame:
    """Convenience: raw OHLCV -> indicators -> signals."""
    return generate_signals(attach_indicators(df_raw, cfg), cfg)
