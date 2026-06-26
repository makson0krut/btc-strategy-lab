"""Strategy signals — a pure function.

Input: a 1m frame from data.build_dataset (has 1m indicators + causal 5m context).
Output: the same frame plus boolean entry columns and a per-bar stop price.

No I/O, no state, no look-ahead: every column is computed from data at or before
the bar. The backtest engine turns a True at bar t into a fill at the open of t+1.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..config import BotConfig


def generate_signals(df: pd.DataFrame, cfg: BotConfig) -> pd.DataFrame:
    s = cfg.strat
    o, h, low, c = df["open"], df["high"], df["low"], df["close"]
    rng_bar = (h - low).replace(0.0, np.nan)

    # ---- Condition 1: trend permitted (5m), evaluated on the last closed 5m bar
    long_trend = (
        (df["t5_ema_fast"] > df["t5_ema_slow"])
        & (df["t5_close"] > df["t5_vwap"])
        & (df["t5_ema_slow"] > df["t5_ema_slow_prev"])  # slope rising
    )
    short_trend = (
        (df["t5_ema_fast"] < df["t5_ema_slow"])
        & (df["t5_close"] < df["t5_vwap"])
        & (df["t5_ema_slow"] < df["t5_ema_slow_prev"])  # slope falling
    )

    # ---- Condition 2: not a chop (5m). ADX gate + optional EMA-separation gate
    adx_ok = df["t5_adx"] >= s.adx_min
    if s.use_ema_sep_filter:
        ema_sep = (df["t5_ema_fast"] - df["t5_ema_slow"]).abs() / df["t5_close"]
        regime_ok = adx_ok & (ema_sep >= s.min_ema_sep_pct)
    else:
        regime_ok = adx_ok

    # ---- "calm pullback" common part (1m): low volume + small range
    calm = (df["volume"] < df["vol_ma"]) & ((h - low) < df["atr"] * s.calm_atr_mult)

    # ---- Condition 3: pullback into the EMA zone (1m), trend intact
    long_pullback = (low <= df["ema_fast"]) & (c > df["ema_slow"]) & calm
    short_pullback = (h >= df["ema_fast"]) & (c < df["ema_slow"]) & calm

    # ---- Condition 4: entry trigger (1m) — reclaim of EMA, close in bar extreme
    long_close_pos = (c - low) / rng_bar
    short_close_pos = (h - c) / rng_bar
    long_trigger = (c > o) & (c > df["ema_fast"]) & (long_close_pos >= s.close_pos_min)
    short_trigger = (c < o) & (c < df["ema_fast"]) & (short_close_pos >= s.close_pos_min)

    long_entry = long_trend & regime_ok & long_pullback & long_trigger
    short_entry = short_trend & regime_ok & short_pullback & short_trigger
    if not s.allow_long:
        long_entry &= False
    if not s.allow_short:
        short_entry &= False

    # ---- Condition 5: protective stop, known at signal time (no future data)
    swing_low = low.rolling(s.swing_lookback, min_periods=s.swing_lookback).min()
    swing_high = h.rolling(s.swing_lookback, min_periods=s.swing_lookback).max()
    long_stop = swing_low * (1.0 - s.stop_buffer_pct)
    short_stop = swing_high * (1.0 + s.stop_buffer_pct)

    out = df.copy()
    out["long_entry"] = long_entry.fillna(False)
    out["short_entry"] = short_entry.fillna(False)
    out["long_stop"] = long_stop
    out["short_stop"] = short_stop
    # diagnostics so the trade log can explain *why* a bar fired
    out["diag_long_trend"] = long_trend.fillna(False)
    out["diag_regime_ok"] = regime_ok.fillna(False)
    out["diag_long_pullback"] = long_pullback.fillna(False)
    return out
