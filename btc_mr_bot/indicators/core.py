"""Indicator implementations.

Self-contained (no pandas-ta dependency) and, importantly, *causal*: every value
at bar t uses only data from bars <= t. ATR/ADX use Wilder's smoothing to match
what most exchanges and charting tools show.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def ema(series: pd.Series, length: int) -> pd.Series:
    """Exponential moving average (adjust=False = recursive, like TradingView)."""
    return series.ewm(span=length, adjust=False, min_periods=length).mean()


def true_range(high: pd.Series, low: pd.Series, close: pd.Series) -> pd.Series:
    """Wilder true range. Uses previous close, so it's shifted by one bar."""
    prev_close = close.shift(1)
    tr = pd.concat(
        [high - low, (high - prev_close).abs(), (low - prev_close).abs()],
        axis=1,
    ).max(axis=1)
    return tr


def _wilder_smooth(series: pd.Series, length: int) -> pd.Series:
    """Wilder's RMA / smoothed moving average (alpha = 1/length)."""
    return series.ewm(alpha=1.0 / length, adjust=False, min_periods=length).mean()


def atr(high: pd.Series, low: pd.Series, close: pd.Series, length: int = 14) -> pd.Series:
    """Average true range (Wilder)."""
    return _wilder_smooth(true_range(high, low, close), length)


def adx(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    length: int = 14,
) -> pd.Series:
    """Average Directional Index (Wilder). Returns the ADX line only."""
    up_move = high.diff()
    down_move = -low.diff()

    plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)
    plus_dm = pd.Series(plus_dm, index=high.index)
    minus_dm = pd.Series(minus_dm, index=high.index)

    tr = true_range(high, low, close)
    atr_ = _wilder_smooth(tr, length)

    # guard against divide-by-zero on flat bars
    plus_di = 100.0 * _wilder_smooth(plus_dm, length) / atr_.replace(0.0, np.nan)
    minus_di = 100.0 * _wilder_smooth(minus_dm, length) / atr_.replace(0.0, np.nan)

    dx = 100.0 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0.0, np.nan)
    return _wilder_smooth(dx, length)


def session_vwap(df: pd.DataFrame) -> pd.Series:
    """Volume-weighted average price, reset at each UTC midnight.

    Expects a UTC DatetimeIndex and columns: high, low, close, volume.
    """
    typical = (df["high"] + df["low"] + df["close"]) / 3.0
    pv = typical * df["volume"]
    day = df.index.normalize()  # 00:00 UTC of each bar's date
    grouped = pd.Series(day, index=df.index)
    cum_pv = pv.groupby(grouped).cumsum()
    cum_vol = df["volume"].groupby(grouped).cumsum().replace(0.0, np.nan)
    return cum_pv / cum_vol


def volume_ma(volume: pd.Series, length: int) -> pd.Series:
    """Simple moving average of volume."""
    return volume.rolling(length, min_periods=length).mean()


# --------------------------------------------------------------------------- #
# Mean-reversion indicators
# --------------------------------------------------------------------------- #
def bollinger(close: pd.Series, length: int = 20, n_std: float = 2.0):
    """Return (mid, upper, lower). Mid is SMA(length); bands at +/- n_std."""
    mid = close.rolling(length, min_periods=length).mean()
    sd = close.rolling(length, min_periods=length).std(ddof=0)
    upper = mid + n_std * sd
    lower = mid - n_std * sd
    return mid, upper, lower


def rsi(close: pd.Series, length: int = 14) -> pd.Series:
    """Wilder RSI. With length=2 this is the Connors-style fast RSI."""
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1.0 / length, adjust=False, min_periods=length).mean()
    avg_loss = loss.ewm(alpha=1.0 / length, adjust=False, min_periods=length).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    out = 100.0 - 100.0 / (1.0 + rs)
    # if there were no losses at all, RSI is 100
    out = out.where(avg_loss != 0.0, 100.0)
    return out


def slope_pct(series: pd.Series, lookback: int, ref: pd.Series) -> pd.Series:
    """(series - series[lookback ago]) / ref, used to measure 'flatness'."""
    return (series - series.shift(lookback)) / ref
