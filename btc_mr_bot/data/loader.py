"""Data layer: load OHLCV, cache it, resample 1m->5m, and build the merged
multi-timeframe frame the strategy consumes.

The trickiest correctness point lives in `build_dataset`: a 1m bar must only see
5m context that has ALREADY CLOSED. We enforce that with a close-time merge_asof.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import BotConfig
from ..indicators import core as ind

CACHE_DIR = Path(os.environ.get("BTC_BOT_CACHE", "./.cache"))
OHLCV_COLS = ["open", "high", "low", "close", "volume"]


# --------------------------------------------------------------------------- #
# Loading real data (ccxt is imported lazily so the backtester runs without it)
# --------------------------------------------------------------------------- #
def fetch_ohlcv_ccxt(
    symbol: str,
    timeframe: str,
    since_ms: int,
    until_ms: int,
    exchange_id: str = "binanceusdm",
    limit: int = 1000,
) -> pd.DataFrame:
    """Paginated OHLCV download via ccxt. Run this locally (needs exchange access).

    NOTE: most exchanges cap a single page (Binance USDM = 1000 klines). We must
    keep paging until we reach `until_ms`; we must NOT stop just because one page
    came back shorter than `limit` — that is normal at the cap.
    """
    import ccxt  # lazy import
    import logging

    log = logging.getLogger("btc_bot.data")
    exchange = getattr(ccxt, exchange_id)({"enableRateLimit": True})
    tf_ms = exchange.parse_timeframe(timeframe) * 1000
    rows: list[list[float]] = []
    cursor = since_ms
    last_ts: int | None = None
    while cursor < until_ms:
        batch = exchange.fetch_ohlcv(symbol, timeframe, since=cursor, limit=limit)
        if not batch:
            break
        # guard against a stall (exchange keeps returning the same final candle)
        if last_ts is not None and batch[-1][0] <= last_ts:
            break
        rows.extend(batch)
        last_ts = batch[-1][0]
        cursor = last_ts + tf_ms
        log.info("downloaded %d bars (up to %s)", len(rows),
                 pd.to_datetime(last_ts, unit="ms", utc=True))
        if last_ts >= until_ms:
            break

    df = pd.DataFrame(rows, columns=["ts", *OHLCV_COLS]).drop_duplicates("ts")
    df["ts"] = pd.to_datetime(df["ts"], unit="ms", utc=True)
    df = df.set_index("ts").sort_index()
    # trim anything at/after the requested end
    df = df[df.index < pd.to_datetime(until_ms, unit="ms", utc=True)]
    return df


def load_ohlcv(
    cfg: BotConfig,
    timeframe: str,
    since_ms: int,
    until_ms: int,
    use_cache: bool = True,
) -> pd.DataFrame:
    """Load OHLCV with a parquet cache keyed by symbol/timeframe/range."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    key = f"{cfg.market.exchange}_{cfg.market.symbol}_{timeframe}_{since_ms}_{until_ms}"
    key = key.replace("/", "-").replace(":", "-")
    path = CACHE_DIR / f"{key}.parquet"
    if use_cache and path.exists():
        return pd.read_parquet(path)
    df = fetch_ohlcv_ccxt(cfg.market.symbol, timeframe, since_ms, until_ms, cfg.market.exchange)
    if use_cache:
        df.to_parquet(path)
    return df


def load_csv(path: str | Path) -> pd.DataFrame:
    """Load a 1m OHLCV CSV with columns ts(ms or iso),open,high,low,close,volume."""
    df = pd.read_csv(path)
    df.columns = [c.lower() for c in df.columns]
    ts = df.get("ts", df.get("timestamp", df.get("time")))
    if np.issubdtype(ts.dtype, np.number):
        df.index = pd.to_datetime(ts, unit="ms", utc=True)
    else:
        df.index = pd.to_datetime(ts, utc=True)
    return df[OHLCV_COLS].sort_index()


# --------------------------------------------------------------------------- #
# Synthetic data — ONLY to exercise the engine, never to judge edge
# --------------------------------------------------------------------------- #
def generate_synthetic_1m(
    n_bars: int = 60 * 24 * 60,  # ~60 days of 1m bars
    seed: int = 7,
    start: str = "2024-01-01",
    base_price: float = 40_000.0,
) -> pd.DataFrame:
    """Regime-switching geometric random walk with intrabar high/low and volume.

    Produces something with alternating trends and ranges so the strategy fires
    some trades. The numbers are MEANINGLESS for evaluating profitability.
    """
    rng = np.random.default_rng(seed)
    idx = pd.date_range(start, periods=n_bars, freq="1min", tz="UTC")

    # regime: 0 = chop, +1 = uptrend, -1 = downtrend, switching every ~6h on avg
    drift_map = {0: 0.0, 1: 0.00004, -1: -0.00004}
    regimes = np.empty(n_bars, dtype=int)
    r = rng.choice([-1, 0, 1])
    for i in range(n_bars):
        if rng.random() < 1.0 / (6 * 60):  # ~every 6h
            r = rng.choice([-1, 0, 1])
        regimes[i] = r

    vol_per_min = 0.0008
    rets = np.array([drift_map[rg] for rg in regimes]) + rng.normal(0, vol_per_min, n_bars)
    close = base_price * np.exp(np.cumsum(rets))

    open_ = np.empty(n_bars)
    open_[0] = base_price
    open_[1:] = close[:-1]
    # intrabar wick size proportional to recent volatility
    wick = np.abs(rng.normal(0, vol_per_min, n_bars)) * close
    high = np.maximum(open_, close) + wick
    low = np.minimum(open_, close) - wick
    # volume higher in trends, with noise
    base_vol = 10.0 + 6.0 * np.abs(regimes)
    volume = base_vol * np.exp(rng.normal(0, 0.4, n_bars))

    return pd.DataFrame(
        {"open": open_, "high": high, "low": low, "close": close, "volume": volume},
        index=idx,
    )


# --------------------------------------------------------------------------- #
# Resampling and multi-timeframe assembly
# --------------------------------------------------------------------------- #
def resample_1m_to_5m(df1: pd.DataFrame) -> pd.DataFrame:
    """Resample 1m OHLCV to 5m (left-labelled, left-closed: ts = bar open time)."""
    agg = {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}
    df5 = df1.resample("5min", label="left", closed="left").agg(agg).dropna()
    return df5


def _add_1m_indicators(df1: pd.DataFrame, cfg: BotConfig) -> pd.DataFrame:
    s = cfg.strat
    out = df1.copy()
    out["ema_fast"] = ind.ema(out["close"], s.ema_fast)
    out["ema_slow"] = ind.ema(out["close"], s.ema_slow)
    out["atr"] = ind.atr(out["high"], out["low"], out["close"], s.atr_len)
    out["vol_ma"] = ind.volume_ma(out["volume"], s.vol_ma_len)
    return out


def _add_5m_indicators(df5: pd.DataFrame, cfg: BotConfig) -> pd.DataFrame:
    s = cfg.strat
    out = df5.copy()
    out["t5_ema_fast"] = ind.ema(out["close"], s.ema_fast)
    out["t5_ema_slow"] = ind.ema(out["close"], s.ema_slow)
    out["t5_vwap"] = ind.session_vwap(out)
    out["t5_adx"] = ind.adx(out["high"], out["low"], out["close"], s.adx_len)
    out["t5_close"] = out["close"]
    out["t5_ema_slow_prev"] = out["t5_ema_slow"].shift(s.slope_lookback)
    # the 5m bar at open time s only becomes known at its CLOSE = s + 5min
    out["available_at"] = out.index + pd.Timedelta("5min")
    keep = [
        "t5_ema_fast", "t5_ema_slow", "t5_vwap", "t5_adx",
        "t5_close", "t5_ema_slow_prev", "available_at",
    ]
    return out[keep]


def build_dataset(df1: pd.DataFrame, cfg: BotConfig) -> pd.DataFrame:
    """Return a 1m frame enriched with 1m indicators and *causal* 5m context.

    Causality rule: a 1m bar [t, t+1m) closes at t+1m. At that instant it may use
    only 5m bars whose close (available_at) <= t+1m. merge_asof(direction=backward)
    on the 1m close time gives exactly the most recent already-closed 5m bar.
    """
    df1i = _add_1m_indicators(df1, cfg)
    df5 = resample_1m_to_5m(df1)
    df5i = _add_5m_indicators(df5, cfg)

    left = df1i.copy()
    left["close_time"] = left.index + pd.Timedelta("1min")
    left = left.sort_values("close_time")

    merged = pd.merge_asof(
        left,
        df5i.sort_values("available_at"),
        left_on="close_time",
        right_on="available_at",
        direction="backward",
    )
    merged.index = df1i.index  # restore 1m open-time index
    merged = merged.drop(columns=["close_time", "available_at"])
    return merged
