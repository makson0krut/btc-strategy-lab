"""Anti-overfitting validation: train/val/test split + walk-forward.

Two honest tests live here:

1. split_report(): compute signals ONCE with fixed (default) params, then judge
   the SAME params on three chronological slices. If default params only work on
   train and fall apart on test, that is already a red flag.

2. walk_forward(): a deliberately SMALL grid (9 combos). On each rolling in-sample
   window we pick the best combo, then we 'deploy' it on the next, unseen window —
   but ONLY if the in-sample edge was actually positive (just like real life). All
   out-of-sample trades are pooled and judged together. This is the result that
   matters: performance on data the parameters never saw.

Indicators are causal, so we compute signals on the full series and slice after
wards — no look-ahead is introduced by slicing.
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd

from ..config import BotConfig
from ..strategy.signals import build_signals
from .engine import run_backtest
from .metrics import compute_metrics


def time_split(df: pd.DataFrame, train_frac: float, val_frac: float):
    n = len(df)
    a = int(n * train_frac)
    b = int(n * (train_frac + val_frac))
    return df.iloc[:a], df.iloc[a:b], df.iloc[b:]


def _evaluate(sig_slice: pd.DataFrame, cfg: BotConfig) -> dict:
    trades, equity = run_backtest(sig_slice, cfg)
    return compute_metrics(trades, equity, cfg), trades


def split_report(df_raw: pd.DataFrame, cfg: BotConfig) -> dict[str, dict]:
    """Fixed default params judged separately on train / validation / test."""
    sig = build_signals(df_raw, cfg)
    parts = dict(zip(("train", "validation", "test"),
                     time_split(sig, cfg.split.train_frac, cfg.split.val_frac)))
    out: dict[str, dict] = {}
    for name, part in parts.items():
        if len(part) < 100:
            out[name] = {"num_trades": 0, "note": "slice too small"}
            continue
        m, _ = _evaluate(part, cfg)
        out[name] = m
    return out


def make_grid(cfg: BotConfig) -> list[tuple[str, BotConfig]]:
    """A SMALL grid on purpose (9 combos). Two structurally meaningful knobs."""
    variants = []
    for rsi_os in (5.0, 10.0, 15.0):
        for adx_max in (20.0, 25.0, 30.0):
            s = replace(cfg.strat, rsi_oversold=rsi_os,
                        rsi_overbought=100.0 - rsi_os, adx_max=adx_max)
            variants.append((f"rsi_os={rsi_os:g},adx_max={adx_max:g}", replace(cfg, strat=s)))
    return variants


def walk_forward(df_raw: pd.DataFrame, cfg: BotConfig):
    """Rolling calibrate-then-test. Returns (pooled_oos_metrics, per_window_df)."""
    sp = cfg.split
    grid = make_grid(cfg)
    # precompute each variant's signals once over the whole series
    cache = [(label, vcfg, build_signals(df_raw, vcfg)) for label, vcfg in grid]
    n = len(df_raw)

    oos_trades: list[pd.DataFrame] = []
    windows: list[dict] = []
    start = 0
    while start + sp.wf_train_bars + sp.wf_test_bars <= n:
        tr_lo, tr_hi = start, start + sp.wf_train_bars
        te_lo, te_hi = tr_hi, tr_hi + sp.wf_test_bars

        # ---- calibrate on the in-sample window ----
        best = None  # (train_expectancy, label, vcfg, signals)
        for label, vcfg, sig in cache:
            m, _ = _evaluate(sig.iloc[tr_lo:tr_hi], vcfg)
            if m.get("num_trades", 0) >= sp.min_trades_for_calib:
                exp = m["expectancy_usdt_per_trade"]
                if best is None or exp > best[0]:
                    best = (exp, label, vcfg, sig)

        rec = {"test_start": str(df_raw.index[te_lo])}
        if best is None or best[0] <= 0:
            # no in-sample edge -> do NOT deploy out of sample (honest)
            rec.update({"chosen": "none (no in-sample edge)",
                        "train_expectancy": None if best is None else round(best[0], 4),
                        "oos_trades": 0, "oos_expectancy": None, "deployed": False})
            windows.append(rec)
            start += sp.wf_step_bars
            continue

        _, label, vcfg, sig = best
        m, trades = _evaluate(sig.iloc[te_lo:te_hi], vcfg)
        if trades is not None and not trades.empty:
            oos_trades.append(trades)
        rec.update({"chosen": label, "train_expectancy": round(best[0], 4),
                    "oos_trades": m.get("num_trades", 0),
                    "oos_expectancy": m.get("expectancy_usdt_per_trade"),
                    "oos_pf": m.get("profit_factor"), "deployed": True})
        windows.append(rec)
        start += sp.wf_step_bars

    if oos_trades:
        pooled = pd.concat(oos_trades, ignore_index=True)
        eq_vals = cfg.initial_equity + pooled["pnl_usdt"].cumsum().to_numpy()
        pooled_equity = pd.Series(np.concatenate([[cfg.initial_equity], eq_vals]))
        pooled_metrics = compute_metrics(pooled, pooled_equity, cfg)
        pooled_metrics["windows_deployed"] = int(sum(w["deployed"] for w in windows))
    else:
        pooled_metrics = {"num_trades": 0, "note": "no out-of-sample trades deployed"}

    return pooled_metrics, pd.DataFrame(windows)
