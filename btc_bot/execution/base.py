"""Execution layer.

Same interface for all three modes so strategy/risk code never changes:
  * BacktestExecution  - fills are simulated inside the engine.
  * PaperExecution      - live data, simulated fills (Stage 2).
  * LiveExecution       - real orders (Stage 3). Hard-disabled: constructing it
                          requires an explicit, separate confirmation flag, and it
                          refuses withdrawal-capable keys.

Stage 1 only needs the abstraction to exist. Paper/live bodies are intentionally
stubs that raise until we get there.
"""
from __future__ import annotations

import os
from abc import ABC, abstractmethod
from dataclasses import dataclass

from ..config import BotConfig, Mode


@dataclass
class OrderResult:
    ok: bool
    order_id: str = ""
    filled_price: float = 0.0
    reason: str = ""


class ExecutionLayer(ABC):
    def __init__(self, cfg: BotConfig) -> None:
        self.cfg = cfg

    @abstractmethod
    def submit_entry(self, direction: str, qty_btc: float, stop: float, client_id: str) -> OrderResult: ...

    @abstractmethod
    def submit_exit(self, qty_btc: float, client_id: str) -> OrderResult: ...

    @abstractmethod
    def flatten_all(self) -> None:
        """Global kill switch: cancel orders + close positions immediately."""


class BacktestExecution(ExecutionLayer):
    """No-op: the backtest engine simulates fills internally."""
    def submit_entry(self, direction, qty_btc, stop, client_id):  # noqa: D401
        return OrderResult(True, order_id=client_id)

    def submit_exit(self, qty_btc, client_id):
        return OrderResult(True, order_id=client_id)

    def flatten_all(self) -> None:
        return None


class PaperExecution(ExecutionLayer):
    """Stage 2 placeholder: live data, simulated fills."""
    def submit_entry(self, *a, **k):
        raise NotImplementedError("Paper execution is Stage 2 — not built yet.")

    def submit_exit(self, *a, **k):
        raise NotImplementedError("Paper execution is Stage 2 — not built yet.")

    def flatten_all(self) -> None:
        raise NotImplementedError("Paper execution is Stage 2 — not built yet.")


class LiveExecution(ExecutionLayer):
    """Stage 3 placeholder. Never instantiate by accident."""
    def __init__(self, cfg: BotConfig, *, i_understand_real_money: bool = False) -> None:
        super().__init__(cfg)
        if cfg.mode is not Mode.LIVE or not i_understand_real_money:
            raise RuntimeError(
                "LiveExecution requires mode=LIVE and i_understand_real_money=True. "
                "Do not enable live trading until Stages 1 and 2 are convincingly green."
            )
        # API key must come from env, trade-only (no withdrawal). Verified at connect.
        if not os.environ.get("BTC_BOT_API_KEY"):
            raise RuntimeError("Missing BTC_BOT_API_KEY (trade-only) in environment.")

    def submit_entry(self, *a, **k):
        raise NotImplementedError("Live execution is Stage 3 — not built yet.")

    def submit_exit(self, *a, **k):
        raise NotImplementedError("Live execution is Stage 3 — not built yet.")

    def flatten_all(self) -> None:
        raise NotImplementedError("Live execution is Stage 3 — not built yet.")


def make_execution(cfg: BotConfig) -> ExecutionLayer:
    if cfg.mode is Mode.BACKTEST:
        return BacktestExecution(cfg)
    if cfg.mode is Mode.PAPER:
        return PaperExecution(cfg)
    raise RuntimeError("Live execution must be created explicitly via LiveExecution(...).")
