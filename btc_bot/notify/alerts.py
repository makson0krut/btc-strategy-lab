"""Alerting. Stage 1 keeps this as safe no-op stubs that log to console/file.

Telegram/email are wired by reading credentials from the environment (never code).
Every trade and every error should call notify(); the bodies are filled in Stage 2/3.
"""
from __future__ import annotations

import logging
import os

logger = logging.getLogger("btc_bot.notify")


class Notifier:
    def __init__(self) -> None:
        self.telegram_token = os.environ.get("BTC_BOT_TG_TOKEN")
        self.telegram_chat = os.environ.get("BTC_BOT_TG_CHAT")

    def notify(self, message: str, level: str = "info") -> None:
        """Send an alert. For now: log it. Stage 2 plugs in Telegram/email here."""
        getattr(logger, level if level in {"info", "warning", "error"} else "info")(message)
        # if self.telegram_token: requests.post(... )   # Stage 2

    def trade(self, message: str) -> None:
        self.notify(f"[TRADE] {message}", "info")

    def error(self, message: str) -> None:
        self.notify(f"[ERROR] {message}", "error")
