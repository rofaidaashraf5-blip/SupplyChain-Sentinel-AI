"""Project-wide logging helper (single configured root handler)."""
from __future__ import annotations

import logging
import os
import sys

_CONFIGURED = False


def get_logger(name: str = "sentinel") -> logging.Logger:
    global _CONFIGURED
    if not _CONFIGURED:
        level = os.getenv("LOG_LEVEL", "INFO").upper()
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(logging.Formatter("%(asctime)s | %(levelname)-7s | %(name)s | %(message)s", "%H:%M:%S"))
        root = logging.getLogger()
        root.setLevel(level)
        root.handlers = [handler]
        _CONFIGURED = True
    return logging.getLogger(name)
