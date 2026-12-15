"""Logging that never writes tokens or chat content.

Core code logs only metadata (request id, mode, model, status, timings).
The filter below is a second line of defence that scrubs bearer tokens and
the active token value if they ever reach a log record.
"""

from __future__ import annotations

import logging
import logging.handlers
import re
from pathlib import Path
from typing import Callable

_BEARER = re.compile(r"(?i)bearer\s+[A-Za-z0-9._~+/=-]+")


class RedactFilter(logging.Filter):
    def __init__(self, secret_provider: Callable[[], str | None] | None = None) -> None:
        super().__init__()
        self._secret_provider = secret_provider

    def filter(self, record: logging.LogRecord) -> bool:
        msg = record.getMessage()
        msg = _BEARER.sub("Bearer [REDACTED]", msg)
        secret = self._secret_provider() if self._secret_provider else None
        if secret:
            msg = msg.replace(secret, "[REDACTED]")
        record.msg = msg
        record.args = None
        return True


def setup_logging(log_dir: Path | None, secret_provider: Callable[[], str | None] | None = None) -> None:
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(name)s %(message)s")
    redact = RedactFilter(secret_provider)
    handlers: list[logging.Handler] = [logging.StreamHandler()]
    if log_dir is not None:
        log_dir.mkdir(parents=True, exist_ok=True)
        handlers.append(
            logging.handlers.RotatingFileHandler(
                log_dir / "nova-core.log", maxBytes=1_000_000, backupCount=3, encoding="utf-8"
            )
        )
    for h in handlers:
        h.setFormatter(fmt)
        h.addFilter(redact)
        root.addHandler(h)
    # httpx logs full URLs at INFO; keep it quiet.
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)
