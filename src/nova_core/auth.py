"""Per-user token provisioning and checking.

The token lives in the user's own data folder (on Windows,
%LOCALAPPDATA%\\NovaCore\\token, which only that Windows user can read).
The desktop app reads it from there. It is never logged or sent anywhere
except in the Authorization header to 127.0.0.1.
"""

from __future__ import annotations

import hmac
import os
import secrets
from pathlib import Path

MIN_TOKEN_LEN = 32


def _write_private(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        fh.write(text)
    os.replace(tmp, path)
    try:
        os.chmod(path, 0o600)
    except OSError:  # pragma: no cover - Windows ignores POSIX modes
        pass


def load_or_create_token(path: Path) -> str:
    if path.exists():
        token = path.read_text(encoding="utf-8").strip()
        if len(token) >= MIN_TOKEN_LEN:
            return token
    token = secrets.token_urlsafe(32)
    _write_private(path, token)
    return token


def rotate_token(path: Path) -> str:
    token = secrets.token_urlsafe(32)
    _write_private(path, token)
    return token


class TokenStore:
    """Holds the token, reloading it if the token file is rotated on disk."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._token = load_or_create_token(path)
        self._mtime = self._stat()

    def _stat(self) -> float | None:
        try:
            return self.path.stat().st_mtime_ns
        except OSError:
            return None

    @property
    def token(self) -> str:
        mtime = self._stat()
        if mtime != self._mtime:
            self._token = load_or_create_token(self.path)
            self._mtime = self._stat()
        return self._token

    def check(self, header_value: str | None) -> bool:
        if not header_value:
            return False
        scheme, _, presented = header_value.partition(" ")
        if scheme.lower() != "bearer" or not presented:
            return False
        return hmac.compare_digest(presented.strip().encode(), self.token.encode())
