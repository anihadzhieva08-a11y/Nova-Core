"""Structured errors. Every API error is returned as {"error": {...}}."""

from __future__ import annotations

from typing import Any


class NovaError(Exception):
    """An error with a stable machine-readable code, mapped to an HTTP status."""

    def __init__(
        self,
        code: str,
        status: int,
        message: str,
        *,
        retryable: bool = False,
        details: Any | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.status = status
        self.message = message
        self.retryable = retryable
        self.details = details

    def to_body(self, request_id: str | None = None) -> dict[str, Any]:
        err: dict[str, Any] = {
            "code": self.code,
            "message": self.message,
            "retryable": self.retryable,
        }
        if self.details is not None:
            err["details"] = self.details
        body: dict[str, Any] = {"error": err}
        if request_id:
            body["request_id"] = request_id
        return body


def runtime_unavailable(message: str | None = None) -> NovaError:
    return NovaError(
        "runtime_unavailable",
        503,
        message or "The local Ollama runtime is not reachable. Start Ollama and try again.",
        retryable=True,
    )


def model_missing(model: str, message: str | None = None) -> NovaError:
    return NovaError(
        "model_missing",
        503,
        message or f"The model '{model}' is not installed in Ollama. Run: ollama pull {model}",
        retryable=False,
        details={"model": model},
    )


def inference_timeout(seconds: float) -> NovaError:
    return NovaError(
        "inference_timeout",
        504,
        f"The local model did not answer within {seconds:g} seconds.",
        retryable=True,
        details={"timeout_s": seconds},
    )
