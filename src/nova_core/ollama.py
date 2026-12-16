"""Client for the local Ollama runtime.

Only talks to a loopback URL (enforced in config), ignores proxy
environment variables, and maps failures to distinct errors:
runtime_unavailable, model_missing, insufficient_memory, inference_timeout
and runtime_error. Only connection failures are retried; a timeout is never
retried, because that would double the wait on slow hardware.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from dataclasses import dataclass, field
from typing import Any

import httpx

from nova_core.errors import NovaError, inference_timeout, model_missing, runtime_unavailable

log = logging.getLogger("nova_core.ollama")


@dataclass
class RuntimeProbe:
    reachable: bool
    version: str | None = None
    installed: set[str] = field(default_factory=set)
    loaded: set[str] = field(default_factory=set)
    # Why the runtime is not usable, when it answered but not like Ollama
    # (for example JSON [] instead of an object). None when all is well.
    problem: str | None = None


@dataclass
class ModelReply:
    content: str
    tool_calls: list[dict[str, Any]]
    duration_ms: float
    eval_count: int | None = None
    prompt_eval_count: int | None = None


def _normalise_name(name: str) -> str:
    return name[:-7] if name.endswith(":latest") else name


class _BadShape(ValueError):
    """Ollama answered, but the JSON does not have the expected shape."""


def _json_object(resp: httpx.Response) -> dict[str, Any]:
    """The response body as a JSON object, or _BadShape (also for [] or plain text)."""
    try:
        data = resp.json()
    except (json.JSONDecodeError, UnicodeDecodeError):
        raise _BadShape("not JSON") from None
    if not isinstance(data, dict):
        raise _BadShape(f"expected a JSON object, got {type(data).__name__}")
    return data


def _model_names(data: dict[str, Any]) -> set[str]:
    """Names from an /api/tags or /api/ps body: {"models": [{"name": "..."}, ...]}."""
    models = data.get("models", [])
    if models is None:
        return set()
    if not isinstance(models, list):
        raise _BadShape("'models' is not a list")
    names: set[str] = set()
    for m in models:
        if not isinstance(m, dict):
            raise _BadShape("a model entry is not an object")
        name = m.get("name", m.get("model"))
        if not isinstance(name, str):
            raise _BadShape("a model entry has no name")
        names.add(_normalise_name(name))
    return names


def _parse_tool_calls(raw: Any) -> list[dict[str, Any]]:
    """Ollama tool_calls -> [{"name", "arguments"}]. Arguments may be an object or JSON text;
    anything else is passed on as-is so the engine rejects it as an invalid call."""
    if raw is None:
        return []
    if not isinstance(raw, list):
        raise _BadShape("'tool_calls' is not a list")
    calls = []
    for tc in raw:
        if not isinstance(tc, dict):
            raise _BadShape("a tool call is not an object")
        fn = tc.get("function")
        if not isinstance(fn, dict):
            raise _BadShape("a tool call has no 'function' object")
        name = fn.get("name", "")
        if not isinstance(name, str):
            raise _BadShape("a tool call name is not text")
        args = fn.get("arguments", {})
        if args is None:
            args = {}
        calls.append({"name": name, "arguments": args})
    return calls


def _parse_chat(data: dict[str, Any]) -> tuple[str, list[dict[str, Any]]]:
    """(content, tool_calls) from an /api/chat body, or _BadShape."""
    msg = data.get("message")
    if msg is None:
        return "", []
    if not isinstance(msg, dict):
        raise _BadShape("'message' is not an object")
    content = msg.get("content")
    if content is None:
        content = ""
    if not isinstance(content, str):
        raise _BadShape("'message.content' is not text")
    return content, _parse_tool_calls(msg.get("tool_calls"))


def _int_or_none(value: Any) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def unexpected_response(detail: str) -> NovaError:
    return NovaError(
        "runtime_error",
        502,
        "Ollama answered in an unexpected format. Check that 127.0.0.1:11434 is Ollama, and restart it.",
        retryable=True,
        details={"problem": detail},
    )


class OllamaClient:
    def __init__(
        self,
        base_url: str,
        *,
        connect_timeout_s: float = 3.0,
        inference_timeout_s: float = 120.0,
        max_retries: int = 1,
        keep_alive: str = "10m",
        num_ctx: int = 4096,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.connect_timeout_s = connect_timeout_s
        self.inference_timeout_s = inference_timeout_s
        self.max_retries = max_retries
        self.keep_alive = keep_alive
        self.num_ctx = num_ctx
        self._client = httpx.AsyncClient(
            base_url=base_url.rstrip("/"),
            transport=transport,
            trust_env=False,  # never route local model traffic through a proxy
            timeout=httpx.Timeout(inference_timeout_s, connect=connect_timeout_s),
        )

    async def aclose(self) -> None:
        await self._client.aclose()

    async def probe(self) -> RuntimeProbe:
        t = httpx.Timeout(self.connect_timeout_s)
        try:
            v = await self._client.get("/api/version", timeout=t)
            tags = await self._client.get("/api/tags", timeout=t)
        except httpx.HTTPError:
            return RuntimeProbe(reachable=False)
        if v.status_code != 200 or tags.status_code != 200:
            return RuntimeProbe(reachable=False, problem=f"HTTP {v.status_code}/{tags.status_code}")
        try:
            version = _json_object(v).get("version")
            if version is not None and not isinstance(version, str):
                raise _BadShape("'version' is not text")
            installed = _model_names(_json_object(tags))
        except _BadShape as exc:
            # Something answers on the Ollama port, but not like Ollama: not ready, no crash.
            log.warning("ollama probe: unexpected response (%s)", exc)
            return RuntimeProbe(reachable=False, problem=f"unexpected response: {exc}")
        loaded: set[str] = set()
        try:
            ps = await self._client.get("/api/ps", timeout=t)
            if ps.status_code == 200:
                loaded = _model_names(_json_object(ps))
        except (httpx.HTTPError, _BadShape):
            pass  # "loaded" is only informative
        return RuntimeProbe(reachable=True, version=version, installed=installed, loaded=loaded)

    async def chat(
        self,
        model: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
    ) -> ModelReply:
        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "stream": False,
            "think": False,
            "keep_alive": self.keep_alive,
            "options": {"num_ctx": self.num_ctx},
        }
        if tools:
            payload["tools"] = tools
        started = time.monotonic()
        attempt = 0
        while True:
            try:
                resp = await asyncio.wait_for(
                    self._client.post("/api/chat", json=payload), timeout=self.inference_timeout_s
                )
                break
            except (httpx.ConnectError, httpx.ConnectTimeout):
                if attempt >= self.max_retries:
                    raise runtime_unavailable() from None
                attempt += 1
                log.warning("ollama connect failed; retry %d/%d", attempt, self.max_retries)
                await asyncio.sleep(0.25 * attempt)
            except (asyncio.TimeoutError, httpx.TimeoutException):
                raise inference_timeout(self.inference_timeout_s) from None
            except httpx.HTTPError:
                raise NovaError(
                    "runtime_error", 502, "The connection to Ollama failed during inference.", retryable=True
                ) from None
        duration_ms = (time.monotonic() - started) * 1000
        if resp.status_code >= 400:
            raise _map_http_error(resp, model)
        try:
            data = _json_object(resp)
            content, calls = _parse_chat(data)
        except _BadShape as exc:
            log.warning("ollama chat: unexpected response (%s)", exc)
            raise unexpected_response(str(exc)) from None
        return ModelReply(
            content=content,
            tool_calls=calls,
            duration_ms=duration_ms,
            eval_count=_int_or_none(data.get("eval_count")),
            prompt_eval_count=_int_or_none(data.get("prompt_eval_count")),
        )


def _map_http_error(resp: httpx.Response, model: str) -> NovaError:
    try:
        body = resp.json()
        text = str(body.get("error", "")) if isinstance(body, dict) else resp.text
    except (json.JSONDecodeError, UnicodeDecodeError):
        text = resp.text
    text = text[:200]
    lowered = text.lower()
    if resp.status_code == 404 or ("not found" in lowered and "model" in lowered):
        return model_missing(model)
    if "memory" in lowered:
        return NovaError(
            "insufficient_memory",
            503,
            "Not enough free memory to load the model. Close other apps or use qwen3:1.7b.",
            retryable=True,
            details={"model": model},
        )
    return NovaError("runtime_error", 502, f"Ollama error: {text}", retryable=True)
