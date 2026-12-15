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


@dataclass
class ModelReply:
    content: str
    tool_calls: list[dict[str, Any]]
    duration_ms: float
    eval_count: int | None = None
    prompt_eval_count: int | None = None


def _normalise_name(name: str) -> str:
    return name[:-7] if name.endswith(":latest") else name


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
            return RuntimeProbe(reachable=False)
        installed = {_normalise_name(m.get("name", "")) for m in tags.json().get("models", [])}
        loaded: set[str] = set()
        try:
            ps = await self._client.get("/api/ps", timeout=t)
            if ps.status_code == 200:
                loaded = {_normalise_name(m.get("name", "")) for m in ps.json().get("models", [])}
        except httpx.HTTPError:
            pass
        return RuntimeProbe(reachable=True, version=v.json().get("version"), installed=installed, loaded=loaded)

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
            data = resp.json()
        except json.JSONDecodeError:
            raise NovaError("runtime_error", 502, "Ollama returned an unreadable response.", retryable=True) from None
        msg = data.get("message") or {}
        calls = []
        for tc in msg.get("tool_calls") or []:
            fn = tc.get("function") or {}
            calls.append({"name": fn.get("name", ""), "arguments": fn.get("arguments", {})})
        return ModelReply(
            content=msg.get("content") or "",
            tool_calls=calls,
            duration_ms=duration_ms,
            eval_count=data.get("eval_count"),
            prompt_eval_count=data.get("prompt_eval_count"),
        )


def _map_http_error(resp: httpx.Response, model: str) -> NovaError:
    try:
        text = str(resp.json().get("error", ""))
    except (json.JSONDecodeError, AttributeError):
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
