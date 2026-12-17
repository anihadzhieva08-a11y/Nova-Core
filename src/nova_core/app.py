"""HTTP API (version 1). See docs/API.md for the contract and examples."""

from __future__ import annotations

import asyncio
import logging
import re
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlparse

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel, ConfigDict, Field, model_validator

from nova_core import API_VERSION, __version__
from nova_core.auth import TokenStore
from nova_core.config import SUPPORTED_MODELS, Settings
from nova_core.engine import ChatEngine, ChatInput, ModelBackend
from nova_core.errors import NovaError
from nova_core.llamacpp import LlamaCppClient, LlamaServerProcess
from nova_core.ollama import OllamaClient, RuntimeProbe
from nova_core.setup_engine import installed_llama_server
from nova_core.storage import Store
from nova_core.tools import ToolRegistry

log = logging.getLogger("nova_core.api")

Mode = Literal["work", "personal"]
ID_PATTERN = r"^[A-Za-z0-9_.:-]{1,128}$"
_ID_RE = re.compile(ID_PATTERN)
PUBLIC_PATHS = {"/v1/health"}


class ToolResultIn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    tool_call_id: str = Field(pattern=ID_PATTERN)
    name: str | None = None
    ok: bool
    output: Any = None
    error: str | None = Field(default=None, max_length=2000)

    @model_validator(mode="after")
    def _check(self) -> "ToolResultIn":
        if not self.ok and not self.error:
            raise ValueError("a failed tool result needs an 'error'")
        return self


class ChatRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    mode: Mode
    conversation_id: str = Field(pattern=ID_PATTERN)
    message: str | None = Field(default=None, min_length=1)
    tool_results: list[ToolResultIn] | None = Field(default=None, min_length=1, max_length=16)
    model: Literal["qwen3:4b", "qwen3:1.7b", "qwen3:1.7b-q4"] | None = None
    language: Literal["auto", "en", "nl", "bg"] = "auto"
    request_id: str | None = Field(default=None, pattern=ID_PATTERN)

    @model_validator(mode="after")
    def _one_of(self) -> "ChatRequest":
        if (self.message is None) == (self.tool_results is None):
            raise ValueError("send exactly one of 'message' or 'tool_results'")
        return self


class CancelRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    request_id: str = Field(pattern=ID_PATTERN)


class MemoryIn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    mode: Mode
    content: str = Field(min_length=1, max_length=500)


def _err(exc: NovaError, request: Request) -> JSONResponse:
    rid = getattr(request.state, "request_id", None)
    return JSONResponse(exc.to_body(rid), status_code=exc.status)


def _check_mode(mode: str) -> None:
    if mode not in ("work", "personal"):
        raise NovaError("invalid_mode", 422, "mode must be 'work' or 'personal'.")


def _check_id(cid: str) -> None:
    if not _ID_RE.match(cid):
        raise NovaError("invalid_conversation_id", 422, "conversation_id must match " + ID_PATTERN)


def make_backend(settings: Settings, command: list[str] | None = None) -> ModelBackend:
    """The model runtime from the settings: Ollama (default) or llama.cpp's llama-server.

    For llama.cpp with a llama_server path (or a command, in tests), Core starts
    and stops llama-server itself on the port of llama_url.
    """
    if settings.runtime == "llamacpp":
        process = None
        server = settings.llama_server or installed_llama_server(settings.data_dir)  # set, or installed by setup
        if command or server:
            process = LlamaServerProcess(
                command or [server],
                settings.model_dir,
                port=urlparse(settings.llama_url).port or 80,
                num_ctx=settings.num_ctx,
                startup_timeout_s=settings.llama_startup_timeout_s,
            )
        return LlamaCppClient(
            settings.llama_url,
            process=process,
            default_model=settings.default_model,
            connect_timeout_s=settings.connect_timeout_s,
            inference_timeout_s=settings.inference_timeout_s,
            max_retries=settings.max_retries,
        )
    return OllamaClient(
        settings.ollama_url,
        connect_timeout_s=settings.connect_timeout_s,
        inference_timeout_s=settings.inference_timeout_s,
        max_retries=settings.max_retries,
        keep_alive=settings.keep_alive,
        num_ctx=settings.num_ctx,
    )


def create_app(
    settings: Settings | None = None,
    backend: ModelBackend | None = None,
    tools: ToolRegistry | None = None,
) -> FastAPI:
    settings = settings or Settings.from_env()
    tokens = TokenStore(settings.token_path)
    store = Store(settings.db_path)
    backend = backend or make_backend(settings)
    registry = tools or ToolRegistry()
    engine = ChatEngine(settings, store, backend, registry)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        log.info("nova-core %s started (api v%s, runtime %s)", __version__, API_VERSION, settings.runtime)
        if hasattr(backend, "start_in_background"):
            backend.start_in_background()  # llama.cpp: load the model while /v1/status already answers
        yield
        engine_tasks = list(engine._inflight.values())
        for info in engine_tasks:
            info.task.cancel()
        await backend.aclose()
        store.close()
        log.info("nova-core stopped")

    app = FastAPI(title="Nova-Core", version=__version__, lifespan=lifespan, docs_url=None, redoc_url=None,
                  openapi_url=None)
    app.state.settings = settings
    app.state.store = store
    app.state.engine = engine
    app.state.tokens = tokens
    app.state.server = None
    app.state.started_at = time.time()

    @app.exception_handler(NovaError)
    async def _nova_error(request: Request, exc: NovaError):
        return _err(exc, request)

    @app.exception_handler(RequestValidationError)
    async def _validation_error(request: Request, exc: RequestValidationError):
        details = []
        code = "invalid_request"
        for e in exc.errors():
            loc = [str(p) for p in e.get("loc", ())]
            if "mode" in loc:
                code = "invalid_mode"
            # never echo the input back: it may contain chat text
            details.append({"loc": loc, "msg": e.get("msg", ""), "type": e.get("type", "")})
        return _err(NovaError(code, 422, "The request is not valid.", details=details), request)

    @app.exception_handler(Exception)
    async def _unexpected_error(request: Request, exc: Exception):
        # Last safety net: a bug must still give the documented error shape, never a bare 500.
        # Only the exception type is logged, never its text (it could contain chat text).
        log.error("unexpected %s on %s", type(exc).__name__, request.url.path)
        return _err(
            NovaError("internal_error", 500, "Nova-Core hit an unexpected problem. Nothing was saved.", retryable=True),
            request,
        )

    @app.middleware("http")
    async def guard(request: Request, call_next):
        rid = request.headers.get("x-request-id")
        request.state.request_id = rid if rid and _ID_RE.match(rid) else uuid.uuid4().hex
        started = time.monotonic()
        host = request.headers.get("host", "")
        origin = request.headers.get("origin")
        if host not in settings.allowed_hosts:
            return _err(NovaError("forbidden_host", 403, "Requests must be addressed to 127.0.0.1:8765."), request)
        if origin is not None and origin not in settings.allowed_origins:
            return _err(NovaError("forbidden_origin", 403, "This origin is not allowed."), request)
        if request.method == "OPTIONS" and origin is not None:
            return Response(status_code=204, headers=_cors(origin))
        if request.url.path not in PUBLIC_PATHS and not tokens.check(request.headers.get("authorization")):
            return _err(NovaError("unauthorized", 401, "Missing or invalid bearer token."), request)
        response = await call_next(request)
        if origin is not None:
            response.headers.update(_cors(origin))
        response.headers["X-Request-Id"] = request.state.request_id
        response.headers["X-Nova-Api-Version"] = API_VERSION
        log.info(
            "%s %s -> %d (%.0f ms) rid=%s",
            request.method,
            request.scope.get("route").path if request.scope.get("route") else "?",
            response.status_code,
            (time.monotonic() - started) * 1000,
            request.state.request_id,
        )
        return response

    # -- health / status ----------------------------------------------------------
    @app.get("/v1/health")
    async def health():
        return {"status": "ok"}

    @app.get("/v1/status")
    async def status():
        probe = await backend.probe()
        models = {
            name: {"installed": name in probe.installed, "loaded": name in probe.loaded}
            for name in SUPPORTED_MODELS
        }
        # A runtime that is busy answering a chat of THIS Core can be too slow to answer the health
        # check (llama.cpp on a 2-core PC). It isn't gone: the app must not think the brain is off
        # (Nova's live test caught that). Only when the probe failed without a known problem.
        busy = not probe.reachable and not probe.problem and engine.inflight_count() > 0
        if busy:
            probe = RuntimeProbe(reachable=True, version=probe.version, installed=probe.installed,
                                 loaded=probe.loaded, problem="busy answering a chat")
            models = {
                name: {"installed": name in probe.installed, "loaded": name in probe.loaded}
                for name in SUPPORTED_MODELS
            }
        if not probe.reachable:
            state = "runtime_unavailable"
        elif not models[settings.default_model]["installed"]:
            state = "model_missing"
        else:
            state = "ready"
        return {
            "service": "nova-core",
            "core_version": __version__,
            "api_version": API_VERSION,
            "state": state,
            "ready": state == "ready",
            "runtime": {"name": settings.runtime, "reachable": probe.reachable, "version": probe.version,
                        "problem": probe.problem},
            "default_model": settings.default_model,
            "models": models,
            "modes": ["work", "personal"],
            "in_flight": engine.inflight_count(),
            "uptime_s": round(time.time() - app.state.started_at, 1),
            "limits": {
                "max_message_chars": settings.max_message_chars,
                "max_context_messages": settings.max_context_messages,
                "max_context_chars": settings.max_context_chars,
                "max_tool_rounds": settings.max_tool_rounds,
                "inference_timeout_s": settings.inference_timeout_s,
                "max_retries": settings.max_retries,
                "num_ctx": settings.num_ctx,
            },
            "cloud_fallback": False,
        }

    # -- chat --------------------------------------------------------------------
    @app.post("/v1/chat")
    async def chat(body: ChatRequest, request: Request):
        if body.message is not None and len(body.message) > settings.max_message_chars:
            raise NovaError(
                "message_too_long", 413, f"message is longer than {settings.max_message_chars} characters."
            )
        rid = body.request_id or request.state.request_id
        request.state.request_id = rid
        inp = ChatInput(
            mode=body.mode,
            conversation_id=body.conversation_id,
            message=body.message,
            tool_results=[r.model_dump() for r in body.tool_results] if body.tool_results else None,
            model=body.model,
            language=body.language,
        )
        result = await engine.chat(inp, rid)
        log.info(
            "chat rid=%s mode=%s status=%s model=%s model_ms=%s",
            rid, body.mode, result["status"], result["model"], result["timings"]["model_ms"],
        )
        return result

    @app.post("/v1/chat/cancel")
    async def cancel(body: CancelRequest):
        return {"request_id": body.request_id, "cancelled": engine.cancel(body.request_id)}

    # -- conversations ---------------------------------------------------------------
    @app.get("/v1/conversations/{mode}")
    async def list_conversations(mode: str):
        _check_mode(mode)
        return {"mode": mode, "conversations": store.list_conversations(mode)}

    @app.get("/v1/conversations/{mode}/{conversation_id}")
    async def get_conversation(mode: str, conversation_id: str):
        _check_mode(mode)
        _check_id(conversation_id)
        epoch = store.current_epoch(mode, conversation_id)
        msgs = [] if epoch is None else store.history(mode, conversation_id, epoch)
        pending = [] if epoch is None else store.pending_calls(mode, conversation_id, epoch)
        return {
            "mode": mode,
            "conversation_id": conversation_id,
            "epoch": epoch or 0,
            "messages": [m.to_public() for m in msgs],
            "pending_tool_calls": [{"id": p.call_id, "name": p.name, "arguments": p.arguments} for p in pending],
        }

    @app.post("/v1/conversations/{mode}/{conversation_id}/reset")
    async def reset_conversation(mode: str, conversation_id: str):
        _check_mode(mode)
        _check_id(conversation_id)
        cancelled = engine.cancel_conversation(mode, conversation_id)
        epoch = store.reset_conversation(mode, conversation_id)
        return {"mode": mode, "conversation_id": conversation_id, "epoch": epoch, "cancelled_requests": cancelled}

    @app.delete("/v1/conversations/{mode}/{conversation_id}")
    async def delete_conversation(mode: str, conversation_id: str):
        _check_mode(mode)
        _check_id(conversation_id)
        cancelled = engine.cancel_conversation(mode, conversation_id)
        epoch = store.reset_conversation(mode, conversation_id)
        return {"mode": mode, "conversation_id": conversation_id, "deleted": True, "epoch": epoch,
                "cancelled_requests": cancelled}

    @app.post("/v1/modes/{mode}/reset")
    async def reset_mode(mode: str):
        _check_mode(mode)
        cancelled = engine.cancel_conversation(mode)
        count = await asyncio.to_thread(store.reset_mode, mode)
        return {"mode": mode, "conversations_reset": count, "memories_deleted": True,
                "cancelled_requests": cancelled}

    # -- memory ------------------------------------------------------------------------
    @app.get("/v1/memory")
    async def list_memory(mode: str):
        _check_mode(mode)
        return {"mode": mode, "memories": store.list_memories(mode)}

    @app.post("/v1/memory", status_code=201)
    async def add_memory(body: MemoryIn):
        return store.add_memory(body.mode, body.content)

    @app.delete("/v1/memory/{memory_id}")
    async def delete_memory(memory_id: int, mode: str):
        _check_mode(mode)
        if not store.delete_memory(mode, memory_id):
            raise NovaError("not_found", 404, "No such memory in this mode.")
        return {"id": memory_id, "deleted": True}

    # -- tools & admin -------------------------------------------------------------------
    @app.get("/v1/tools")
    async def list_tools():
        return {"tools": registry.public()}

    @app.post("/v1/shutdown", status_code=202)
    async def shutdown():
        server = app.state.server
        if server is None:
            raise NovaError("not_supported", 409, "Shutdown is only available when started with 'nova-core serve'.")
        server.should_exit = True
        return {"stopping": True}

    return app


def _cors(origin: str) -> dict[str, str]:
    return {
        "Access-Control-Allow-Origin": origin,
        "Access-Control-Allow-Methods": "GET, POST, DELETE, OPTIONS",
        "Access-Control-Allow-Headers": "Authorization, Content-Type, X-Request-Id",
        "Access-Control-Max-Age": "600",
        "Vary": "Origin",
    }
