"""Chat engine: context building, the tool loop, cancellation and late-response protection."""

from __future__ import annotations

import asyncio
import json
import logging
import time
from dataclasses import dataclass
from typing import Any, Protocol

from nova_core.config import SUPPORTED_MODELS, Settings
from nova_core.errors import NovaError
from nova_core.ollama import ModelReply, RuntimeProbe
from nova_core.persona import TOOL_LIMIT_FALLBACK, detect_language, strip_thinking, system_prompt
from nova_core.storage import Message, PendingCall, Store
from nova_core.tools import ToolRegistry, ToolValidationError, new_call_id

log = logging.getLogger("nova_core.engine")


class ModelBackend(Protocol):
    async def probe(self) -> RuntimeProbe: ...

    async def chat(
        self, model: str, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None
    ) -> ModelReply: ...

    async def aclose(self) -> None: ...


@dataclass
class ChatInput:
    mode: str
    conversation_id: str
    message: str | None
    tool_results: list[dict[str, Any]] | None
    model: str | None
    language: str


@dataclass
class _Inflight:
    mode: str
    conversation_id: str
    task: asyncio.Task
    cancel_reason: str | None = None


def _to_ollama(m: Message) -> dict[str, Any]:
    if m.role == "tool":
        return {"role": "tool", "content": m.content, "tool_name": m.tool_name or ""}
    out: dict[str, Any] = {"role": m.role, "content": m.content}
    if m.tool_calls:
        out["tool_calls"] = [{"function": {"name": c["name"], "arguments": c["arguments"]}} for c in m.tool_calls]
    return out


def _tool_message(call_id: str, name: str, payload: dict[str, Any]) -> Message:
    return Message(role="tool", content=json.dumps(payload, ensure_ascii=False), tool_call_id=call_id, tool_name=name)


class ChatEngine:
    def __init__(self, settings: Settings, store: Store, backend: ModelBackend, tools: ToolRegistry) -> None:
        self.settings = settings
        self.store = store
        self.backend = backend
        self.tools = tools
        self._inflight: dict[str, _Inflight] = {}
        self._busy: set[tuple[str, str]] = set()

    # -- public API ------------------------------------------------------------
    async def chat(self, inp: ChatInput, request_id: str) -> dict[str, Any]:
        key = (inp.mode, inp.conversation_id)
        if request_id in self._inflight:
            raise NovaError("duplicate_request_id", 409, "A request with this request_id is already running.")
        if key in self._busy:
            raise NovaError(
                "conversation_busy",
                409,
                "This conversation already has a request in progress. Wait for it or cancel it.",
                retryable=True,
            )
        task = asyncio.create_task(self._chat(inp, request_id))
        info = _Inflight(inp.mode, inp.conversation_id, task)
        self._inflight[request_id] = info
        self._busy.add(key)
        try:
            return await task
        except asyncio.CancelledError:
            if info.cancel_reason == "cancelled":
                raise NovaError("cancelled", 409, "The request was cancelled. Nothing was saved.") from None
            if info.cancel_reason == "reset":
                raise NovaError(
                    "conversation_reset",
                    409,
                    "The conversation was reset while this request was running. The response was discarded.",
                ) from None
            task.cancel()  # our caller went away (client disconnected or shutdown)
            raise
        finally:
            self._inflight.pop(request_id, None)
            self._busy.discard(key)

    def cancel(self, request_id: str) -> bool:
        info = self._inflight.get(request_id)
        if info is None or info.task.done():
            return False
        info.cancel_reason = "cancelled"
        info.task.cancel()
        return True

    def cancel_conversation(self, mode: str, conversation_id: str | None = None) -> int:
        n = 0
        for info in list(self._inflight.values()):
            if info.mode == mode and (conversation_id is None or info.conversation_id == conversation_id):
                if not info.task.done():
                    info.cancel_reason = "reset"
                    info.task.cancel()
                    n += 1
        return n

    def inflight_count(self) -> int:
        return len(self._inflight)

    # -- internals -------------------------------------------------------------
    async def _chat(self, inp: ChatInput, request_id: str) -> dict[str, Any]:
        s = self.settings
        started = time.monotonic()
        model = inp.model or s.default_model
        if model not in SUPPORTED_MODELS:
            raise NovaError("unsupported_model", 422, f"Model must be one of {', '.join(SUPPORTED_MODELS)}.")
        mode, cid = inp.mode, inp.conversation_id
        epoch = self.store.ensure_conversation(mode, cid)
        history = self.store.history(mode, cid, epoch)
        pending = self.store.pending_calls(mode, cid, epoch)
        working: list[Message] = []
        verified: list[dict[str, Any]] = []

        last_lang = next((m.language for m in reversed(history) if m.role == "user" and m.language), "en")
        if inp.message is not None:
            for p in pending:  # the user moved on: record honestly that these never ran
                working.append(
                    _tool_message(p.call_id, p.name, {"ok": False, "error": "not executed: superseded by a new message"})
                )
            language = detect_language(inp.message, last_lang) if inp.language == "auto" else inp.language
            working.append(Message(role="user", content=inp.message, language=language))
            tool_round = 0
        else:
            if not pending:
                raise NovaError("no_pending_tool_calls", 409, "There are no tool calls waiting for results.")
            working.extend(self._match_tool_results(pending, inp.tool_results or [], verified))
            language = last_lang if inp.language == "auto" else inp.language
            tool_round = pending[0].round

        memories = [m["content"] for m in self.store.list_memories(mode, limit=s.max_memories)]
        model_ms = 0.0
        rejected: list[dict[str, Any]] = []

        while True:
            tools_allowed = tool_round < s.max_tool_rounds
            prompt = system_prompt(mode, language, memories, tools_allowed)
            messages = self._build_context(prompt, history, working)
            reply = await self.backend.chat(model, messages, self.tools.ollama_tools() if tools_allowed else None)
            model_ms += reply.duration_ms
            content = strip_thinking(reply.content)

            if reply.tool_calls and tools_allowed:
                calls, errors = self._validate_calls(reply.tool_calls)
                assistant = Message(role="assistant", content=content, tool_calls=calls)
                if errors:
                    # Feed the problems back to the model; never forward an invalid call.
                    working.append(assistant)
                    for c in calls:
                        err = errors.get(c["id"], "not executed: another call in the same step was invalid")
                        working.append(_tool_message(c["id"], c["name"], {"ok": False, "error": err}))
                        if c["id"] in errors:
                            rejected.append({"name": c["name"], "reason": err})
                    tool_round += 1
                    continue
                working.append(assistant)
                pend = [PendingCall(c["id"], c["name"], c["arguments"], tool_round + 1) for c in calls]
                self._commit(mode, cid, epoch, working, pend)
                return self._response(
                    request_id, inp, model, epoch, language, "tool_calls_required", None, calls,
                    tool_round + 1, verified, rejected, started, model_ms,
                )

            if not content:
                if reply.tool_calls:  # asked for tools after the limit
                    content = TOOL_LIMIT_FALLBACK[language]
                else:
                    raise NovaError("empty_response", 502, "The model returned an empty answer.", retryable=True)
            working.append(Message(role="assistant", content=content, language=language))
            self._commit(mode, cid, epoch, working, [])
            return self._response(
                request_id, inp, model, epoch, language, "completed", content, [],
                tool_round, verified, rejected, started, model_ms,
            )

    def _commit(self, mode: str, cid: str, epoch: int, msgs: list[Message], pending: list[PendingCall]) -> None:
        if not self.store.commit_turn(mode, cid, epoch, msgs, pending):
            raise NovaError(
                "conversation_reset",
                409,
                "The conversation was reset while this request was running. The response was discarded.",
            )

    def _validate_calls(self, raw: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, str]]:
        calls: list[dict[str, Any]] = []
        errors: dict[str, str] = {}
        for rc in raw:
            cid = new_call_id()
            name = str(rc.get("name", ""))
            args = rc.get("arguments", {})
            try:
                args = self.tools.validate_call(name, args)
            except ToolValidationError as exc:
                errors[cid] = f"invalid tool call: {exc}"
                if not isinstance(args, dict):
                    args = {}
            calls.append({"id": cid, "name": name, "arguments": args})
        return calls, errors

    def _match_tool_results(
        self, pending: list[PendingCall], results: list[dict[str, Any]], verified: list[dict[str, Any]]
    ) -> list[Message]:
        by_id = {p.call_id: p for p in pending}
        ids = [r["tool_call_id"] for r in results]
        dupes = sorted({i for i in ids if ids.count(i) > 1})
        missing = sorted(set(by_id) - set(ids))
        unexpected = sorted(set(ids) - set(by_id))
        if dupes or missing or unexpected:
            raise NovaError(
                "tool_result_mismatch",
                422,
                "tool_results must contain exactly one result for each pending tool call.",
                details={"missing": missing, "unexpected": unexpected, "duplicates": dupes},
            )
        out: list[Message] = []
        for r in results:
            p = by_id[r["tool_call_id"]]
            if r.get("name") and r["name"] != p.name:
                raise NovaError(
                    "tool_result_mismatch",
                    422,
                    f"Result for {p.call_id} names tool '{r['name']}' but the call was '{p.name}'.",
                )
            payload: dict[str, Any] = {"ok": bool(r["ok"])}
            if r["ok"]:
                payload["output"] = r.get("output")
            else:
                payload["error"] = r.get("error") or "failed"
            encoded = json.dumps(payload, ensure_ascii=False)
            if len(encoded) > self.settings.max_tool_result_chars:
                raise NovaError("tool_result_too_large", 413, "A tool result is too large.")
            out.append(Message(role="tool", content=encoded, tool_call_id=p.call_id, tool_name=p.name))
            verified.append({"tool_call_id": p.call_id, "name": p.name, "ok": bool(r["ok"])})
        return out

    def _build_context(self, prompt: str, history: list[Message], working: list[Message]) -> list[dict[str, Any]]:
        s = self.settings
        budget_msgs = max(s.max_context_messages - len(working), 0)
        budget_chars = s.max_context_chars - sum(len(m.content) for m in working)
        kept: list[Message] = []
        for m in reversed(history):
            if len(kept) >= budget_msgs or budget_chars - len(m.content) < 0:
                break
            kept.append(m)
            budget_chars -= len(m.content)
        kept.reverse()
        # Never start the window in the middle of a tool exchange.
        while kept and (kept[0].role == "tool" or kept[0].tool_calls):
            kept.pop(0)
        return [{"role": "system", "content": prompt}] + [_to_ollama(m) for m in kept + working]

    @staticmethod
    def _response(
        request_id: str,
        inp: ChatInput,
        model: str,
        epoch: int,
        language: str,
        status: str,
        content: str | None,
        calls: list[dict[str, Any]],
        tool_round: int,
        verified: list[dict[str, Any]],
        rejected: list[dict[str, Any]],
        started: float,
        model_ms: float,
    ) -> dict[str, Any]:
        return {
            "request_id": request_id,
            "status": status,
            "mode": inp.mode,
            "conversation_id": inp.conversation_id,
            "epoch": epoch,
            "model": model,
            "language": language,
            "message": {"role": "assistant", "content": content} if content is not None else None,
            "tool_calls": calls,
            "tool_round": tool_round,
            "tool_results": verified,
            "rejected_tool_calls": rejected,
            "timings": {
                "total_ms": round((time.monotonic() - started) * 1000, 1),
                "model_ms": round(model_ms, 1),
            },
        }
