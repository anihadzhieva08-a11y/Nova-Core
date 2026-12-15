from __future__ import annotations

import asyncio
from typing import Any

import httpx
import pytest

from nova_core.app import create_app
from nova_core.config import Settings
from nova_core.ollama import ModelReply, RuntimeProbe

BASE_URL = "http://127.0.0.1:8765"


def reply(content: str = "", tool_calls: list[dict[str, Any]] | None = None) -> ModelReply:
    return ModelReply(content=content, tool_calls=tool_calls or [], duration_ms=5.0)


def call(tool_name: str, /, **arguments: Any) -> dict[str, Any]:
    return {"name": tool_name, "arguments": arguments}


class FakeBackend:
    """Stands in for Ollama. Queue replies (ModelReply or Exception) with .queue()."""

    def __init__(self) -> None:
        self.replies: list[Any] = []
        self.calls: list[dict[str, Any]] = []
        self.delay = 0.0
        self.started = asyncio.Event()
        self.probe_result = RuntimeProbe(True, "0.13.0", {"qwen3:4b", "qwen3:1.7b"}, set())
        self.closed = False

    def queue(self, *items: Any) -> None:
        self.replies.extend(items)

    async def probe(self) -> RuntimeProbe:
        return self.probe_result

    async def chat(self, model, messages, tools=None):
        self.calls.append({"model": model, "messages": messages, "tools": tools})
        self.started.set()
        if self.delay:
            await asyncio.sleep(self.delay)
        item = self.replies.pop(0) if self.replies else reply("Hello from Nova.")
        if isinstance(item, Exception):
            raise item
        return item

    async def aclose(self) -> None:
        self.closed = True

    # helpers for assertions
    def last_text(self) -> str:
        return "\n".join(str(m.get("content", "")) for m in self.calls[-1]["messages"])

    def last_system(self) -> str:
        return self.calls[-1]["messages"][0]["content"]


@pytest.fixture
def settings(tmp_path) -> Settings:
    return Settings(data_dir=tmp_path / "data", allowed_origins=("tauri://localhost",))


@pytest.fixture
def backend() -> FakeBackend:
    return FakeBackend()


def make_client(app) -> httpx.AsyncClient:
    token = app.state.tokens.token
    return httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url=BASE_URL,
        headers={"Authorization": f"Bearer {token}"},
    )


@pytest.fixture
async def app(settings, backend):
    application = create_app(settings, backend=backend)
    yield application
    application.state.store.close()


@pytest.fixture
async def client(app):
    async with make_client(app) as c:
        yield c


async def send(client: httpx.AsyncClient, mode: str = "work", cid: str = "c1", message: str = "Hi", **extra):
    body = {"mode": mode, "conversation_id": cid, "message": message, **extra}
    return await client.post("/v1/chat", json=body)
