"""Live smoke tests against a real local Ollama. Skipped unless NOVA_LIVE_OLLAMA=1.

    set NOVA_LIVE_OLLAMA=1            (PowerShell: $env:NOVA_LIVE_OLLAMA = "1")
    python -m pytest -m live -v

Optional: NOVA_LIVE_MODELS=qwen3:4b,qwen3:1.7b (default: qwen3:4b)
"""

from __future__ import annotations

import os

import pytest

from conftest import make_client
from nova_core.app import create_app
from nova_core.config import Settings

pytestmark = [
    pytest.mark.live,
    pytest.mark.skipif(os.environ.get("NOVA_LIVE_OLLAMA") != "1", reason="set NOVA_LIVE_OLLAMA=1 to run live tests"),
]

MODELS = [m.strip() for m in os.environ.get("NOVA_LIVE_MODELS", "qwen3:4b").split(",") if m.strip()]


@pytest.fixture
async def live_client(tmp_path):
    settings = Settings(data_dir=tmp_path / "live", inference_timeout_s=float(os.environ.get("NOVA_LIVE_TIMEOUT", "180")))
    app = create_app(settings)
    async with make_client(app) as c:
        yield c
    await app.state.engine.backend.aclose()
    app.state.store.close()


async def test_live_status_ready(live_client):
    body = (await live_client.get("/v1/status")).json()
    assert body["runtime"]["reachable"], "Ollama is not running"
    for m in MODELS:
        assert body["models"][m]["installed"], f"run: ollama pull {m}"


@pytest.mark.parametrize("model", MODELS)
async def test_live_chat_english_and_dutch(live_client, model):
    r = await live_client.post("/v1/chat", json={"mode": "work", "conversation_id": "live-en", "model": model,
                                                 "message": "Reply with one short sentence: what is 2 + 3?"})
    assert r.status_code == 200, r.text
    assert r.json()["message"]["content"].strip()
    r = await live_client.post("/v1/chat", json={"mode": "personal", "conversation_id": "live-nl", "model": model,
                                                 "message": "Hoi Nova, wat is de hoofdstad van Nederland? Antwoord kort."})
    assert r.status_code == 200, r.text
    assert r.json()["language"] == "nl"


@pytest.mark.parametrize("model", MODELS)
async def test_live_tool_round_trip(live_client, model):
    r = await live_client.post("/v1/chat", json={"mode": "work", "conversation_id": "live-tool", "model": model,
                                                 "message": "Use the get_current_time tool to tell me the time."})
    assert r.status_code == 200, r.text
    body = r.json()
    if body["status"] != "tool_calls_required":
        pytest.skip(f"{model} answered without calling a tool this time")
    results = [{"tool_call_id": c["id"], "ok": True, "output": {"time": "14:05"}} for c in body["tool_calls"]]
    r = await live_client.post("/v1/chat", json={"mode": "work", "conversation_id": "live-tool", "model": model,
                                                 "tool_results": results})
    assert r.status_code == 200, r.text
    assert r.json()["status"] in ("completed", "tool_calls_required")
