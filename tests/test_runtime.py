"""Runtime failures, timeouts, cancellation and recovery."""

import asyncio
import json

import httpx
import pytest

from conftest import reply, send
from nova_core.errors import NovaError, inference_timeout, model_missing, runtime_unavailable
from nova_core import __version__
from nova_core.ollama import OllamaClient, RuntimeProbe


def ollama_with(handler, **kw) -> OllamaClient:
    return OllamaClient("http://127.0.0.1:11434", transport=httpx.MockTransport(handler), **kw)


# -- OllamaClient error mapping -------------------------------------------------------------
async def test_connect_failure_retries_then_runtime_unavailable():
    attempts = []

    def handler(request):
        attempts.append(1)
        raise httpx.ConnectError("refused")

    client = ollama_with(handler, max_retries=1)
    with pytest.raises(NovaError) as exc:
        await client.chat("qwen3:4b", [{"role": "user", "content": "hi"}])
    assert exc.value.code == "runtime_unavailable" and exc.value.status == 503
    assert len(attempts) == 2  # 1 try + 1 retry, then stop


async def test_connect_recovers_on_retry():
    attempts = []

    def handler(request):
        attempts.append(1)
        if len(attempts) == 1:
            raise httpx.ConnectError("refused")
        return httpx.Response(200, json={"message": {"role": "assistant", "content": "back"}})

    out = await ollama_with(handler, max_retries=1).chat("qwen3:4b", [])
    assert out.content == "back"


async def test_missing_model():
    def handler(request):
        return httpx.Response(404, json={"error": "model 'qwen3:4b' not found, try pulling it first"})

    with pytest.raises(NovaError) as exc:
        await ollama_with(handler).chat("qwen3:4b", [])
    assert exc.value.code == "model_missing"
    assert "ollama pull qwen3:4b" in exc.value.message


async def test_insufficient_memory():
    def handler(request):
        return httpx.Response(500, json={"error": "model requires more system memory (5.6 GiB) than is available"})

    with pytest.raises(NovaError) as exc:
        await ollama_with(handler).chat("qwen3:4b", [])
    assert exc.value.code == "insufficient_memory"


async def test_slow_inference_times_out_without_retry():
    attempts = []

    async def handler(request):
        attempts.append(1)
        await asyncio.sleep(1.0)
        return httpx.Response(200, json={"message": {"content": "too late"}})

    with pytest.raises(NovaError) as exc:
        await ollama_with(handler, inference_timeout_s=0.1).chat("qwen3:4b", [])
    assert exc.value.code == "inference_timeout" and exc.value.status == 504
    assert len(attempts) == 1


async def test_request_payload_is_local_and_bounded():
    seen = {}

    def handler(request):
        seen["url"] = str(request.url)
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json={"message": {"content": "ok", "tool_calls": [
            {"function": {"name": "get_current_time", "arguments": {}}}]}})

    out = await ollama_with(handler, num_ctx=4096).chat("qwen3:1.7b", [{"role": "user", "content": "x"}],
                                                       tools=[{"type": "function"}])
    assert seen["url"].startswith("http://127.0.0.1:11434/api/chat")
    assert seen["body"]["stream"] is False and seen["body"]["think"] is False
    assert seen["body"]["options"]["num_ctx"] == 4096
    assert seen["body"]["model"] == "qwen3:1.7b"
    assert out.tool_calls == [{"name": "get_current_time", "arguments": {}}]


async def test_client_ignores_proxy_env(monkeypatch):
    monkeypatch.setenv("HTTPS_PROXY", "http://proxy.example:3128")
    monkeypatch.setenv("HTTP_PROXY", "http://proxy.example:3128")
    client = OllamaClient("http://127.0.0.1:11434")
    assert client._client._trust_env is False
    await client.aclose()


async def test_probe_states():
    def handler(request):
        if request.url.path == "/api/version":
            return httpx.Response(200, json={"version": "0.13.0"})
        if request.url.path == "/api/tags":
            return httpx.Response(200, json={"models": [{"name": "qwen3:4b"}]})
        return httpx.Response(200, json={"models": [{"name": "qwen3:4b"}]})

    probe = await ollama_with(handler).probe()
    assert probe.reachable and probe.version == "0.13.0"
    assert probe.installed == {"qwen3:4b"} and probe.loaded == {"qwen3:4b"}

    def down(request):
        raise httpx.ConnectError("refused")

    assert (await ollama_with(down).probe()).reachable is False


# -- status endpoint ------------------------------------------------------------------------------
async def test_status_ready(client):
    body = (await client.get("/v1/status")).json()
    assert body["state"] == "ready" and body["ready"] is True
    assert body["api_version"] == "1" and body["core_version"] == __version__
    assert body["cloud_fallback"] is False
    assert body["models"]["qwen3:1.7b"]["installed"] is True


async def test_status_runtime_unavailable(client, backend):
    backend.probe_result = RuntimeProbe(reachable=False)
    body = (await client.get("/v1/status")).json()
    assert body["state"] == "runtime_unavailable" and body["ready"] is False


async def test_status_busy_answering_is_still_ready(client, backend, app):
    # While llama-server works on a long answer its /health can time out. That is not "down":
    # status stays ready so the app does not tell the user the brain is off mid-answer.
    backend.probe_result = RuntimeProbe(reachable=False, installed={"qwen3:4b", "qwen3:1.7b"})
    app.state.engine._inflight["busy-test"] = object()
    try:
        body = (await client.get("/v1/status")).json()
    finally:
        app.state.engine._inflight.pop("busy-test", None)
    assert body["state"] == "ready" and body["ready"] is True
    assert body["runtime"]["problem"] == "busy answering a chat"
    # With nothing in flight the same probe still means the runtime is really unavailable.
    body = (await client.get("/v1/status")).json()
    assert body["state"] == "runtime_unavailable" and body["ready"] is False


async def test_status_model_missing(client, backend):
    backend.probe_result = RuntimeProbe(True, "0.13.0", {"qwen3:1.7b"}, set())
    body = (await client.get("/v1/status")).json()
    assert body["state"] == "model_missing"
    assert body["models"]["qwen3:4b"]["installed"] is False


# -- chat error paths and recovery ----------------------------------------------------------------
@pytest.mark.parametrize(
    "error, status, code",
    [
        (runtime_unavailable(), 503, "runtime_unavailable"),
        (model_missing("qwen3:4b"), 503, "model_missing"),
        (inference_timeout(120), 504, "inference_timeout"),
    ],
)
async def test_chat_errors_are_structured_and_nothing_saved(client, backend, error, status, code):
    backend.queue(error)
    r = await send(client, message="hello?")
    assert r.status_code == status
    body = r.json()
    assert body["error"]["code"] == code
    assert "request_id" in body
    assert (await client.get("/v1/conversations/work/c1")).json()["messages"] == []


async def test_recovery_after_runtime_comes_back(client, backend):
    backend.queue(runtime_unavailable(), reply("I'm back."))
    assert (await send(client, message="first try")).status_code == 503
    r = await send(client, message="second try")
    assert r.status_code == 200
    msgs = (await client.get("/v1/conversations/work/c1")).json()["messages"]
    assert [m["content"] for m in msgs] == ["second try", "I'm back."]


async def test_no_cloud_fallback_on_failure(client, backend):
    backend.queue(runtime_unavailable())
    await send(client)
    assert len(backend.calls) == 1  # one local attempt, no other backend was tried


# -- cancellation and concurrency -----------------------------------------------------------------
async def test_cancel_in_flight_request(client, backend):
    backend.delay = 2.0
    task = asyncio.create_task(send(client, message="long one", request_id="req-123"))
    await asyncio.wait_for(backend.started.wait(), 2)
    r = await client.post("/v1/chat/cancel", json={"request_id": "req-123"})
    assert r.json() == {"request_id": "req-123", "cancelled": True}
    res = await asyncio.wait_for(task, 2)
    assert res.status_code == 409
    assert res.json()["error"]["code"] == "cancelled"
    assert (await client.get("/v1/conversations/work/c1")).json()["messages"] == []
    # conversation is usable again
    backend.delay = 0
    assert (await send(client, message="next")).status_code == 200


async def test_cancel_unknown_request(client):
    r = await client.post("/v1/chat/cancel", json={"request_id": "nope"})
    assert r.json()["cancelled"] is False


async def test_second_request_on_busy_conversation_rejected(client, backend):
    backend.delay = 0.3
    first = asyncio.create_task(send(client, message="one"))
    await asyncio.wait_for(backend.started.wait(), 2)
    second = await send(client, message="two")
    assert second.status_code == 409 and second.json()["error"]["code"] == "conversation_busy"
    # other conversations and the other mode are not blocked
    other = await send(client, mode="personal", message="parallel")
    assert other.status_code == 200
    assert (await first).status_code == 200


async def test_shutdown_requires_server(client):
    r = await client.post("/v1/shutdown")
    assert r.status_code == 409


async def test_shutdown_sets_exit_flag(client, app):
    class Srv:
        should_exit = False

    app.state.server = Srv()
    r = await client.post("/v1/shutdown")
    assert r.status_code == 202 and app.state.server.should_exit is True
