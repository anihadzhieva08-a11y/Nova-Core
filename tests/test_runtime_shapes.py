"""Ollama answers that are valid JSON but the wrong shape (ChatGPT's report on #1).

Before: JSON [] from /api/tags or /api/chat gave an unhandled HTTP 500.
Now: /v1/status says "not ready" with a reason, /v1/chat gives a structured
runtime_error, nothing is saved, and both recover when Ollama answers normally.
"""

import httpx
import pytest

from conftest import make_client
from nova_core.app import create_app
from nova_core.errors import NovaError
from nova_core.ollama import OllamaClient

GOOD_TAGS = {"models": [{"name": "qwen3:4b"}, {"name": "qwen3:1.7b"}]}


class SwitchableOllama:
    """A fake Ollama over a real httpx transport. Set .bad to make /api/* answer `bad`."""

    def __init__(self):
        self.bad = None
        self.chat_replies = []

    def handler(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if self.bad is not None and path in self.bad_paths:
            return httpx.Response(200, json=self.bad)
        if path == "/api/version":
            return httpx.Response(200, json={"version": "0.13.0"})
        if path == "/api/tags":
            return httpx.Response(200, json=GOOD_TAGS)
        if path == "/api/ps":
            return httpx.Response(200, json={"models": []})
        if path == "/api/chat":
            body = self.chat_replies.pop(0) if self.chat_replies else {"message": {"role": "assistant", "content": "Hello again."}}
            return httpx.Response(200, json=body)
        return httpx.Response(404, json={"error": "not found"})

    bad_paths = ("/api/version", "/api/tags", "/api/ps", "/api/chat")


def client_for(handler) -> OllamaClient:
    return OllamaClient("http://127.0.0.1:11434", transport=httpx.MockTransport(handler))


def respond(json_body, path_filter=None):
    def handler(request):
        if path_filter and request.url.path != path_filter:
            if request.url.path == "/api/version":
                return httpx.Response(200, json={"version": "0.13.0"})
            return httpx.Response(200, json=GOOD_TAGS)
        return httpx.Response(200, json=json_body)
    return handler


# -- probe ----------------------------------------------------------------------------------
@pytest.mark.parametrize(
    "path,body",
    [
        ("/api/tags", []),
        ("/api/tags", {"models": "qwen3:4b"}),
        ("/api/tags", {"models": ["qwen3:4b"]}),
        ("/api/tags", {"models": [{"size": 1}]}),
        ("/api/version", []),
        ("/api/version", {"version": 13}),
    ],
)
async def test_probe_bad_shape_is_not_ready_with_a_reason(path, body):
    probe = await client_for(respond(body, path)).probe()
    assert probe.reachable is False
    assert probe.problem and probe.problem.startswith("unexpected response")


async def test_probe_bad_ps_only_loses_loaded_info():
    def handler(request):
        if request.url.path == "/api/ps":
            return httpx.Response(200, json=[])
        if request.url.path == "/api/version":
            return httpx.Response(200, json={"version": "0.13.0"})
        return httpx.Response(200, json=GOOD_TAGS)

    probe = await client_for(handler).probe()
    assert probe.reachable and probe.installed == {"qwen3:4b", "qwen3:1.7b"} and probe.loaded == set()


async def test_probe_accepts_model_key_and_latest_suffix():
    probe = await client_for(respond({"models": [{"model": "qwen3:4b"}, {"name": "qwen3:1.7b:latest"}]}, "/api/tags")).probe()
    assert probe.reachable and probe.installed == {"qwen3:4b", "qwen3:1.7b"} and probe.problem is None


# -- chat -----------------------------------------------------------------------------------
@pytest.mark.parametrize(
    "body",
    [
        [],
        "just text",
        {"message": []},
        {"message": {"content": 5}},
        {"message": {"content": "", "tool_calls": {"function": {}}}},
        {"message": {"content": "", "tool_calls": ["open_application"]}},
        {"message": {"content": "", "tool_calls": [{"function": "open_application"}]}},
        {"message": {"content": "", "tool_calls": [{"function": {"name": 7}}]}},
    ],
)
async def test_chat_bad_shape_is_a_structured_runtime_error(body):
    with pytest.raises(NovaError) as exc:
        await client_for(respond(body)).chat("qwen3:4b", [{"role": "user", "content": "hi"}])
    assert exc.value.code == "runtime_error" and exc.value.status == 502 and exc.value.retryable
    assert "hi" not in str(exc.value.details)  # never echoes chat text


async def test_chat_tolerates_missing_parts_and_string_arguments():
    body = {"message": {"role": "assistant", "content": None, "tool_calls": [
        {"function": {"name": "open_application", "arguments": "{\"name\": \"Word\"}"}},
        {"function": {"name": "get_current_time", "arguments": None}},
    ]}, "eval_count": "many"}
    out = await client_for(respond(body)).chat("qwen3:4b", [])
    assert out.content == ""
    assert out.tool_calls == [
        {"name": "open_application", "arguments": "{\"name\": \"Word\"}"},
        {"name": "get_current_time", "arguments": {}},
    ]
    assert out.eval_count is None


async def test_error_body_that_is_a_list_still_maps():
    def handler(request):
        return httpx.Response(500, json=["boom"])

    with pytest.raises(NovaError) as exc:
        await client_for(handler).chat("qwen3:4b", [])
    assert exc.value.code == "runtime_error"


# -- through the real API: no 500, nothing saved, recovery ------------------------------------
@pytest.fixture
async def live_like(settings):
    fake = SwitchableOllama()
    backend = client_for(fake.handler)
    application = create_app(settings, backend=backend)
    async with make_client(application) as c:
        yield fake, c
    application.state.store.close()


async def test_api_bad_shapes_then_recovery(live_like):
    fake, c = live_like
    fake.bad = []

    s = await c.get("/v1/status")
    assert s.status_code == 200
    body = s.json()
    assert body["ready"] is False and body["state"] == "runtime_unavailable"
    assert body["runtime"]["problem"].startswith("unexpected response")

    r = await c.post("/v1/chat", json={"mode": "work", "conversation_id": "c1", "message": "Hi there"})
    assert r.status_code == 502
    assert r.json()["error"]["code"] == "runtime_error"
    conv = (await c.get("/v1/conversations/work/c1")).json()
    assert conv["messages"] == []  # the failed turn saved nothing, not even the user's message

    fake.bad = None
    s = await c.get("/v1/status")
    assert s.json()["ready"] is True and s.json()["runtime"]["problem"] is None
    r = await c.post("/v1/chat", json={"mode": "work", "conversation_id": "c1", "message": "Hi there"})
    assert r.status_code == 200 and r.json()["message"]["content"] == "Hello again."
    conv = (await c.get("/v1/conversations/work/c1")).json()
    assert [m["role"] for m in conv["messages"]] == ["user", "assistant"]


async def test_bad_shape_after_tool_results_keeps_calls_pending(live_like):
    fake, c = live_like
    fake.chat_replies.append({"message": {"role": "assistant", "content": "", "tool_calls": [
        {"function": {"name": "open_application", "arguments": {"name": "Word"}}}]}})
    r = await c.post("/v1/chat", json={"mode": "work", "conversation_id": "t1", "message": "open word"})
    assert r.json()["status"] == "tool_calls_required"
    call_id = r.json()["tool_calls"][0]["id"]
    results = {"mode": "work", "conversation_id": "t1",
               "tool_results": [{"tool_call_id": call_id, "name": "open_application", "ok": True, "output": {"opened": "word"}}]}

    fake.bad = []
    r = await c.post("/v1/chat", json=results)
    assert r.status_code == 502
    conv = (await c.get("/v1/conversations/work/t1")).json()
    assert [p["id"] for p in conv["pending_tool_calls"]] == [call_id]

    fake.bad = None
    fake.chat_replies.append({"message": {"role": "assistant", "content": "Word is open."}})
    r = await c.post("/v1/chat", json=results)
    assert r.status_code == 200 and r.json()["message"]["content"] == "Word is open."
    assert r.json()["tool_results"] == [{"tool_call_id": call_id, "name": "open_application", "ok": True}]


async def test_unexpected_exception_has_the_documented_shape(settings):
    class Broken:
        async def probe(self):
            raise RuntimeError("secret chat text")

        async def chat(self, *a, **k):
            raise RuntimeError("secret chat text")

        async def aclose(self):
            pass

    application = create_app(settings, backend=Broken())
    transport = httpx.ASGITransport(app=application, raise_app_exceptions=False)
    async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:8765",
                                 headers={"Authorization": f"Bearer {application.state.tokens.token}"}) as c:
        r = await c.get("/v1/status")
        assert r.status_code == 500
        assert r.json()["error"]["code"] == "internal_error"
        assert "secret" not in r.text
    application.state.store.close()
