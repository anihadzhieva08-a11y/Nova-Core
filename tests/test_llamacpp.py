"""llama.cpp runtime (NOVA_CORE_RUNTIME=llamacpp): the client, the managed llama-server
process and the whole chat through Core, against tests/fake_llama_server.py."""

from __future__ import annotations

import asyncio
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

import httpx
import pytest

from conftest import make_client, send
from nova_core.app import create_app, make_backend
from nova_core.config import ConfigError, MODEL_FILES, Settings
from nova_core.errors import NovaError
from nova_core.llamacpp import LlamaCppClient, LlamaServerProcess, to_openai_messages

FAKE = str(Path(__file__).with_name("fake_llama_server.py"))
FAKE_COMMAND = [sys.executable, FAKE]


def llama_with(handler, **kw) -> LlamaCppClient:
    return LlamaCppClient("http://127.0.0.1:8766", transport=httpx.MockTransport(handler), **kw)


def completion(content=None, calls=None) -> dict:
    msg = {"role": "assistant", "content": content}
    if calls:
        msg["tool_calls"] = calls
    return {"choices": [{"message": msg}], "usage": {"prompt_tokens": 10, "completion_tokens": 3}}


def models(alias="qwen3:4b") -> dict:
    return {"object": "list", "data": [{"id": alias}]}


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def alive(pid: int) -> bool:
    if sys.platform == "win32":
        out = subprocess.run(["tasklist", "/FI", f"PID eq {pid}"], capture_output=True, text=True).stdout
        return str(pid) in out
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    try:  # a finished child that nobody waited for yet is not "running"
        with open(f"/proc/{pid}/stat") as f:
            return f.read().split()[2] != "Z"
    except OSError:
        return True


# -- messages and answers -----------------------------------------------------------------
def test_messages_get_openai_shape_with_linked_tool_ids():
    out = to_openai_messages([
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "time and notepad"},
        {"role": "assistant", "content": "", "tool_calls": [
            {"function": {"name": "get_current_time", "arguments": {}}},
            {"function": {"name": "open_application", "arguments": {"name": "Notepad"}}}]},
        {"role": "tool", "content": '{"ok": true}', "tool_name": "open_application"},
        {"role": "tool", "content": '{"time": "10:00"}', "tool_name": "get_current_time"},
    ])
    calls = out[2]["tool_calls"]
    assert [c["id"] for c in calls] == ["call_1", "call_2"]
    assert calls[1] == {"id": "call_2", "type": "function",
                        "function": {"name": "open_application", "arguments": '{"name": "Notepad"}'}}
    assert out[3] == {"role": "tool", "tool_call_id": "call_2", "content": '{"ok": true}'}
    assert out[4]["tool_call_id"] == "call_1"
    assert "tool_name" not in out[3]


async def test_payload_is_local_without_thinking_and_with_key(monkeypatch):
    monkeypatch.setenv("HTTPS_PROXY", "http://proxy.invalid:9")
    monkeypatch.setenv("HTTP_PROXY", "http://proxy.invalid:9")
    seen = {}

    def handler(request):
        if request.url.path == "/v1/models":
            return httpx.Response(200, json=models())
        seen["auth"] = request.headers.get("authorization")
        seen["url"] = str(request.url)
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json=completion("Hi!"))

    client = llama_with(handler, api_key="k123")
    tools = [{"type": "function", "function": {"name": "get_current_time", "parameters": {}}}]
    r = await client.chat("qwen3:4b", [{"role": "user", "content": "hi"}], tools)
    await client.aclose()
    assert r.content == "Hi!" and r.eval_count == 3 and r.prompt_eval_count == 10
    assert seen["url"].startswith("http://127.0.0.1:8766/v1/chat/completions")
    assert seen["auth"] == "Bearer k123"
    assert seen["body"]["chat_template_kwargs"] == {"enable_thinking": False}
    assert seen["body"]["stream"] is False and seen["body"]["tools"] == tools


async def test_tool_call_arguments_text_becomes_object():
    def handler(request):
        if request.url.path == "/v1/models":
            return httpx.Response(200, json=models())
        return httpx.Response(200, json=completion(None, [
            {"id": "x", "type": "function", "function": {"name": "open_application", "arguments": '{"name": "Notepad"}'}},
            {"id": "y", "type": "function", "function": {"name": "get_current_time", "arguments": "not json"}}]))

    client = llama_with(handler)
    r = await client.chat("qwen3:4b", [{"role": "user", "content": "x"}])
    await client.aclose()
    assert r.content == ""
    assert r.tool_calls == [{"name": "open_application", "arguments": {"name": "Notepad"}},
                            {"name": "get_current_time", "arguments": "not json"}]  # the engine rejects this one


@pytest.mark.parametrize("status,body,code", [
    (200, [], "runtime_error"),
    (200, {"choices": []}, "runtime_error"),
    (200, {"choices": [{"message": {"content": 5}}]}, "runtime_error"),
    (503, {"error": {"code": 503, "message": "Loading model"}}, "runtime_unavailable"),
    (401, {"error": {"code": 401, "message": "Invalid API Key"}}, "runtime_error"),
    (500, {"error": {"code": 500, "message": "failed to allocate buffer: out of memory"}}, "insufficient_memory"),
    (400, {"error": {"code": 400, "message": "the request exceeds the available context size"}}, "runtime_error"),
])
async def test_bad_answers_give_structured_errors(status, body, code):
    def handler(request):
        if request.url.path == "/v1/models":
            return httpx.Response(200, json=models())
        return httpx.Response(status, json=body)

    client = llama_with(handler)
    with pytest.raises(NovaError) as e:
        await client.chat("qwen3:4b", [{"role": "user", "content": "x"}])
    await client.aclose()
    assert e.value.code == code


async def test_connect_failure_retries_then_runtime_unavailable():
    attempts = []

    def handler(request):
        attempts.append(1)
        raise httpx.ConnectError("refused")

    client = llama_with(handler, max_retries=1)
    with pytest.raises(NovaError) as e:
        await client.chat("qwen3:4b", [{"role": "user", "content": "x"}])
    await client.aclose()
    assert e.value.code == "runtime_unavailable" and len(attempts) == 2


async def test_slow_answer_times_out_without_retry():
    calls = []

    async def handler(request):
        if request.url.path == "/v1/models":
            return httpx.Response(200, json=models())
        calls.append(1)
        await asyncio.sleep(1)
        return httpx.Response(200, json=completion("late"))

    client = llama_with(handler, inference_timeout_s=0.1)
    with pytest.raises(NovaError) as e:
        await client.chat("qwen3:4b", [{"role": "user", "content": "x"}])
    await client.aclose()
    assert e.value.code == "inference_timeout" and len(calls) == 1


async def test_unmanaged_server_with_other_model_is_model_missing():
    client = llama_with(lambda request: httpx.Response(200, json=models("qwen3:1.7b")))
    with pytest.raises(NovaError) as e:
        await client.chat("qwen3:4b", [{"role": "user", "content": "x"}])
    await client.aclose()
    assert e.value.code == "model_missing"


async def test_probe_loading_ready_and_down():
    state = {"health": 503}

    def handler(request):
        if request.url.path == "/health":
            return httpx.Response(state["health"], json={"status": "ok"})
        if request.url.path == "/v1/models":
            return httpx.Response(200, json=models())
        return httpx.Response(200, json={"build_info": "b1234-abc"})

    client = llama_with(handler)
    p = await client.probe()
    assert not p.reachable and p.problem == "loading the model"
    state["health"] = 200
    p = await client.probe()
    assert p.reachable and p.loaded == {"qwen3:4b"} and "qwen3:4b" in p.installed and p.version == "llama.cpp b1234-abc"
    await client.aclose()

    def down(request):
        raise httpx.ConnectError("refused")

    client = llama_with(down)
    assert (await client.probe()).reachable is False
    await client.aclose()


# -- settings --------------------------------------------------------------------------------
def test_settings_runtime_and_loopback_only(tmp_path, monkeypatch):
    assert Settings(data_dir=tmp_path).runtime == "ollama"  # the default does not change
    with pytest.raises(ConfigError):
        Settings(data_dir=tmp_path, runtime="cloud")
    with pytest.raises(ConfigError):
        Settings(data_dir=tmp_path, runtime="llamacpp", llama_url="http://192.168.1.5:8766")
    monkeypatch.setenv("NOVA_CORE_RUNTIME", "LlamaCpp")
    monkeypatch.setenv("NOVA_CORE_LLAMA_URL", "http://127.0.0.1:9999")
    monkeypatch.setenv("NOVA_CORE_LLAMA_SERVER", "C:/NovaCore/engine/llama-server.exe")
    monkeypatch.setenv("NOVA_CORE_MODELS_DIR", str(tmp_path / "m"))
    s = Settings.from_env()
    assert (s.runtime, s.llama_url, s.llama_server, s.model_dir) == (
        "llamacpp", "http://127.0.0.1:9999", "C:/NovaCore/engine/llama-server.exe", tmp_path / "m")
    assert isinstance(make_backend(s), LlamaCppClient)


# -- the managed llama-server process ---------------------------------------------------------
@pytest.fixture
def llama(tmp_path, monkeypatch):
    """Settings for a Core with runtime llamacpp that starts the fake llama-server."""
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    for name in MODEL_FILES.values():
        (models_dir / name).write_bytes(b"GGUF" + b"\0" * 64)
    log = tmp_path / "fake.log"
    monkeypatch.setenv("FAKE_LLAMA_LOG", str(log))
    monkeypatch.setenv("FAKE_LLAMA_LOAD_S", "0.3")
    port = free_port()
    settings = Settings(data_dir=tmp_path / "data", runtime="llamacpp", llama_url=f"http://127.0.0.1:{port}",
                        models_dir=models_dir, llama_startup_timeout_s=20)
    return {"settings": settings, "models": models_dir, "log": log, "port": port}


def log_lines(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()] if path.exists() else []


async def test_core_chat_and_tool_round_trip_through_llama_server(llama):
    backend = make_backend(llama["settings"], command=FAKE_COMMAND)
    app = create_app(llama["settings"], backend=backend)
    try:
        async with make_client(app) as client:
            st = (await client.get("/v1/status")).json()
            assert st["runtime"]["name"] == "llamacpp" and st["state"] == "runtime_unavailable"  # not started yet
            r = await send(client, message="Hello")
            assert r.status_code == 200, r.text
            assert r.json()["message"]["content"] == "Hello from fake llama.cpp (qwen3:4b)."
            st = (await client.get("/v1/status")).json()
            assert st["ready"] and st["runtime"]["version"] == "llama.cpp b0-fake"
            assert st["cloud_fallback"] is False

            r = await send(client, cid="t1", message="What time is it?")
            data = r.json()
            assert data["status"] == "tool_calls_required" and data["tool_calls"][0]["name"] == "get_current_time"
            tc = data["tool_calls"][0]
            r = await client.post("/v1/chat", json={"mode": "work", "conversation_id": "t1", "tool_results": [
                {"tool_call_id": tc["id"], "name": "get_current_time", "ok": True, "output": {"local_time": "10:00"}}]})
            assert r.json()["status"] == "completed" and r.json()["message"]["content"].startswith("Tool said:")
        start = log_lines(llama["log"])[0]
        assert start["key_set"] is True
        argv = start["start"]
        for flag in ("--offline", "--no-webui", "--jinja"):
            assert flag in argv
        assert argv[argv.index("--host") + 1] == "127.0.0.1" and argv[argv.index("--alias") + 1] == "qwen3:4b"
        assert backend.process.api_key and backend.process.api_key not in " ".join(argv)  # key not on the command line
        last_chat = log_lines(llama["log"])[-1]["chat"]
        tool_answer = last_chat["messages"][-1]
        assert tool_answer["role"] == "tool" and tool_answer["tool_call_id"] == last_chat["messages"][-2]["tool_calls"][0]["id"]
    finally:
        pid = backend.process.pid
        await backend.aclose()
        app.state.store.close()
    assert not alive(pid)  # no orphan llama-server


async def test_fake_server_refuses_calls_without_the_key(llama):
    backend = make_backend(llama["settings"], command=FAKE_COMMAND)
    try:
        await backend.process.ensure("qwen3:4b")
        async with httpx.AsyncClient(trust_env=False) as c:
            r = await c.get(f"http://127.0.0.1:{llama['port']}/v1/models")
        assert r.status_code == 401
    finally:
        await backend.aclose()


async def test_missing_model_file_is_model_missing_and_starts_nothing(llama):
    (llama["models"] / MODEL_FILES["qwen3:4b"]).unlink()
    backend = make_backend(llama["settings"], command=FAKE_COMMAND)
    try:
        with pytest.raises(NovaError) as e:
            await backend.chat("qwen3:4b", [{"role": "user", "content": "hi"}])
        assert e.value.code == "model_missing" and "Qwen3-4B-Q4_K_M.gguf" in e.value.message
        assert backend.process.pid is None and not llama["log"].exists()
        p = await backend.probe()
        assert not p.reachable and p.installed == set(MODEL_FILES) - {"qwen3:4b"}
    finally:
        await backend.aclose()


async def test_broken_model_file_gives_clear_error(llama):
    (llama["models"] / MODEL_FILES["qwen3:4b"]).write_bytes(b"not a model")
    backend = make_backend(llama["settings"], command=FAKE_COMMAND)
    try:
        with pytest.raises(NovaError) as e:
            await backend.chat("qwen3:4b", [{"role": "user", "content": "hi"}])
        assert e.value.code == "runtime_error" and e.value.details == {"exit_code": 1}
        assert "broken" in e.value.message
        p = await backend.probe()
        assert not p.reachable and "exit code 1" in p.problem
        assert any("invalid magic" in line for line in backend.process.last_lines)
    finally:
        await backend.aclose()


async def test_crashed_server_is_restarted_on_the_next_chat(llama):
    backend = make_backend(llama["settings"], command=FAKE_COMMAND)
    try:
        await backend.chat("qwen3:4b", [{"role": "user", "content": "hi"}])
        first = backend.process.pid
        backend.process._proc.kill()
        await backend.process._proc.wait()
        assert not (await backend.probe()).reachable
        r = await backend.chat("qwen3:4b", [{"role": "user", "content": "hi again"}])
        assert r.content.startswith("Hello from fake llama.cpp") and backend.process.pid != first
    finally:
        await backend.aclose()


async def test_other_model_restarts_with_its_file(llama):
    backend = make_backend(llama["settings"], command=FAKE_COMMAND)
    try:
        r = await backend.chat("qwen3:4b", [{"role": "user", "content": "hi"}])
        first = backend.process.pid
        r = await backend.chat("qwen3:1.7b", [{"role": "user", "content": "hi"}])
        assert r.content == "Hello from fake llama.cpp (qwen3:1.7b)." and backend.process.pid != first
        assert not alive(first)
        argv = [line["start"] for line in log_lines(llama["log"]) if "start" in line][-1]
        assert argv[argv.index("-m") + 1].endswith(MODEL_FILES["qwen3:1.7b"])
    finally:
        await backend.aclose()


HOLDER = """
import asyncio, sys
from pathlib import Path
from nova_core.llamacpp import LlamaServerProcess

async def main():
    proc = LlamaServerProcess([sys.executable, sys.argv[1]], Path(sys.argv[2]), port=int(sys.argv[3]), startup_timeout_s=20)
    await proc.ensure("qwen3:4b")
    print(proc.pid, flush=True)
    await asyncio.sleep(60)

asyncio.run(main())
"""


@pytest.mark.skipif(sys.platform == "darwin", reason="macOS has no parent-death signal or Job Object")
def test_killed_core_takes_llama_server_with_it(llama, tmp_path):
    """Core is killed hard (no clean stop): its llama-server must not keep running (ChatGPT's QA)."""
    holder = tmp_path / "holder.py"
    holder.write_text(HOLDER)
    core = subprocess.Popen([sys.executable, str(holder), FAKE, str(llama["models"]), str(llama["port"])],
                            stdout=subprocess.PIPE, text=True)
    try:
        child = int(core.stdout.readline().strip())
        assert alive(child)
        core.kill()  # SIGKILL on Linux, TerminateProcess on Windows: no clean-up code runs
        core.wait()
        for _ in range(50):
            if not alive(child):
                break
            time.sleep(0.1)
        assert not alive(child)
    finally:
        if core.poll() is None:
            core.kill()


async def test_port_used_by_another_program_is_refused(llama, monkeypatch):
    """A busy port is refused and NOTHING is signalled, even with an old PID file around (ChatGPT's QA):
    a PID from an earlier run may belong to any program by now."""
    pid_file = Path(llama["settings"].data_dir) / "llama-server.pid"
    pid_file.parent.mkdir(parents=True, exist_ok=True)
    pid_file.write_text("424242")  # stale or reused PID
    signalled = []
    env = {**os.environ, "FAKE_LLAMA_LOAD_S": "0"}
    other = subprocess.Popen(FAKE_COMMAND + ["-m", str(llama["models"] / MODEL_FILES["qwen3:4b"]),
                                             "--port", str(llama["port"])], env=env)
    try:
        for _ in range(80):
            try:
                httpx.get(f"http://127.0.0.1:{llama['port']}/health", trust_env=False)
                break
            except httpx.HTTPError:
                time.sleep(0.1)
        backend = make_backend(llama["settings"], command=FAKE_COMMAND)  # no pid file: not ours
        try:
            with monkeypatch.context() as m, pytest.raises(NovaError) as e:
                m.setattr(os, "kill", lambda pid, sig: signalled.append((pid, sig)))  # records instead of signalling
                await backend.chat("qwen3:4b", [{"role": "user", "content": "hi"}])
            assert e.value.code == "runtime_error" and "already used" in e.value.message
            assert backend.process.pid is None and other.poll() is None  # the other program keeps running
            assert signalled == []  # no process was signalled
            assert pid_file.read_text() == "424242"  # Core does not use PID files at all
        finally:
            await backend.aclose()
    finally:
        other.kill()
        other.wait()


@pytest.mark.parametrize("kind", ["accept_then_close", "silent", "http_404"])
async def test_non_llama_listener_on_the_port_is_refused(llama, monkeypatch, kind):
    """ChatGPT's QA: a program that accepts TCP but does not speak HTTP (or answers 404) must also
    block the start: no llama-server is spawned and no process is signalled."""
    import threading

    server = socket.socket()
    server.bind(("127.0.0.1", llama["port"]))
    server.listen(8)
    stop = threading.Event()

    def serve():
        server.settimeout(0.2)
        while not stop.is_set():
            try:
                conn, _ = server.accept()
            except OSError:
                continue
            if kind == "accept_then_close":
                conn.close()
            elif kind == "http_404":
                conn.recv(1024)
                conn.sendall(b"HTTP/1.1 404 Not Found\r\ncontent-length: 0\r\n\r\n")
                conn.close()
            else:  # silent: keeps the connection open and says nothing
                threading.Timer(3, conn.close).start()

    thread = threading.Thread(target=serve, daemon=True)
    thread.start()
    pid_file = Path(llama["settings"].data_dir) / "llama-server.pid"
    pid_file.parent.mkdir(parents=True, exist_ok=True)
    pid_file.write_text("424242")  # a stale PID nearby must not matter
    spawned, signalled = [], []
    backend = make_backend(llama["settings"], command=FAKE_COMMAND)
    try:
        real_exec = asyncio.create_subprocess_exec

        async def record_exec(*args, **kwargs):
            spawned.append(args)
            return await real_exec(*args, **kwargs)

        with monkeypatch.context() as m, pytest.raises(NovaError) as e:
            m.setattr(asyncio, "create_subprocess_exec", record_exec)
            m.setattr(os, "kill", lambda pid, sig: signalled.append((pid, sig)))
            await backend.chat("qwen3:4b", [{"role": "user", "content": "hi"}])
        assert e.value.code == "runtime_error" and "already used" in e.value.message
        assert spawned == [] and signalled == [] and backend.process.pid is None
        assert not llama["log"].exists()  # the fake llama-server never started
    finally:
        await backend.aclose()
        stop.set()
        thread.join()
        server.close()
