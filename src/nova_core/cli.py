"""Command line: serve, stop, status, token, doctor."""

from __future__ import annotations

import argparse
import json
import sys

import httpx

from nova_core import __version__
from nova_core.auth import load_or_create_token, rotate_token
from nova_core.config import HOST, PORT, SUPPORTED_MODELS, ConfigError, Settings

BASE = f"http://{HOST}:{PORT}"


def _client(settings: Settings) -> httpx.Client:
    token = load_or_create_token(settings.token_path)
    return httpx.Client(base_url=BASE, headers={"Authorization": f"Bearer {token}"}, trust_env=False, timeout=10)


def cmd_serve(settings: Settings) -> int:
    import uvicorn

    from nova_core.app import create_app
    from nova_core.logging_setup import setup_logging

    app = create_app(settings)
    setup_logging(settings.log_dir, lambda: app.state.tokens.token)
    config = uvicorn.Config(app, host=HOST, port=PORT, access_log=False, log_config=None, lifespan="on")
    server = uvicorn.Server(config)
    app.state.server = server
    print(f"Nova-Core {__version__} on {BASE}  (data: {settings.data_dir})", file=sys.stderr)
    server.run()
    return 0


def cmd_stop(settings: Settings) -> int:
    try:
        with _client(settings) as c:
            r = c.post("/v1/shutdown")
    except httpx.ConnectError:
        print("Nova-Core is not running.", file=sys.stderr)
        return 1
    print("Stopping." if r.status_code == 202 else f"Stop failed: HTTP {r.status_code}", file=sys.stderr)
    return 0 if r.status_code == 202 else 1


def cmd_status(settings: Settings) -> int:
    try:
        with _client(settings) as c:
            r = c.get("/v1/status")
    except httpx.ConnectError:
        print(json.dumps({"running": False}))
        return 1
    print(json.dumps(r.json(), indent=2))
    return 0 if r.status_code == 200 and r.json().get("ready") else 2


def cmd_token(settings: Settings, action: str) -> int:
    if action == "path":
        load_or_create_token(settings.token_path)
        print(settings.token_path)
    elif action == "show":
        print(load_or_create_token(settings.token_path))
    elif action == "rotate":
        rotate_token(settings.token_path)
        print(f"New token written to {settings.token_path}. Running servers pick it up automatically.")
    return 0


# -- doctor: a plain check of everything Nova-Core needs, with what to do about each problem ----
class _Report:
    def __init__(self) -> None:
        self.failed = 0

    def ok(self, what: str, detail: str = "") -> None:
        print(f"[ OK ] {what}" + (f": {detail}" if detail else ""))

    def fail(self, what: str, fix: str) -> None:
        self.failed += 1
        print(f"[FAIL] {what}\n       Fix: {fix}")

    def skip(self, what: str, why: str) -> None:
        print(f"[SKIP] {what}: {why}")


def _check_ollama(settings: Settings, rep: _Report) -> bool:
    """Ollama itself (not through Core). True when the default model is installed."""
    import asyncio

    from nova_core.ollama import OllamaClient

    async def probe():
        client = OllamaClient(settings.ollama_url, connect_timeout_s=3.0)
        try:
            return await client.probe()
        finally:
            await client.aclose()

    p = asyncio.run(probe())
    if not p.reachable:
        if p.problem:
            rep.fail(f"Ollama at {settings.ollama_url}", f"something answers there, but not like Ollama ({p.problem}). "
                     "Close that program, then start Ollama from the Start menu.")
        else:
            rep.fail(f"Ollama at {settings.ollama_url}", "Ollama is not running. Start Ollama from the Start menu "
                     "(or run 'ollama serve'), wait a few seconds, and run this check again.")
        return False
    rep.ok("Ollama is running", f"version {p.version or 'unknown'}")
    ready = True
    for model in SUPPORTED_MODELS:
        if model in p.installed:
            rep.ok(f"model {model} installed", "loaded in memory" if model in p.loaded else "not loaded yet")
        elif model == settings.default_model:
            rep.fail(f"model {model} (the default) is missing", f"run: ollama pull {model}")
            ready = False
        else:
            rep.skip(f"model {model}", f"optional, not installed (ollama pull {model})")
    return ready


def cmd_setup(settings: Settings, gpu: bool, light: bool, models_arg: str | None = None) -> int:
    """Download the pinned llama.cpp build and model, check their SHA-256 and install them.
    Does not switch the runtime: Ollama stays the default until NOVA_CORE_RUNTIME=llamacpp."""
    from nova_core.setup_engine import SetupError, setup_llamacpp

    models = ("qwen3:4b", "qwen3:1.7b") if light else ("qwen3:4b",)
    if models_arg:  # --models: exactly these pinned models (Nova's offline installer uses qwen3:1.7b-q4)
        from nova_core import pins
        models = tuple(m.strip() for m in models_arg.split(",") if m.strip())
        unknown = [m for m in models if m not in pins.MODELS]
        if unknown or not models:
            print(f"[FAIL] unknown model {', '.join(unknown) or '(none)'}; choose from {', '.join(pins.MODELS)}")
            return 1
    try:
        # flush=True: every line shows at once, also when the output goes to a log file
        info = setup_llamacpp(settings.data_dir, settings.model_dir, variant="vulkan" if gpu else "cpu", models=models,
                              say=lambda line: print(line, flush=True))
    except SetupError as exc:
        print(f"[FAIL] {exc}")
        return 1
    print(f"[ OK ] llama.cpp {info['tag']} ({info['variant']}) and {', '.join(models)} are installed and checked.")
    print("       Nova-Core still uses Ollama. To use llama.cpp, set NOVA_CORE_RUNTIME=llamacpp and start Nova-Core again.")
    return 0


def _check_llamacpp(settings: Settings, rep: _Report) -> bool:
    """The llama.cpp runtime: llama-server and the model files. True when the default model can start.
    Doctor does not start llama-server itself: Nova-Core does that when it starts."""
    from pathlib import Path

    from nova_core.config import MODEL_FILES

    from nova_core.setup_engine import installed_llama_server

    rep.ok("runtime llama.cpp", f"NOVA_CORE_RUNTIME=llamacpp, llama-server on {settings.llama_url}")
    ready = True
    server = settings.llama_server or installed_llama_server(settings.data_dir)
    if server:
        if Path(server).is_file():
            rep.ok("llama-server program", server)
        else:
            rep.fail("llama-server program is missing", f"{server} does not exist. "
                     "Run 'nova-core setup --engine llamacpp', or set NOVA_CORE_LLAMA_SERVER to llama-server.exe.")
            ready = False
    else:
        rep.skip("llama-server program", "not installed: run 'nova-core setup --engine llamacpp'. Until then Nova-Core "
                 f"uses a llama-server that is already running on {settings.llama_url}")
    for model in SUPPORTED_MODELS:
        path = settings.model_dir / MODEL_FILES[model]
        if path.is_file():
            rep.ok(f"model {model} file", f"{path} ({path.stat().st_size / 1e9:.2f} GB)")
        elif model == settings.default_model and server:
            rep.fail(f"model {model} (the default) is missing", f"put {MODEL_FILES[model]} in {settings.model_dir}")
            ready = False
        else:
            rep.skip(f"model {model}", f"optional, no file {MODEL_FILES[model]} in {settings.model_dir}")
    return ready


def cmd_doctor(settings: Settings, chat: bool) -> int:
    import platform
    import time
    import uuid

    import logging

    logging.getLogger("nova_core").setLevel(logging.ERROR)  # the report below says it in plain words
    rep = _Report()
    print(f"Nova-Core doctor {__version__} on {platform.system()} {platform.release()}, Python {platform.python_version()}")
    if sys.version_info >= (3, 11):
        rep.ok("Python 3.11 or newer")
    else:
        rep.fail("Python is too old", "install Python 3.11 or newer and run scripts\\install.ps1 again")
    try:
        load_or_create_token(settings.token_path)
        rep.ok("token file", str(settings.token_path))
    except OSError as exc:
        rep.fail("token file", f"Nova-Core can't write {settings.token_path} ({type(exc).__name__}). Check the folder's permissions.")
        return 1
    model_ready = _check_llamacpp(settings, rep) if settings.runtime == "llamacpp" else _check_ollama(settings, rep)

    try:
        with httpx.Client(base_url=BASE, trust_env=False, timeout=3) as c:
            health = c.get("/v1/health")
        running = health.status_code == 200 and health.json() == {"status": "ok"}
    except (httpx.HTTPError, ValueError):
        running = False
    if not running:
        rep.fail(f"Nova-Core on {BASE}", "it is not running. Start it with scripts\\start.ps1 (or 'nova-core serve') "
                 "in another window and run this check again. If it says the port is in use, another program has port 8765.")
        print(f"\n{rep.failed} problem(s) found.")
        return 1
    with _client(settings) as c:
        status = c.get("/v1/status")
        if status.status_code == 401:
            rep.fail("Nova-Core token", "the running Nova-Core uses another data folder. Stop it and start it again as this user.")
            return 1
        st = status.json()
        if st.get("api_version") != "1":
            rep.fail("API version", f"Nova-Core speaks API v{st.get('api_version')}, Nova needs v1. Update both.")
        else:
            rep.ok("Nova-Core is running", f"version {st.get('core_version')}, API v1, state {st.get('state')}")
        if not st.get("ready"):
            rep.fail("Nova-Core is not ready", f"state '{st.get('state')}'. Fix the {'llama.cpp' if settings.runtime == 'llamacpp' else 'Ollama'} problems above first.")

        if not chat:
            rep.skip("live chat and tool test", "add --chat to also ask the real model (takes up to 2 minutes the first time)")
        elif not (model_ready and st.get("ready")):
            rep.skip("live chat and tool test", "Nova-Core is not ready")
        else:
            cid = "doctor-" + uuid.uuid4().hex[:8]
            body = {"mode": "work", "conversation_id": cid}
            try:
                t0 = time.monotonic()
                r = c.post("/v1/chat", json={**body, "message": "Reply with one short friendly sentence."}, timeout=200)
                ms = (time.monotonic() - t0) * 1000
                if r.status_code == 200 and (r.json().get("message") or {}).get("content"):
                    rep.ok("live chat", f"{r.json()['model']} answered in {ms / 1000:.1f} s")
                else:
                    err = r.json().get("error", {}) if r.headers.get("content-type", "").startswith("application/json") else {}
                    rep.fail("live chat", f"{err.get('code', r.status_code)}: {err.get('message', 'no answer')}")
                t0 = time.monotonic()
                r = c.post("/v1/chat", json={**body, "message": "What time is it? Use the get_current_time tool."}, timeout=200)
                data = r.json()
                if r.status_code == 200 and data.get("status") == "tool_calls_required":
                    names = [tc["name"] for tc in data["tool_calls"]]
                    results = [{"tool_call_id": tc["id"], "name": tc["name"], "ok": True,
                                "output": {"local_time": time.strftime("%Y-%m-%dT%H:%M")}} for tc in data["tool_calls"]]
                    r2 = c.post("/v1/chat", json={**body, "tool_results": results}, timeout=200)
                    ms = (time.monotonic() - t0) * 1000
                    if r2.status_code == 200 and r2.json().get("status") == "completed":
                        rep.ok("live tool round trip", f"asked for {', '.join(names)}, finished in {ms / 1000:.1f} s")
                    else:
                        rep.fail("live tool round trip", f"HTTP {r2.status_code} after the tool result")
                elif r.status_code == 200:
                    rep.skip("live tool round trip", "the model answered without using the tool (that can happen; try again)")
                else:
                    rep.fail("live tool round trip", f"HTTP {r.status_code}")
            finally:
                c.post(f"/v1/conversations/work/{cid}/reset")  # leave no test chat behind
    print("\nAll checks passed." if rep.failed == 0 else f"\n{rep.failed} problem(s) found.")
    return 0 if rep.failed == 0 else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="nova-core", description="Nova-Core local backend")
    parser.add_argument("--version", action="version", version=__version__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("serve", help="run the service on 127.0.0.1:8765")
    sub.add_parser("stop", help="ask a running service to shut down")
    sub.add_parser("status", help="print readiness (exit 0 ready, 1 not running, 2 not ready)")
    doc = sub.add_parser("doctor", help="check Python, Ollama, the models and the service, and say how to fix problems")
    doc.add_argument("--chat", action="store_true", help="also send a real test chat and a tool round trip")
    st = sub.add_parser("setup", help="download and check the llama.cpp engine and Qwen model (opt-in, online once)")
    st.add_argument("--engine", choices=["llamacpp"], required=True)
    st.add_argument("--gpu", action="store_true", help="use the Vulkan build (graphics card) instead of the CPU build")
    st.add_argument("--light", action="store_true", help="also download the smaller qwen3:1.7b model")
    st.add_argument("--models", help="exactly these models, comma separated (for example qwen3:1.7b-q4)")
    tok = sub.add_parser("token", help="manage the per-user API token")
    tok.add_argument("action", choices=["path", "show", "rotate"])
    args = parser.parse_args(argv)
    try:
        settings = Settings.from_env()
    except ConfigError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 3
    if args.cmd == "serve":
        return cmd_serve(settings)
    if args.cmd == "stop":
        return cmd_stop(settings)
    if args.cmd == "status":
        return cmd_status(settings)
    if args.cmd == "doctor":
        return cmd_doctor(settings, args.chat)
    if args.cmd == "setup":
        return cmd_setup(settings, gpu=args.gpu, light=args.light, models_arg=args.models)
    return cmd_token(settings, args.action)
