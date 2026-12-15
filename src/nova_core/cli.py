"""Command line: serve, stop, status, token."""

from __future__ import annotations

import argparse
import json
import sys

import httpx

from nova_core import __version__
from nova_core.auth import load_or_create_token, rotate_token
from nova_core.config import HOST, PORT, ConfigError, Settings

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


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="nova-core", description="Nova-Core local backend")
    parser.add_argument("--version", action="version", version=__version__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("serve", help="run the service on 127.0.0.1:8765")
    sub.add_parser("stop", help="ask a running service to shut down")
    sub.add_parser("status", help="print readiness (exit 0 ready, 1 not running, 2 not ready)")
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
    return cmd_token(settings, args.action)
