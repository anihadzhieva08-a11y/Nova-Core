"""A fake llama-server for the tests (no model, no GPU, answers in a few ms).

Accepts llama-server's command line (-m, --alias, --host, --port, -c, --jinja,
--no-webui, --offline) and speaks /health, /v1/models, /props and
/v1/chat/completions like llama-server does. Like the real one, it refuses
/v1/* calls without the key from LLAMA_API_KEY.

Test controls (environment):
  FAKE_LLAMA_LOAD_S   seconds of "Loading model" (503 on /health) before ready, default 0.3
  FAKE_LLAMA_LOG      file: one JSON line for the start (argv) and for every chat request
The model file must exist and start with b"GGUF", or the fake stops with exit code 1
(like llama-server with a broken file).
"""

from __future__ import annotations

import json
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


def arg(name: str, default: str = "") -> str:
    argv = sys.argv[1:]
    return argv[argv.index(name) + 1] if name in argv else default


MODEL = arg("-m")
ALIAS = arg("--alias", MODEL)
PORT = int(arg("--port", "8766"))
KEY = os.environ.get("LLAMA_API_KEY", "")
READY_AT = time.monotonic() + float(os.environ.get("FAKE_LLAMA_LOAD_S", "0.3"))
LOG_PATH = os.environ.get("FAKE_LLAMA_LOG")
LOCK = threading.Lock()


def log(entry: dict) -> None:
    if LOG_PATH:
        with LOCK, open(LOG_PATH, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")


def check_model() -> None:
    try:
        with open(MODEL, "rb") as f:
            ok = f.read(4) == b"GGUF"
    except OSError:
        ok = False
    if not ok:
        print("llama_model_load: error loading model: invalid magic", file=sys.stderr, flush=True)
        sys.exit(1)


class Handler(BaseHTTPRequestHandler):
    def send_json(self, body, code: int = 200) -> None:
        data = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def authorised(self) -> bool:
        if KEY and self.headers.get("authorization") != f"Bearer {KEY}":
            self.send_json({"error": {"code": 401, "message": "Invalid API Key", "type": "authentication_error"}}, 401)
            return False
        return True

    def do_GET(self) -> None:
        loading = time.monotonic() < READY_AT
        if self.path in ("/health", "/v1/health"):
            if loading:
                return self.send_json({"error": {"code": 503, "message": "Loading model", "type": "unavailable_error"}}, 503)
            return self.send_json({"status": "ok"})
        if not self.authorised():
            return None
        if self.path == "/v1/models":
            return self.send_json({"object": "list", "data": [{"id": ALIAS, "object": "model", "owned_by": "llamacpp"}]})
        if self.path == "/props":
            return self.send_json({"build_info": "b0-fake", "model_path": MODEL})
        return self.send_json({"error": {"code": 404, "message": "File Not Found"}}, 404)

    def do_POST(self) -> None:
        if not self.authorised():
            return None
        body = json.loads(self.rfile.read(int(self.headers["content-length"])))
        log({"chat": body})
        msgs = body["messages"]
        last = msgs[-1]
        tools = [t["function"]["name"] for t in body.get("tools") or []]

        def answer(content: str = "", calls: list | None = None) -> None:
            message = {"role": "assistant", "content": content or None}
            if calls:
                message["tool_calls"] = [{"id": f"fake_{i}", "type": "function", "function": {
                    "name": n, "arguments": json.dumps(a)}} for i, (n, a) in enumerate(calls)]
            self.send_json({"choices": [{"index": 0, "message": message,
                                         "finish_reason": "tool_calls" if calls else "stop"}],
                            "usage": {"prompt_tokens": 42, "completion_tokens": 7}, "model": ALIAS})

        if last["role"] == "tool":
            return answer("Tool said: " + str(last["content"])[:160])
        text = str(last.get("content", "")).lower()
        if "slow" in text:
            time.sleep(5)
        if "what time" in text and "get_current_time" in tools:
            return answer("", [("get_current_time", {})])
        if "notepad" in text and "open_application" in tools:
            return answer("", [("open_application", {"name": "Notepad"})])
        return answer(f"Hello from fake llama.cpp ({ALIAS}).")

    def log_message(self, *args) -> None:
        pass


if __name__ == "__main__":
    log({"start": sys.argv[1:], "key_set": bool(KEY)})
    check_model()
    print("main: server is listening on http://127.0.0.1:%d" % PORT, file=sys.stderr, flush=True)
    ThreadingHTTPServer((arg("--host", "127.0.0.1"), PORT), Handler).serve_forever()
