"""llama.cpp runtime: talks to llama-server instead of Ollama (NOVA_CORE_RUNTIME=llamacpp).

Two parts:

* ``LlamaServerProcess`` starts, watches and stops one llama-server process on
  127.0.0.1 with one GGUF model file. It gives the server a new random API key
  each start (through the environment, never on the command line), runs it with
  ``--offline`` and without the web page, and stops it again when Core stops.
* ``LlamaCppClient`` is the ModelBackend the chat engine uses. It speaks the
  OpenAI-style API of llama-server (/health, /v1/models, /props,
  /v1/chat/completions) and gives the same errors as the Ollama client:
  runtime_unavailable, model_missing, insufficient_memory, inference_timeout
  and runtime_error.

The chat text is never logged, and llama-server's own output is only kept in
memory (the last lines) to explain a failed start.
"""

from __future__ import annotations

import asyncio
import collections
import json
import logging
import os
import secrets
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import httpx

from nova_core.config import MODEL_FILES
from nova_core.errors import NovaError, inference_timeout, model_missing, runtime_unavailable
from nova_core.ollama import ModelReply, RuntimeProbe, _BadShape, _json_object

log = logging.getLogger("nova_core.llamacpp")

NOT_RUNNING = "llama-server is not running. Start Nova-Core again, or run 'nova-core doctor'."
PROXY_VARIABLES = ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy")


def missing_model_file(model: str, folder: Path) -> NovaError:
    name = MODEL_FILES.get(model, "?")
    return model_missing(model, f"The model file for '{model}' is missing. Put {name} in {folder}.")


def to_openai_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The engine's messages (Ollama style) -> OpenAI style for llama-server.

    An assistant's tool calls get ids ("call_1", ...) and JSON text arguments;
    each tool answer after it is linked to the first open call with its name.
    """
    out: list[dict[str, Any]] = []
    open_calls: list[tuple[str, str]] = []  # (id, tool name) not answered yet
    counter = 0
    for m in messages:
        role = m.get("role")
        if role == "assistant" and m.get("tool_calls"):
            calls = []
            for c in m["tool_calls"]:
                fn = c.get("function", c)
                counter += 1
                call_id = f"call_{counter}"
                args = fn.get("arguments", {})
                calls.append({"id": call_id, "type": "function", "function": {
                    "name": fn.get("name", ""),
                    "arguments": args if isinstance(args, str) else json.dumps(args, ensure_ascii=False),
                }})
                open_calls.append((call_id, fn.get("name", "")))
            out.append({"role": "assistant", "content": m.get("content") or "", "tool_calls": calls})
        elif role == "tool":
            name = m.get("tool_name", "")
            match = next((c for c in open_calls if c[1] == name), open_calls[0] if open_calls else None)
            if match:
                open_calls.remove(match)
                call_id = match[0]
            else:
                counter += 1
                call_id = f"call_{counter}"
            out.append({"role": "tool", "tool_call_id": call_id, "content": m.get("content", "")})
        else:
            out.append({"role": role, "content": m.get("content", "")})
    return out


def _parse_arguments(raw: Any) -> Any:
    """Arguments arrive as JSON text; give a dict when it is one, else pass it on (the engine rejects it)."""
    if isinstance(raw, str):
        try:
            value = json.loads(raw) if raw.strip() else {}
        except json.JSONDecodeError:
            return raw
        return value
    return {} if raw is None else raw


def parse_completion(data: dict[str, Any]) -> tuple[str, list[dict[str, Any]]]:
    """(content, tool_calls) from a /v1/chat/completions body, or _BadShape."""
    choices = data.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        raise _BadShape("no 'choices'")
    msg = choices[0].get("message")
    if not isinstance(msg, dict):
        raise _BadShape("'message' is not an object")
    content = msg.get("content")
    if content is None:
        content = ""
    if not isinstance(content, str):
        raise _BadShape("'message.content' is not text")
    raw_calls = msg.get("tool_calls") or []
    if not isinstance(raw_calls, list):
        raise _BadShape("'tool_calls' is not a list")
    calls = []
    for tc in raw_calls:
        fn = tc.get("function") if isinstance(tc, dict) else None
        if not isinstance(fn, dict) or not isinstance(fn.get("name", ""), str):
            raise _BadShape("a tool call has no 'function' object")
        calls.append({"name": fn.get("name", ""), "arguments": _parse_arguments(fn.get("arguments"))})
    return content, calls


def _usage(data: dict[str, Any], key: str) -> int | None:
    usage = data.get("usage")
    value = usage.get(key) if isinstance(usage, dict) else None
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _end_with_parent() -> None:
    """Linux, in the new process before llama-server runs: end it when Core ends, even when Core is killed."""
    import ctypes

    PR_SET_PDEATHSIG = 1
    ctypes.CDLL(None, use_errno=True).prctl(PR_SET_PDEATHSIG, signal.SIGTERM)


def _kill_on_close_job(pid: int) -> Any:
    """Windows: put llama-server in a Job Object that ends it when the job's last handle closes.
    Core holds that handle, and Windows closes it when Core ends in any way (also when killed).
    Gives the job handle, or None if Windows refused (then llama-server is only stopped normally)."""
    import ctypes
    from ctypes import wintypes

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)

    class BasicLimits(ctypes.Structure):
        _fields_ = [("PerProcessUserTimeLimit", ctypes.c_int64), ("PerJobUserTimeLimit", ctypes.c_int64),
                    ("LimitFlags", wintypes.DWORD), ("MinimumWorkingSetSize", ctypes.c_size_t),
                    ("MaximumWorkingSetSize", ctypes.c_size_t), ("ActiveProcessLimit", wintypes.DWORD),
                    ("Affinity", ctypes.c_size_t), ("PriorityClass", wintypes.DWORD),
                    ("SchedulingClass", wintypes.DWORD)]

    class IoCounters(ctypes.Structure):
        _fields_ = [(name, ctypes.c_uint64) for name in ("ReadOperationCount", "WriteOperationCount",
                    "OtherOperationCount", "ReadTransferCount", "WriteTransferCount", "OtherTransferCount")]

    class ExtendedLimits(ctypes.Structure):
        _fields_ = [("BasicLimitInformation", BasicLimits), ("IoInfo", IoCounters),
                    ("ProcessMemoryLimit", ctypes.c_size_t), ("JobMemoryLimit", ctypes.c_size_t),
                    ("PeakProcessMemoryUsed", ctypes.c_size_t), ("PeakJobMemoryUsed", ctypes.c_size_t)]

    JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x2000
    JobObjectExtendedLimitInformation = 9
    PROCESS_SET_QUOTA_AND_TERMINATE = 0x0101
    kernel32.CreateJobObjectW.restype = wintypes.HANDLE
    kernel32.OpenProcess.restype = wintypes.HANDLE
    job = kernel32.CreateJobObjectW(None, None)
    if not job:
        log.warning("llama-server: no Job Object (error %s)", ctypes.get_last_error())
        return None
    info = ExtendedLimits()
    info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
    process = kernel32.OpenProcess(PROCESS_SET_QUOTA_AND_TERMINATE, False, pid)
    ok = bool(process) and kernel32.SetInformationJobObject(
        wintypes.HANDLE(job), JobObjectExtendedLimitInformation, ctypes.byref(info), ctypes.sizeof(info)
    ) and kernel32.AssignProcessToJobObject(wintypes.HANDLE(job), wintypes.HANDLE(process))
    if process:
        kernel32.CloseHandle(wintypes.HANDLE(process))
    if not ok:
        log.warning("llama-server: could not use a Job Object (error %s)", ctypes.get_last_error())
        kernel32.CloseHandle(wintypes.HANDLE(job))
        return None
    return job


class LlamaServerProcess:
    """One llama-server process that Core owns: start, restart for another model, stop."""

    def __init__(
        self,
        command: Sequence[str],
        models_dir: Path,
        *,
        port: int,
        num_ctx: int = 4096,
        startup_timeout_s: float = 180.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.command = list(command)  # the program (and, in tests, its interpreter)
        self.models_dir = Path(models_dir)
        self.port = port
        self.num_ctx = num_ctx
        self.startup_timeout_s = startup_timeout_s
        self.api_key = ""
        self.model: str | None = None
        self.problem: str | None = None  # why the last start failed, for /v1/status
        self.last_lines: collections.deque[str] = collections.deque(maxlen=20)
        self._proc: asyncio.subprocess.Process | None = None
        self._job: Any = None  # Windows Job Object that holds llama-server
        self._reader: asyncio.Task | None = None
        self._lock = asyncio.Lock()
        self._http = httpx.AsyncClient(base_url=f"http://127.0.0.1:{port}", transport=transport,
                                       trust_env=False, timeout=httpx.Timeout(2.0))

    @property
    def running(self) -> bool:
        return self._proc is not None and self._proc.returncode is None

    @property
    def pid(self) -> int | None:
        return self._proc.pid if self._proc else None

    def model_path(self, model: str) -> Path:
        return self.models_dir / MODEL_FILES.get(model, "")

    def available_models(self) -> set[str]:
        """The supported models whose GGUF file is in the models folder."""
        return {m for m in MODEL_FILES if self.model_path(m).is_file()}

    async def ensure(self, model: str) -> None:
        """Make sure llama-server runs with this model (starts or restarts it)."""
        async with self._lock:
            if self.running and self.model == model:
                return
            path = self.model_path(model)
            if model not in MODEL_FILES or not path.is_file():
                raise missing_model_file(model, self.models_dir)
            await self._stop()
            await self._start(model, path)

    async def _port_in_use(self) -> bool:
        """True when any program holds the port, HTTP or not. We try to take the port ourselves:
        if that fails for any reason, it counts as busy (fail closed). Quick and the same on
        Windows and Linux (a TCP connect to a closed port takes seconds on Windows)."""
        probe = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            if sys.platform == "win32":
                probe.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)  # no sharing with anyone
            else:
                probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)  # still fails next to any listener
            probe.bind(("127.0.0.1", self.port))
            return False
        except OSError:
            return True
        finally:
            probe.close()

    async def _start(self, model: str, path: Path) -> None:
        # A busy port is always refused. Core never stops or signals a process it did not start
        # itself in this run (a PID from earlier could belong to any program by now).
        if await self._port_in_use():
            self.problem = f"another program already uses port {self.port}"
            raise NovaError("runtime_error", 502, f"Port {self.port} is already used by another program. "
                            "Close it, or stop the old llama-server, and try again.", retryable=True)
        self.api_key = secrets.token_urlsafe(24)
        env = {k: v for k, v in os.environ.items() if k not in PROXY_VARIABLES}
        env["LLAMA_API_KEY"] = self.api_key  # not on the command line, so other programs can't read it there
        args = self.command + [
            "-m", str(path), "--alias", model, "--host", "127.0.0.1", "--port", str(self.port),
            "--jinja", "-c", str(self.num_ctx), "--no-webui", "--offline",
        ]
        flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
        self.last_lines.clear()
        try:
            self._proc = await asyncio.create_subprocess_exec(
                *args, stdin=asyncio.subprocess.DEVNULL, stdout=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.PIPE, env=env, creationflags=flags,
                preexec_fn=_end_with_parent if sys.platform.startswith("linux") else None,
            )
        except OSError as exc:
            self.problem = f"llama-server could not start ({type(exc).__name__})"
            raise NovaError("runtime_unavailable", 503, f"llama-server could not be started from {self.command[-1]}. "
                            "Run 'nova-core doctor'.", retryable=True) from None
        self._reader = asyncio.create_task(self._read_output(self._proc))
        if sys.platform == "win32":
            self._job = _kill_on_close_job(self._proc.pid)  # ends llama-server when Core ends, even when killed
        self.model = model
        log.info("llama-server started (pid %s, model %s)", self._proc.pid, model)
        deadline = time.monotonic() + self.startup_timeout_s
        while time.monotonic() < deadline:
            if self._proc.returncode is not None:
                code = self._proc.returncode
                await asyncio.sleep(0.1)  # let the last output lines arrive
                self.problem = f"llama-server stopped while loading the model (exit code {code})"
                log.warning("%s; last output: %s", self.problem, " | ".join(self.last_lines))
                self.model = None
                raise NovaError("runtime_error", 502, "llama-server stopped while loading the model. The model file "
                                "may be broken, or there is not enough memory. Run 'nova-core doctor'.",
                                retryable=True, details={"exit_code": code})
            try:
                r = await self._http.get("/health")
                if r.status_code == 200:
                    self.problem = None
                    return
            except httpx.HTTPError:
                pass
            await asyncio.sleep(0.25)
        self.problem = f"the model did not finish loading within {self.startup_timeout_s:g} s"
        await self._stop()
        raise NovaError("runtime_unavailable", 503, f"llama-server did not finish loading the model within "
                        f"{self.startup_timeout_s:g} seconds.", retryable=True)

    async def _read_output(self, proc: asyncio.subprocess.Process) -> None:
        """Keep the last lines of llama-server's output in memory (never written to disk)."""
        assert proc.stderr is not None
        while True:
            line = await proc.stderr.readline()
            if not line:
                return
            self.last_lines.append(line.decode("utf-8", "replace").rstrip()[:300])

    async def _stop(self) -> None:
        proc, self._proc = self._proc, None
        if proc is not None and proc.returncode is None:
            proc.terminate()
            try:
                await asyncio.wait_for(proc.wait(), timeout=5)
            except asyncio.TimeoutError:
                proc.kill()
                await proc.wait()
            log.info("llama-server stopped (pid %s)", proc.pid)
        if self._reader is not None:
            self._reader.cancel()
            self._reader = None
        if self._job is not None:
            import ctypes

            ctypes.WinDLL("kernel32").CloseHandle(ctypes.c_void_p(self._job))
            self._job = None
        self.model = None

    async def stop(self) -> None:
        async with self._lock:
            await self._stop()

    async def aclose(self) -> None:
        await self.stop()
        await self._http.aclose()


class LlamaCppClient:
    """ModelBackend for llama-server. With a process, Core manages llama-server itself."""

    def __init__(
        self,
        base_url: str,
        *,
        process: LlamaServerProcess | None = None,
        default_model: str = "qwen3:4b",
        api_key: str = "",
        connect_timeout_s: float = 3.0,
        inference_timeout_s: float = 120.0,
        max_retries: int = 1,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.process = process
        self.default_model = default_model
        self._api_key = api_key
        self.connect_timeout_s = connect_timeout_s
        self.inference_timeout_s = inference_timeout_s
        self.max_retries = max_retries
        self._start_task: asyncio.Task | None = None
        self._client = httpx.AsyncClient(
            base_url=base_url.rstrip("/"),
            transport=transport,
            trust_env=False,  # never route local model traffic through a proxy
            timeout=httpx.Timeout(inference_timeout_s, connect=connect_timeout_s),
        )

    def _headers(self) -> dict[str, str]:
        key = self.process.api_key if self.process else self._api_key
        return {"Authorization": f"Bearer {key}"} if key else {}

    def start_in_background(self) -> None:
        """Start llama-server with the default model while Core already answers /v1/status."""
        if self.process is not None and self._start_task is None:
            self._start_task = asyncio.create_task(self._start_default())

    async def _start_default(self) -> None:
        try:
            await self.process.ensure(self.default_model)
        except NovaError as exc:
            log.warning("llama-server not started: %s", exc.code)

    async def aclose(self) -> None:
        if self._start_task is not None and not self._start_task.done():
            self._start_task.cancel()
        if self.process is not None:
            await self.process.aclose()
        await self._client.aclose()

    async def probe(self) -> RuntimeProbe:
        installed = self.process.available_models() if self.process else set()
        if self.process is not None and not self.process.running:
            return RuntimeProbe(reachable=False, installed=installed, problem=self.process.problem or
                                ("starting" if self._start_task and not self._start_task.done() else "not running"))
        t = httpx.Timeout(self.connect_timeout_s)
        try:
            health = await self._client.get("/health", timeout=t)
        except httpx.HTTPError:
            return RuntimeProbe(reachable=False, installed=installed)
        if health.status_code == 503:
            return RuntimeProbe(reachable=False, installed=installed, problem="loading the model")
        if health.status_code != 200:
            return RuntimeProbe(reachable=False, installed=installed, problem=f"HTTP {health.status_code}")
        try:
            models = await self._client.get("/v1/models", timeout=t, headers=self._headers())
            if models.status_code == 401:
                return RuntimeProbe(reachable=False, installed=installed, problem="llama-server refused the key")
            data = _json_object(models).get("data")
            if not isinstance(data, list):
                raise _BadShape("'data' is not a list")
            loaded = {m.get("id") for m in data if isinstance(m, dict) and isinstance(m.get("id"), str)}
        except (httpx.HTTPError, _BadShape) as exc:
            log.warning("llama-server probe: unexpected response (%s)", type(exc).__name__)
            return RuntimeProbe(reachable=False, installed=installed, problem="unexpected response")
        version = None
        try:
            props = await self._client.get("/props", timeout=t, headers=self._headers())
            if props.status_code == 200 and isinstance(_json_object(props).get("build_info"), str):
                version = "llama.cpp " + _json_object(props)["build_info"]
        except (httpx.HTTPError, _BadShape):
            pass  # the version is only informative
        return RuntimeProbe(reachable=True, version=version, installed=installed | loaded, loaded=loaded)

    async def _served_models(self) -> set[str]:
        r = await self._client.get("/v1/models", headers=self._headers(), timeout=httpx.Timeout(self.connect_timeout_s))
        data = _json_object(r).get("data") if r.status_code == 200 else None
        return {m.get("id") for m in data if isinstance(m, dict)} if isinstance(data, list) else set()

    async def chat(
        self,
        model: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
    ) -> ModelReply:
        payload: dict[str, Any] = {
            "model": model,
            "messages": to_openai_messages(messages),
            "stream": False,
            "chat_template_kwargs": {"enable_thinking": False},  # Qwen3: no thinking, like "think": false in Ollama
        }
        if tools:
            payload["tools"] = tools
        started = time.monotonic()
        attempt = 0
        while True:
            try:
                if self.process is not None:
                    await self.process.ensure(model)  # starts it, or restarts it after a crash or for another model
                elif model not in await self._served_models():
                    raise model_missing(model, f"llama-server does not serve '{model}'. Start it with --alias {model}.")
                resp = await asyncio.wait_for(
                    self._client.post("/v1/chat/completions", json=payload, headers=self._headers()),
                    timeout=self.inference_timeout_s,
                )
                break
            except (httpx.ConnectError, httpx.ConnectTimeout):
                if attempt >= self.max_retries:
                    raise runtime_unavailable(NOT_RUNNING) from None
                attempt += 1
                log.warning("llama-server connect failed; retry %d/%d", attempt, self.max_retries)
                await asyncio.sleep(0.25 * attempt)
            except (asyncio.TimeoutError, httpx.TimeoutException):
                raise inference_timeout(self.inference_timeout_s) from None
            except httpx.HTTPError:
                raise NovaError(
                    "runtime_error", 502, "The connection to llama-server failed during inference.", retryable=True
                ) from None
            except _BadShape:
                raise unexpected_response("bad /v1/models answer") from None
        duration_ms = (time.monotonic() - started) * 1000
        if resp.status_code >= 400:
            raise _map_http_error(resp, model)
        try:
            data = _json_object(resp)
            content, calls = parse_completion(data)
        except _BadShape as exc:
            log.warning("llama-server chat: unexpected response (%s)", exc)
            raise unexpected_response(str(exc)) from None
        return ModelReply(
            content=content,
            tool_calls=calls,
            duration_ms=duration_ms,
            eval_count=_usage(data, "completion_tokens"),
            prompt_eval_count=_usage(data, "prompt_tokens"),
        )


def unexpected_response(detail: str) -> NovaError:
    return NovaError(
        "runtime_error",
        502,
        "llama-server answered in an unexpected format. Restart Nova-Core.",
        retryable=True,
        details={"problem": detail},
    )


def _map_http_error(resp: httpx.Response, model: str) -> NovaError:
    try:
        body = resp.json()
        err = body.get("error", "") if isinstance(body, dict) else resp.text
        text = str(err.get("message", "")) if isinstance(err, dict) else str(err)
    except (json.JSONDecodeError, UnicodeDecodeError):
        text = resp.text
    text = text[:200]
    lowered = text.lower()
    if resp.status_code == 503:
        return runtime_unavailable("llama-server is still loading the model. Try again in a moment.")
    if resp.status_code == 401:
        return NovaError("runtime_error", 502, "llama-server refused Nova-Core's key. Restart Nova-Core.", retryable=True)
    if resp.status_code == 404:
        return model_missing(model, f"llama-server does not serve '{model}'.")
    if "memory" in lowered or "alloc" in lowered:
        return NovaError(
            "insufficient_memory",
            503,
            "Not enough free memory for the model. Close other apps or use qwen3:1.7b.",
            retryable=True,
            details={"model": model},
        )
    if "context" in lowered or "exceed" in lowered:
        return NovaError("runtime_error", 502, "The chat is too long for the model's memory. Start a new chat.",
                         retryable=False)
    return NovaError("runtime_error", 502, f"llama-server error: {text}", retryable=True)
