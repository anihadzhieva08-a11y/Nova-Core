# Nova-Core setup (Windows)

This guide is for Windows 10/11. Linux and macOS work the same way with the
shell commands adjusted.

## Requirements

| Item | Version / note |
| --- | --- |
| Python | 3.11, 3.12 or 3.13 (64-bit) from python.org; tick "Add to PATH" |
| Ollama for Windows | 0.9 or newer (needs the `think` option and tool calls). Check with `ollama --version` |
| Model | `qwen3:4b` (about 2.6 GB). Optional: `qwen3:1.7b` (about 1.4 GB) |
| Target hardware | 16 GB RAM, NVIDIA RTX 3050 6 GB. qwen3:4b fits fully in 6 GB VRAM at the default 4096-token context |

Python packages (installed by the script): fastapi, uvicorn, httpx, pydantic.
Exact ranges are in `pyproject.toml`.

## Install

```powershell
# 1. Models (uses the weights Ollama already has, downloads only if missing)
ollama pull qwen3:4b
ollama pull qwen3:1.7b        # optional

# 2. Nova-Core, from the repo folder
powershell -ExecutionPolicy Bypass -File scripts\install.ps1
```

## First launch

```powershell
.\.venv\Scripts\nova-core.exe serve
```

On first launch Nova-Core creates its data folder `%LOCALAPPDATA%\NovaCore\`:

| File | What it is |
| --- | --- |
| `token` | The API token (random, 43 characters). Only your Windows user can read this folder |
| `nova-core.db` | Chat history and memory (SQLite) |
| `logs\nova-core.log` | Metadata-only log (no chat text, no token), rotated at 1 MB, 3 kept |

None of these are inside the repo, and `.gitignore` also blocks `*.db`, `token`, model files and logs.

## Token provisioning

- The desktop app reads the token from `%LOCALAPPDATA%\NovaCore\token` and sends
  `Authorization: Bearer <token>` with every request except `/v1/health`.
- `nova-core token path` prints where it is; `nova-core token show` prints it.
- `nova-core token rotate` writes a new one. A running server picks it up on the next
  request; the desktop app must re-read the file.
- Never paste the token into issues, logs or chats.

## Health and readiness

```powershell
nova-core status          # exit code 0 = ready, 1 = not running, 2 = running but not ready
curl.exe http://127.0.0.1:8765/v1/health
```

`/v1/status` reports `state`:

| state | Meaning | Fix |
| --- | --- | --- |
| `ready` | Ollama reachable, default model installed | |
| `runtime_unavailable` | Ollama is not running, or something else answers on its port (`runtime.problem` says what) | Start Ollama from the Start menu; close the other program |
| `model_missing` | Default model not pulled | `ollama pull qwen3:4b` |

### One check for everything: `nova-core doctor`

With Nova-Core running in another window:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\check.ps1     # = nova-core doctor --chat
```

It prints `[ OK ]`, `[FAIL]` (with a "Fix:" line) or `[SKIP]` for: Python version, the token
file, Ollama, each model, Nova-Core itself and its API version, and with `--chat` one real
test chat and one tool round trip (with timings). The test chat is deleted afterwards.
It never prints the token or any chat text. Exit code 0 means everything passed.

`models.<name>.loaded` tells whether the model is already in memory. The first chat after a
cold start can take noticeably longer while Ollama loads it.

## Shutdown and restart

- Stop: `nova-core stop` (asks the running server to exit cleanly), or Ctrl+C in its window.
  In-flight requests are cancelled and nothing partial is saved.
- Restart: run `nova-core serve` again. History, memory and Start fresh resets persist.
- Port 8765 busy: another Nova-Core is probably running. `nova-core status` tells you.

## Settings (environment variables)

| Variable | Default | Notes |
| --- | --- | --- |
| `NOVA_CORE_MODEL` | `qwen3:4b` | Or `qwen3:1.7b` for lower memory use |
| `NOVA_CORE_DATA_DIR` | `%LOCALAPPDATA%\NovaCore` | |
| `NOVA_CORE_OLLAMA_URL` | `http://127.0.0.1:11434` | Must be loopback; remote URLs are refused |
| `NOVA_CORE_ALLOWED_ORIGINS` | empty | Comma list, e.g. `tauri://localhost`. Requests with any other Origin are refused |
| `NOVA_CORE_INFERENCE_TIMEOUT` | `120` | Seconds per model call |
| `NOVA_CORE_NUM_CTX` | `4096` | Context tokens; raising it costs VRAM |
| `NOVA_CORE_RUNTIME` | `ollama` | `llamacpp` runs the model with llama.cpp's `llama-server` instead (opt-in, see below) |
| `NOVA_CORE_LLAMA_SERVER` | empty | Full path of `llama-server.exe`. Set: Core starts and stops it. Empty: Core uses one already running |
| `NOVA_CORE_LLAMA_URL` | `http://127.0.0.1:8766` | Where llama-server listens. Must be loopback |
| `NOVA_CORE_MODELS_DIR` | `%LOCALAPPDATA%\NovaCore\models` | Holds `Qwen3-4B-Q4_K_M.gguf` (and optional `Qwen3-1.7B-Q8_0.gguf`) |
| `NOVA_CORE_LLAMA_STARTUP_TIMEOUT` | `180` | Seconds to wait for llama-server to load the model |

The bind address `127.0.0.1:8765` is fixed in code.

### llama.cpp runtime (opt-in, not yet tested on Windows)

With `NOVA_CORE_RUNTIME=llamacpp` Nova-Core needs no Ollama. When Core starts it
starts `llama-server` with the default model on `127.0.0.1:8766`, with
`--offline` (no downloads), `--no-webui` and a new random API key each time
(passed in the environment, never on the command line). `/v1/status` says
`runtime.name: "llamacpp"` and `problem: "loading the model"` until it is ready.
A crashed llama-server is started again on the next chat; asking for the other
model restarts it with that file; `nova-core stop` stops it too. llama-server
is tied to Core: on Windows it runs in a Job Object and on Linux it gets a
parent-death signal, so it also ends when Core is killed. A port used by
another program is refused, never shared, and Core never signals a process it
did not start itself (no PID files).

Install it with one command (online once; Ollama stays the default):

```powershell
.\.venv\Scripts\nova-core.exe setup --engine llamacpp          # CPU build + qwen3:4b
.\.venv\Scripts\nova-core.exe setup --engine llamacpp --gpu    # Vulkan build (graphics card)
.\.venv\Scripts\nova-core.exe setup --engine llamacpp --light  # also qwen3:1.7b
```

It downloads llama.cpp build `b12939` from GitHub and the official Qwen GGUF from
Hugging Face (at a fixed commit), and uses a file only when its size and SHA-256
match `src/nova_core/pins.py`. A failed, interrupted or wrong download is
deleted and changes nothing: a working install stays as it was, and running the
setup again continues. It needs about 2.6 GB of free space. Then set
`NOVA_CORE_RUNTIME=llamacpp` and start Nova-Core again; `NOVA_CORE_LLAMA_SERVER`
is not needed after setup. Licences: llama.cpp MIT, Qwen3 GGUF Apache-2.0.
`nova-core doctor` checks the program and the model files.

## Version compatibility

- `core_version` (now 0.1.0) follows semver. `api_version` is `1` and every route is under `/v1`.
- Within API v1, changes are additive only: new optional request fields, new response fields,
  new error codes. Clients must ignore unknown response fields.
- A breaking change ships as `/v2` alongside `/v1` for at least one minor release.
- Every response carries `X-Nova-Api-Version`. The desktop app should check
  `GET /v1/status` → `api_version == "1"` on start.
- The database has a `schema_version` (now 1) in its `meta` table for future migrations.

## Upgrade and rollback

Upgrade:

```powershell
nova-core stop
Copy-Item "$env:LOCALAPPDATA\NovaCore\nova-core.db" "$env:LOCALAPPDATA\NovaCore\nova-core.db.bak"
git pull
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
nova-core serve
```

Rollback to a previous version:

```powershell
nova-core stop
git checkout <previous-tag-or-commit>
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
# only if the new version changed the database:
Copy-Item "$env:LOCALAPPDATA\NovaCore\nova-core.db.bak" "$env:LOCALAPPDATA\NovaCore\nova-core.db" -Force
nova-core serve
```

Full uninstall: stop Nova-Core, delete the repo folder and `%LOCALAPPDATA%\NovaCore`
(this deletes all history and memory).

## Privacy

- Chats go only to Ollama on 127.0.0.1. There is no cloud fallback, and the Ollama URL
  cannot point anywhere else. Proxy environment variables are ignored for model traffic.
- Nothing is used for training.
- Logs contain request ids, routes, status codes, model names and timings only.
- Deleting a conversation, Start fresh and mode reset remove the text from the database;
  a mode reset also vacuums the file.
