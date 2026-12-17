# Changelog

All notable changes to Nova-Core. Versions follow [Semantic Versioning](https://semver.org/);
the HTTP API has its own major version (`/v1`).

## [0.1.16] - unreleased

### Fixed
- `/v1/status` no longer says "runtime_unavailable" while the llama.cpp engine is busy answering
  a chat. On a slow CPU its health check can time out mid-answer; Nova then thought the brain was
  off and the document fill-in stopped with "Turn on my AI brain". Status now stays ready with
  `runtime.problem` "busy answering a chat" when a chat is in flight and the probe found no other
  problem. With nothing in flight it still reports the runtime as unavailable.
- Model comparison workflow installs exactly the compared models (`--models`).

## [0.1.15] - unreleased

### Added
- Model `qwen3:1.7b-q4`: the same small Qwen3 model as a 4-bit Q4_K_M file (1.28 GB, Apache-2.0,
  from ggml-org at a fixed commit, size and SHA-256 pinned). It is the model that fits inside
  Nova's planned offline installer (one file must stay under 2 GiB). llama.cpp runtime only.
- `nova-core setup --engine llamacpp --models qwen3:1.7b-q4`: install exactly these pinned models.
  Defaults are unchanged (Ollama, qwen3:4b).

## [0.1.14] - unreleased

### Fixed
- Model comparison: a reply that is only an answer every language writes the same way ("Au", "7")
  is now "ambiguous", also in Bulgarian. Run 3 counted Qwen3-4B's "Au" for the gold symbol as the
  wrong language. Tooling only; no change to Core itself.

## [0.1.13] - unreleased

### Fixed
- Language check: "is" is an everyday word in Dutch too, so it now counts for both languages
  (like "we"). "Dit is goed" and "Mijn kat is ziek" were detected as English (a tie fell back to
  English); now they are Dutch. "This is good" stays English.
- Model comparison (ChatGPT's QA): the reply language now has three outcomes. Confirmed = the reply
  shows the asked language (everyday words, or an answer word only that language uses, like
  "zeven"); ambiguous = nothing tells ("Rome.", "7."); wrong = clearly another language, a
  Bulgarian reply without Cyrillic, or Russian/Ukrainian-only letters. Before, a one-word answer
  like "Yellow." counted as "in language" for every language. The run log is now printed as UTF-8
  (run 2 crashed printing a Cyrillic miss on the Windows console).

## [0.1.12] - unreleased

### Fixed
- Model comparison: a short answer without everyday words ("Zeven.", "Rome.") was counted as the
  wrong language (Core's check falls back to English). Now only a reply that is clearly another
  language counts as wrong. Every miss is also printed in the run log (the report artifact can't
  always be downloaded). Tooling only; no change to Core itself.

## [0.1.11] - unreleased

### Added
- Model comparison (ChatGPT's ask): `.github/workflows/model-eval.yml` (started by hand only) and
  `scripts/eval_models.py` ask the held-out questions in `evals/heldout.json` (10 facts in
  English, Dutch and Bulgarian, never used in other tests) several times per model, each in a new
  chat, and report accuracy, reply language (also Russian/Ukrainian-only letters in Bulgarian),
  latency and llama-server peak RAM per model and language. A measurement, not a gate. No change
  to Core itself.

## [0.1.10] - unreleased

### Fixed
- Bulgarian commands with Latin product names (ChatGPT's QA): "Отвори Microsoft Teams" counted as
  English, because it has more Latin than Cyrillic letters. Now Core compares the number of
  Cyrillic words with English/Dutch everyday words, so product names don't count. English and
  Dutch sentences with one Cyrillic name ("call Иван tomorrow") stay English/Dutch.

## [0.1.9] - unreleased

### Added
- `.github/workflows/live-windows.yml` (ChatGPT's ask): a real CPU-only Qwen3-4B chat on a clean
  Windows runner with no Ollama. Core data lives in a temporary folder; `nova-core setup --engine
  llamacpp` downloads the pinned files; then Windows Firewall blocks all non-loopback outbound
  traffic of Python, nova-core and llama-server (the block is proven before the model starts);
  `scripts/smoke_live.py` runs the live checks; Core stops and no llama-server may be left.
  This is a CI check, not the desktop QA with the Nova app on a real PC.
- `scripts/smoke_live.py`: a Bulgarian chat check (answer must use Cyrillic) and a cancel check
  (a running answer is cancelled: 409 `cancelled`, nothing saved, the next chat still works).

### Fixed
- `nova-core setup`: an interrupted or stalled download (timeout, dropped connection) is tried
  again, 3 tries in all, each from the start and still checked by size and SHA-256. Found by the
  first live Windows run: github.com gave a 60 s ReadTimeout for the llama.cpp zip right after
  the model download. Setup output is now flushed line by line.

## [0.1.8] - unreleased

### Fixed
- Bulgarian (found by the live Windows check with the real Qwen3-4B): Core only knew English and
  Dutch, so a Bulgarian message was treated as English and the model was told "Always reply in
  English". Now text with more Cyrillic than Latin letters is Bulgarian (`language: "bg"`), the
  model is told to reply in Bulgarian, and `"bg"` can also be chosen in the chat request.

## [0.1.7] - unreleased

### Fixed
- `nova-core setup` (ChatGPT's QA): when the engine in place was damaged and a complete, checked
  backup (`.old-*`, left by an interrupted clean-up) was still there, the setup deleted that backup
  before downloading; if the new folder then could not be moved in, the damaged files came back.
  Now a checked backup is put in place first (no download needed), and only an invalid backup is
  ever deleted.

## [0.1.6] - unreleased

### Fixed
- `nova-core setup` repair (ChatGPT's QA): when putting a new llama.cpp folder in place failed (for
  example PermissionError because a file is in use), the previous engine stayed in `.old-*` and
  Core found no llama-server. Now the previous engine is moved back and the setup says so.
- A setup that was stopped in the middle of a swap is recovered first on the next run (the old
  engine is put back, or the new one kept), before any backup is deleted.
- The engine marker now holds the SHA-256 of every unpacked file, so a damaged or missing
  `llama-server.exe` or DLL is repaired even when the marker still names the right build.

## [0.1.5] - unreleased

### Added
- `nova-core setup --engine llamacpp [--gpu] [--light]`: downloads llama.cpp build b12939 (Windows
  x64, CPU or Vulkan) and the official Qwen3 GGUF (4B, optional 1.7B) at fixed commits, and uses a
  file only when its size and SHA-256 match `src/nova_core/pins.py`. Downloads go to `.part` files
  and the engine is unpacked next to the old one, so a failed, interrupted or wrong download changes
  nothing; zip entries outside the folder, redirects to other hosts or plain http, and low disk space
  are refused. It does not switch the runtime: Ollama stays the default.
- With `NOVA_CORE_RUNTIME=llamacpp`, Core uses the llama-server that setup installed
  (`engine/installed.json`); `nova-core doctor` checks it.
- `.github/workflows/verify-pins.yml` downloads every pinned file from its official source and checks
  it whenever the pins change. The Qwen3-4B hash matches Hugging Face's own record.

## [0.1.4] - unreleased

### Fixed
- llama.cpp runtime start-up (ChatGPT's QA): the "is port 8766 free?" check no longer asks HTTP
  `/health`. Core tries to take the port itself (a socket bind, exclusive on Windows); if that fails
  for any reason the port counts as busy. A program that accepts connections but does not speak
  HTTP (or stays silent) now also blocks the start. No llama-server is started and nothing is signalled.

## [0.1.3] - unreleased

### Fixed
- llama.cpp runtime start-up (ChatGPT's QA): Core no longer reads a PID file and signals that PID
  when port 8766 is busy. A PID from an earlier run can belong to any program by now. A busy port
  is now always refused without signalling anything.
- llama-server no longer outlives a killed Core: it runs in a Windows Job Object that ends it when
  Core's handle closes, and on Linux it gets a parent-death signal. Tested by killing a Core process
  hard on both systems.

## [0.1.2] - unreleased

### Added
- Opt-in llama.cpp runtime (`NOVA_CORE_RUNTIME=llamacpp`): Nova-Core runs the model with
  `llama-server` instead of Ollama. Ollama stays the default until the Windows check is done.
  - Core starts `llama-server` itself (`NOVA_CORE_LLAMA_SERVER`) on `127.0.0.1:8766` with
    `--offline`, `--no-webui`, `--jinja` and a new random API key per start (in the environment,
    not on the command line), restarts it after a crash or for the other model and stops it with
    Core. A port used by another program is refused.
  - Same API and errors as with Ollama: `model_missing` names the missing GGUF file, a broken model
    file gives `runtime_error` with the exit code, plus `runtime_unavailable` while loading,
    `inference_timeout` and `insufficient_memory`. Qwen3 runs without thinking (`enable_thinking: false`).
  - `/v1/status` shows `runtime.name` (`ollama` or `llamacpp`); `nova-core doctor` checks
    `llama-server` and the model files for this runtime.
  - Tested with `tests/fake_llama_server.py` (a fake llama-server process), not yet with real
    llama.cpp and Qwen on Windows.

## [0.1.1] - unreleased

### Fixed
- Ollama answering valid JSON of the wrong shape (for example `[]`) no longer gives an unhandled
  HTTP 500: `/v1/status` reports not ready with `runtime.problem`, `/v1/chat` returns a structured
  `502 runtime_error`, nothing is saved, and both recover when Ollama answers normally.
- Any other unexpected failure returns `500 internal_error` in the documented error shape.

### Added
- `contract/desktop-tools.json`: the desktop tool adapter contract (open_application -> open_app,
  create_reminder -> add_reminder with time zone conversion, get_current_time answered by the app),
  tested on both sides.
- `nova-core doctor [--chat]` and `scripts/check.ps1`: one plain check of Python, token, Ollama,
  models, the service and (with `--chat`) a real chat and tool round trip, with a fix for each problem.
- `open_application` tells the model which apps Nova can open.

## [0.1.0] - unreleased

First standalone version of the Core backend.

### Added
- Local service on `127.0.0.1:8765` only (fixed; not configurable), started with `nova-core serve`,
  stopped with `nova-core stop` or Ctrl+C.
- Per-user bearer token, created on first launch in the user's data folder
  (`%LOCALAPPDATA%\NovaCore\token` on Windows), rotatable without restart.
- Host header check (DNS rebinding) and an origin allowlist (empty by default).
- `GET /v1/health` (liveness, no auth) and `GET /v1/status` (readiness: runtime, models, limits).
- `POST /v1/chat` with required `mode` (`work`/`personal`) and `conversation_id`, Qwen3 4B default
  and 1.7B option, Nova persona, English/Dutch language handling.
- Distinct errors for missing runtime, missing model, insufficient memory, inference timeout,
  cancellation and late responses after a reset.
- `POST /v1/chat/cancel` and cancellation of in-flight requests on Start fresh.
- SQLite storage isolated by mode; Start fresh (`/reset`), delete, and full per-mode wipe,
  persistent across restarts; late responses from before a reset are never saved.
- Per-mode memory notes (`/v1/memory`).
- Structured tool calls returned to the desktop app, validated against a schema, with result
  matching, a bounded loop (4 rounds) and honest handling of failed or skipped tools. Mock tool set.
- Mock test suite, opt-in live Ollama tests, `scripts/smoke_live.py`, CI on Windows and Ubuntu.
