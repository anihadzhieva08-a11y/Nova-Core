# Testing Nova-Core

There are two kinds of results, always reported separately:

- **Mock**: the full automated suite. A fake model backend stands in for Ollama, so it runs
  anywhere (including CI) and is deterministic. It proves the contract, not model quality.
- **Live**: real Ollama with real Qwen3 weights on real hardware. Needs a machine with the
  models pulled. CI runners have no GPU and no models, so live results only come from a
  manual run.

## Mock suite

```powershell
.\.venv\Scripts\python.exe -m pytest -v -rs
```

Covers: auth (token, host, origin, CORS, rotation, log redaction), required and invalid
modes and ids, mode isolation with identical conversation ids (history and memory), Start
fresh and delete (including across a simulated restart and a late response arriving after
a reset), per-mode wipe, missing runtime, missing model, insufficient memory, timeouts
(no retry), connection retry limit and recovery, cancellation, busy conversations, chat
round trip, context limits, English/Dutch handling, and the tool round trip (validation,
result matching, bounded loop, failed and superseded tools).

The live tests in `tests/test_live.py` are reported as **skipped** in this run.

CI (`.github/workflows/ci.yml`) runs the mock suite on Windows and Ubuntu with Python 3.11,
3.12 and 3.13, then starts the real server, checks `/v1/health`, checks that
`nova-core status` reports "not ready" (no Ollama), and stops it.

## Quick live check (Windows)

```powershell
powershell -ExecutionPolicy Bypass -File scripts\check.ps1
```

Runs `nova-core doctor --chat` against the running service: every problem comes with a fix.
Paste its output into the issue (it has no token and no chat text).

## Live tests

With Ollama running and the models pulled:

```powershell
$env:NOVA_LIVE_OLLAMA = "1"
$env:NOVA_LIVE_MODELS = "qwen3:4b,qwen3:1.7b"
.\.venv\Scripts\python.exe -m pytest -m live -v -rs
```

End-to-end smoke against the running service, with timings and hardware info:

```powershell
# window 1
.\.venv\Scripts\nova-core.exe serve
# window 2
.\.venv\Scripts\python.exe scripts\smoke_live.py --models qwen3:4b,qwen3:1.7b --out smoke-report.json
```

`smoke-report.json` has pass/fail per check, cold and warm response times per model, OS, CPU,
RAM, and GPU name and VRAM use (from `nvidia-smi` if present). It contains no chat text and
no token, so it is safe to attach to an issue. If `nvidia-smi` is not found, the report says
VRAM was not measured.

The smoke also runs with llama.cpp instead of Ollama (`$env:NOVA_CORE_RUNTIME = "llamacpp"`
after `nova-core setup --engine llamacpp`). It checks English (cold and warm), Dutch,
Bulgarian (Cyrillic answer), mode isolation, a tool round trip, Start fresh, and cancel.

## Live CPU check in CI (Windows, no Ollama)

`.github/workflows/live-windows.yml` runs on a clean `windows-latest` runner (CPU only, no
Ollama) when the llama.cpp, setup, engine or smoke files change, or by hand (Actions > Live CPU
check > Run workflow). It installs the pinned CPU llama.cpp and Qwen3-4B into a temporary data
folder, blocks every non-loopback outbound connection of Python, nova-core and llama-server with
Windows Firewall (and proves the block first), runs `scripts/smoke_live.py`, stops Core, and fails
if a llama-server is left running. The report is uploaded as the `live-report-windows-cpu`
artifact. This is **Live (CI runner)**: it does not replace the desktop QA on a real PC with
the Nova app.

## Model comparison in CI (Windows, held-out questions)

`.github/workflows/model-eval.yml` runs only when started by hand (Actions > "Model comparison" >
Run workflow; inputs: models, repeats). On a clean Windows runner (CPU only, no Ollama, outbound
blocked like the live check) it installs the pinned engine and both pinned Qwen3 models, then
`scripts/eval_models.py` asks every question of `evals/heldout.json` `repeats` times per model and
language, each in a new chat. The run page shows a table (right, in language, median and slowest
answer, first answer with model load, peak RAM); `eval-report.json` (artifact) lists every miss.
Only made-up public questions are used. Another model can only be compared after it is pinned
(SHA-256 measured by `verify-pins.yml`) and its license is checked.

## Reporting results

For each run, post: the commit SHA, the exact command, passed/failed/skipped counts, and the
relevant log lines with private data removed. Label each block **Mock** or **Live**, and for
live runs include the hardware section of `smoke-report.json`. Say explicitly when a test
target (for example the RTX 3050 machine) was not available.
