# Changelog

All notable changes to Nova-Core. Versions follow [Semantic Versioning](https://semver.org/);
the HTTP API has its own major version (`/v1`).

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
