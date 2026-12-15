# Nova-Core

Independent AI intelligence and backend system for Nova.

Nova-Core is a small local service that the Nova desktop app talks to. It runs
Nova's model through a local [Ollama](https://ollama.com) (Qwen3 4B by default,
Qwen3 1.7B optional), keeps Work and Personal history apart, and hands tool
requests to the desktop app for permission. Everything stays on the computer.

- Listens only on `127.0.0.1:8765`, with a per-user bearer token
- `GET /v1/status`, `POST /v1/chat`, cancellation, Start fresh, per-mode memory
- No cloud fallback, no training on chats, no chat text in logs
- Windows-first, also runs on Linux and macOS

| Doc | What it covers |
| --- | --- |
| [docs/SETUP.md](docs/SETUP.md) | Install, first launch, stop/restart, token, health, upgrade and rollback |
| [docs/API.md](docs/API.md) | The v1 API with request and response examples |
| [docs/TESTING.md](docs/TESTING.md) | Mock and live test commands, and how to report results |
| [CHANGELOG.md](CHANGELOG.md) | Release notes |

Quick start (Windows PowerShell, from the repo folder):

```powershell
ollama pull qwen3:4b
powershell -ExecutionPolicy Bypass -File scripts\install.ps1
.\.venv\Scripts\nova-core.exe serve
```
