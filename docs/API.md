# Nova-Core API v1

Base URL: `http://127.0.0.1:8765`. All bodies are JSON.

Every route except `GET /v1/health` needs `Authorization: Bearer <token>` (see SETUP.md).
Requests with a `Host` other than `127.0.0.1:8765` / `localhost:8765`, or an `Origin` that is
not in the allowlist, are refused with 403. You may send `X-Request-Id`; it is echoed back.

## Errors

All errors have the same shape:

```json
{
  "error": {"code": "model_missing", "message": "The model 'qwen3:4b' is not installed in Ollama. Run: ollama pull qwen3:4b",
            "retryable": false, "details": {"model": "qwen3:4b"}},
  "request_id": "b7804edc4f5f4a10839d49838376e158"
}
```

| HTTP | code | When | Retry? |
| --- | --- | --- | --- |
| 401 | `unauthorized` | Missing or wrong token | no |
| 403 | `forbidden_host`, `forbidden_origin` | Wrong Host header / Origin not allowed | no |
| 422 | `invalid_mode` | `mode` missing or not `work`/`personal` | no |
| 422 | `invalid_request` | Any other invalid field (details list the field, never your text) | no |
| 422 | `tool_result_mismatch` | Tool results do not match the pending calls one-to-one | no |
| 413 | `message_too_long`, `tool_result_too_large` | Over the limits in `/v1/status` | no |
| 409 | `conversation_busy` | Another request on this conversation is running | after it ends |
| 409 | `cancelled` | The request was cancelled; nothing saved | no |
| 409 | `conversation_reset` | Start fresh/delete happened while it ran; response discarded | no |
| 409 | `no_pending_tool_calls` | Tool results sent but nothing is waiting | no |
| 409 | `duplicate_request_id` | That `request_id` is already running | no |
| 503 | `runtime_unavailable` | Ollama not reachable (after 1 quick retry) | yes |
| 503 | `model_missing` | Model not pulled | after `ollama pull` |
| 503 | `insufficient_memory` | Ollama could not load the model | yes, or use 1.7B |
| 504 | `inference_timeout` | No answer within `inference_timeout_s` (default 120 s, never retried by Core) | yes |
| 502 | `runtime_error`, `empty_response` | Ollama failed, answered nothing, or answered in the wrong shape | yes |
| 500 | `internal_error` | A bug in Core; nothing was saved | yes |

A failed chat request never writes anything to history.

## GET /v1/health

No auth. Liveness only.

```json
{"status": "ok"}
```

## GET /v1/status

Readiness. `state` is `ready`, `runtime_unavailable` or `model_missing`.

```json
{
  "service": "nova-core",
  "core_version": "0.1.0",
  "api_version": "1",
  "state": "ready",
  "ready": true,
  "runtime": {"name": "ollama", "reachable": true, "version": "0.13.0"},
  // with NOVA_CORE_RUNTIME=llamacpp: {"name": "llamacpp", "reachable": true, "version": "llama.cpp b1234-abc"}
  "default_model": "qwen3:4b",
  "models": {"qwen3:4b": {"installed": true, "loaded": false},
             "qwen3:1.7b": {"installed": true, "loaded": false}},
  "modes": ["work", "personal"],
  "in_flight": 0,
  "uptime_s": 12.4,
  "limits": {"max_message_chars": 8000, "max_context_messages": 24, "max_context_chars": 12000,
             "max_tool_rounds": 4, "inference_timeout_s": 120.0, "max_retries": 1, "num_ctx": 4096},
  "cloud_fallback": false
}
```

## POST /v1/chat

Request: send exactly one of `message` or `tool_results`.

| Field | Required | Notes |
| --- | --- | --- |
| `mode` | yes | `"work"` or `"personal"` |
| `conversation_id` | yes | 1-128 chars of `A-Z a-z 0-9 _ . : -`. The same id in two modes is two separate conversations |
| `message` | one of | The user's text |
| `tool_results` | one of | Results for every pending tool call (see below) |
| `model` | no | `"qwen3:4b"` (default) or `"qwen3:1.7b"` |
| `language` | no | `"auto"` (default), `"en"`, `"nl"` or `"bg"` (auto: Cyrillic text is Bulgarian) |
| `request_id` | no | Your id for this request, so you can cancel it before it returns |

The context sent to the model is the last 24 messages / 12,000 characters of the
conversation, plus the Nova persona, the mode, and up to 20 memory notes of that mode.

### Plain chat

```json
POST /v1/chat
{"mode": "personal", "conversation_id": "day-2026-12-15", "message": "Hoi Nova, wat zal ik vanavond koken?",
 "request_id": "desk-001"}
```

```json
200 OK
{
  "request_id": "desk-001",
  "status": "completed",
  "mode": "personal",
  "conversation_id": "day-2026-12-15",
  "epoch": 0,
  "model": "qwen3:4b",
  "language": "nl",
  "message": {"role": "assistant", "content": "Wat dacht je van een snelle pasta met spinazie en feta?"},
  "tool_calls": [],
  "tool_round": 0,
  "tool_results": [],
  "rejected_tool_calls": [],
  "timings": {"total_ms": 2140.3, "model_ms": 2121.8}
}
```

`epoch` is the conversation's Start fresh counter. If the app has reset a conversation, it
should drop any response whose `epoch` is lower than the current one (Core already refuses to
save such a response, see `conversation_reset`).

### Tool round trip

1. The model asks for a tool. Core validates the call against the tool's schema and returns it.
   Nothing has run yet.

```json
POST /v1/chat
{"mode": "work", "conversation_id": "w-42", "message": "Remind me to call Sam tomorrow at 9"}
```

```json
200 OK
{
  "request_id": "6f1c...",
  "status": "tool_calls_required",
  "mode": "work", "conversation_id": "w-42", "epoch": 0, "model": "qwen3:4b", "language": "en",
  "message": null,
  "tool_calls": [
    {"id": "call_3b5a0e2f9c1d4e7a8b6c5d4e", "name": "create_reminder",
     "arguments": {"text": "Call Sam", "due": "2026-12-16T09:00:00"}}
  ],
  "tool_round": 1,
  "tool_results": [],
  "rejected_tool_calls": [],
  "timings": {"total_ms": 1890.0, "model_ms": 1874.2}
}
```

2. The desktop app asks the user, runs (or skips) each tool and sends one result per call id.
   `ok: true` needs `output`; `ok: false` needs `error`.

```json
POST /v1/chat
{"mode": "work", "conversation_id": "w-42",
 "tool_results": [{"tool_call_id": "call_3b5a0e2f9c1d4e7a8b6c5d4e", "name": "create_reminder",
                   "ok": true, "output": {"reminder_id": "r-881"}}]}
```

```json
200 OK
{
  "status": "completed",
  "message": {"role": "assistant", "content": "Done: I'll remind you to call Sam tomorrow at 9:00."},
  "tool_calls": [],
  "tool_round": 1,
  "tool_results": [{"tool_call_id": "call_3b5a0e2f9c1d4e7a8b6c5d4e", "name": "create_reminder", "ok": true}],
  ...
}
```

`tool_results` in the response is the verified outcome the app reported. Show success
in the UI from this list, not from the model's wording. If the user denied the tool:

```json
{"tool_results": [{"tool_call_id": "call_3b5a...", "ok": false, "error": "denied by user"}]}
```

Rules:
- Results must cover every pending call exactly once, in the same mode and conversation,
  otherwise `422 tool_result_mismatch` and the calls stay pending.
- At most 4 tool rounds per user message. After that the model is called without tools and
  told to report what did and did not happen.
- An invalid call from the model (unknown tool, bad arguments) is never sent to the app. Core
  tells the model it failed and lists it in `rejected_tool_calls`.
- Sending a new `message` while calls are pending records them as "not executed".

The current tools are listed by `GET /v1/tools`: `get_current_time`, `open_application`,
`create_reminder`.

### Desktop adapter contract

[`contract/desktop-tools.json`](../contract/desktop-tools.json) is the shared table of how the
Nova desktop app handles each Core tool call. Core's tests and the desktop app's tests both
read it.

| Core call | Desktop | Notes |
| --- | --- | --- |
| `open_application(name)` | `open_app(app)` | `name` is matched case-insensitively to `word`, `excel`, `powerpoint`, `outlook`, `teams` or `onedrive` (also "Microsoft Word", "Power Point"). Anything else: `ok: false`, nothing opened. |
| `create_reminder(text, due)` | `add_reminder(text, when)` | `when` is local `YYYY-MM-DDTHH:MM`. A `due` with `Z` or an offset is converted to the PC's time zone; without one it is already local; a date alone means 09:00. |
| `get_current_time(timezone?)` | answered by the app itself | `{"local_time", "timezone", "weekday"}`; an unknown zone is `ok: false`. Read-only, no approval needed. |

Outcomes: a desktop result text that starts with `Error` is sent as `ok: false` with that text;
anything else as `ok: true, output: {"result": text}`. A call skipped because the user pressed
Stop is `ok: false, error: "not executed: stopped by the user"`.

### Unexpected answers from Ollama

If Ollama (or something else on its port) answers with JSON of the wrong shape, for example
`[]`, `/v1/status` reports `ready: false`, `state: "runtime_unavailable"` and a short
`runtime.problem`, and `/v1/chat` returns `502 runtime_error` with `details.problem`. Nothing is
saved, pending tool calls stay pending, and both recover as soon as Ollama answers normally.
Any other unexpected failure returns `500 internal_error` in the usual error shape.

### Timeout

```json
504
{"error": {"code": "inference_timeout", "message": "The local model did not answer within 120 seconds.",
           "retryable": true, "details": {"timeout_s": 120.0}}, "request_id": "desk-002"}
```

## POST /v1/chat/cancel

```json
POST /v1/chat/cancel
{"request_id": "desk-001"}
```

```json
{"request_id": "desk-001", "cancelled": true}
```

The original `/v1/chat` call then returns `409 cancelled` and nothing is saved.
`cancelled: false` means it was not running (already finished or unknown id).

## Conversations

| Method and path | Does |
| --- | --- |
| `GET /v1/conversations/{mode}` | List conversations of that mode that have messages |
| `GET /v1/conversations/{mode}/{id}` | `epoch`, `messages`, `pending_tool_calls` |
| `POST /v1/conversations/{mode}/{id}/reset` | Start fresh: delete messages, bump `epoch`, cancel running requests |
| `DELETE /v1/conversations/{mode}/{id}` | Delete the conversation's content (same effect as reset) |
| `POST /v1/modes/{mode}/reset` | Delete all history and memory of one mode |

```json
POST /v1/conversations/work/w-42/reset
{"mode": "work", "conversation_id": "w-42", "epoch": 1, "cancelled_requests": 0}
```

## Memory (per mode)

| Method and path | Body / query |
| --- | --- |
| `GET /v1/memory?mode=work` | |
| `POST /v1/memory` | `{"mode": "work", "content": "Manager is Priya"}` (max 500 chars) |
| `DELETE /v1/memory/{id}?mode=work` | 404 if that id is not in that mode |

## GET /v1/tools

The tool schemas Core offers the model.

## POST /v1/shutdown

Stops the server cleanly (used by `nova-core stop`). Returns `202 {"stopping": true}`.
