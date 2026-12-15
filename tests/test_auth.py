import logging
import os

import httpx

from conftest import BASE_URL
from nova_core.auth import TokenStore, rotate_token
from nova_core.logging_setup import RedactFilter


def raw_client(app, **headers):
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url=BASE_URL, headers=headers)


async def test_health_is_public(app):
    async with raw_client(app) as c:
        r = await c.get("/v1/health")
    assert r.status_code == 200 and r.json() == {"status": "ok"}


async def test_missing_token_rejected(app):
    async with raw_client(app) as c:
        r = await c.get("/v1/status")
    assert r.status_code == 401
    assert r.json()["error"]["code"] == "unauthorized"


async def test_wrong_token_rejected(app):
    async with raw_client(app, Authorization="Bearer " + "x" * 43) as c:
        r = await c.post("/v1/chat", json={"mode": "work", "conversation_id": "a", "message": "hi"})
    assert r.status_code == 401


async def test_non_bearer_scheme_rejected(app):
    token = app.state.tokens.token
    async with raw_client(app, Authorization=f"Basic {token}") as c:
        r = await c.get("/v1/status")
    assert r.status_code == 401


async def test_valid_token_accepted(client):
    r = await client.get("/v1/status")
    assert r.status_code == 200


async def test_foreign_host_header_rejected(app):
    token = app.state.tokens.token
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://evil.example:8765",
        headers={"Authorization": f"Bearer {token}"},
    ) as c:
        r = await c.get("/v1/status")
    assert r.status_code == 403
    assert r.json()["error"]["code"] == "forbidden_host"


async def test_foreign_origin_rejected(client):
    r = await client.get("/v1/status", headers={"Origin": "https://evil.example"})
    assert r.status_code == 403
    assert r.json()["error"]["code"] == "forbidden_origin"


async def test_allowed_origin_gets_cors(client):
    r = await client.get("/v1/status", headers={"Origin": "tauri://localhost"})
    assert r.status_code == 200
    assert r.headers["access-control-allow-origin"] == "tauri://localhost"


async def test_preflight_for_allowed_origin(app):
    async with raw_client(app, Origin="tauri://localhost") as c:
        r = await c.options("/v1/chat")
    assert r.status_code == 204
    assert "Authorization" in r.headers["access-control-allow-headers"]


async def test_preflight_for_foreign_origin(app):
    async with raw_client(app, Origin="https://evil.example") as c:
        r = await c.options("/v1/chat")
    assert r.status_code == 403


def test_token_file_created_private(tmp_path):
    store = TokenStore(tmp_path / "token")
    assert len(store.token) >= 32
    if os.name != "nt":
        assert (tmp_path / "token").stat().st_mode & 0o077 == 0


def test_token_rotation_picked_up(tmp_path):
    store = TokenStore(tmp_path / "token")
    old = store.token
    new = rotate_token(tmp_path / "token")
    os.utime(tmp_path / "token", ns=(1, 1))  # make sure the mtime differs on coarse clocks
    assert store.token == new != old
    assert store.check(f"Bearer {new}") and not store.check(f"Bearer {old}")


def test_redact_filter_scrubs_tokens():
    f = RedactFilter(lambda: "s3cr3t-token-value")
    rec = logging.LogRecord("x", logging.INFO, __file__, 1, "auth=%s raw=%s", ("Bearer abc.def", "s3cr3t-token-value"), None)
    f.filter(rec)
    assert "abc.def" not in rec.getMessage()
    assert "s3cr3t-token-value" not in rec.getMessage()


async def test_logs_contain_no_token_or_chat_text(client, app, caplog):
    caplog.set_level(logging.INFO)
    secret_text = "my bank pin is 4321"
    await client.post("/v1/chat", json={"mode": "personal", "conversation_id": "p", "message": secret_text})
    joined = "\n".join(r.getMessage() for r in caplog.records)
    assert secret_text not in joined
    assert app.state.tokens.token not in joined


async def test_validation_errors_do_not_echo_input(client):
    r = await client.post("/v1/chat", json={"mode": "bogus", "conversation_id": "a", "message": "private words"})
    assert "private words" not in r.text
