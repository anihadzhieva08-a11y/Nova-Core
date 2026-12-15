import asyncio

from conftest import FakeBackend, make_client, reply, send
from nova_core.app import create_app
from nova_core.storage import Message, Store


async def test_start_fresh_clears_history_and_bumps_epoch(client, backend):
    await send(client, message="Remember the word pineapple")
    r = await client.post("/v1/conversations/work/c1/reset")
    assert r.json()["epoch"] == 1
    conv = (await client.get("/v1/conversations/work/c1")).json()
    assert conv["messages"] == [] and conv["epoch"] == 1
    r = await send(client, message="What word?")
    assert r.json()["epoch"] == 1
    assert "pineapple" not in backend.last_text()


async def test_start_fresh_survives_restart(settings):
    backend = FakeBackend()
    app1 = create_app(settings, backend=backend)
    async with make_client(app1) as c:
        await send(c, message="secret plan alpha")
        await c.post("/v1/conversations/work/c1/reset")
    app1.state.store.close()

    backend2 = FakeBackend()
    app2 = create_app(settings, backend=backend2)  # simulated restart, same data folder
    async with make_client(app2) as c:
        conv = (await c.get("/v1/conversations/work/c1")).json()
        assert conv["epoch"] == 1 and conv["messages"] == []
        await send(c, message="continue")
        assert "secret plan alpha" not in backend2.last_text()
    app2.state.store.close()


async def test_history_survives_restart(settings):
    app1 = create_app(settings, backend=FakeBackend())
    async with make_client(app1) as c:
        await send(c, mode="personal", cid="keep", message="note one")
    app1.state.store.close()
    app2 = create_app(settings, backend=FakeBackend())
    async with make_client(app2) as c:
        msgs = (await c.get("/v1/conversations/personal/keep")).json()["messages"]
    assert [m["content"] for m in msgs][:1] == ["note one"]
    app2.state.store.close()


async def test_late_response_after_reset_is_discarded(client, backend, app):
    backend.delay = 0.3
    backend.queue(reply("late answer"))
    task = asyncio.create_task(send(client, message="slow question"))
    await asyncio.wait_for(backend.started.wait(), 2)
    r = await client.post("/v1/conversations/work/c1/reset")
    assert r.json()["cancelled_requests"] == 1
    late = await task
    assert late.status_code == 409
    assert late.json()["error"]["code"] == "conversation_reset"
    conv = (await client.get("/v1/conversations/work/c1")).json()
    assert conv["messages"] == [] and conv["epoch"] == 1


async def test_store_rejects_commit_for_old_epoch_even_after_restart(tmp_path):
    path = tmp_path / "db.sqlite"
    s1 = Store(path)
    epoch = s1.ensure_conversation("work", "c")
    s1.reset_conversation("work", "c")
    s1.close()
    s2 = Store(path)  # restart
    assert s2.commit_turn("work", "c", epoch, [Message("user", "late")]) is False
    assert s2.history("work", "c", s2.current_epoch("work", "c")) == []
    s2.close()


async def test_delete_conversation(client):
    await send(client, cid="gone", message="delete me")
    r = await client.delete("/v1/conversations/work/gone")
    assert r.json()["deleted"] is True
    assert (await client.get("/v1/conversations/work/gone")).json()["messages"] == []
    assert (await client.get("/v1/conversations/work")).json()["conversations"] == []


async def test_reset_mode_wipes_only_that_mode(client, app, settings):
    await send(client, mode="work", cid="a", message="work text")
    await send(client, mode="personal", cid="a", message="personal text")
    await client.post("/v1/memory", json={"mode": "work", "content": "work fact"})
    await client.post("/v1/memory", json={"mode": "personal", "content": "personal fact"})
    r = await client.post("/v1/modes/work/reset")
    assert r.status_code == 200 and r.json()["conversations_reset"] == 1
    assert (await client.get("/v1/conversations/work/a")).json()["messages"] == []
    assert (await client.get("/v1/memory", params={"mode": "work"})).json()["memories"] == []
    assert len((await client.get("/v1/conversations/personal/a")).json()["messages"]) == 2
    assert len((await client.get("/v1/memory", params={"mode": "personal"})).json()["memories"]) == 1
    # deleted text is not left in the database file
    app.state.store.close()
    raw = settings.db_path.read_bytes()
    assert b"work text" not in raw and b"work fact" not in raw
