from conftest import reply, send


async def test_same_id_in_both_modes_is_isolated(client, backend):
    backend.queue(reply("noted (work)"), reply("noted (personal)"))
    await send(client, mode="work", cid="shared-1", message="Quarterly budget is 40k")
    await send(client, mode="personal", cid="shared-1", message="My sister's birthday is in May")

    # the personal request never saw the work message
    assert "Quarterly budget" not in backend.last_text()
    assert "birthday" in backend.last_text()

    await send(client, mode="work", cid="shared-1", message="What do you know?")
    assert "birthday" not in backend.last_text()
    assert "Quarterly budget" in backend.last_text()

    work = (await client.get("/v1/conversations/work/shared-1")).json()["messages"]
    personal = (await client.get("/v1/conversations/personal/shared-1")).json()["messages"]
    assert all("birthday" not in m["content"] for m in work)
    assert all("budget" not in m["content"] for m in personal)


async def test_reset_in_one_mode_leaves_other_mode(client):
    await send(client, mode="work", cid="same")
    await send(client, mode="personal", cid="same")
    r = await client.post("/v1/conversations/work/same/reset")
    assert r.status_code == 200
    assert (await client.get("/v1/conversations/work/same")).json()["messages"] == []
    assert len((await client.get("/v1/conversations/personal/same")).json()["messages"]) == 2


async def test_memory_is_isolated_by_mode(client, backend):
    r = await client.post("/v1/memory", json={"mode": "work", "content": "Manager is called Priya"})
    assert r.status_code == 201
    work_mem_id = r.json()["id"]
    await client.post("/v1/memory", json={"mode": "personal", "content": "Likes jazz"})

    await send(client, mode="personal", cid="m")
    assert "Priya" not in backend.last_system() and "jazz" in backend.last_system()
    await send(client, mode="work", cid="m")
    assert "Priya" in backend.last_system() and "jazz" not in backend.last_system()

    # cannot delete or see a work memory through personal mode
    r = await client.delete(f"/v1/memory/{work_mem_id}", params={"mode": "personal"})
    assert r.status_code == 404
    personal = (await client.get("/v1/memory", params={"mode": "personal"})).json()["memories"]
    assert [m["content"] for m in personal] == ["Likes jazz"]
    r = await client.delete(f"/v1/memory/{work_mem_id}", params={"mode": "work"})
    assert r.status_code == 200


async def test_conversation_list_is_per_mode(client):
    await send(client, mode="work", cid="w1")
    await send(client, mode="personal", cid="p1")
    work = (await client.get("/v1/conversations/work")).json()["conversations"]
    assert [c["conversation_id"] for c in work] == ["w1"]


async def test_invalid_mode_in_paths(client):
    for method, path in [
        ("GET", "/v1/conversations/admin/c1"),
        ("POST", "/v1/conversations/Work/c1/reset"),
        ("DELETE", "/v1/conversations/all/c1"),
        ("POST", "/v1/modes/both/reset"),
        ("GET", "/v1/memory?mode=other"),
    ]:
        r = await client.request(method, path)
        assert r.status_code == 422, path
        assert r.json()["error"]["code"] == "invalid_mode"


async def test_memory_requires_mode(client):
    r = await client.get("/v1/memory")
    assert r.status_code == 422
    assert r.json()["error"]["code"] == "invalid_mode"
