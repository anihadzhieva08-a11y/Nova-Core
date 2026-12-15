from conftest import call, reply, send


async def start_tool_turn(client, backend, *calls):
    backend.queue(reply("", list(calls)))
    r = await send(client, message="What time is it?")
    assert r.status_code == 200, r.text
    return r.json()


async def test_tool_round_trip(client, backend):
    body = await start_tool_turn(client, backend, call("get_current_time"))
    assert body["status"] == "tool_calls_required"
    assert body["message"] is None
    [tc] = body["tool_calls"]
    assert tc["name"] == "get_current_time" and tc["id"].startswith("call_")
    assert body["tool_round"] == 1

    pending = (await client.get("/v1/conversations/work/c1")).json()["pending_tool_calls"]
    assert [p["id"] for p in pending] == [tc["id"]]

    backend.queue(reply("It is 14:05."))
    r = await client.post(
        "/v1/chat",
        json={"mode": "work", "conversation_id": "c1",
              "tool_results": [{"tool_call_id": tc["id"], "name": "get_current_time", "ok": True,
                                "output": {"time": "14:05"}}]},
    )
    assert r.status_code == 200, r.text
    done = r.json()
    assert done["status"] == "completed"
    assert done["message"]["content"] == "It is 14:05."
    assert done["tool_results"] == [{"tool_call_id": tc["id"], "name": "get_current_time", "ok": True}]
    tool_msgs = [m for m in backend.calls[-1]["messages"] if m["role"] == "tool"]
    assert '"ok": true' in tool_msgs[0]["content"] and "14:05" in tool_msgs[0]["content"]
    conv = (await client.get("/v1/conversations/work/c1")).json()
    assert conv["pending_tool_calls"] == []
    assert [m["role"] for m in conv["messages"]] == ["user", "assistant", "tool", "assistant"]


async def test_failed_tool_result_is_reported_as_failed(client, backend):
    body = await start_tool_turn(client, backend, call("open_application", name="Spotify"))
    tc = body["tool_calls"][0]
    backend.queue(reply("I couldn't open Spotify because you declined."))
    r = await client.post(
        "/v1/chat",
        json={"mode": "work", "conversation_id": "c1",
              "tool_results": [{"tool_call_id": tc["id"], "ok": False, "error": "denied by user"}]},
    )
    assert r.json()["tool_results"][0]["ok"] is False
    tool_msg = [m for m in backend.calls[-1]["messages"] if m["role"] == "tool"][0]
    assert '"ok": false' in tool_msg["content"] and "denied by user" in tool_msg["content"]
    assert "Never say an action happened" in backend.last_system()


async def test_failed_result_needs_error(client, backend):
    body = await start_tool_turn(client, backend, call("get_current_time"))
    r = await client.post(
        "/v1/chat",
        json={"mode": "work", "conversation_id": "c1",
              "tool_results": [{"tool_call_id": body["tool_calls"][0]["id"], "ok": False}]},
    )
    assert r.status_code == 422


async def test_result_ids_must_match_pending(client, backend):
    body = await start_tool_turn(
        client, backend, call("get_current_time"), call("open_application", name="Notes")
    )
    a, b = (c["id"] for c in body["tool_calls"])
    cases = [
        [{"tool_call_id": a, "ok": True, "output": 1}],  # missing b
        [{"tool_call_id": a, "ok": True, "output": 1}, {"tool_call_id": b, "ok": True, "output": 1},
         {"tool_call_id": "call_bogus", "ok": True, "output": 1}],  # unexpected
        [{"tool_call_id": a, "ok": True, "output": 1}, {"tool_call_id": a, "ok": True, "output": 1}],  # dupe
        [{"tool_call_id": a, "name": "create_reminder", "ok": True, "output": 1},
         {"tool_call_id": b, "ok": True, "output": 1}],  # wrong name
    ]
    for results in cases:
        r = await client.post("/v1/chat", json={"mode": "work", "conversation_id": "c1", "tool_results": results})
        assert r.status_code == 422, results
        assert r.json()["error"]["code"] == "tool_result_mismatch"
    # still pending after rejected attempts
    assert len((await client.get("/v1/conversations/work/c1")).json()["pending_tool_calls"]) == 2


async def test_results_cannot_cross_modes(client, backend):
    body = await start_tool_turn(client, backend, call("get_current_time"))
    r = await client.post(
        "/v1/chat",
        json={"mode": "personal", "conversation_id": "c1",
              "tool_results": [{"tool_call_id": body["tool_calls"][0]["id"], "ok": True, "output": "x"}]},
    )
    assert r.status_code == 409
    assert r.json()["error"]["code"] == "no_pending_tool_calls"


async def test_results_without_pending_calls(client):
    r = await client.post(
        "/v1/chat",
        json={"mode": "work", "conversation_id": "none",
              "tool_results": [{"tool_call_id": "call_x", "ok": True, "output": 1}]},
    )
    assert r.status_code == 409


async def test_invalid_tool_call_never_reaches_desktop(client, backend):
    backend.queue(
        reply("", [call("delete_all_files")]),
        reply("", [call("create_reminder", text="Call mum")]),  # missing 'due'
        reply("Sorry, I can't do that."),
    )
    r = await send(client, message="do something")
    body = r.json()
    assert body["status"] == "completed"
    assert body["tool_calls"] == []
    assert [x["name"] for x in body["rejected_tool_calls"]] == ["delete_all_files", "create_reminder"]
    tool_msgs = [m for m in backend.calls[-1]["messages"] if m["role"] == "tool"]
    assert "unknown tool" in tool_msgs[0]["content"]
    assert "missing required argument 'due'" in tool_msgs[1]["content"]


async def test_tool_argument_validation(client, backend):
    backend.queue(reply("", [call("create_reminder", text="Dentist", due="tomorrow-ish")]), reply("ok"))
    body = (await send(client)).json()
    assert body["status"] == "completed" and body["rejected_tool_calls"]

    backend.queue(reply("", [call("create_reminder", text="Dentist", due="2026-12-16T09:00:00", extra=1)]),
                  reply("ok"))
    body = (await send(client)).json()
    assert "unexpected argument" in body["rejected_tool_calls"][0]["reason"]


async def test_tool_loop_is_bounded(client, backend, settings):
    for _ in range(settings.max_tool_rounds + 2):
        backend.queue(reply("", [call("get_current_time")]))
    body = await start_tool_turn(client, backend, call("get_current_time"))
    rounds = 1
    while body["status"] == "tool_calls_required":
        results = [{"tool_call_id": c["id"], "ok": True, "output": "12:00"} for c in body["tool_calls"]]
        r = await client.post("/v1/chat", json={"mode": "work", "conversation_id": "c1", "tool_results": results})
        body = r.json()
        rounds += 1
        assert rounds <= settings.max_tool_rounds + 1
    assert body["status"] == "completed"
    assert body["tool_round"] == settings.max_tool_rounds
    assert backend.calls[-1]["tools"] is None  # last call made without tools
    assert "tool limit" in backend.last_system()


async def test_new_message_supersedes_pending_calls(client, backend):
    body = await start_tool_turn(client, backend, call("open_application", name="Mail"))
    backend.queue(reply("Sure, never mind."))
    r = await send(client, message="Actually, forget it")
    assert r.json()["status"] == "completed"
    conv = (await client.get("/v1/conversations/work/c1")).json()
    assert conv["pending_tool_calls"] == []
    tool_msg = [m for m in conv["messages"] if m["role"] == "tool"][0]
    assert tool_msg["tool_call_id"] == body["tool_calls"][0]["id"]
    assert "not executed" in tool_msg["content"]


async def test_string_arguments_are_parsed(client, backend):
    backend.queue(reply("", [{"name": "open_application", "arguments": '{"name": "Calculator"}'}]))
    body = (await send(client)).json()
    assert body["tool_calls"][0]["arguments"] == {"name": "Calculator"}
