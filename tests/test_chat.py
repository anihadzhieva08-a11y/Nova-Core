import pytest

from conftest import reply, send
from nova_core.persona import detect_language


async def test_chat_round_trip_persists(client, backend):
    backend.queue(reply("Hi! How can I help?"))
    r = await send(client, message="Hello Nova")
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["status"] == "completed"
    assert body["message"] == {"role": "assistant", "content": "Hi! How can I help?"}
    assert body["mode"] == "work" and body["conversation_id"] == "c1" and body["epoch"] == 0
    assert body["model"] == "qwen3:4b"
    hist = (await client.get("/v1/conversations/work/c1")).json()["messages"]
    assert [m["role"] for m in hist] == ["user", "assistant"]


async def test_history_sent_as_context(client, backend):
    await send(client, message="My project is called Orion")
    await send(client, message="What is my project called?")
    assert "Orion" in backend.last_text()
    assert backend.calls[-1]["messages"][0]["role"] == "system"


async def test_system_prompt_has_persona_and_mode(client, backend):
    await send(client, mode="personal")
    assert "You are Nova" in backend.last_system()
    assert "Personal mode" in backend.last_system()


@pytest.mark.parametrize(
    "body",
    [
        {"conversation_id": "c1", "message": "hi"},
        {"mode": "", "conversation_id": "c1", "message": "hi"},
        {"mode": "Work", "conversation_id": "c1", "message": "hi"},
        {"mode": "family", "conversation_id": "c1", "message": "hi"},
        {"mode": None, "conversation_id": "c1", "message": "hi"},
    ],
)
async def test_missing_or_invalid_mode_rejected(client, backend, body):
    r = await client.post("/v1/chat", json=body)
    assert r.status_code == 422
    assert r.json()["error"]["code"] == "invalid_mode"
    assert backend.calls == []


@pytest.mark.parametrize(
    "body",
    [
        {"mode": "work", "message": "hi"},
        {"mode": "work", "conversation_id": "", "message": "hi"},
        {"mode": "work", "conversation_id": "a/b", "message": "hi"},
        {"mode": "work", "conversation_id": "x" * 129, "message": "hi"},
    ],
)
async def test_missing_or_invalid_conversation_id_rejected(client, body):
    r = await client.post("/v1/chat", json=body)
    assert r.status_code == 422
    assert r.json()["error"]["code"] == "invalid_request"


async def test_message_and_tool_results_are_exclusive(client):
    r = await client.post("/v1/chat", json={"mode": "work", "conversation_id": "a"})
    assert r.status_code == 422
    r = await client.post(
        "/v1/chat",
        json={"mode": "work", "conversation_id": "a", "message": "x",
              "tool_results": [{"tool_call_id": "call_1", "ok": True, "output": 1}]},
    )
    assert r.status_code == 422


async def test_unknown_fields_rejected(client):
    r = await client.post("/v1/chat", json={"mode": "work", "conversation_id": "a", "message": "x", "cloud": True})
    assert r.status_code == 422


async def test_message_too_long(client, settings, backend):
    r = await send(client, message="a" * (settings.max_message_chars + 1))
    assert r.status_code == 413
    assert r.json()["error"]["code"] == "message_too_long"
    assert backend.calls == []


async def test_small_model_option(client, backend):
    r = await send(client, model="qwen3:1.7b")
    assert r.json()["model"] == "qwen3:1.7b"
    assert backend.calls[-1]["model"] == "qwen3:1.7b"


async def test_other_models_rejected(client, backend):
    r = await send(client, model="gpt-4o")
    assert r.status_code == 422
    assert backend.calls == []


async def test_thinking_is_stripped(client, backend):
    backend.queue(reply("<think>internal reasoning</think>\nThe answer is 4."))
    r = await send(client, message="2+2?")
    assert r.json()["message"]["content"] == "The answer is 4."


async def test_empty_model_answer_is_an_error_and_not_saved(client, backend):
    backend.queue(reply("<think>only thinking</think>"))
    r = await send(client)
    assert r.status_code == 502
    assert r.json()["error"]["code"] == "empty_response"
    assert (await client.get("/v1/conversations/work/c1")).json()["messages"] == []


async def test_dutch_message_gets_dutch_instruction(client, backend):
    r = await send(client, message="Hoi Nova, kun je mij helpen met mijn planning voor morgen?")
    assert r.json()["language"] == "nl"
    assert "Nederlands" in backend.last_system()


async def test_english_message_gets_english_instruction(client, backend):
    r = await send(client, message="Can you help me with my plan for tomorrow?")
    assert r.json()["language"] == "en"
    assert "Always reply in English" in backend.last_system()


async def test_bulgarian_message_gets_bulgarian_instruction(client, backend):
    # Live Windows CI: Qwen answered a Bulgarian question in English, because Core told it to.
    r = await send(client, message="Здравей, Нова! Колко е 2 + 3? Отговори с едно изречение.")
    assert r.json()["language"] == "bg"
    assert "на български" in backend.last_system()
    assert "Always reply in English" not in backend.last_system()


async def test_bulgarian_with_latin_words_is_still_bulgarian(client, backend):
    r = await send(client, message="Можеш ли да отвориш Word и Teams за домашното ми?")
    assert r.json()["language"] == "bg"


async def test_english_with_one_cyrillic_name_stays_english(client, backend):
    r = await send(client, message="Can you remind me to call Иван tomorrow?")
    assert r.json()["language"] == "en"


@pytest.mark.parametrize("text,expected", [
    # ChatGPT's QA: Bulgarian commands with Latin product names are Bulgarian
    ("Отвори Microsoft Teams", "bg"),
    ("Отвори Word", "bg"),
    ("Пусни Spotify и отвори Outlook", "bg"),
    ("Напомни ми за Packet Tracer утре", "bg"),
    # English and Dutch controls with the same names, or with one Cyrillic name
    ("Open Microsoft Teams please", "en"),
    ("Can you open Teams for me?", "en"),
    ("Can you remind me to call Иван tomorrow?", "en"),
    ("Open Microsoft Teams alsjeblieft", "nl"),
    ("Kun je Иван morgen bellen?", "nl"),
    # "is" is Dutch too (ChatGPT's QA of the model eval: "Vers gras is groen." counted as English)
    ("Dit is goed", "nl"),
    ("Mijn kat is ziek", "nl"),
    ("Vers gras is groen. Het is mooi.", "nl"),
    ("This is good", "en"),
    ("It is my turn", "en"),
])
def test_language_with_latin_product_names(text, expected):
    assert detect_language(text) == expected


async def test_explicit_bulgarian_is_accepted(client, backend):
    r = await send(client, message="Hello there, how are you?", language="bg")
    assert r.json()["language"] == "bg"
    assert "на български" in backend.last_system()


async def test_ambiguous_message_keeps_conversation_language(client, backend):
    await send(client, message="Wat moet ik vandaag nog doen?")
    r = await send(client, message="OK")
    assert r.json()["language"] == "nl"


async def test_explicit_language_wins(client, backend):
    r = await send(client, message="Hello there, how are you?", language="nl")
    assert r.json()["language"] == "nl"


async def test_context_window_is_bounded(client, backend, settings):
    for i in range(settings.max_context_messages + 6):
        await send(client, message=f"message number {i}")
    sent = backend.calls[-1]["messages"]
    assert len(sent) <= settings.max_context_messages + 1  # + system prompt
    assert "message number 0" not in backend.last_text()
    assert f"message number {settings.max_context_messages + 5}" in backend.last_text()


async def test_tools_endpoint(client):
    names = {t["name"] for t in (await client.get("/v1/tools")).json()["tools"]}
    assert {"get_current_time", "open_application", "create_reminder"} <= names


async def test_small_q4_model_can_be_asked_for(client, backend):
    r = await send(client, model="qwen3:1.7b-q4")
    assert r.json()["model"] == "qwen3:1.7b-q4"
    assert backend.calls[-1]["model"] == "qwen3:1.7b-q4"
