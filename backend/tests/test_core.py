from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any

import pytest

from app import memory, personality, reminders, safety
from app.config import Settings
from app.db import Database, now_str
from app.engine import BRIDGES, ONBOARDING, Companion, classify_chat_preference, guess_name, split_sentences


class FakeLLM:
    def __init__(self, reply: str = "That sounds lovely. Tell me more!", data: dict | None = None):
        self.reply = reply
        self.data = data or {}
        self.stream_calls: list[list[dict]] = []
        self.json_calls: list[list[dict]] = []

    async def stream_chat(self, messages):
        self.stream_calls.append(messages)
        for word in self.reply.split(" "):
            yield word + " "

    async def json_chat(self, messages, schema=None) -> dict[str, Any]:
        self.json_calls.append(messages)
        return self.data


PID = 1


@pytest.fixture
def db():
    d = Database(":memory:")
    d.ensure_profile(PID)
    return d


async def collect(gen) -> list[str]:
    return [s async for s in gen]


# ---------------------------------------------------------------- personality
def test_trait_scoring_handles_reverse_keys():
    responses = [
        {"item_id": "tipi1", "score": 7, "ts": now_str()},  # extraverted: agree strongly
        {"item_id": "tipi6", "score": 1, "ts": now_str()},  # reserved (reverse): disagree strongly
    ]
    traits = personality.compute_traits(responses)
    assert traits["extraversion"]["score"] == 1.0
    assert traits["extraversion"]["items"] == 2
    assert traits["openness"]["score"] is None


def test_loneliness_prorated():
    responses = [{"item_id": "ucla1", "score": 3, "ts": now_str()}, {"item_id": "ucla2", "score": 2, "ts": now_str()}]
    lon = personality.compute_loneliness(responses)
    assert lon["score"] == 7.5 and lon["items"] == 2


def test_drip_order_retries_and_repeats():
    now = datetime.now()
    assert personality.next_drip_item([], now).id == "tipi1"
    # every item attempted once, tipi1 unanswered -> retried
    responses = [{"item_id": i, "score": 4 if i != "tipi1" else None, "ts": now_str()} for i in personality.DRIP_ORDER]
    for r in responses:
        if r["item_id"].startswith("ucla"):
            r["score"] = 2
    assert personality.next_drip_item(responses, now).id == "tipi1"
    responses.append({"item_id": "tipi1", "score": None, "ts": now_str()})
    assert personality.next_drip_item(responses, now) is None  # gave up after 2 attempts
    assert personality.next_drip_item(responses, now + timedelta(days=22)).id == "ucla1"


def test_tone_policy_adapts_only_in_adaptive_condition():
    traits = personality.compute_traits([{"item_id": "tipi6", "score": 7, "ts": now_str()}])
    lon = {"normalized": None}
    assert "reserved" in personality.tone_policy(traits, lon, "adaptive")
    assert personality.tone_policy(traits, lon, "control") == personality.NEUTRAL_TONE


# ---------------------------------------------------------------- safety
@pytest.mark.parametrize("text,category", [
    ("I've fallen and I can't get up", "medical_emergency"),
    ("sometimes I just want to die", "self_harm"),
    ("I don't know where I am", "confusion"),
    ("I'm feeling so sad today", "low_mood"),
])
def test_safety_detects(text, category):
    assert safety.check(text).category == category


def test_safety_ignores_normal_talk():
    assert safety.check("I fell in love with that film") is None
    assert safety.check("The garden looks lovely today") is None


# ---------------------------------------------------------------- helpers
def test_guess_name_and_preference():
    assert guess_name("Call me Margaret, please") == "Margaret"
    assert guess_name("my name is john smith") == "John Smith"
    assert guess_name("Betty") == "Betty"
    assert classify_chat_preference("keep it short please") == "short"
    assert classify_chat_preference("oh I love a good chat") == "long"


def test_split_sentences():
    done, rest = split_sentences("Hello there. How are you? I am")
    assert done == ["Hello there.", "How are you?"] and rest == "I am"


def test_memory_retrieval(db):
    memory.add_memory(db, PID, "Important people: daughter Sue", "people")
    memory.add_memory(db, PID, "Their grandson Tom plays football", "fact")
    memory.add_memory(db, PID, "They like gardening", "fact")
    mems = [m["content"] for m in memory.relevant_memories(db, PID, "Tom has a football match", k=1)]
    assert mems == ["Important people: daughter Sue", "Their grandson Tom plays football"]  # core first
    # Nothing related -> no facts at all (no "top up" with unrelated recent memories).
    assert [m["content"] for m in memory.relevant_memories(db, PID, "Let's continue our chat", include_core=False)] == []


def test_grounding_rejects_facts_the_user_never_said():
    said = "I want to have a chat right now. Let's continue our chat."
    # The copied prompt example from issues.md: Tom never appears in what the user said.
    assert not memory.grounded("Johnny's grandson Tom is visiting on Sunday", "my grandson Tom", said, ("Johnny",))
    assert not memory.grounded("Johnny's grandson Tom is visiting on Sunday", None, said, ("Johnny",))
    said = "I'm trying to learn Swedish, so I have a Swedish class in the afternoon."
    assert memory.grounded("Johnny is learning Swedish and has classes in the afternoon",
                           "I have a Swedish class in the afternoon", said, ("Johnny", "Ronnie"))
    # Real quote, but the fact adds a name that wasn't said.
    assert not memory.grounded("Johnny's teacher Ingrid runs the Swedish class",
                               "I have a Swedish class", said, ("Johnny",))


def test_daily_reminder_reschedules(db):
    now = datetime.now().replace(second=0, microsecond=0)
    reminders.add(db, PID, "Take tablet", now - timedelta(minutes=1), "daily")
    due = reminders.due(db, now)
    assert len(due) == 1
    reminders.mark_fired(db, due[0], now)
    assert reminders.due(db, now) == []
    row = db.one("SELECT * FROM reminders")
    assert datetime.fromisoformat(row["due_at"]) > now and row["active"] == 1


# ---------------------------------------------------------------- engine
async def onboard(c: Companion, session="s1"):
    c.opening(session)
    answers = ["Call me Margaret", "My daughter Sue and my cat Whiskers", "Tea, then a walk",
               "Gardening and old films", "Short and sweet please"]
    replies = []
    for a in answers:
        replies += await collect(c.respond(session, a))
    return replies


@pytest.mark.asyncio
async def test_onboarding_flow(db):
    c = Companion(db, FakeLLM(), Settings(), PID)
    replies = await onboard(c)
    p = db.profile(PID)
    assert p["name"] == "Margaret"
    assert p["onboarding_step"] == len(ONBOARDING)
    assert p["chat_preference"] == "short"
    assert "how are you feeling" in replies[-1].lower()
    assert len(db.query("SELECT * FROM memories WHERE kind IN ('people','routine','interests')")) == 3


@pytest.mark.asyncio
async def test_emergency_bypasses_llm(db):
    llm = FakeLLM()
    c = Companion(db, llm, Settings(emergency_number="999"), PID)
    await onboard(c)
    out = await collect(c.respond("s1", "I've fallen over and can't get up"))
    assert "999" in out[0]
    assert llm.stream_calls == []
    assert db.one("SELECT * FROM concerns")["category"] == "medical_emergency"


@pytest.mark.asyncio
async def test_drip_question_asked_then_scored(db):
    llm = FakeLLM(data={"memories": [{"fact": "Margaret had soup for lunch", "evidence": "I had soup"},
                                     "an old-style string with no evidence"],
                        "meals": ["soup", "Manchester United"], "mood": "positive",
                        "reminders": [{"text": "Call Sue", "due_at": "2030-01-01 10:00", "repeat": "none"},
                                      {"text": "bad", "due_at": "tomorrow"}],
                        "questionnaire_score": 6})
    c = Companion(db, llm, Settings(), PID)
    await onboard(c, "s1")
    for t in ["Hello", "I had soup. Please remind me to call Sue"]:
        await collect(c.respond("s2", t))
    sentences = await collect(c.respond("s2", "It was nice"))
    await c.drain()
    # third user turn in the session -> the app adds the item in its fixed wording after the model's reply
    assert "tipi1" == db.profile(PID)["pending_item"]
    item = personality.ITEMS["tipi1"]
    assert sentences[-1].endswith(item.phrasing)
    assert sentences[-1].removesuffix(item.phrasing).strip() in BRIDGES["TIPI"]
    assert sentences[0].startswith("That sounds lovely")  # the model's own reply comes first
    last_call = llm.stream_calls[-1]
    assert "Do not end this reply with a question" in last_call[-1]["content"]  # per-turn <context>
    assert "Do not end" not in last_call[0]["content"]  # system prompt stays stable (prompt cache)
    await collect(c.respond("s2", "Oh yes, I love having people round"))
    assert "This message is their answer" in llm.stream_calls[-1][-1]["content"]
    await c.drain()
    resp = db.one("SELECT * FROM questionnaire_responses")
    assert resp["item_id"] == "tipi1" and resp["score"] == 6
    assert db.profile(PID)["pending_item"] is None
    # Only what the user's words support is saved (the same fake JSON came back after every turn).
    assert [r["content"] for r in db.query("SELECT content FROM memories WHERE kind = 'fact'")] == [
        "Margaret had soup for lunch"]
    assert [r["description"] for r in db.query("SELECT description FROM meals")] == ["soup"]
    assert [r["text"] for r in db.query("SELECT text FROM reminders")] == ["Call Sue"]  # only that turn said "remind"
    assert db.one("SELECT mood FROM messages WHERE role='user' ORDER BY id DESC LIMIT 1")["mood"] == "positive"


@pytest.mark.asyncio
async def test_control_condition_prompt_is_neutral(db):
    llm = FakeLLM()
    c = Companion(db, llm, Settings(), PID)
    await onboard(c)
    db.update_profile(PID, condition="control")
    await collect(c.respond("s1", "Lovely weather"))
    system = llm.stream_calls[-1][0]["content"]
    assert personality.NEUTRAL_TONE in system
    assert "2 to 3 sentences" in system
