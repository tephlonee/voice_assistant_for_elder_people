"""Embedding retrieval, date-aware grounding, appointments -> calendar, live lookups, the town question,
the promise filter, and the schema v1 -> v2 upgrade."""
from __future__ import annotations

import sqlite3
from datetime import datetime, timedelta

import numpy as np
import pytest

from app import lookup, memory
from app.calendar_client import Agenda, MockCalendar
from app.config import Settings
from app.db import SCHEMA_VERSION, Database
from app.engine import FILLER, ONBOARDING, Companion, guess_town
from tests.test_core import FakeLLM, collect

PID = 1


@pytest.fixture
def db():
    d = Database(":memory:")
    d.ensure_profile(PID)
    d.update_profile(PID, name="Johnny", onboarding_step=len(ONBOARDING), chat_preference="medium")
    return d


class FakeEmbedder:
    """Vectors from a fixed table of 'topics', so similarities are known exactly."""
    model = "fake-embed"
    TOPICS = ["grandson", "pizza", "doctor", "football", "swedish"]

    def _vec(self, text: str) -> np.ndarray:
        t = text.lower()
        v = np.array([1.0 if k in t else 0.0 for k in self.TOPICS] + [0.3], dtype=np.float32)
        return v / np.linalg.norm(v)

    async def embed_query(self, text: str) -> np.ndarray:
        return self._vec(text)

    async def embed_documents(self, texts: list[str]) -> np.ndarray:
        return np.stack([self._vec(t) for t in texts])


class FakeLookups:
    def __init__(self):
        self.calls: list[tuple[lookup.LookupRequest, str | None]] = []

    async def run(self, req, town=None, country=None):
        self.calls.append((req, town))
        return lookup.LookupResult(req.kind, True, [f"Sunny in {town}, 12°C (Source: test)"])


# ---------------------------------------------------------------- grounding with dates
def test_grounding_allows_months_weekdays_and_titles():
    said = "I have a doctor's appointment next Tuesday at 3"
    assert memory.grounded("Johnny has a doctor's appointment on Tuesday, December 1 at 3 PM.",
                           "doctor's appointment next Tuesday at 3", said, ("Johnny",))
    assert memory.grounded("Johnny is seeing Dr Patel on Tuesday.", "doctor's appointment next Tuesday",
                           "I have a doctor's appointment next Tuesday with Patel", ("Johnny",))
    # ...but an invented person is still rejected
    assert not memory.grounded("Johnny's grandson Tom visits on Tuesday.", "next Tuesday", said, ("Johnny",))


# ---------------------------------------------------------------- retrieval by meaning
@pytest.mark.asyncio
async def test_embedding_retrieval_uses_margin_and_falls_back_to_keywords(db):
    for fact in ["Johnny's grandson Tom is visiting on Sunday.", "Johnny loves pizza.",
                 "Johnny has a doctor's appointment.", "Johnny supports a football club.",
                 "Johnny is learning Swedish."]:
        memory.add_memory(db, PID, fact, evidence=fact)
    emb = FakeEmbedder()
    assert await memory.backfill_embeddings(db, PID, emb) == 5
    assert await memory.backfill_embeddings(db, PID, emb) == 0  # nothing left to do

    def found(text):
        q = emb._vec(text)
        return [m["content"] for m in memory.relevant_memories(
            db, PID, text, include_core=False, query_vec=q, embed_model=emb.model, min_similarity=0.5)]

    assert found("My grandson is coming round") == ["Johnny's grandson Tom is visiting on Sunday."]
    assert found("We're playing on Sunday") == []  # a shared weekday is not relatedness any more
    # Without a query vector, keyword matching (time words ignored)
    no_vec = memory.relevant_memories(db, PID, "We're playing on Sunday", include_core=False)
    assert no_vec == []
    assert [m["content"] for m in memory.relevant_memories(db, PID, "pizza tonight?", include_core=False)] == [
        "Johnny loves pizza."]


# ---------------------------------------------------------------- appointments -> calendar
@pytest.mark.asyncio
async def test_appointments_go_into_the_calendar_once(db):
    day = (datetime.now() + timedelta(days=3)).strftime("%Y-%m-%d")
    said = "I have a doctor's appointment on Tuesday at 3"
    llm = FakeLLM(data={"memories": [], "reminders": [], "meals": [], "mood": "neutral", "appointments": [
        {"summary": "Doctor's appointment", "start": f"{day} 15:00", "evidence": "doctor's appointment on Tuesday at 3"},
        {"summary": "Dentist with Tom", "start": f"{day} 09:00", "evidence": "dentist"},  # not said: rejected
        {"summary": "Old", "start": "2001-01-01 10:00", "evidence": "doctor's appointment"},  # in the past
    ]})
    agenda = Agenda(MockCalendar(db, PID, seed="t", templates=()))
    c = Companion(db, llm, Settings(), PID, agenda)
    await collect(c.respond("s", said))
    await c.drain()
    await collect(c.respond("s", said))  # the same thing again: no duplicate
    await c.drain()
    rows = db.query("SELECT summary, start FROM calendar_events WHERE profile_id = ?", (PID,))
    assert [r["summary"] for r in rows] == ["Doctor's appointment"]
    assert any("Doctor" in line for line in agenda.context_lines(datetime.now()))


# ---------------------------------------------------------------- live lookups
@pytest.mark.parametrize("text,kind,local", [
    ("What's the weather like today?", "weather", True),
    ("Is it going to rain tomorrow?", "weather", True),
    ("How did Manchester United get on at the weekend?", "search", False),
    ("How much is a loaf of bread at the supermarket?", "search", True),
])
def test_plan_lookup(text, kind, local):
    req = lookup.plan_lookup(text, ("Ronnie",))
    assert req and req.kind == kind and req.needs_location == local


@pytest.mark.parametrize("text", ["I watched the match yesterday", "How are you doing?", "I'm playing bingo later",
                                  "It's a lovely day"])
def test_plan_lookup_ignores_chat(text):
    assert lookup.plan_lookup(text) is None


def test_news_questions_search_news_sites():
    assert lookup.plan_lookup("How did Manchester United get on?").news
    assert not lookup.plan_lookup("How much is bread at the supermarket?").news


def test_lookup_query_drops_names_and_filler():
    req = lookup.plan_lookup("Hi Ronnie, can you tell me the latest news please?", ("Ronnie", "Johnny"))
    assert req.query == "latest news"
    assert lookup.plan_lookup("How did Manchester United get on at the weekend?").query == "Manchester United result"
    assert lookup.plan_lookup("Who are Arsenal playing next?").query == "Who are Arsenal playing next"
    assert not lookup.plan_lookup("Who are Arsenal playing next?").news  # fixtures: general search
    assert lookup.plan_lookup("How much is bread at the supermarket?").query == "How much is bread at the supermarket"


@pytest.mark.parametrize("text,town", [("I live in Leeds", "Leeds"), ("Harrogate.", "Harrogate"),
                                       ("It's York", "York"), ("in north allerton", "North Allerton"),
                                       ("Well I don't really want to say that just now", None)])
def test_guess_town(text, town):
    assert guess_town(text) == town


@pytest.mark.asyncio
async def test_asks_for_town_with_a_reason_then_answers(db):
    lk = FakeLookups()
    llm = FakeLLM("It's sunny in Leeds today.")
    c = Companion(db, llm, Settings(), PID, lookups=lk)
    first = await collect(c.respond("s", "What's the weather like?"))
    assert len(first) == 1 and "which town" in first[0].lower() and "weather" in first[0]
    assert not lk.calls and not llm.stream_calls  # no lookup, no LLM call yet
    second = await collect(c.respond("s", "I live in Leeds"))
    assert db.profile(PID)["town"] == "Leeds"
    assert second[0] == FILLER and lk.calls[0][0].kind == "weather" and lk.calls[0][1] == "Leeds"
    context = llm.stream_calls[-1][-1]["content"]
    assert "What's the weather like?" in context and "Sunny in Leeds" in context and "lives in Leeds" in context
    # Known town: straight to the lookup next time
    await collect(c.respond("s", "Will it rain tomorrow?"))
    assert len(lk.calls) == 2


@pytest.mark.asyncio
async def test_no_town_question_without_lookups(db):
    llm = FakeLLM("I can't check the weather, I'm afraid.")
    c = Companion(db, llm, Settings(), PID)  # lookups off
    out = await collect(c.respond("s", "What's the weather like?"))
    assert out == ["I can't check the weather, I'm afraid."]


# ---------------------------------------------------------------- promises
@pytest.mark.asyncio
async def test_unkept_promises_are_dropped(db):
    llm = FakeLLM("That sounds important. I'll call the surgery for you. I've saved that. Take care.")
    c = Companion(db, llm, Settings(), PID)
    out = await collect(c.respond("s", "My knee has been bad lately"))
    assert out == ["That sounds important.", "Take care."]


@pytest.mark.asyncio
async def test_promises_allowed_when_asked(db):
    llm = FakeLLM("Of course. I'll remind you at ten. Anything else?")
    c = Companion(db, llm, Settings(), PID)
    out = await collect(c.respond("s", "Please remind me to take my tablets at ten"))
    assert out == ["Of course.", "I'll remind you at ten.", "Anything else?"]


# ---------------------------------------------------------------- schema v1 -> v2
def test_v1_database_gets_new_columns(tmp_path):
    path = tmp_path / "v1.db"
    con = sqlite3.connect(path)
    con.executescript("""
        CREATE TABLE profiles (id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT, chat_preference TEXT,
            onboarding_step INTEGER NOT NULL DEFAULT 0, condition TEXT NOT NULL DEFAULT 'adaptive',
            pending_item TEXT, drip_date TEXT, drip_count INTEGER NOT NULL DEFAULT 0, drip_last TEXT,
            share_transcripts INTEGER NOT NULL DEFAULT 1, voice_speed REAL NOT NULL DEFAULT 1.0,
            created_at TEXT, last_active TEXT);
        CREATE TABLE memories (id INTEGER PRIMARY KEY AUTOINCREMENT,
            profile_id INTEGER NOT NULL REFERENCES profiles(id) ON DELETE CASCADE,
            kind TEXT NOT NULL DEFAULT 'fact', content TEXT NOT NULL, evidence TEXT, ts TEXT NOT NULL);
        INSERT INTO profiles (name) VALUES ('Johnny');
        INSERT INTO memories (profile_id, content, ts) VALUES (1, 'Johnny likes pizza.', '2026-11-27 10:00:00');
        PRAGMA user_version = 1;
    """)
    con.close()
    d = Database(str(path))
    assert d.one("PRAGMA user_version")["user_version"] == SCHEMA_VERSION == 3
    assert d.query("SELECT * FROM details") == []  # v3 table created
    assert d.profile(1)["town"] is None and d.profile(1)["name"] == "Johnny"
    d.update_profile(1, town="Leeds")
    assert d.one("SELECT embedding FROM memories")["embedding"] is None
    assert list(tmp_path.glob("v1.db.bak-v1-*"))


@pytest.mark.asyncio
async def test_overview_and_export_survive_embeddings(tmp_path, monkeypatch):
    monkeypatch.setenv("DB_PATH", str(tmp_path / "api.db"))
    monkeypatch.setenv("EMBED_PROVIDER", "none")
    monkeypatch.setenv("SEARCH_PROVIDER", "mock")
    import importlib

    from fastapi.testclient import TestClient

    import app.main as main
    main = importlib.reload(main)
    pid = main.db.create_profile(name="Johnny")
    memory.add_memory(main.db, pid, "Johnny likes pizza.", evidence="I like pizza")
    await memory.backfill_embeddings(main.db, pid, FakeEmbedder())
    client = TestClient(main.app)
    h = {"X-Caregiver-Pin": main.settings.caregiver_pin}
    over = client.get(f"/api/caregiver/overview?profile_id={pid}", headers=h)
    assert over.status_code == 200 and over.json()["memories"][0]["content"] == "Johnny likes pizza."
    assert client.post(f"/api/caregiver/profile?profile_id={pid}", headers=h,
                       json={"town": " Leeds ", "country": "UK"}).json() == {"town": "Leeds", "country": "UK"}
    assert client.get(f"/api/caregiver/overview?profile_id={pid}", headers=h).json()["profile"]["town"] == "Leeds"
    assert client.get(f"/api/caregiver/export?profile_id={pid}", headers=h).status_code == 200


@pytest.mark.asyncio
async def test_tavily_request_and_missing_key(monkeypatch):
    import dataclasses

    import httpx

    sent = {}

    def handler(request: httpx.Request) -> httpx.Response:
        import json
        sent["auth"] = request.headers["Authorization"]
        sent["body"] = json.loads(request.content)
        return httpx.Response(200, json={"answer": "United drew 1-1 with Brentford.", "results": [
            {"title": "Man Utd 1-1 Brentford", "url": "https://www.bbc.co.uk/sport/x", "content": "A late equaliser...",
             "published_date": "Sat, 29 Nov 2026 17:30:00 GMT"}]})

    t = lookup.TavilySearch("tvly-test")
    t._client = httpx.AsyncClient(base_url="https://api.tavily.com", transport=httpx.MockTransport(handler),
                                  headers={"Authorization": "Bearer tvly-test"})
    lk = lookup.Lookups(t, None)
    res = await lk.run(lookup.plan_lookup("How did Manchester United get on at the weekend?"))
    assert sent["auth"] == "Bearer tvly-test"
    assert sent["body"]["query"] == "Manchester United result" and sent["body"]["topic"] == "news"
    assert "include_answer" not in sent["body"]  # Tavily's undated summary is no longer used
    assert res.ok and len(res.lines) == 1 and res.lines[0].startswith("Man Utd 1-1 Brentford")
    assert "published Sun 29 November 2026" in res.lines[0] and "bbc.co.uk" in res.lines[0]
    # No key: search off, weather still on, nothing crashes
    s = dataclasses.replace(Settings(), search_provider="tavily", tavily_api_key="")
    assert lookup.make_lookups(s).search_provider is None


def test_calendar_endpoints(tmp_path, monkeypatch):
    monkeypatch.setenv("DB_PATH", str(tmp_path / "cal.db"))
    monkeypatch.setenv("EMBED_PROVIDER", "none")
    monkeypatch.setenv("SEARCH_PROVIDER", "mock")
    monkeypatch.setenv("CALENDAR_MOCK_LATENCY", "0")
    import importlib

    from fastapi.testclient import TestClient

    import app.main as main
    main = importlib.reload(main)
    pid = main.db.create_profile(name="Johnny")
    with TestClient(main.app) as client:
        today = client.get(f"/api/today?profile_id={pid}&upcoming=3").json()
        assert len(today["upcoming"]) <= 3 and {"day_label", "time", "summary"} <= set(today["upcoming"][0])
        start = datetime.now().date()
        cal = client.get(f"/api/calendar?profile_id={pid}&start={start}&end={start + timedelta(days=30)}").json()
        assert cal["events"] and all(str(start) <= e["day"] <= str(start + timedelta(days=30)) for e in cal["events"])
        assert client.get(f"/api/calendar?profile_id={pid}&start={start}&end={start + timedelta(days=90)}"
                          ).status_code == 400
        assert client.get(f"/api/calendar?profile_id={pid}&start=nonsense").status_code == 400
