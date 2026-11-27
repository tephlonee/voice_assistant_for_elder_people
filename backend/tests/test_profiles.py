"""Multi-profile data model: migration from the single-user schema, isolation, cascade delete, API."""
from __future__ import annotations

import glob
import importlib
import sqlite3
import sys

import pytest

from app import memory, reminders
from app.db import SCHEMA_VERSION, Database

# The original single-user schema (version 0), as it was before profiles existed.
V0_SCHEMA = """
CREATE TABLE profile (id INTEGER PRIMARY KEY CHECK (id = 1), name TEXT, chat_preference TEXT,
    onboarding_step INTEGER NOT NULL DEFAULT 0, condition TEXT NOT NULL DEFAULT 'adaptive', pending_item TEXT,
    drip_date TEXT, drip_count INTEGER NOT NULL DEFAULT 0, drip_last TEXT,
    share_transcripts INTEGER NOT NULL DEFAULT 0, voice_speed REAL NOT NULL DEFAULT 0.9, created_at TEXT);
CREATE TABLE messages (id INTEGER PRIMARY KEY, session_id TEXT, role TEXT NOT NULL, content TEXT NOT NULL,
    mood TEXT, stt_confidence REAL, ts TEXT NOT NULL);
CREATE TABLE memories (id INTEGER PRIMARY KEY, kind TEXT NOT NULL, content TEXT NOT NULL, ts TEXT NOT NULL);
CREATE TABLE questionnaire_responses (id INTEGER PRIMARY KEY, instrument TEXT NOT NULL, item_id TEXT NOT NULL,
    phrasing TEXT NOT NULL, answer_text TEXT NOT NULL, score INTEGER, ts TEXT NOT NULL);
CREATE TABLE reminders (id INTEGER PRIMARY KEY, text TEXT NOT NULL, due_at TEXT NOT NULL,
    repeat TEXT NOT NULL DEFAULT 'none', active INTEGER NOT NULL DEFAULT 1, created_by TEXT NOT NULL,
    last_fired TEXT, ts TEXT NOT NULL);
CREATE TABLE meals (id INTEGER PRIMARY KEY, description TEXT NOT NULL, ts TEXT NOT NULL);
CREATE TABLE concerns (id INTEGER PRIMARY KEY, severity TEXT NOT NULL, category TEXT NOT NULL, text TEXT NOT NULL,
    acknowledged INTEGER NOT NULL DEFAULT 0, ts TEXT NOT NULL);
CREATE TABLE calendar_events (id TEXT PRIMARY KEY, summary TEXT NOT NULL, start TEXT NOT NULL, end TEXT NOT NULL,
    location TEXT, description TEXT, created_by TEXT NOT NULL, status TEXT NOT NULL DEFAULT 'confirmed',
    ts TEXT NOT NULL);
CREATE INDEX idx_messages_ts ON messages(ts);
INSERT INTO profile (id, name, onboarding_step, condition, created_at) VALUES (1, 'Johnny', 5, 'adaptive', '2026-11-24');
INSERT INTO messages (session_id, role, content, mood, ts) VALUES ('s', 'user', 'Hello', 'positive', '2026-11-25 08:00:00');
INSERT INTO messages (session_id, role, content, ts) VALUES ('s', 'assistant', 'Hi Johnny', '2026-11-25 08:00:05');
INSERT INTO memories (kind, content, ts) VALUES ('fact', 'Johnny is learning Swedish', '2026-11-25 08:01:00');
INSERT INTO meals (description, ts) VALUES ('bananas', '2026-11-25 08:02:00');
INSERT INTO questionnaire_responses (instrument, item_id, phrasing, answer_text, score, ts)
    VALUES ('TIPI', 'tipi1', 'q', 'a', 5, '2026-11-25 08:03:00');
"""


def make_v0(path) -> None:
    con = sqlite3.connect(path)
    con.executescript(V0_SCHEMA)
    con.commit()
    con.close()


def test_migrates_single_user_database(tmp_path):
    path = tmp_path / "companion.db"
    make_v0(path)
    db = Database(path)
    assert db.one("PRAGMA user_version")["user_version"] == SCHEMA_VERSION
    assert db.profile(1)["name"] == "Johnny"
    for table, n in {"messages": 2, "memories": 1, "meals": 1, "questionnaire_responses": 1}.items():
        rows = db.query(f"SELECT profile_id FROM {table}")
        assert len(rows) == n and {r["profile_id"] for r in rows} == {1}, table
    assert db.one("SELECT mood FROM messages WHERE role = 'user'")["mood"] == "positive"  # data kept
    assert glob.glob(str(path) + ".bak-v0-*"), "backup of the old database was not made"
    # Foreign keys are enforced: a row for a profile that doesn't exist is refused.
    with pytest.raises(sqlite3.IntegrityError):
        db.execute("INSERT INTO meals (profile_id, description, ts) VALUES (99, 'x', 'now')")
    # Re-opening a migrated database doesn't migrate again.
    Database(path)
    assert len(glob.glob(str(path) + ".bak-v0-*")) == 1


def test_profiles_are_isolated_and_delete_cascades():
    db = Database(":memory:")
    a, b = db.create_profile(name="Ann"), db.create_profile(name="Bob")
    memory.add_memory(db, a, "Ann grows roses", "fact")
    memory.add_memory(db, b, "Bob grows roses", "fact")  # not a duplicate: different person
    reminders.add(db, a, "Tablets", __import__("datetime").datetime(2030, 1, 1, 9))
    assert [m["content"] for m in memory.relevant_memories(db, a, "roses")] == ["Ann grows roses"]
    assert [m["content"] for m in memory.relevant_memories(db, b, "roses")] == ["Bob grows roses"]
    assert reminders.today(db, b, __import__("datetime").datetime(2030, 1, 1, 8)) == []
    assert db.delete_profile(a)
    assert db.query("SELECT * FROM memories WHERE profile_id = ?", (a,)) == []
    assert db.query("SELECT * FROM reminders") == []
    assert len(db.query("SELECT * FROM memories")) == 1
    assert [p["name"] for p in db.list_profiles()] == ["Bob"]


@pytest.fixture
def api(tmp_path, monkeypatch):
    """The real FastAPI app on a throwaway database (lifespan not run: no models are loaded)."""
    from fastapi.testclient import TestClient

    monkeypatch.setenv("DB_PATH", str(tmp_path / "api.db"))
    monkeypatch.setenv("PROFILE_MODE", "multi")
    monkeypatch.setenv("CAREGIVER_PIN", "4321")
    monkeypatch.setenv("CALENDAR_MOCK_LATENCY", "0")
    sys.modules.pop("app.main", None)
    main = importlib.import_module("app.main")
    yield TestClient(main.app), main
    sys.modules.pop("app.main", None)


def test_profile_api(api):
    client, main = api
    assert client.get("/api/profiles").json()["profiles"] == []
    assert client.get("/api/today").status_code == 400  # no profile chosen
    a = client.post("/api/profiles").json()["id"]
    b = client.post("/api/profiles").json()["id"]
    main.db.update_profile(a, name="Ann")
    memory.add_memory(main.db, a, "Ann loves crosswords", "fact")
    mid = main.db.execute("INSERT INTO meals (profile_id, description, ts) VALUES (?, 'toast', 'now')", (a,))
    pin = {"X-Caregiver-Pin": "4321"}

    over_a = client.get(f"/api/caregiver/overview?profile_id={a}", headers=pin).json()
    over_b = client.get(f"/api/caregiver/overview?profile_id={b}", headers=pin).json()
    assert [m["content"] for m in over_a["memories"]] == ["Ann loves crosswords"] and over_b["memories"] == []
    assert client.get(f"/api/today?profile_id={a}").status_code == 200
    assert client.get("/api/today?profile_id=999").status_code == 404

    # Removing a bad record only works for the profile it belongs to.
    assert client.delete(f"/api/caregiver/records/meals/{mid}?profile_id={b}", headers=pin).status_code == 404
    assert client.delete(f"/api/caregiver/records/meals/{mid}?profile_id={a}", headers=pin).status_code == 200
    assert main.db.query("SELECT * FROM meals") == []

    assert client.delete(f"/api/profiles/{a}").status_code == 401  # needs the caregiver PIN
    assert client.delete(f"/api/profiles/{a}", headers=pin).status_code == 200
    assert [p["id"] for p in client.get("/api/profiles").json()["profiles"]] == [b]


def test_websocket_needs_a_profile(api):
    client, main = api
    pid = client.post("/api/profiles").json()["id"]
    with client.websocket_connect("/ws") as ws:
        assert ws.receive_json()["type"] == "ready"
        ws.send_json({"type": "text", "text": "Hello"})
        assert ws.receive_json()["type"] == "need_profile"
        ws.send_json({"type": "hello", "profile_id": pid})
        msg = ws.receive_json()
        assert msg["type"] == "profile" and msg["profile"]["id"] == pid and not msg["profile"]["onboarded"]
