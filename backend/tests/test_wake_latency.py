from __future__ import annotations

import asyncio
import dataclasses

import pytest

from app.config import Settings
from app.db import Database
from app.engine import ONBOARDING, Companion
from app.wake import find_wake, is_goodbye


@pytest.mark.parametrize("text,remainder", [
    ("Hi Ronnie.", ""),
    ("Hey Ronny, what's the weather like?", "what's the weather like?"),
    ("Hello Ronni", ""),
    ("Ronnie, remind me to call Sue", "remind me to call Sue"),
    ("Oh hi Rani how are you", "how are you"),  # weaker match accepted after a greeting
])
def test_wake_phrase_variants(text, remainder):
    r = find_wake(text, "Ronnie")
    assert r.woke and r.remainder == remainder


@pytest.mark.parametrize("text", [
    "The news is on at six",
    "I was running for the bus",
    "Pass me the remote please, it's by the window, Ronnie",  # name too late in the sentence
    "",
])
def test_wake_ignores_other_speech(text):
    assert not find_wake(text, "Ronnie").woke


def test_goodbye():
    assert is_goodbye("Goodbye Ronnie")
    assert is_goodbye("That's all for now, thanks")
    assert not is_goodbye("My friend said goodbye to her old house last year and moved to Spain")


class SlowJsonLLM:
    """Streams instantly; json_chat (extraction) is slow and records cancellations."""

    def __init__(self):
        self.json_started = 0
        self.json_cancelled = 0
        self.json_finished = 0

    async def stream_chat(self, messages):
        yield "Lovely. "

    async def json_chat(self, messages, schema=None):
        self.json_started += 1
        try:
            await asyncio.sleep(0.3)
        except asyncio.CancelledError:
            self.json_cancelled += 1
            raise
        self.json_finished += 1
        return {"mood": "positive"}


async def test_extraction_yields_to_new_turn():
    db = Database(":memory:")
    pid = db.create_profile(name="Margaret", onboarding_step=len(ONBOARDING))
    llm = SlowJsonLLM()
    c = Companion(db, llm, dataclasses.replace(Settings(), extraction_delay_seconds=0.05), pid)
    [s async for s in c.respond("s", "Hello there")]
    await asyncio.sleep(0.15)  # idle delay passed: extraction has started
    assert llm.json_started == 1
    c.begin_turn()  # the user starts speaking
    await asyncio.sleep(0.05)
    assert llm.json_cancelled == 1 and llm.json_finished == 0
    c.end_turn()
    await asyncio.sleep(0.6)  # retried once idle again
    assert llm.json_finished == 1
    assert db.one("SELECT mood FROM messages WHERE role='user'")["mood"] == "positive"
    await c.close()


def test_history_slides_in_blocks():
    db = Database(":memory:")
    c = Companion(db, None, dataclasses.replace(Settings(), history_messages=4), db.create_profile())
    starts = []
    for i in range(12):
        mid = c._save("user" if i % 2 == 0 else "assistant", f"m{i}", "s")
        hist = c._history(mid + 1)
        starts.append(hist[0]["content"])
        assert 4 <= len(hist) <= 7 or len(hist) == i + 1
    # The first message in the prompt only changes every 4 messages, not every turn.
    assert starts == ["m0"] * 7 + ["m4"] * 4 + ["m8"]


@pytest.mark.parametrize("text", ["Bonnie and Clyde is on TV", "Hey Johnny", "Connie rang earlier"])
def test_similar_other_names_do_not_wake(text):
    assert not find_wake(text, "Ronnie").woke


def test_aliases():
    assert find_wake("Hi Lonnie", "Ronnie", aliases=("Lonnie",)).woke
