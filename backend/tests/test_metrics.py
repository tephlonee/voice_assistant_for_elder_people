"""Observability: events are recorded with the right labels, tokens and cost, and never any conversation text."""
from __future__ import annotations

import asyncio
import json
import time
from types import SimpleNamespace

import pytest

from app import metrics
from app.llm import OpenAIProvider


@pytest.fixture
def rec(tmp_path):
    r = metrics.configure(tmp_path / "metrics.db", metrics.Prices(input=1.0, cached=0.1, output=4.0))
    yield r
    metrics.disable()


def rows(rec, kind=None):
    return [dict(r) for r in rec.rows(0) if kind is None or r["kind"] == kind]


class Completions:
    """Fake OpenAI client: streams two words then a usage chunk; JSON calls return usage too."""

    def __init__(self, fail=False):
        self.fail = fail

    async def create(self, **kw):
        if self.fail:
            raise RuntimeError("boom")
        usage = SimpleNamespace(prompt_tokens=1000, completion_tokens=50,
                                prompt_tokens_details=SimpleNamespace(cached_tokens=800),
                                completion_tokens_details=SimpleNamespace(reasoning_tokens=20))
        if kw.get("stream"):
            assert kw["stream_options"] == {"include_usage": True}

            async def gen():
                for piece in ["Hello ", "there."]:
                    await asyncio.sleep(0)
                    yield SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content=piece))], usage=None)
                yield SimpleNamespace(choices=[], usage=usage)
            return gen()
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content='{"a": 1}'))], usage=usage)


def provider(fail=False):
    return OpenAIProvider("key", "gpt-4.1-mini", client=SimpleNamespace(chat=SimpleNamespace(completions=Completions(fail))))


async def test_json_call_records_purpose_tokens_and_cost(rec):
    metrics.profile(7)
    with metrics.purpose("planner"):
        assert await provider().json_chat([{"role": "user", "content": "JSON"}]) == {"a": 1}
    [r] = rows(rec, "llm")
    assert (r["purpose"], r["profile_id"], r["model"]) == ("planner", 7, "gpt-4.1-mini")
    assert (r["input_tokens"], r["cached_tokens"], r["output_tokens"], r["reasoning_tokens"]) == (1000, 800, 50, 20)
    # 200 fresh * $1 + 800 cached * $0.10 + 50 out * $4, per million
    assert r["cost_usd"] == pytest.approx((200 * 1 + 800 * 0.1 + 50 * 4) / 1e6)
    assert r["ok"] == 1 and r["cancelled"] == 0


async def test_stream_label_is_taken_where_the_call_is_made(rec):
    with metrics.purpose("speculative"):
        stream = provider().stream_chat([{"role": "user", "content": "hi"}])
    assert "".join([c async for c in stream]) == "Hello there."  # read outside the block
    [r] = rows(rec, "llm")
    assert r["purpose"] == "speculative" and r["first_ms"] is not None and r["input_tokens"] == 1000


async def test_unlabelled_stream_counts_as_reply(rec):
    _ = [c async for c in provider().stream_chat([{"role": "user", "content": "hi"}])]
    assert rows(rec, "llm")[0]["purpose"] == "reply"


async def test_cancelled_stream_is_marked(rec):
    with metrics.purpose("speculative"):
        stream = provider().stream_chat([{"role": "user", "content": "hi"}])

    from app.engine import _Speculative
    spec = _Speculative(stream)   # as the engine does: reply written while planning...
    await asyncio.sleep(0)
    spec.cancel()                 # ...then not needed
    await asyncio.sleep(0.05)
    [r] = rows(rec, "llm")
    assert r["cancelled"] == 1 and r["ok"] == 1


async def test_failed_call_is_marked(rec):
    with metrics.purpose("review"), pytest.raises(RuntimeError):
        await provider(fail=True).json_chat([{"role": "user", "content": "JSON"}])
    [r] = rows(rec, "llm")
    assert r["purpose"] == "review" and r["ok"] == 0


def test_record_without_configure_does_nothing():
    metrics.disable()
    metrics.record("llm", purpose="reply")  # no error, nowhere to write


def test_old_events_are_removed(tmp_path):
    r = metrics.Recorder(tmp_path / "m.db")
    r.record("turn", ts=time.time() - 100 * 86400, ms=1)
    r.record("turn", ms=2)
    r.close()
    r = metrics.Recorder(tmp_path / "m.db", keep_days=90)
    assert [x["ms"] for x in r.rows(0)] == [2]


def test_report_and_demo(tmp_path):
    r = metrics.Recorder(tmp_path / "m.db", metrics.Prices(1, 0.1, 4))
    metrics.demo(r)
    text = metrics.report(r.rows(0), 24)
    for part in ("LLM calls by purpose", "planner", "speculative", "speech-to-text", "Slowest turns", "ignored"):
        assert part in text
    assert "per turn" in text


async def test_conversation_text_is_never_stored(rec, tmp_path):
    """Run a real turn through the Companion and check no words from it reach the metrics file."""
    from app.config import Settings
    from app.db import Database
    from app.engine import Companion
    from tests.test_agent import ParallelLLM, search_plan  # noqa: F401  (reuse the fakes)

    secret = "Margaret's grandson Bartholomew"

    class LLM:
        parallel = False

        def stream_chat(self, messages):
            async def gen():
                with metrics.purpose("reply"):
                    metrics.record("llm", input_tokens=10, output_tokens=3)
                yield "That sounds lovely."
            return gen()

        async def json_chat(self, messages, schema=None):
            return {}

    db = Database(tmp_path / "c.db")
    db.ensure_profile(1)
    c = Companion(db, LLM(), Settings(), 1)
    c.update_profile(onboarding_step=99, name="Johnny")
    metrics.record("stt", extra={"words": 4, "decision": "reply"})
    _ = [s async for s in c.respond("s", f"I saw {secret} today")]
    raw = (tmp_path / "metrics.db").read_bytes()
    assert b"Bartholomew" not in raw and b"Johnny" not in raw
    assert all("Bartholomew" not in json.dumps(dict(x)) for x in rec.rows(0))
