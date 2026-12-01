"""The planning step before a reply (agent.py): dates and follow-ups resolved by the planner, asking for a
missing detail and coming back to the question, grounded details, one re-search at most, the keyword
fallback, and date-aware Tavily requests."""
from __future__ import annotations

import json
from datetime import date, timedelta

import httpx
import pytest

from app import agent, lookup
from app.config import Settings
from app.db import Database
from app.engine import FILLER, MORE_FILLER, ONBOARDING, Companion
from tests.test_core import FakeLLM, collect

PID = 1
TODAY = date.today()


@pytest.fixture
def db():
    d = Database(":memory:")
    d.ensure_profile(PID)
    d.update_profile(PID, name="Johnny", onboarding_step=len(ONBOARDING), chat_preference="medium")
    return d


class ScriptedLLM(FakeLLM):
    """json_chat answers from a list, in order (planner, review, ...); then {}."""

    def __init__(self, reply: str = "Here's what I found.", plans: list[dict] | None = None):
        super().__init__(reply)
        self.plans = list(plans or [])

    async def json_chat(self, messages, schema=None):
        self.json_calls.append(messages)
        return self.plans.pop(0) if self.plans else {}


class FakeLookups:
    def __init__(self, lines=None):
        self.calls: list[lookup.LookupRequest] = []
        self.lines = lines or ["Man Utd v Everton, Tue 1 Dec, 8pm (published Mon 30 November 2026) [bbc.co.uk]"]

    async def run(self, req, town=None, country=None):
        self.calls.append(req)
        res = lookup.LookupResult(req.kind, True, [f"{line} #{len(self.calls)}" for line in self.lines])
        res.date_from, res.date_to, res.queries = req.date_from, req.date_to, req.all_queries
        return res


def search_plan(question, queries, day=TODAY, **extra):
    return {"question": question, "action": "lookup", "remember": [], "tool": "search", "queries": queries,
            "date_from": day.isoformat(), "date_to": day.isoformat(), "news": True, "local": False, **extra}


ANSWERED = {"answered": True, "queries": []}


# ---------------------------------------------------------------- planning a lookup
@pytest.mark.asyncio
async def test_planner_turns_today_into_a_date_and_searches(db):
    llm = ScriptedLLM(plans=[search_plan(
        f"Are Manchester United playing on {TODAY:%A %d %B %Y}?",
        [f"Manchester United fixture {TODAY:%d %B %Y} Johnny", "Manchester United next fixtures"]), ANSWERED])
    lk = FakeLookups()
    c = Companion(db, llm, Settings(), PID, lookups=lk)
    out = await collect(c.respond("s", "Is Manchester United playing today?"))
    assert out[0] == FILLER
    req = lk.calls[0]
    assert req.kind == "search" and req.date_from == TODAY and req.news
    assert len(req.all_queries) == 2 and "Johnny" not in req.all_queries[0]  # their name never leaves the app
    planner_prompt = llm.json_calls[0][-1]["content"]
    assert f"today is {TODAY:%Y-%m-%d}" in planner_prompt and "Is Manchester United playing today?" in planner_prompt
    context = llm.stream_calls[-1][-1]["content"]
    assert "They are asking about today" in context and "Man Utd v Everton" in context
    assert "published before the day they ask about" in context
    assert any("plan" in s for s in c.last_steps)


@pytest.mark.asyncio
async def test_follow_up_without_keywords_is_planned_with_history(db):
    tomorrow = TODAY + timedelta(days=1)
    llm = ScriptedLLM(plans=[
        search_plan("Are Manchester United playing today?", ["Manchester United fixture today"]), ANSWERED,
        search_plan("Are Manchester United playing tomorrow?", ["Manchester United fixture tomorrow"],
                    day=tomorrow), ANSWERED])
    lk = FakeLookups()
    c = Companion(db, llm, Settings(), PID, lookups=lk)
    await collect(c.respond("s", "Is Manchester United playing today?"))
    await collect(c.respond("s", "Okay. And tomorrow"))  # no question mark, no keyword: still a follow-up
    assert len(lk.calls) == 2 and lk.calls[1].date_from == tomorrow
    second_prompt = llm.json_calls[2][-1]["content"]
    assert "LAST LOOKUP" in second_prompt and "Is Manchester United playing today?" in second_prompt


@pytest.mark.asyncio
async def test_ordinary_chat_skips_the_planner(db):
    llm = ScriptedLLM("How lovely.")
    c = Companion(db, llm, Settings(), PID, lookups=FakeLookups())
    await collect(c.respond("s", "My daughter rang this morning, it was lovely"))
    assert llm.json_calls == []  # no planning call (note-taking runs later, in the background)


# ---------------------------------------------------------------- missing details
@pytest.mark.asyncio
async def test_asks_for_a_missing_detail_remembers_it_and_resumes(db):
    llm = ScriptedLLM("They play Everton tonight at eight.", plans=[
        {"question": "Is their team playing today?", "action": "ask", "remember": [], "queries": [],
         "ask_detail": "favourite_team", "ask_question": "I'd love to check. Which team do you support?"},
        search_plan("Are Manchester United playing today?", ["Manchester United fixture today"],
                    remember=[{"detail": "favourite_team", "value": "Manchester United"}]),
        ANSWERED])
    lk = FakeLookups()
    c = Companion(db, llm, Settings(), PID, lookups=lk)
    first = await collect(c.respond("s", "Is my team playing today?"))
    assert first == ["I'd love to check. Which team do you support?"] and not lk.calls
    p = db.profile(PID)
    assert p["pending_field"] == "favourite_team" and p["pending_query"] == "Is their team playing today?"

    second = await collect(c.respond("s", "Oh, Manchester United of course"))
    assert agent.known_details(db, PID)["favourite_team"] == "Manchester United"
    assert second[0] == FILLER and lk.calls[0].all_queries == ("Manchester United fixture today",)
    assert db.profile(PID)["pending_field"] is None
    assert 'WAITING FOR: favourite_team, to answer "Is their team playing today?"' in llm.json_calls[1][-1]["content"]
    context = llm.stream_calls[-1][-1]["content"]
    assert 'Earlier they asked: "Is their team playing today?"' in context
    assert "favourite team: Manchester United" in context


@pytest.mark.asyncio
async def test_weather_without_a_town_becomes_a_question(db):
    llm = ScriptedLLM(plans=[{"question": "What's the weather today?", "action": "lookup", "remember": [],
                              "tool": "weather", "queries": [], "local": True}])
    lk = FakeLookups()
    c = Companion(db, llm, Settings(), PID, lookups=lk)
    out = await collect(c.respond("s", "What's the weather doing?"))
    assert out == [agent.default_question("town")] and not lk.calls
    assert db.profile(PID)["pending_field"] == "town"


@pytest.mark.asyncio
async def test_never_asks_the_same_thing_twice_in_a_row(db):
    db.update_profile(PID, pending_field="favourite_team", pending_query="Is their team playing today?")
    llm = ScriptedLLM("No problem at all.", plans=[
        {"question": "They don't want to say.", "action": "ask", "remember": [], "queries": [],
         "ask_detail": "favourite_team", "ask_question": "Which team do you support?"}])
    c = Companion(db, llm, Settings(), PID, lookups=FakeLookups())
    out = await collect(c.respond("s", "Never mind about that"))
    assert out == ["No problem at all."] and db.profile(PID)["pending_field"] is None


def test_details_must_come_from_their_words():
    known = {"town": "Leeds"}
    proposed = [{"detail": "favourite_team", "value": "Arsenal"}, {"detail": "town", "value": "Leeds"},
                {"detail": "bank_pin", "value": "1234"}, {"detail": "gp_surgery", "value": "Park Lane Surgery"}]
    assert agent.check_details(proposed, "yes please, it's the Park Lane one", known) == {
        "gp_surgery": "Park Lane Surgery"}  # Arsenal invented, Leeds already known, bank_pin not allowed


@pytest.mark.asyncio
async def test_note_taking_learns_details_from_chat(db):
    llm = FakeLLM(data={"memories": [], "reminders": [], "appointments": [], "meals": [], "mood": "positive",
                        "details": [{"detail": "favourite_team", "value": "Leeds United"},
                                    {"detail": "pharmacy", "value": "Boots"}]})
    c = Companion(db, llm, Settings(), PID)
    await collect(c.respond("s", "I've supported Leeds United since I was a boy"))
    await c.drain()
    assert agent.known_details(db, PID) == {"favourite_team": "Leeds United"}  # Boots wasn't said


# ---------------------------------------------------------------- review: one more search at most
@pytest.mark.asyncio
async def test_unanswered_results_get_one_more_search(db):
    llm = ScriptedLLM(plans=[
        search_plan("Are Manchester United playing today?", ["Manchester United fixture today"]),
        {"answered": False, "queries": ["Manchester United fixtures December 2026"]}])
    lk = FakeLookups()
    c = Companion(db, llm, Settings(), PID, lookups=lk)
    out = await collect(c.respond("s", "Is Manchester United playing today?"))
    assert out[:2] == [FILLER, MORE_FILLER]
    assert [r.all_queries for r in lk.calls] == [("Manchester United fixture today",),
                                                  ("Manchester United fixtures December 2026",)]
    context = llm.stream_calls[-1][-1]["content"]
    assert "#1" in context and "#2" in context  # both searches' results reach the reply
    assert len(llm.json_calls) == 2  # planner + one review, no loop


# ---------------------------------------------------------------- fallback
@pytest.mark.asyncio
async def test_unusable_plan_falls_back_to_keyword_rules(db):
    db.update_profile(PID, town="Leeds")
    llm = ScriptedLLM("Sunny.", plans=[{"nonsense": True}])
    lk = FakeLookups(["Sunny in Leeds"])
    c = Companion(db, llm, Settings(), PID, lookups=lk)
    out = await collect(c.respond("s", "What's the weather like?"))
    assert out[0] == FILLER and lk.calls[0].kind == "weather"
    assert "planner failed: using keyword rules" in c.last_steps


# ---------------------------------------------------------------- Tavily with dates and country
@pytest.mark.asyncio
async def test_tavily_gets_dates_country_and_merges_two_queries():
    bodies = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        bodies.append(body)
        shared = {"title": "Fixtures", "url": "https://example.org/fixtures", "content": "Upcoming fixtures list",
                  "published_date": "Fri, 27 Nov 2026 09:00:00 GMT"}
        own = {"title": f"Match preview for {body['query']}", "url": f"https://example.org/{len(bodies)}", "content": "Match preview text",
               "published_date": "Mon, 30 Nov 2026 09:00:00 GMT"}
        return httpx.Response(200, json={"results": [own, shared]})

    t = lookup.TavilySearch("tvly-test")
    t._client = httpx.AsyncClient(base_url="https://api.tavily.com", transport=httpx.MockTransport(handler))
    day = date(2026, 12, 1)
    req = lookup.LookupRequest("search", "q1", False, news=False, queries=("q1", "q2"), date_from=day, date_to=day)
    res = await lookup.Lookups(t, None).run(req, None, "UK")
    assert len(bodies) == 2 and all("include_answer" not in b for b in bodies)
    first, second = sorted(bodies, key=lambda b: b["query"])
    assert first["country"] == second["country"] == "united kingdom"
    assert first["start_date"] == "2026-11-24" and first["end_date"] <= TODAY.isoformat()
    assert "start_date" in first and "start_date" not in second  # q2 is the broad, undated search
    assert len(res.lines) == 3  # the shared page appears once
    assert res.lines[0].startswith("Match preview for q") and "published Mon 30 November 2026" in res.lines[0]
    assert res.lines[-1].startswith("Fixtures")  # older page last


def test_context_states_the_day_asked_about():
    res = lookup.LookupResult("search", True, ["A (published Sat 28 November 2026) [x.org]"],
                              date_from=date(2026, 12, 2), date_to=date(2026, 12, 2))
    text = res.context("Are United playing tomorrow?", today=date(2026, 12, 1))
    assert "They are asking about tomorrow, Wednesday 2 December 2026." in text
    assert "An undated result can't confirm a date" in text


def test_times_and_titles_dont_split_spoken_sentences():
    from app.engine import split_sentences
    done, rest = split_sentences("They kick off at 8 p.m. UK time. See Dr. Patel at 10 a.m. on Friday. Then ")
    assert done == ["They kick off at 8 p.m. UK time.", "See Dr. Patel at 10 a.m. on Friday."] and rest == "Then "


# ---------------------------------------------------------------- the model decides (round 2 of the agent)
def weather_plan(place, **extra):
    return {"question": f"What is the weather in {place} today?", "action": "lookup", "remember": [],
            "tool": "weather", "place": place, "queries": [], "date_from": TODAY.isoformat(), **extra}


@pytest.mark.asyncio
async def test_weather_for_a_named_place_needs_no_town(db):
    llm = ScriptedLLM("It's sunny in Los Angeles.", plans=[weather_plan("Los Angeles")])
    lk = FakeLookups(["Weather in Los Angeles: 24C"])
    c = Companion(db, llm, Settings(), PID, lookups=lk)
    out = await collect(c.respond("s", "Ronnie, what is the weather in Los Angeles?"))
    assert out[0] == FILLER and lk.calls[0].kind == "weather" and lk.calls[0].query == "Los Angeles"
    assert db.profile(PID)["pending_field"] is None  # never asked where they live


@pytest.mark.asyncio
async def test_a_misheard_town_is_remembered_with_the_right_spelling(db):
    db.update_profile(PID, pending_field="town", pending_query="What films are on near them today?")
    llm = ScriptedLLM("Here's what's on.", plans=[{
        "question": "What films are showing in Trollhättan today?", "action": "lookup",
        "remember": [{"detail": "town", "value": "Trollhättan"}], "tool": "search", "place": "Trollhättan",
        "queries": ["cinema listings today"], "date_from": TODAY.isoformat()}, ANSWERED])
    lk = FakeLookups()
    c = Companion(db, llm, Settings(), PID, lookups=lk)
    out = await collect(c.respond("s", "I live in Troll Hetan."))
    assert db.profile(PID)["town"] == "Trollhättan"
    assert out[0] == FILLER and lk.calls[0].all_queries == ("cinema listings today Trollhättan",)
    assert 'Earlier they asked: "What films are on near them today?"' in llm.stream_calls[-1][-1]["content"]


@pytest.mark.asyncio
async def test_yes_after_an_offer_is_planned(db):
    db.update_profile(PID, town="Leeds")
    llm = ScriptedLLM("Sunny.", plans=[weather_plan("Leeds")])
    lk = FakeLookups()
    c = Companion(db, llm, Settings(), PID, lookups=lk)
    c._save("assistant", "I can look up the weather for you. Would you like me to check?", "s")
    await collect(c.respond("s", "Yes. Check."))  # not a question, no keyword: the offer makes it plannable
    assert len(llm.json_calls) == 1 and lk.calls and lk.calls[0].query == "Leeds"


def test_sounds_like_grounding():
    assert agent.grounded_detail("Trollhättan", "I live in Troll Hetan.")
    assert agent.grounded_detail("Harrogate", "I live in Hara Gate")
    assert not agent.grounded_detail("York", "I work in the garden")  # short names must match exactly
    assert not agent.grounded_detail("Arsenal", "yes please")


class ParallelLLM(ScriptedLLM):
    parallel = True


@pytest.mark.asyncio
async def test_parallel_llm_plans_every_turn_without_slowing_chat(db):
    llm = ParallelLLM("How lovely to hear.", plans=[
        {"question": "Their daughter rang.", "action": "answer", "remember": [], "queries": []}])
    c = Companion(db, llm, Settings(), PID, lookups=FakeLookups())
    out = await collect(c.respond("s", "My daughter rang this morning"))
    assert out == ["How lovely to hear."]
    assert len(llm.json_calls) == 1 and len(llm.stream_calls) == 1  # planned, and the early reply was used
    assert "used the reply written while planning" in c.last_steps


@pytest.mark.asyncio
async def test_parallel_llm_drops_the_early_reply_when_a_lookup_is_needed(db):
    llm = ParallelLLM("Here you go.", plans=[weather_plan("Stockholm"), ANSWERED])
    lk = FakeLookups(["Weather in Stockholm: -2C"])
    c = Companion(db, llm, Settings(), PID, lookups=lk)
    out = await collect(c.respond("s", "What's the weather in Sweden today?"))
    assert out[0] == FILLER and lk.calls[0].query == "Stockholm"
    assert "Weather in Stockholm" in llm.stream_calls[-1][-1]["content"]  # the reply used the lookup
