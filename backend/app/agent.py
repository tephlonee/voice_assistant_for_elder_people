"""The thinking step before a reply: does Ronnie have what it needs to answer, and if not, where does it get it?

Each turn that might need more than conversation (a question, an answer to something Ronnie asked, a
follow-up to a lookup) goes through a short, bounded loop. Code does the cheap, safe parts; the LLM only
makes the judgements:

  1. Gather what's known (code, every time): date and time, the profile's named DETAILS (town, favourite
     team...), memories that match the message (embeddings), the last few messages, what Ronnie was
     waiting for, and the last thing it looked up.
  2. plan() (LLM, one JSON call): understand the question in context ("what about tomorrow?" after a football
     question; "today" -> 1 December 2026; misheard words), then choose:
        answer  - nothing more is needed (chat, or it's in the calendar/memories)
        ask     - a detail is missing (e.g. which team they support): ask them, and come back to the question
        lookup  - call a tool (weather, web search) with real dates and focused queries
     and list details their message gave (e.g. "I support Leeds") so they're remembered.
  3. The engine acts on the plan: asks, or speaks a filler while the tool runs.
  4. review() (LLM, at most once): if the search results don't answer the question, one more search with
     better queries. Never more, so a reply can't turn into a long silence.

Saving: the LLM never writes to the database. It can only propose values for the DETAILS listed below; code
checks the value against the user's own words (the same grounding idea as memories) and saves it.

Small local models handle a JSON plan much better than native tool calling, and it works the same with
Ollama and OpenAI. If the plan call fails, the engine falls back to keyword rules (lookup.plan_lookup).
"""
from __future__ import annotations

import json
import logging
import re
import unicodedata
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from datetime import date, datetime
from typing import Any

from . import lookup, memory, metrics
from .db import Database, now_str
from .llm import LLMProvider

log = logging.getLogger(__name__)

# Named facts Ronnie can know about someone and use for tools. town/country live in the profiles table
# (the caregiver can set them); the rest in the details table. Add new ones here: nothing else to change.
DETAILS: dict[str, str] = {
    "town": "the town or city they live in (needed for weather and anything local)",
    "country": "the country they live in",
    "favourite_team": "the sports team they support",
    "favourite_sport": "the sport they like to follow",
    "gp_surgery": "their doctor's surgery",
    "pharmacy": "the pharmacy or chemist they use",
    "place_of_worship": "the church, mosque, temple or other place of worship they go to",
}
PROFILE_DETAILS = ("town", "country")

TOOLS: dict[str, str] = {
    "weather": "the weather forecast (today and the next two days) for a place",
    "search": "a web search: news, sport fixtures and results, TV, cinema, prices, opening times, events",
}

ACTIONS = ("answer", "ask", "lookup")

PLAN_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "question": {"type": "string"},
        "action": {"type": "string", "enum": list(ACTIONS)},
        "remember": {"type": "array", "items": {
            "type": "object",
            "properties": {"detail": {"type": "string"}, "value": {"type": "string"}},
            "required": ["detail", "value"]}},
        "ask_detail": {"type": ["string", "null"]},
        "ask_question": {"type": ["string", "null"]},
        "tool": {"type": ["string", "null"]},
        "place": {"type": ["string", "null"]},
        "queries": {"type": "array", "items": {"type": "string"}},
        "date_from": {"type": ["string", "null"]},
        "date_to": {"type": ["string", "null"]},
        "news": {"type": "boolean"},
    },
    "required": ["question", "action", "remember", "queries"],
}

REVIEW_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {"answered": {"type": "boolean"}, "queries": {"type": "array", "items": {"type": "string"}}},
    "required": ["answered", "queries"],
}

PLANNER_RULES = """You are the planning step of a voice companion for an older person. You do NOT write the reply.
Read their latest message in the context of the conversation and decide what the companion needs before it can
answer well. Return only a JSON object:
{"question": the latest message rewritten as one complete, standalone question or statement, with relative
   dates turned into real dates ("today" -> "Tuesday 1 December 2026"), misheard words corrected, and
   follow-ups resolved from the conversation ("what about tomorrow?" after a football question -> that team on
   tomorrow's date; "yes, check" after you offered to look something up -> that thing),
 "action": "answer" | "ask" | "lookup",
 "remember": details their LATEST message states about themselves, as [{"detail": a detail name,
   "value": the value, correctly spelled}],
 "ask_detail": when action is "ask": the missing detail name, else null,
 "ask_question": when action is "ask": one short, friendly question that says why you need it, else null,
 "tool": when action is "lookup": "weather" or "search", else null,
 "place": the place the question is about, correctly spelled ("Troll Hetan" -> "Trollhättan"), or their town
   when it's about where they are (the weather "here", "near me", "local"), else null,
 "queries": for "search": 1 or 2 short web search queries: topic words, the place if any, explicit dates;
   never the person's name or private details. Else [],
 "date_from", "date_to": the day(s) the question is about as YYYY-MM-DD, or null,
 "news": true for news, sport results and fixtures, false otherwise}

Rules:
- "lookup" whenever the answer needs current information from outside: weather, news, sport, TV, cinema,
  prices, opening times, events, anything you'd need to check. Their calendar, reminders and what they told you
  are already known: use "answer" for those.
- Use the place they name, anywhere in the world. Only when the question is about where THEY are and their
  town isn't KNOWN, use "ask" for town. A country isn't enough for weather: use its capital or best-known city
  and say so in "question" ("weather in Sweden" -> Stockholm).
- If the answer depends on something about them that isn't KNOWN and the memories don't say it ("is my team
  playing?" without favourite_team), use "ask". Never guess it.
- If their message answers what you were WAITING FOR, put it in "remember" (spelled correctly) and carry on with
  the original question, usually "lookup". If they decline, "answer".
- Their words come from speech recognition and may be misheard: read them by sound and context
  ("mark schedule" = "match schedule", "primary fixtures" = "Premier League fixtures", "Troll Hetan" =
  "Trollhättan"). Don't ask about spelling.
- Chit-chat, feelings, stories and thanks: "answer", with no queries.
- For sport, search for the specific day ("Manchester United fixture 1 December 2026") and, as a second
  query, the team's upcoming fixtures, so there is an answer even if they don't play that day."""

PLANNER_EXAMPLES = """Examples (for a different person; today in these examples is Monday 7 April 2025):
KNOWN: town: York | favourite_team: unknown
LATEST MESSAGE: "is my team playing tonight"
{"question": "Is their team playing on Monday 7 April 2025?", "action": "ask", "remember": [],
 "ask_detail": "favourite_team", "ask_question": "I'd love to check for you. Which team do you support?",
 "tool": null, "place": null, "queries": [], "date_from": "2025-04-07", "date_to": "2025-04-07", "news": true}

WAITING FOR: favourite_team, to answer "Is their team playing on Monday 7 April 2025?"
LATEST MESSAGE: "oh it's Leeds United, always has been"
{"question": "Are Leeds United playing on Monday 7 April 2025?", "action": "lookup",
 "remember": [{"detail": "favourite_team", "value": "Leeds United"}], "ask_detail": null, "ask_question": null,
 "tool": "search", "place": null, "queries": ["Leeds United fixture 7 April 2025", "Leeds United next fixtures April 2025"],
 "date_from": "2025-04-07", "date_to": "2025-04-07", "news": true}

KNOWN: town: unknown
LATEST MESSAGE: "what's the weather like in Los Angeles"
{"question": "What is the weather in Los Angeles on Monday 7 April 2025?", "action": "lookup", "remember": [],
 "ask_detail": null, "ask_question": null, "tool": "weather", "place": "Los Angeles", "queries": [],
 "date_from": "2025-04-07", "date_to": "2025-04-07", "news": false}

KNOWN: town: unknown
LATEST MESSAGE: "what films are on at the pictures near me tonight"
{"question": "What films are showing at cinemas near them on Monday 7 April 2025?", "action": "ask",
 "remember": [], "ask_detail": "town", "ask_question": "I'd be glad to look. Which town do you live in?",
 "tool": "search", "place": null, "queries": [], "date_from": "2025-04-07", "date_to": "2025-04-07", "news": false}

WAITING FOR: town, to answer "What films are showing at cinemas near them on Monday 7 April 2025?"
LATEST MESSAGE: "I live in Hara Gate"
{"question": "What films are showing at cinemas in Harrogate on Monday 7 April 2025?", "action": "lookup",
 "remember": [{"detail": "town", "value": "Harrogate"}], "ask_detail": null, "ask_question": null,
 "tool": "search", "place": "Harrogate", "queries": ["cinema listings Harrogate 7 April 2025", "Harrogate cinema films showing"],
 "date_from": "2025-04-07", "date_to": "2025-04-07", "news": false}

LATEST MESSAGE: "my daughter rang this morning, it was lovely"
{"question": "Their daughter rang this morning and it was lovely.", "action": "answer", "remember": [],
 "ask_detail": null, "ask_question": null, "tool": null, "place": null, "queries": [], "date_from": null,
 "date_to": null, "news": false}"""


@dataclass
class Plan:
    question: str                 # the message as a complete question, with real dates
    action: str = "answer"        # answer | ask | lookup
    remember: dict[str, str] = field(default_factory=dict)   # detail -> value (already checked)
    ask_detail: str | None = None
    ask_question: str | None = None
    request: lookup.LookupRequest | None = None
    source: str = "llm"           # llm | keywords (fallback)
    steps: list[str] = field(default_factory=list)   # what happened, for logs and the CLI

    def describe(self) -> str:
        if self.action == "ask":
            return f"ask for {self.ask_detail}: {self.ask_question!r}"
        if self.action == "lookup" and self.request:
            r = self.request
            dates = f" dates {r.date_from}..{r.date_to}" if r.date_from else ""
            what = list(r.all_queries) if r.kind == "search" else f"for {r.query}"
            return f"lookup {r.kind} {what}{dates}"
        return "answer (nothing to look up)"


# ---------------------------------------------------------------- details (what Ronnie knows by name)
def known_details(db: Database, pid: int) -> dict[str, str]:
    p = db.profile(pid)
    known = {k: p[k] for k in PROFILE_DETAILS if p.get(k)}
    for row in db.query("SELECT key, value FROM details WHERE profile_id = ?", (pid,)):
        if row["key"] in DETAILS:
            known.setdefault(row["key"], row["value"])
    return known


def save_detail(db: Database, pid: int, key: str, value: str, evidence: str | None = None) -> None:
    if key not in DETAILS:
        raise ValueError(f"Unknown detail {key!r}")
    if key in PROFILE_DETAILS:
        db.update_profile(pid, **{key: value})
    else:
        db.execute("INSERT INTO details (profile_id, key, value, evidence, ts) VALUES (?, ?, ?, ?, ?) "
                   "ON CONFLICT(profile_id, key) DO UPDATE SET value = excluded.value, "
                   "evidence = excluded.evidence, ts = excluded.ts", (pid, key, value, evidence, now_str()))
    log.info("Remembered %s = %r for profile %d", key, value, pid)


def _letters(text: str) -> str:
    """Lower-case letters and digits only, accents removed: "Trollhättan" -> "trollhattan"."""
    plain = unicodedata.normalize("NFKD", text)
    plain = "".join(c for c in plain if not unicodedata.combining(c)).lower()
    return re.sub(r"[^a-z0-9 ]+", " ", plain)


def grounded_detail(value: str, user_text: str) -> bool:
    """Only save a value their own words support, so the planner can't invent a team or a town.

    Speech recognition mangles names ("Troll Hetan" for Trollhättan), so a value counts if it is in their
    words or SOUNDS like one to three of their words run together (letter similarity of 75% or more).
    "it's Leeds United" supports "Leeds United", "I live in Troll Hetan" supports "Trollhättan", "yes please"
    supports nothing."""
    if memory.tokens(value) & memory.tokens(user_text):
        return True
    target = _letters(value).replace(" ", "")
    words = _letters(user_text).split()
    if len(target) < 6:  # short names ("York") must match exactly: "York" and "work" look alike
        return False
    for n in (1, 2, 3):
        for i in range(len(words) - n + 1):
            if SequenceMatcher(None, target, "".join(words[i:i + n])).ratio() >= 0.75:
                return True
    return False


def check_details(proposed: Any, user_text: str, known: dict[str, str]) -> dict[str, str]:
    out: dict[str, str] = {}
    for item in proposed if isinstance(proposed, list) else []:
        if not isinstance(item, dict):
            continue
        key, value = str(item.get("detail", "")).strip(), " ".join(str(item.get("value", "")).split())
        if key not in DETAILS or not 1 < len(value) <= 60 or known.get(key, "").lower() == value.lower():
            continue
        if grounded_detail(value, user_text):
            out[key] = value
        else:
            log.info("Rejected detail %s=%r (not in what they said)", key, value)
    return out


# ---------------------------------------------------------------- planning
def _parse_date(value: Any) -> date | None:
    try:
        return date.fromisoformat(str(value).strip()[:10]) if value else None
    except ValueError:
        return None


def _clean_query(q: Any, private: tuple[str, ...]) -> str:
    q = " ".join(str(q).split())[:120]
    for word in private:
        if word:
            q = re.sub(rf"\b{re.escape(word)}\b", " ", q, flags=re.I)
    return " ".join(q.split())


class Planner:
    def __init__(self, llm: LLMProvider):
        self.llm = llm

    def prompt(self, text: str, *, now: datetime, known: dict[str, str], memories: list[str],
               history: list[dict[str, str]], waiting: tuple[str, str] | None, last_lookup: str | None) -> list[dict]:
        lines = [f"NOW: {now:%A} {now.day} {now:%B %Y}, {now:%H:%M} (today is {now:%Y-%m-%d})",
                 "KNOWN: " + " | ".join(f"{k}: {known.get(k, 'unknown')}" for k in DETAILS)]
        if memories:
            lines.append("MEMORIES (things they told you before):\n" + "\n".join(f"- {m}" for m in memories))
        if waiting:
            lines.append(f'WAITING FOR: {waiting[0]}, to answer "{waiting[1]}"')
        if last_lookup:
            lines.append(f'LAST LOOKUP: "{last_lookup}"')
        if history:
            lines.append("CONVERSATION (oldest first):\n" + "\n".join(
                f"{'Them' if h['role'] == 'user' else 'You'}: {h['content'][:300]}" for h in history))
        lines.append(f'LATEST MESSAGE: "{text}"')
        system = "\n\n".join([PLANNER_RULES, "Detail names: " + "; ".join(f"{k} = {v}" for k, v in DETAILS.items()),
                              "Tools: " + "; ".join(f"{k}: {v}" for k, v in TOOLS.items()),
                              PLANNER_EXAMPLES])
        return [{"role": "system", "content": system}, {"role": "user", "content": "\n".join(lines) + "\nJSON:"}]

    async def plan(self, text: str, *, now: datetime, known: dict[str, str], memories: list[str] | None = None,
                   history: list[dict[str, str]] | None = None, waiting: tuple[str, str] | None = None,
                   last_lookup: str | None = None, private: tuple[str, ...] = ()) -> Plan | None:
        """One LLM call -> a checked Plan, or None if the model's answer can't be used (caller falls back)."""
        messages = self.prompt(text, now=now, known=known, memories=memories or [], history=history or [],
                               waiting=waiting, last_lookup=last_lookup)
        try:
            with metrics.purpose("planner"):
                data = await self.llm.json_chat(messages, schema=PLAN_SCHEMA)
        except Exception as e:
            log.warning("Planner call failed: %s", e)
            return None
        if not isinstance(data, dict) or data.get("action") not in ACTIONS:
            log.warning("Planner returned an unusable plan: %r", str(data)[:300])
            return None
        return self.check(data, text, known, waiting, private)

    @staticmethod
    def check(data: dict[str, Any], text: str, known: dict[str, str], waiting: tuple[str, str] | None,
              private: tuple[str, ...] = ()) -> Plan:
        """Turn the model's JSON into a safe Plan. The model's decisions stand (which tool, which place, what to
        search for); code only drops what isn't allowed or isn't safe: unknown detail names, details their
        words don't support, private names in queries, and asking the same thing twice in a row. The one
        thing it fills in is a missing place for the weather (their town, or a question asking for it)."""
        question = " ".join(str(data.get("question") or text).split())[:300]
        plan = Plan(question, data["action"], check_details(data.get("remember"), text, known))
        plan.steps.append(f"planner: {json.dumps(data, ensure_ascii=False)[:700]}")
        have = {**known, **plan.remember}

        if plan.action == "lookup":
            tool = data.get("tool") if data.get("tool") in TOOLS else ("search" if data.get("queries") else "weather")
            place = " ".join(str(data.get("place") or "").split())[:80] or None
            date_from = _parse_date(data.get("date_from"))
            date_to = _parse_date(data.get("date_to")) or date_from
            if tool == "weather":
                place = place or have.get("town")
                if place:
                    plan.request = lookup.LookupRequest("weather", place, False, date_from=date_from,
                                                        date_to=date_to)
                else:
                    plan.action, plan.ask_detail = "ask", "town"
            else:
                queries = [q for q in (_clean_query(q, private) for q in (data.get("queries") or [])[:2]) if q]
                queries = queries or [_clean_query(question, private)]
                if place:  # make sure the place is in the searches ("cinema listings" alone is useless)
                    queries = [q if _letters(place).strip() in _letters(q) else f"{q} {place}" for q in queries]
                plan.request = lookup.LookupRequest(
                    "search", queries[0], False, news=bool(data.get("news")), queries=tuple(queries),
                    date_from=date_from, date_to=date_to)

        if plan.action == "ask":
            detail = plan.ask_detail or str(data.get("ask_detail") or "")
            if detail not in DETAILS or have.get(detail) or (waiting and waiting[0] == detail):
                # Unknown, already known, or we asked last turn and they didn't say: don't ask again, reply.
                plan.steps.append(f"not asking for {detail!r} (unknown, known, or asked last turn)")
                plan.action, plan.ask_detail = "answer", None
            else:
                plan.ask_detail = detail
                asked = " ".join(str(data.get("ask_question") or "").split())
                plan.ask_question = asked if asked.endswith("?") and len(asked) < 200 else default_question(detail)
        return plan

    async def review(self, question: str, result: lookup.LookupResult, today: date,
                     private: tuple[str, ...] = ()) -> tuple[str, ...]:
        """Do the search results answer the question? If not, up to 2 better queries (else ())."""
        if not result.ok or result.kind != "search":
            return ()
        messages = [
            {"role": "system", "content": (
                "You check web search results for a voice companion. Today is "
                f"{today:%A} {today.day} {today:%B %Y}. Pages published before the day asked about that say "
                "'today' or 'next' are about an earlier day. Return JSON: {\"answered\": true if the results "
                "clearly answer the question for the right date, \"queries\": [] if answered, else 1-2 better, "
                "short web search queries with explicit dates]}.")},
            {"role": "user", "content": f'QUESTION: "{question}"\nQUERIES USED: {list(result.queries)}\n'
                                        "RESULTS:\n" + "\n".join(f"- {line}" for line in result.lines) + "\nJSON:"},
        ]
        try:
            with metrics.purpose("review"):
                data = await self.llm.json_chat(messages, schema=REVIEW_SCHEMA)
        except Exception as e:
            log.warning("Review call failed: %s", e)
            return ()
        if not isinstance(data, dict) or data.get("answered") is not False:
            return ()
        used = {q.lower() for q in result.queries}
        new = [q for q in (_clean_query(q, private) for q in (data.get("queries") or [])[:2]) if q and q.lower() not in used]
        return tuple(new)


def default_question(detail: str) -> str:
    return {
        "town": "I'd be glad to check that for you. Which town do you live in?",
        "country": "Which country do you live in?",
        "favourite_team": "I'd love to check for you. Which team do you support?",
        "favourite_sport": "Which sport do you like to follow?",
        "gp_surgery": "Which doctor's surgery are you with?",
        "pharmacy": "Which chemist do you usually use?",
        "place_of_worship": "Which place of worship do you go to?",
    }.get(detail, "Could you tell me a little more?")


def might_need_planning(text: str, waiting: bool, recent_lookup: bool) -> bool:
    """Cheap gate so ordinary chat doesn't pay for a planner call: questions, requests, answers to what Ronnie
    asked, and follow-ups shortly after a lookup ("what about tomorrow", "check it again")."""
    return (waiting or recent_lookup or bool(lookup._QUESTION.search(text))
            or lookup.plan_lookup(text) is not None)


if __name__ == "__main__":
    # Hand test from backend/ (or: docker compose exec backend python -m app.agent ...). Works on a COPY of the
    # database, so nothing real is changed. Prints every step: what was known, the plan, what was searched.
    #   python -m app.agent "Is Manchester United playing today?" --profile 1
    #   python -m app.agent "What about tomorrow?" --history "Is Manchester United playing today?" --profile 1
    #   python -m app.agent "Is my team playing tonight?" --name Ann --town York        (fresh profile)
    #   python -m app.agent "What's the weather like?" --search mock --no-lookup
    import argparse
    import asyncio
    import dataclasses
    import shutil
    import sys
    import tempfile
    from pathlib import Path

    from .config import Settings
    from .llm import make_provider

    ap = argparse.ArgumentParser(prog="python -m app.agent", description="See how Ronnie plans a reply.")
    ap.add_argument("text", help="What they say")
    ap.add_argument("--history", action="append", default=[],
                    help="Earlier messages, oldest first. Prefix with 'ronnie:' for Ronnie's lines (repeatable)")
    ap.add_argument("--profile", type=int, help="Use this profile from a copy of the real database")
    ap.add_argument("--db", help="Database to copy (default: DB_PATH)")
    ap.add_argument("--name", default="Ann", help="Name for a fresh test profile (when --profile isn't given)")
    ap.add_argument("--town")
    ap.add_argument("--team", help="Set favourite_team on the test profile")
    ap.add_argument("--waiting", nargs=2, metavar=("DETAIL", "QUESTION"),
                    help='Pretend Ronnie just asked for DETAIL to answer QUESTION')
    ap.add_argument("--search", choices=["tavily", "searxng", "mock", "none"], help="Override SEARCH_PROVIDER")
    ap.add_argument("--no-lookup", action="store_true", help="Only plan; don't call weather/search")
    ap.add_argument("--reply", action="store_true", help="Also run the whole turn and print Ronnie's reply")
    args = ap.parse_args()
    logging.basicConfig(level=logging.WARNING, format="   [%(name)s] %(message)s")

    s = Settings()
    if args.search:
        s = dataclasses.replace(s, search_provider=args.search)

    async def main() -> None:
        tmp = Path(tempfile.mkdtemp(prefix="ronnie-agent-"))
        if args.profile:
            src = Path(args.db or s.db_path)
            if not src.exists():
                sys.exit(f"No database at {src}")
            shutil.copy(src, tmp / "copy.db")
            db = Database(tmp / "copy.db")
            pid = args.profile
            db.profile(pid)
            print(f"Using a copy of {src}, profile {pid} (the real database is not changed)")
        else:
            db = Database(tmp / "test.db")
            pid = db.create_profile(name=args.name, onboarding_step=99, chat_preference="medium")
            print(f"Fresh test profile {args.name!r} in {tmp / 'test.db'}")
        if args.town:
            db.update_profile(pid, town=args.town)
        if args.team:
            save_detail(db, pid, "favourite_team", args.team)
        if args.waiting:
            db.update_profile(pid, pending_field=args.waiting[0], pending_query=args.waiting[1])
        for h in args.history:
            role, content = ("assistant", h.split(":", 1)[1].strip()) if h.lower().startswith("ronnie:") \
                else ("user", h)
            db.execute("INSERT INTO messages (profile_id, session_id, role, content, ts) VALUES (?, 'cli', ?, ?, ?)",
                       (pid, role, content, now_str()))
        llm = make_provider(s)
        lookups = lookup.make_lookups(s)
        try:
            if args.reply:
                from .engine import Companion
                c = Companion(db, llm, s, pid, lookups=lookups)
                print(f"\nThem: {args.text}")
                async for sentence in c.respond("cli", args.text):
                    print(f"{s.persona_name}: {sentence}")
                print("\nSteps:\n" + "\n".join(f"  {x}" for x in c.last_steps))
                await c.close()  # in the app, note-taking runs later in the background; skip it here
                return
            p = db.profile(pid)
            known = known_details(db, pid)
            mems = [m["content"] for m in memory.relevant_memories(db, pid, args.text, k=4, include_core=False)]
            history = db.query("SELECT role, content FROM messages WHERE profile_id = ? ORDER BY id DESC LIMIT 6",
                               (pid,))[::-1]
            waiting = (p["pending_field"], p["pending_query"]) if p["pending_field"] else None
            print(f"\nNow:      {datetime.now():%A %d %B %Y %H:%M}")
            print("Known:    " + (", ".join(f"{k}={v}" for k, v in known.items()) or "nothing"))
            print("Memories: " + ("; ".join(mems) or "none matched"))
            if waiting:
                print(f"Waiting:  {waiting[0]} (for {waiting[1]!r})")
            print(f"History:  {len(history)} messages\nThem:     {args.text!r}\n")
            plan = await Planner(llm).plan(args.text, now=datetime.now(), known=known, memories=mems,
                                           history=history, waiting=waiting,
                                           private=(p["name"] or "", s.persona_name))
            if plan is None:
                print("Planner failed: the app would fall back to keyword rules:", lookup.plan_lookup(args.text))
                return
            for step in plan.steps:
                print(step)
            print(f"\nQuestion: {plan.question}")
            print(f"Remember: {plan.remember or 'nothing'}")
            print(f"Decision: {plan.describe()}")
            if plan.action == "lookup" and plan.request and not args.no_lookup:
                town = plan.remember.get("town") or known.get("town")
                res = await lookups.run(plan.request, town, known.get("country"))
                print("\n" + res.context(plan.question))
                more = await Planner(llm).review(plan.question, res, date.today(), (p["name"] or "",))
                print(f"\nReview: {'answered' if not more else f'not answered, searching again: {list(more)}'}")
                if more:
                    res2 = await lookups.run(dataclasses.replace(plan.request, query=more[0], queries=more),
                                             town, known.get("country"))
                    print("\n" + res.merged_with(res2).context(plan.question))
        finally:
            await lookups.aclose()
            if hasattr(llm, "aclose"):
                await llm.aclose()

    asyncio.run(main())
