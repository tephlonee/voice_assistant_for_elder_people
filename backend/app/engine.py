"""Conversation engine: onboarding, prompt building, drip-fed questionnaire and
post-turn extraction (memories, reminders, meals, mood, questionnaire scores).

One `Companion` serves one profile. All companions share one `TurnScheduler`, because the local
LLM serves one request at a time: background note-taking for any profile waits while anyone talks.

Small local models are unreliable at native tool calling, so the live reply is
plain streamed text and structured data is pulled out afterwards with a separate
JSON-mode call that runs in the background.
"""
from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import logging
import re
import time
from collections import deque
from contextlib import suppress
from datetime import date, datetime, timedelta
from typing import Any, AsyncIterator, Awaitable, Callable

from . import agent, lookup, memory, metrics, personality, reminders, safety
from .calendar_client import Agenda
from .config import Settings
from .db import Database, now_str
from .llm import LLMProvider, Message

log = logging.getLogger(__name__)

# (key, question). {name} and {persona} are filled in.
ONBOARDING: list[tuple[str, str]] = [
    ("name", "Hello! I'm {persona}. I'm here to keep you company, have a chat, and help with little things "
             "like reminders. What would you like me to call you?"),
    ("people", "Lovely to meet you, {name}. Who are the important people in your life? Family, friends, "
               "even pets count."),
    ("routine", "Thank you for telling me. What does a normal day look like for you?"),
    ("interests", "That sounds nice. What do you enjoy talking about, or doing to pass the time?"),
    ("chat_pref", "One last thing. Do you like a good long chat, or do you prefer to keep things short and "
                  "sweet?"),
]
ONBOARDING_DONE = ("Thank you, {name}. I'll remember all of that. Just so you know, I'm a computer "
                   "programme, not a person, but I'm always happy to talk. You can ask me what I know about "
                   "you at any time. So, how are you feeling today?")
MEMORY_LABELS = {"people": "Important people", "routine": "Usual day", "interests": "Enjoys"}

CLARIFY = "Sorry, I didn't quite catch that. Could you say it again for me?"
LLM_ERROR = "Sorry, I'm having a little trouble thinking just now. Could you say that again?"

WHAT_DO_YOU_KNOW = re.compile(r"\bwhat do you (know|remember) about me\b", re.I)
FORGET = re.compile(r"\bforget (that|what i (just )?said)\b", re.I)
# A sentence ends at . ! ? followed by a space, but not after "p.m.", "a.m.", "Dr.", "Mr.", "Mrs.", "Ms.", "St."
_SENTENCE_END = re.compile(r"(?<=[.!?])(?<![ap]\.m\.)(?<!\bDr\.)(?<!\bMr\.)(?<!\bMrs\.)(?<!\bMs\.)(?<!\bSt\.)\s+")

# Questionnaire items are asked by the app, not the model: the model replies normally, then one of these
# lead-ins and the item's fixed wording are added. Fixed wording keeps the instrument the same for everyone.
BRIDGES = {
    "TIPI": ["Can I ask you something? I like getting to know you better.",
             "I've been wondering something about you.",
             "Here's something I'd love to know about you.",
             "Can I ask you a little question about yourself?"],
    "UCLA3": ["Can I ask you something, just so I can be a better companion?",
              "I'd like to check in with you about something.",
              "May I ask you something a little more personal?"],
}
# Not the moment for a questionnaire item: they're telling us how they feel or what they need,
# asking something, or correcting us.
NOT_NOW = re.compile(
    r"\?|\b(lonely|alone|company|sad|upset|worried|scared|frightened|anxious|help|hurt|pain|ill|unwell|miss|"
    r"want to (talk|chat)|don't want|do not want|correct|correction|i meant|that's (wrong|not)|no,)\b", re.I)

# Promises the app can't keep unless the user asked for that kind of thing (see _unkept_promise).
PROMISE = re.compile(
    r"\bI(?:'ll|’ll| will| am going to|'m going to|’m going to)\s+(?:also\s+|definitely\s+|make sure to\s+)?"
    r"(remind|check|look|let you know|get back|call|ring|book|schedule|text|email|message|save|note|add|set|"
    r"keep an eye|update|arrange|order|send)\b"
    r"|\bI(?:'ve|’ve| have)\s+(?:now\s+|also\s+)?(saved|noted|added|booked|scheduled|set|made a note|put)\b", re.I)
ASKED_TO_SAVE = re.compile(r"\b(remind|reminder|save|note|write (it |that |this )?down|remember|appointment|"
                           r"don't let me forget|add (it|this|that)|calendar|diary|schedule)\b", re.I)
SAVE_WORDS = {"remind", "save", "saved", "note", "noted", "made a note", "add", "added", "set", "put",
              "let you know", "schedule", "scheduled"}
FILLER = "Let me have a quick look for you."
MORE_FILLER = "Just checking one more place."

# JSON schema for note-taking. With Ollama this is enforced while generating (structured outputs), so the
# reply always has the right shape. It does not make the content true: see memory.grounded().
EXTRACTION_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "memories": {"type": "array", "items": {
            "type": "object",
            "properties": {"fact": {"type": "string"}, "evidence": {"type": "string"}},
            "required": ["fact", "evidence"]}},
        "reminders": {"type": "array", "items": {
            "type": "object",
            "properties": {"text": {"type": "string"}, "due_at": {"type": "string"},
                           "repeat": {"type": "string", "enum": ["none", "daily"]}},
            "required": ["text", "due_at", "repeat"]}},
        "appointments": {"type": "array", "items": {
            "type": "object",
            "properties": {"summary": {"type": "string"}, "start": {"type": "string"},
                           "evidence": {"type": "string"}},
            "required": ["summary", "start", "evidence"]}},
        "details": {"type": "array", "items": {
            "type": "object",
            "properties": {"detail": {"type": "string", "enum": list(agent.DETAILS)}, "value": {"type": "string"}},
            "required": ["detail", "value"]}},
        "meals": {"type": "array", "items": {"type": "string"}},
        "mood": {"type": "string", "enum": ["positive", "neutral", "low"]},
        "questionnaire_score": {"type": ["integer", "null"]},
    },
    "required": ["memories", "reminders", "appointments", "meals", "mood"],
}


def split_sentences(buffer: str) -> tuple[list[str], str]:
    parts = _SENTENCE_END.split(buffer)
    return [p.strip() for p in parts[:-1] if p.strip()], parts[-1]


def clean_for_speech(text: str) -> str:
    """Strip markdown/emoji the model may emit despite instructions."""
    text = re.sub(r"[*_#`>]+", "", text)
    text = re.sub(r"[\U0001F000-\U0001FAFF☀-➿]", "", text)
    return " ".join(text.split())


def guess_name(text: str) -> str | None:
    t = text.strip()
    m = re.search(r"\b(?:call me|my name is|name's|i'm|i am|it's)\s+([A-Za-z][A-Za-z' -]{0,40})", t, re.I)
    candidate = m.group(1) if m else (t if len(t.split()) <= 3 else None)
    if not candidate:
        return None
    candidate = re.split(r"[.,!?;]| and | but ", candidate)[0].strip()
    words = [w for w in candidate.split() if w.lower() not in {"please", "thanks", "thank", "you"}][:3]
    return " ".join(w[:1].upper() + w[1:] for w in words) or None


def guess_town(text: str) -> str | None:
    """The town from an answer like "I live in Leeds" or just "Harrogate". None if it doesn't look like one."""
    t = text.strip().rstrip(".!")
    m = re.search(r"\b(?:live in|living in|i'm in|i am in|it's|it is|from|in)\s+([A-Za-z][A-Za-z' -]{1,40})", t, re.I)
    candidate = m.group(1) if m else (t if len(t.split()) <= 3 else None)
    if not candidate:
        return None
    candidate = re.split(r"[.,!?;]| and | but | near ", candidate)[0].strip()
    words = [w for w in candidate.split() if w.lower() not in {"the", "town", "of", "city", "please", "thanks"}][:3]
    return " ".join(w[:1].upper() + w[1:] for w in words) or None


def classify_chat_preference(text: str) -> str:
    t = text.lower()
    if re.search(r"\b(short|brief|quick|sweet|not (too )?(long|much))\b", t):
        return "short"
    if re.search(r"\b(long|chat|natter|talk|lots)\b", t):
        return "long"
    return "medium"


class TurnScheduler:
    """Decides when background LLM work (note-taking) may run. Shared by every profile's Companion.

    Ollama on CPU serves one request at a time, so note-taking running when someone speaks would
    hold up their reply by several seconds. Jobs therefore only run when no turn is in progress and
    the conversation has been quiet for `delay` seconds, and a running job is cancelled (and retried
    later) as soon as a new turn starts.
    """

    def __init__(self, delay: float):
        self.delay = delay
        self._jobs: deque[Callable[[], Awaitable[None]]] = deque()
        self._worker: asyncio.Task | None = None
        self._current: asyncio.Task | None = None
        self._active_turns = 0
        self._idle = asyncio.Event()
        self._idle.set()
        self._last_activity = 0.0

    def begin_turn(self) -> None:
        self._active_turns += 1
        self._idle.clear()
        self._last_activity = time.monotonic()
        if self._current and not self._current.done():
            log.info("Pausing background extraction: the user is talking")
            self._current.cancel()

    def end_turn(self) -> None:
        self._active_turns = max(0, self._active_turns - 1)
        self._last_activity = time.monotonic()
        if self._active_turns == 0:
            self._idle.set()

    def queue(self, job: Callable[[], Awaitable[None]]) -> None:
        self._jobs.append(job)
        if self._worker is None or self._worker.done():
            self._worker = asyncio.create_task(self._run())

    async def _run(self) -> None:
        while self._jobs:
            await self._idle.wait()
            wait = self.delay - (time.monotonic() - self._last_activity)
            if wait > 0:
                await asyncio.sleep(wait)
                continue  # re-check: someone may have spoken meanwhile
            self._current = asyncio.create_task(self._jobs[0]())
            await asyncio.wait({self._current})
            if not self._current.cancelled():
                self._jobs.popleft()  # done (or failed and logged); cancelled ones retry
            self._current = None

    async def drain(self) -> None:
        """Run all pending jobs now, ignoring the idle delay (tests, CLI)."""
        await self.close()
        while self._jobs:
            await self._jobs.popleft()()

    async def close(self) -> None:
        """Stop the worker; unfinished jobs stay queued."""
        for task in (self._current, self._worker):
            if task and not task.done():
                task.cancel()
                with suppress(asyncio.CancelledError):
                    await task
        self._worker = self._current = None


class _Speculative:
    """An LLM reply started early (while the planner runs), buffered until we know whether to use it."""

    def __init__(self, stream: AsyncIterator[str]):
        self._queue: asyncio.Queue = asyncio.Queue()
        self._task = asyncio.create_task(self._pump(stream))

    async def _pump(self, stream: AsyncIterator[str]) -> None:
        try:
            async for delta in stream:
                await self._queue.put(delta)
            await self._queue.put(None)
        except asyncio.CancelledError:
            # Close the LLM stream now (stops generation, and its metrics row is written as cancelled).
            close = getattr(stream, "aclose", None)
            if close:
                with contextlib.suppress(Exception):
                    await close()
            raise
        except Exception as e:  # passed on to whoever reads the stream
            await self._queue.put(e)

    async def stream(self) -> AsyncIterator[str]:
        while True:
            item = await self._queue.get()
            if item is None:
                return
            if isinstance(item, Exception):
                raise item
            yield item

    def cancel(self) -> None:
        self._task.cancel()


class Companion:
    def __init__(self, db: Database, llm: LLMProvider, settings: Settings, pid: int,
                 agenda: Agenda | None = None, scheduler: TurnScheduler | None = None,
                 embedder=None, lookups: lookup.Lookups | None = None):
        self.db = db
        self.llm = llm
        self.settings = settings
        self.pid = pid  # the profile this companion talks to; every read and write is scoped to it
        self.agenda = agenda  # cached calendar (refreshed elsewhere); None = no calendar
        self.scheduler = scheduler or TurnScheduler(settings.extraction_delay_seconds)
        self.embedder = embedder  # embeddings.OllamaEmbedder for memory retrieval; None = keyword matching
        self.lookups = lookups    # live lookups (weather, search); None = off
        self.planner = agent.Planner(llm)  # decides what a reply needs (see agent.py)
        self._last_lookup: dict[str, tuple[str, float]] = {}  # session -> (question, when): for follow-ups
        self.last_steps: list[str] = []    # what the last turn's planning did (logs, CLI)

    # ------------------------------------------------------------------ helpers
    def profile(self) -> dict[str, Any]:
        return self.db.profile(self.pid)

    def update_profile(self, **fields: Any) -> None:
        self.db.update_profile(self.pid, **fields)

    def _fmt(self, template: str) -> str:
        return template.format(persona=self.settings.persona_name, name=self.profile()["name"] or "friend")

    def _save(self, role: str, content: str, session_id: str, stt_confidence: float | None = None) -> int:
        ts = now_str()
        self.update_profile(last_active=ts)
        return self.db.execute(
            "INSERT INTO messages (profile_id, session_id, role, content, stt_confidence, ts) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (self.pid, session_id, role, content, stt_confidence, ts),
        )

    def log_exchange(self, session_id: str, user_text: str, reply: str) -> None:
        """Record a turn that was answered without the LLM (e.g. goodbye)."""
        self._save("user", user_text, session_id)
        self._save("assistant", reply, session_id)

    def onboarded(self) -> bool:
        return self.profile()["onboarding_step"] >= len(ONBOARDING)

    # ------------------------------------------------------------------ turn priority (see TurnScheduler)
    def begin_turn(self) -> None:
        """Call when the user starts a turn (audio arrives). Pauses background extraction."""
        self.scheduler.begin_turn()

    def end_turn(self) -> None:
        self.scheduler.end_turn()

    async def drain(self) -> None:
        await self.scheduler.drain()

    async def close(self) -> None:
        await self.scheduler.close()

    # ------------------------------------------------------------------ opening
    def opening(self, session_id: str) -> str:
        p = self.profile()
        step = p["onboarding_step"]
        if step < len(ONBOARDING):
            text = self._fmt(ONBOARDING[step][1])
            if step > 0:
                text = "Welcome back! Let's carry on getting to know each other. " + text
        else:
            hour = datetime.now().hour
            part = "morning" if hour < 12 else "afternoon" if hour < 18 else "evening"
            text = f"Good {part}, {p['name'] or 'there'}! It's lovely to hear from you."
            nxt = self.agenda.next_today(datetime.now()) if self.agenda else None
            if nxt and nxt.start - datetime.now() < timedelta(hours=4):
                text += f" Don't forget, you've got {nxt.summary.lower()} at {nxt.time_label()}."
            text += " How are you today?"
        self._save("assistant", text, session_id)
        return text

    # ------------------------------------------------------------------ main turn
    async def respond(self, session_id: str, text: str, stt_confidence: float | None = None) -> AsyncIterator[str]:
        """Yield the reply one sentence at a time."""
        text = text.strip()
        if not text:
            yield CLARIFY
            return
        message_id = self._save("user", text, session_id, stt_confidence)
        p = self.profile()

        concern = safety.check(text)
        if concern:
            self.db.execute(
                "INSERT INTO concerns (profile_id, severity, category, text, ts) VALUES (?, ?, ?, ?, ?)",
                (self.pid, concern.severity, concern.category, text, now_str()),
            )
            fixed = safety.fixed_reply(concern, self.settings.emergency_number, p["name"])
            if fixed:
                self.update_profile(pending_item=None)
                self._save("assistant", fixed, session_id)
                yield fixed
                return

        if p["onboarding_step"] < len(ONBOARDING):
            reply = await self._onboarding_turn(p, text)
            self._save("assistant", reply, session_id)
            yield reply
            return

        if WHAT_DO_YOU_KNOW.search(text):
            reply = self.describe_known()
            self._save("assistant", reply, session_id)
            yield reply
            return
        if FORGET.search(text):
            forgotten = memory.forget_last(self.db, self.pid)
            reply = "Alright, I've forgotten that." if forgotten else "There's nothing new for me to forget."
            self._save("assistant", reply, session_id)
            yield reply
            return

        parts: list[str] = []
        self.last_steps = []
        query_vec = await self._embed_query(text)
        names = (self.settings.persona_name, p["name"] or "")

        # Before replying: does Ronnie have what it needs? (agent.py: plan -> ask / look up -> review once)
        waiting = (p["pending_field"], p["pending_query"]) if p["pending_field"] else None
        if waiting:
            self.update_profile(pending_field=None, pending_query=None)
        planning = self._should_plan(text, waiting, session_id)
        # While the planner thinks, start the ordinary reply too (if the LLM can take two requests at once).
        # Most turns are conversation: then that reply is used and the plan costs no extra time. If the plan
        # says to look something up or ask, it's thrown away.
        spec = spec_drip = spec_messages = None
        if planning and not waiting and getattr(self.llm, "parallel", False):
            spec_drip = None if concern or NOT_NOW.search(text) else self._drip_due(p, session_id)
            spec_messages = self._build_messages(p, text, message_id, spec_drip, concern, query_vec=query_vec)
            with metrics.purpose("speculative"):
                spec = _Speculative(self.llm.stream_chat(spec_messages))
        plan = await self._plan(p, text, message_id, query_vec, waiting, session_id) if planning else None
        if spec and plan and (plan.action != "answer" or plan.remember):
            spec.cancel()
            spec = None
            metrics.record("speculative", extra={"used": False, "why": plan.action})
        req: lookup.LookupRequest | None = None
        resumed = None          # the earlier question we can now answer (they just told us what was missing)
        question = text         # what the lookup answers, as a complete question
        if plan:
            for key, value in plan.remember.items():
                agent.save_detail(self.db, self.pid, key, value, evidence=text)
            if waiting and waiting[0] in plan.remember:
                resumed = waiting[1]
            p = self.profile()
            if plan.action == "ask":  # (any reply started alongside the plan was already cancelled)
                reply = plan.ask_question or agent.default_question(plan.ask_detail or "")
                self.update_profile(pending_field=plan.ask_detail, pending_query=plan.question)
                self._save("assistant", reply, session_id)
                self._note(f"asked for {plan.ask_detail}; will come back to {plan.question!r}")
                yield reply
                return
            req, question = plan.request, plan.question
        else:
            # Keyword rules (LOOKUP_PLANNER=keywords, ordinary chat, or the planner failed).
            if waiting and waiting[0] == "town":
                town = guess_town(text)
                if town:  # (if it wasn't a town after all, carry on with the conversation as normal)
                    self.update_profile(town=town)
                    resumed = waiting[1]
                p = self.profile()
            question = resumed or text
            req = lookup.plan_lookup(question, names) if self.lookups else None
            if req and req.needs_location and not p["town"]:
                if spec:
                    spec.cancel()
                reply = self._ask_for_town(req, text, session_id)
                yield reply
                return

        # Live lookup (weather, news, results, prices): a filler is spoken while it runs.
        found: lookup.LookupResult | None = None
        if req and spec:  # (keyword fallback found something to look up)
            spec.cancel()
            spec = None
            metrics.record("speculative", extra={"used": False, "why": "lookup"})
        if req and self.lookups:
            parts.append(FILLER)
            yield FILLER
            known = agent.known_details(self.db, self.pid)
            town, country = known.get("town"), known.get("country")
            found = await self.lookups.run(req, town, country)
            self._note(f"looked up {req.kind} {list(req.all_queries)}: "
                       + (f"{len(found.lines)} results" if found.ok else f"failed ({found.error})"))
            # Did that answer it? If not, one more search with better queries (never more than one).
            more = await self.planner.review(question, found, date.today(), names) if plan else ()
            if more:
                parts.append(MORE_FILLER)
                yield MORE_FILLER
                extra = await self.lookups.run(dataclasses.replace(req, query=more[0], queries=more), town, country)
                self._note(f"results didn't answer it; searched again {list(more)}: "
                           + (f"{len(extra.lines)} results" if extra.ok else f"failed ({extra.error})"))
                found = found.merged_with(extra)
            self._last_lookup[session_id] = (question, time.monotonic())

        pending = p["pending_item"]
        if spec:  # the reply started alongside the plan is the right one: use it
            drip, messages, stream = spec_drip, spec_messages, spec.stream()
            self._note("used the reply written while planning")
            metrics.record("speculative", extra={"used": True})
        else:
            drip = None if concern or found or NOT_NOW.search(text) else self._drip_due(p, session_id)
            messages = self._build_messages(p, text, message_id, drip, concern, query_vec=query_vec, found=found,
                                            lookup_question=question if found else None, resumed=resumed)
            with metrics.purpose("reply"):
                stream = self.llm.stream_chat(messages)

        buf = ""
        allow = self._allowed_promises(text, found)
        try:
            async for delta in stream:
                buf += delta
                sentences, buf = split_sentences(buf)
                for s in map(clean_for_speech, sentences):
                    if s and not self._unkept_promise(s, allow):
                        parts.append(s)
                        yield s
            tail = clean_for_speech(buf)
            if tail and not self._unkept_promise(tail, allow):
                parts.append(tail)
                yield tail
        except Exception:
            log.exception("LLM call failed")
            if not parts or parts == [FILLER]:
                parts.append(LLM_ERROR)
                yield LLM_ERROR
            drip = None

        if drip:  # the questionnaire item, asked by the app in its fixed wording
            bridges = BRIDGES[drip.instrument]
            question = f"{bridges[self._drip_count_today(p) % len(bridges)]} {drip.phrasing}"
            parts.append(question)
            yield question

        reply = " ".join(parts)
        self._save("assistant", reply, session_id)
        if drip:
            self.update_profile(
                pending_item=drip.id,
                drip_date=datetime.now().strftime("%Y-%m-%d"),
                drip_count=self._drip_count_today(p) + 1,
                drip_last=now_str(),
            )
        elif pending:
            self.update_profile(pending_item=None)
        self.scheduler.queue(lambda: self._extract(message_id, text, reply, pending, messages))

    def _should_plan(self, text: str, waiting: tuple[str, str] | None, session_id: str) -> bool:
        """The planner looks at every turn when the LLM can plan and reply at the same time (OpenAI): the model
        decides, not keywords. A local model serves one request at a time, so there a planner call on plain
        chat would add seconds to every reply; it is skipped for messages that clearly don't need it (not a
        question or request, not an answer to Ronnie's question, not right after a lookup or an offer)."""
        if not self.lookups or self.settings.lookup_planner != "llm":
            return False
        if getattr(self.llm, "parallel", False):
            return True
        last = self._last_lookup.get(session_id)
        recent = bool(last and time.monotonic() - last[1] < 15 * 60)
        asked = self.db.one("SELECT content FROM messages WHERE profile_id = ? AND session_id = ? AND role = "
                            "'assistant' ORDER BY id DESC LIMIT 1", (self.pid, session_id))
        ronnie_asked = bool(asked and asked["content"].rstrip().endswith("?"))
        return agent.might_need_planning(text, bool(waiting) or ronnie_asked, recent)

    async def _plan(self, p: dict[str, Any], text: str, message_id: int, query_vec,
                    waiting: tuple[str, str] | None, session_id: str) -> agent.Plan | None:
        """Run the planner (agent.py); None = it failed, use the keyword rules."""
        last = self._last_lookup.get(session_id)
        recent = bool(last and time.monotonic() - last[1] < 15 * 60)
        mems = memory.relevant_memories(
            self.db, self.pid, text, k=4, include_core=False, query_vec=query_vec,
            embed_model=self.embedder.model if self.embedder else None,
            min_similarity=self.settings.memory_min_similarity, min_margin=self.settings.memory_min_margin)
        t0 = time.monotonic()
        plan = await self.planner.plan(
            text, now=datetime.now(), known=agent.known_details(self.db, self.pid),
            memories=[m["content"] for m in mems], history=self._history(message_id)[-6:], waiting=waiting,
            last_lookup=last[0] if recent and last else None, private=(self.settings.persona_name, p["name"] or ""))
        if plan is None:
            self._note("planner failed: using keyword rules")
            return None
        self.last_steps += plan.steps
        self._note(f"plan ({time.monotonic() - t0:.1f}s): {plan.describe()}; question {plan.question!r}"
                   + (f"; remember {plan.remember}" if plan.remember else ""))
        return plan

    def _note(self, step: str) -> None:
        """A step of the thinking before a reply: logged, and kept for the CLI (python -m app.agent --reply)."""
        self.last_steps.append(step)
        log.info("Agent [profile %d] %s", self.pid, step)

    def _ask_for_town(self, req: lookup.LookupRequest, text: str, session_id: str) -> str:
        """A lookup needs their town and we don't know it: ask, and say why. The answer comes next turn."""
        self.update_profile(pending_field="town", pending_query=text)
        why = ("To check the weather for you" if req.kind == "weather"
               else "To find what's near you")
        reply = f"I'd be glad to look that up. {why}, I need to know which town you live in. Which town is it?"
        self._save("assistant", reply, session_id)
        return reply

    async def _embed_query(self, text: str):
        """Embed the user's message for memory retrieval; None (keyword matching) if that fails."""
        if not self.embedder:
            return None
        try:
            return await asyncio.wait_for(self.embedder.embed_query(text), 3)
        except Exception as e:
            log.warning("Embedding the message failed (%s); using keyword matching", e)
            return None

    @staticmethod
    def _allowed_promises(text: str, found: lookup.LookupResult | None) -> set[str]:
        allow: set[str] = set()
        if ASKED_TO_SAVE.search(text):
            allow |= SAVE_WORDS  # note-taking will save the reminder/appointment they asked for
        if found:
            allow |= {"look", "check"}
        return allow

    @staticmethod
    def _unkept_promise(sentence: str, allow: set[str]) -> bool:
        """True for a sentence promising something the app won't do ("I'll call the surgery for you")."""
        for m in PROMISE.finditer(sentence):
            verb = (m.group(1) or m.group(2) or "").lower()
            if verb not in allow:
                log.info("Dropped a promise the app can't keep: %r", sentence)
                return True
        return False

    # ------------------------------------------------------------------ onboarding
    async def _onboarding_turn(self, p: dict[str, Any], text: str) -> str:
        step = p["onboarding_step"]
        key = ONBOARDING[step][0]
        if key == "name":
            name = guess_name(text)
            if not name:
                try:
                    with metrics.purpose("name"):
                        data = await self.llm.json_chat([
                            {"role": "system", "content": "Extract the name the person wants to be called. "
                                                          'Reply as JSON: {"name": "..."} or {"name": null}.'},
                            {"role": "user", "content": text},
                        ])
                    name = data.get("name") if isinstance(data.get("name"), str) else None
                except Exception:
                    log.exception("Name extraction failed")
            self.update_profile(name=(name or "friend").strip()[:40])
        elif key == "chat_pref":
            self.update_profile(chat_preference=classify_chat_preference(text))
        else:
            memory.add_memory(self.db, self.pid, f"{MEMORY_LABELS[key]}: {text}", kind=key, evidence=text)
        step += 1
        self.update_profile(onboarding_step=step)
        return self._fmt(ONBOARDING[step][1] if step < len(ONBOARDING) else ONBOARDING_DONE)

    def describe_known(self) -> str:
        p = self.profile()
        mems = [m["content"] for m in self.db.query(
            "SELECT content FROM memories WHERE profile_id = ? ORDER BY id DESC LIMIT 6", (self.pid,))]
        parts = [f"I know your name is {p['name']}."]
        if mems:
            parts.append("You've told me: " + "; ".join(reversed(mems)) + ".")
        parts.append("If there's anything you'd like me to forget, just say forget that.")
        return " ".join(parts)

    # ------------------------------------------------------------------ drip questionnaire
    def _drip_count_today(self, p: dict[str, Any]) -> int:
        return p["drip_count"] if p["drip_date"] == datetime.now().strftime("%Y-%m-%d") else 0

    def _drip_due(self, p: dict[str, Any], session_id: str) -> personality.Item | None:
        if p["pending_item"] or self._drip_count_today(p) >= self.settings.max_drip_per_day:
            return None
        if p["drip_last"] and datetime.now() - datetime.fromisoformat(p["drip_last"]) < timedelta(
            minutes=self.settings.drip_min_gap_minutes
        ):
            return None
        turns = self.db.one(
            "SELECT COUNT(*) AS n FROM messages WHERE profile_id = ? AND session_id = ? AND role = 'user'",
            (self.pid, session_id),
        )["n"]
        if turns < self.settings.drip_min_user_turns:
            return None
        recent_concern = self.db.one(
            "SELECT id FROM concerns WHERE profile_id = ? AND ts >= ?",
            (self.pid, now_str(datetime.now() - timedelta(hours=1))),
        )
        if recent_concern:
            return None
        return personality.next_drip_item(self._responses(), datetime.now())

    def _responses(self) -> list[dict[str, Any]]:
        return self.db.query("SELECT item_id, score, ts FROM questionnaire_responses WHERE profile_id = ? "
                             "ORDER BY id", (self.pid,))

    # ------------------------------------------------------------------ prompt
    # Latency note: on CPU, Ollama reads prompt text at only ~40 tokens/s, but re-uses its cache for
    # any prefix identical to the previous call. So:
    #   - the system prompt holds only things that rarely change (rules, tone, onboarding facts);
    #   - per-turn details (time, relevant memories, reminders, questionnaire) go in a <context> block
    #     at the END of the newest user message. History stores the plain text, so the next prompt
    #     matches the cache right up to the end of what the user said last time;
    #   - background extraction continues this same conversation, so it shares the cache too.
    def stable_prompt(self, p: dict[str, Any]) -> str:
        responses = self._responses()
        traits = personality.compute_traits(responses)
        loneliness = personality.compute_loneliness(responses)
        name = p["name"] or "friend"
        lines = [
            f"You are {self.settings.persona_name}, a warm, patient companion for an older adult called {name}. "
            "Your conversation is spoken aloud, so:",
            "- Use plain, natural spoken English. No lists, headings, emojis or markdown.",
            f"- Keep each reply to {personality.reply_length(p['chat_preference'], p['condition'])}.",
            "- Ask at most one question per reply.",
            "- You are an AI. Never claim to be human if asked.",
            "- You are not a doctor. For health matters give only general wellbeing information and suggest "
            "checking with their doctor or pharmacist.",
            f"- Follow {name}'s lead. Stay on the topic they choose; don't steer back to earlier topics unless "
            "they bring them up.",
            "- Only talk about things they have actually told you or that the app's notes say. Never invent "
            "people, plans, visits, appointments, weather or news. If you are not sure, say so honestly.",
            "- Offer suggestions gently and only when they fit. Never nag or lecture.",
            "- The app saves reminders and appointments when they tell you about them, and shows you their "
            "calendar in the notes. If they ask you to remember or be reminded of something, confirm what and "
            "when. You can't do anything else (phone, book, order, check things later): never promise to; if "
            "they ask, say kindly that you can't.",
            "- The app looks up live information for you (weather, news, sport, prices, opening times) when "
            "they ask, and puts the results in the notes; it searches again if they ask you to check again. "
            "Answer only from those results, and never make up news, scores, fixtures, prices or weather. If "
            "there are no results in the notes, say you don't have that to hand right now and they can ask "
            "you to look it up; never claim you have no way of checking.",
            "- Their words come from speech recognition and may contain misheard words. Read them by sound and "
            "context (\"mark schedule\" probably means \"match schedule\"); if the meaning is really unclear, ask.",
            f"How to speak with {name}: {personality.tone_policy(traits, loneliness, p['condition'])}",
            f"{name}'s newest message may end with a <context> block of background notes from the app "
            "(the time, things you remember, reminders, instructions). Use them quietly; never read them out "
            "or mention the notes.",
        ]
        core = memory.core_memories(self.db, self.pid)
        if core:
            lines.append(f"What {name} told you when you first met:\n" + "\n".join(f"- {m}" for m in core))
        return "\n".join(lines)

    def context_block(self, p: dict[str, Any], user_text: str,
                      drip: personality.Item | None = None, concern: safety.Concern | None = None,
                      query_vec=None, found: lookup.LookupResult | None = None,
                      lookup_question: str | None = None, resumed: str | None = None) -> str:
        name = p["name"] or "friend"
        now = datetime.now()
        lines = [f"Right now it is {now:%A %d %B %Y, %I:%M %p}."]
        if p["town"]:
            lines.append(f"{name} lives in {p['town']}" + (f", {p['country']}." if p["country"] else "."))
        details = {k: v for k, v in agent.known_details(self.db, self.pid).items() if k not in agent.PROFILE_DETAILS}
        if details:
            lines.append(f"Details {name} has told you: "
                         + "; ".join(f"{k.replace('_', ' ')}: {v}" for k, v in details.items()) + ".")
        mems = memory.relevant_memories(
            self.db, self.pid, user_text, k=4, include_core=False, query_vec=query_vec,
            embed_model=self.embedder.model if self.embedder else None,
            min_similarity=self.settings.memory_min_similarity, min_margin=self.settings.memory_min_margin)
        if mems:
            lines.append(
                f"Things {name} told you before that may relate to this message, with when you learned them. "
                "Only mention one if it really fits what they are talking about now, and remember that old "
                "plans may already have happened:\n"
                + "\n".join(f"- {m['content']} (learned {datetime.fromisoformat(m['ts']):%a %d %b})" for m in mems))
        todays = reminders.today(self.db, self.pid, now)
        if todays:
            lines.append("Today's reminders: " + "; ".join(f"{r['time']} {r['text']}" for r in todays) + ".")
        if self.agenda:
            lines += self.agenda.context_lines(now)
        if concern and concern.severity == "low":
            lines.append(safety.LOW_MOOD_GUIDANCE)
        if resumed:
            lines.append(f'Earlier they asked: "{resumed}". You asked them something you needed to answer it, and '
                         "this message is their reply: thank them briefly, then answer that earlier question.")
        if found:
            lines.append(found.context(lookup_question or user_text, now.date()))
        answered = personality.ITEMS.get(p["pending_item"]) if p["pending_item"] else None
        if answered:
            lines.append(
                f'Your last message ended by asking them: "{answered.phrasing}" This message is their answer. '
                "Respond to it warmly in a few words, the way a friend would (not \"Got it\"), without repeating "
                "it back, then carry on the conversation.")
        if drip:
            lines.append("Do not end this reply with a question: the app will ask them something straight after.")
        return "\n".join(lines)

    def system_prompt(self, p: dict[str, Any], user_text: str,
                      drip: personality.Item | None = None, concern: safety.Concern | None = None) -> str:
        """Everything the model is told this turn, in one string (for inspection and tests)."""
        return self.stable_prompt(p) + "\n\n" + self._with_context(user_text or "(their message)",
                                                                    self.context_block(p, user_text, drip, concern))

    @staticmethod
    def _with_context(text: str, context: str) -> str:
        return f"{text}\n\n<context>\n{context}\n</context>"

    def _history(self, message_id: int) -> list[dict[str, Any]]:
        """Recent messages, trimmed in blocks so the start of the prompt stays the same for several
        turns (keeps Ollama's prompt cache valid). Holds between N and 2N-1 messages."""
        n = self.settings.history_messages
        since = now_str(datetime.now() - timedelta(hours=self.settings.history_hours))
        total = self.db.one("SELECT COUNT(*) AS c FROM messages WHERE profile_id = ? AND id < ? AND ts >= ?",
                            (self.pid, message_id, since))["c"]
        offset = max(0, ((total - n) // n) * n) if total > n else 0
        return self.db.query(
            "SELECT role, content FROM messages WHERE profile_id = ? AND id < ? AND ts >= ? "
            "ORDER BY id LIMIT -1 OFFSET ?",
            (self.pid, message_id, since, offset),
        )

    async def prime(self) -> None:
        """Load the system prompt and recent history into the LLM's cache ahead of the user's next
        message (e.g. right after the wake phrase, while the greeting is being spoken)."""
        if not self.onboarded() or not hasattr(self.llm, "prime"):
            return
        last = self.db.one("SELECT MAX(id) AS m FROM messages")["m"] or 0
        messages = [{"role": "system", "content": self.stable_prompt(self.profile())},
                    *({"role": h["role"], "content": h["content"]} for h in self._history(last + 1))]
        if messages[-1]["role"] != "user":
            messages.append({"role": "user", "content": "Hi"})
        t0 = time.monotonic()
        try:
            await self.llm.prime(messages)
            log.info("Primed LLM cache for profile %d with %d messages in %.1fs", self.pid, len(messages),
                     time.monotonic() - t0)
        except Exception as e:
            log.warning("Cache priming failed: %s", e)

    def _build_messages(self, p: dict[str, Any], text: str, message_id: int,
                        drip: personality.Item | None, concern: safety.Concern | None, query_vec=None,
                        found: lookup.LookupResult | None = None, lookup_question: str | None = None,
                        resumed: str | None = None) -> list[Message]:
        context = self.context_block(p, text, drip, concern, query_vec, found, lookup_question, resumed)
        return [
            {"role": "system", "content": self.stable_prompt(p)},
            *({"role": h["role"], "content": h["content"]} for h in self._history(message_id)),
            {"role": "user", "content": self._with_context(text, context)},
        ]

    # ------------------------------------------------------------------ extraction
    def extraction_followup(self, item: personality.Item | None) -> str:
        """Note-taking, asked as a follow-up inside the same conversation so the cached prompt is reused.

        The examples are complete message -> JSON pairs, including one where there is nothing to save. A lone
        example sentence gets copied by small models when there's nothing real to report (that is how a
        made-up "grandson Tom" ended up in memory); pairs show the mapping, and memory.grounded() rejects any
        fact the user's own words don't support.
        """
        name = self.profile()["name"] or "the user"
        now = datetime.now()
        lines = [
            f"[Note from the app, not from {name}; do not reply to {name}.] Current date and time: "
            f"{now:%A %Y-%m-%d %H:%M}.",
            f"Take notes on {name}'s LAST message only: their own words, not your replies and not the app's "
            "<context> notes. Return a JSON object with these keys:",
            f'"memories": lasting facts about {name}\'s life: people, health, routines, likes, and plans with a '
            'date. Each is {"fact": short third-person sentence using their name, "evidence": the exact words '
            "from their message it comes from}. Not questions or requests they made to you, not one-off "
            "chit-chat, not things you already knew. Usually [].",
            '"reminders": [{"text": ..., "due_at": "YYYY-MM-DD HH:MM", "repeat": "none" or "daily"}] ONLY if '
            "they explicitly asked to be reminded. Otherwise [].",
            '"appointments": things they say they have booked or planned for a particular day and time (doctor, '
            'dentist, hairdresser, a visit, a class). Each {"summary": a short title like "Doctor\'s appointment", '
            '"start": "YYYY-MM-DD HH:MM" worked out from the current date above, "evidence": the exact words from '
            "their message}. Only if they gave a day and a time. Otherwise [].",
            '"details": named details their message states, from this list only: '
            + "; ".join(f"{k} ({v})" for k, v in agent.DETAILS.items())
            + '. Each {"detail": the name, "value": e.g. "Leeds United"}. Otherwise [].',
            '"meals": foods or drinks they say they actually ate or drank, a few words each. Otherwise [].',
            '"mood": their mood in that message: "positive", "neutral" or "low".',
        ]
        if item:
            lines.append(f'"questionnaire_score": you had asked "{item.phrasing}" {item.scoring_instructions()} '
                         "Give an integer, or null if their last message doesn't answer it.")
        lines += [
            "Examples (made-up people, for format only; never copy them):",
            'Message: "Yes, that sounds nice. What do you think about it?"',
            'JSON: {"memories": [], "reminders": [], "appointments": [], "meals": [], "mood": "neutral"}',
            'Message: "I had beans on toast earlier. My neighbour Pat is driving me to the clinic on Friday."',
            'JSON: {"memories": [{"fact": "' + name + '\'s neighbour Pat is driving them to the clinic on Friday", '
            '"evidence": "My neighbour Pat is driving me to the clinic on Friday"}], "reminders": [], '
            '"appointments": [], "meals": ["beans on toast"], "mood": "neutral"}',
            'Message: "I\'ve got the dentist on Monday at half past ten."',
            'JSON: {"memories": [], "reminders": [], "appointments": [{"summary": "Dentist", '
            '"start": "<that Monday\'s date> 10:30", "evidence": "I\'ve got the dentist on Monday at half past ten"}], '
            '"meals": [], "mood": "neutral"}',
        ]
        return "\n".join(lines)

    async def _extract(self, message_id: int, user_text: str, reply: str, pending: str | None,
                       messages: list[Message]) -> None:
        item = personality.ITEMS.get(pending) if pending else None
        request = [*messages, {"role": "assistant", "content": reply},
                   {"role": "user", "content": self.extraction_followup(item)}]
        try:
            with metrics.purpose("extraction"):
                data = await self.llm.json_chat(request, schema=EXTRACTION_SCHEMA)
        except Exception:
            log.exception("Extraction failed")
            data = {}
        try:
            self.apply_extraction(message_id, user_text, data, item)
            await self.save_appointments(data.get("appointments") or [], user_text)
            await memory.backfill_embeddings(self.db, self.pid, self.embedder)
        except Exception:  # e.g. the profile was deleted meanwhile, or the embedder is down
            log.exception("Saving extracted notes failed for profile %d", self.pid)

    async def save_appointments(self, items: list[Any], user_text: str) -> int:
        """Put appointments the user mentioned into their calendar (after the same grounding check as memories)."""
        if not self.agenda or not items:
            return 0
        names = (self.profile()["name"] or "", self.settings.persona_name)
        saved = 0
        for a in items:
            if not isinstance(a, dict):
                continue
            summary, evidence = str(a.get("summary", "")).strip(), a.get("evidence")
            try:
                start = datetime.fromisoformat(str(a.get("start", "")).strip())
            except ValueError:
                log.info("Rejected appointment (no usable date/time): %r", a)
                continue
            if not summary or start < datetime.now() - timedelta(hours=1):
                log.info("Rejected appointment (empty or in the past): %r", a)
                continue
            if not memory.grounded(summary + ".", evidence if isinstance(evidence, str) else None, user_text, names):
                log.info("Rejected appointment (not supported by what the user said): %r", a)
                continue
            nearby = await self.agenda.client.list_events(start - timedelta(hours=2), start + timedelta(hours=2))
            if any(memory.tokens(e.summary) & memory.tokens(summary) for e in nearby):
                continue  # already in the calendar
            await self.agenda.client.insert_event(summary, start, start + timedelta(hours=1),
                                                  description=f'They said: "{evidence}"', created_by="user")
            log.info("Added appointment to the calendar: %s at %s", summary, start)
            saved += 1
        if saved:
            await self.agenda.refresh()
        return saved

    def apply_extraction(self, message_id: int, user_text: str, data: dict[str, Any],
                         item: personality.Item | None) -> None:
        names = (self.profile()["name"] or "", self.settings.persona_name)
        for m in data.get("memories") or []:
            fact, evidence = (m.get("fact"), m.get("evidence")) if isinstance(m, dict) else (m, None)
            if not isinstance(fact, str) or not 3 < len(fact) < 300:
                continue
            if memory.grounded(fact, evidence if isinstance(evidence, str) else None, user_text, names):
                memory.add_memory(self.db, self.pid, fact, "fact", evidence)
            else:
                log.info("Rejected memory (not supported by what the user said): %r, evidence %r", fact, evidence)
        for r in data.get("reminders") or []:
            if not isinstance(r, dict):
                continue
            try:
                due = datetime.fromisoformat(str(r.get("due_at", "")).strip())
            except ValueError:
                continue
            text = str(r.get("text", "")).strip()
            if text and re.search(r"\bremind", user_text, re.I):
                repeat = r.get("repeat") if r.get("repeat") in ("none", "daily") else "none"
                reminders.add(self.db, self.pid, text, due, repeat, created_by="user")
            elif text:
                log.info("Rejected reminder (the user didn't ask to be reminded): %r", text)
        for key, value in agent.check_details(data.get("details"), user_text,
                                              agent.known_details(self.db, self.pid)).items():
            agent.save_detail(self.db, self.pid, key, value, evidence=user_text)
        said = memory.tokens(user_text)
        for meal in data.get("meals") or []:
            if not isinstance(meal, str) or not meal.strip():
                continue
            if len(meal.split()) <= 6 and memory.tokens(meal) & said:
                self.db.execute("INSERT INTO meals (profile_id, description, ts) VALUES (?, ?, ?)",
                                (self.pid, meal.strip(), now_str()))
            else:
                log.info("Rejected meal (not in what the user said): %r", meal)
        if data.get("mood") in ("positive", "neutral", "low"):
            self.db.execute("UPDATE messages SET mood = ? WHERE id = ? AND profile_id = ?",
                            (data["mood"], message_id, self.pid))
        if item:
            score = data.get("questionnaire_score")
            if isinstance(score, bool) or not isinstance(score, (int, float)) or not (
                item.scale_min <= score <= item.scale_max
            ):
                score = None
            self.db.execute(
                "INSERT INTO questionnaire_responses (profile_id, instrument, item_id, phrasing, answer_text, "
                "score, ts) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (self.pid, item.instrument, item.id, item.phrasing, user_text,
                 int(round(score)) if score is not None else None, now_str()),
            )


if __name__ == "__main__":
    # Live test from backend/: a full text conversation in the terminal using the real LLM.
    #   python -m app.engine                         (fresh throwaway DB, starts with onboarding)
    #   python -m app.engine --name Margaret --drip-now
    #   python -m app.engine --provider openai --condition control
    #   python -m app.engine --db data/companion.db --profile 2   (continue a profile in a real database)
    # Commands while chatting: /profile  /prompt  /memories  /calendar  /quit
    import argparse
    import dataclasses
    import json
    import sys

    from .calendar_client import make_calendar
    from .llm import make_provider

    ap = argparse.ArgumentParser(prog="python -m app.engine", description="Chat with the companion in the terminal.")
    ap.add_argument("--db", default=":memory:")
    ap.add_argument("--profile", type=int, help="Profile id to use (default: a new profile)")
    ap.add_argument("--provider", choices=["ollama", "openai"])
    ap.add_argument("--name", help="Skip onboarding and use this name")
    ap.add_argument("--condition", choices=["adaptive", "control"])
    ap.add_argument("--drip-now", action="store_true", help="Ask questionnaire items from the first turn")
    ap.add_argument("--town", help="Set where they live (for weather/local lookups)")
    ap.add_argument("--search", choices=["tavily", "searxng", "mock", "none"], help="Override SEARCH_PROVIDER")
    ap.add_argument("--no-embed", action="store_true", help="Keyword memory matching instead of embeddings")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="   [%(name)s] %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)

    s = Settings()
    if args.provider:
        s = dataclasses.replace(s, llm_provider=args.provider)
    if args.drip_now:
        s = dataclasses.replace(s, drip_min_user_turns=1, drip_min_gap_minutes=0, max_drip_per_day=99)
    if args.search:
        s = dataclasses.replace(s, search_provider=args.search)
    if args.no_embed:
        s = dataclasses.replace(s, embed_provider="none")

    def counts(db: Database, pid: int) -> dict[str, int]:
        return {t: db.one(f"SELECT COUNT(*) AS n FROM {t} WHERE profile_id = ?", (pid,))["n"]
                for t in ("memories", "reminders", "meals", "questionnaire_responses", "concerns")}

    async def chat() -> None:
        db = Database(args.db)
        pid = db.ensure_profile(args.profile) if args.profile else db.create_profile()
        if args.name:
            db.update_profile(pid, name=args.name, onboarding_step=len(ONBOARDING), chat_preference="medium")
        if args.condition:
            db.update_profile(pid, condition=args.condition)
        if args.town:
            db.update_profile(pid, town=args.town)
        try:
            llm = make_provider(s)
        except RuntimeError as e:
            sys.exit(str(e))
        agenda = Agenda(make_calendar(dataclasses.replace(s, calendar_mock_latency=0), db, pid))
        await agenda.refresh()
        from .embeddings import make_embedder
        embedder = make_embedder(s)
        try:
            await memory.backfill_embeddings(db, pid, embedder)
        except Exception as e:
            print(f"[embeddings unavailable ({e}); using keyword matching]")
            embedder = None
        c = Companion(db, llm, s, pid, agenda, embedder=embedder, lookups=lookup.make_lookups(s))
        print(f"[{s.llm_provider}: {s.active_model} | profile {pid} | condition: {c.profile()['condition']} | "
              f"db: {args.db}]")
        print("[commands: /profile /prompt /memories /calendar /quit]\n")
        print(f"{s.persona_name}: {c.opening('cli')}")
        try:
            while True:
                text = (await asyncio.to_thread(input, "\nYou: ")).strip()
                if text in ("/quit", "/exit"):
                    break
                if text == "/profile":
                    responses = c._responses()
                    print(json.dumps({"profile": c.profile(),
                                      "traits": personality.compute_traits(responses),
                                      "loneliness": personality.compute_loneliness(responses)}, indent=2))
                    continue
                if text == "/prompt":
                    print(c.system_prompt(c.profile(), ""))
                    continue
                if text == "/calendar":
                    print("\n".join(agenda.context_lines(datetime.now())) or "(no calendar)")
                    continue
                if text == "/memories":
                    rows = db.query("SELECT kind, content FROM memories WHERE profile_id = ? ORDER BY id", (pid,))
                    print("\n".join(f"[{r['kind']}] {r['content']}" for r in rows) or "(none)")
                    continue
                before = counts(db, pid)
                loop = asyncio.get_running_loop()
                t0 = loop.time()
                print(f"{s.persona_name}: ", end="", flush=True)
                first = None
                c.begin_turn()
                async for sentence in c.respond("cli", text):
                    first = first or loop.time() - t0
                    print(sentence, end=" ", flush=True)
                c.end_turn()
                st = getattr(llm, "last_stats", {}) or {}
                llm_info = (f", LLM read {st['prompt_tokens']} tok in {st['prompt_s']:.1f}s + wrote "
                            f"{st['output_tokens']} tok in {st['output_s']:.1f}s" if st else "")
                print(f"\n   (first sentence {first or 0:.1f}s, whole reply {loop.time() - t0:.1f}s{llm_info})")
                await c.drain()  # run note-taking now so you can see what was extracted
                pending = c.profile()["pending_item"]
                changes = {k: v - before[k] for k, v in counts(db, pid).items() if v != before[k]}
                last = db.one("SELECT mood FROM messages WHERE profile_id = ? AND role = 'user' "
                              "ORDER BY id DESC LIMIT 1", (pid,))
                print(f"   [mood: {last['mood'] if last else None}"
                      + (f" | new: {changes}" if changes else "")
                      + (f" | asked questionnaire item {pending}" if pending else "") + "]")
        finally:
            await c.drain()
            await llm.aclose()

    try:
        asyncio.run(chat())
    except (KeyboardInterrupt, EOFError):
        print()
