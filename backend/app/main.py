"""FastAPI server: WebSocket voice loop for the user app, REST API for the caregiver dashboard.

Profiles: several people can use one install (PROFILE_MODE=multi, for testing). The user app picks a
profile first; the WebSocket is then bound to it with {"type": "hello", "profile_id": N}, and REST calls
pass ?profile_id=N. With PROFILE_MODE=single, profile 1 is always used and profile_id can be left out.

Run from the backend/ folder:  .venv\\Scripts\\python -m uvicorn app.main:app --host 0.0.0.0 --port 8000
"""
from __future__ import annotations

import asyncio
import base64
import json
import logging
import time
import uuid
from contextlib import asynccontextmanager, suppress
from datetime import datetime, timedelta
from typing import Any, AsyncIterator

from fastapi import Depends, FastAPI, Header, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import memory, metrics, personality, reminders, wake
from .calendar_client import Agenda, CalendarUnavailable, make_calendar
from .config import Settings
from .db import Database, now_str
from .embeddings import make_embedder
from .lookup import make_lookups
from .engine import CLARIFY, ONBOARDING, Companion, TurnScheduler
from .llm import make_provider
from .speech import Speaker, Transcriber

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("companion")

settings = Settings()
db = Database(settings.db_path)
if settings.profile_mode == "single":
    db.ensure_profile(1)
llm = make_provider(settings)
# Every LLM call, transcription, spoken sentence, lookup and turn is recorded here (see metrics.py).
metrics.configure(settings.metrics_db,
                  metrics.Prices(settings.llm_price_input, settings.llm_price_cached, settings.llm_price_output)
                  if settings.llm_provider == "openai" else metrics.Prices(),
                  settings.metrics_days)
embedder = make_embedder(settings)  # memory retrieval by meaning (None = keywords)
lookups = make_lookups(settings)    # weather + web search
scheduler = TurnScheduler(settings.extraction_delay_seconds)  # shared: the LLM does one thing at a time
_companions: dict[int, Companion] = {}
transcriber = Transcriber(settings.whisper_model, settings.whisper_compute_type,
                          settings.whisper_download_root or None)
speaker = Speaker(settings.piper_voice)
clients: dict[WebSocket, int | None] = {}  # open connections -> the profile each one is using
_tasks: set[asyncio.Task] = set()


def background(coro) -> None:
    """Fire-and-forget, keeping a reference so the task isn't garbage-collected mid-run."""
    task = asyncio.create_task(coro)
    _tasks.add(task)
    task.add_done_callback(_tasks.discard)


def companion_for(pid: int) -> Companion:
    """The Companion (and calendar) for one profile, created on first use."""
    if pid not in _companions:
        db.profile(pid)  # KeyError if it doesn't exist
        agenda = Agenda(make_calendar(settings, db, pid))
        _companions[pid] = Companion(db, llm, settings, pid, agenda, scheduler, embedder, lookups)
    return _companions[pid]


def current_profile(profile_id: int | None = None) -> int:
    """FastAPI dependency: the profile a REST call is about (?profile_id=N)."""
    if settings.profile_mode == "single":
        return 1
    if profile_id is None:
        raise HTTPException(status_code=400, detail="Choose a profile first (profile_id is missing).")
    try:
        db.profile(profile_id)
    except KeyError:
        raise HTTPException(status_code=404, detail="No such profile.")
    return profile_id


def profile_summary(row: dict[str, Any]) -> dict[str, Any]:
    return {"id": row["id"], "name": row["name"], "onboarded": row["onboarding_step"] >= len(ONBOARDING),
            "created_at": row["created_at"], "last_active": row.get("last_active"), "turns": row.get("turns", 0)}


async def speak_to_profile(pid: int, text: str) -> None:
    """Say something to every open app that is using profile `pid` (reminders, calendar heads-ups)."""
    for ws, bound in list(clients.items()):
        if bound == pid:
            with suppress(Exception):
                await say(ws, text, kind="reminder")


async def _reminder_loop() -> None:
    while True:
        try:
            now = datetime.now()
            for r in reminders.due(db, now):  # every profile
                reminders.mark_fired(db, r, now)
                name = db.profile(r["profile_id"])["name"]
                await speak_to_profile(r["profile_id"],
                                       f"{name + ', just' if name else 'Just'} a reminder: {r['text']}.")
        except Exception:
            log.exception("Reminder loop error")
        await asyncio.sleep(20)


async def _calendar_loop() -> None:
    """Keep each profile's cached agenda fresh, and give a spoken heads-up before each event."""
    while True:
        try:
            now = datetime.now()
            lead = settings.calendar_lead_minutes
            for row in db.list_profiles():
                pid = row["id"]
                agenda = companion_for(pid).agenda
                if agenda is None:
                    continue
                if agenda.needs_refresh(now):
                    await agenda.refresh(now)
                for e in agenda.upcoming(now, lead) if lead > 0 else []:
                    if db.one("SELECT event_id FROM calendar_notices WHERE profile_id = ? AND event_id = ?",
                              (pid, e.id)):
                        continue
                    db.execute("INSERT INTO calendar_notices (profile_id, event_id, ts) VALUES (?, ?, ?)",
                               (pid, e.id, now_str(now)))
                    mins = round((e.start - now).total_seconds() / 60)
                    when = f"in about {mins} minutes" if mins < 50 else f"at {e.time_label()}"
                    where = f" at {e.location}" if e.location and e.location != "home" else ""
                    name = row["name"]
                    await speak_to_profile(pid, f"{name + ', just' if name else 'Just'} a heads-up: "
                                                f"{e.summary.lower()}{where} {when}.")
        except Exception:
            log.exception("Calendar loop error")
        await asyncio.sleep(30)


async def _warm_llm() -> None:
    """Load the model into memory, retrying until the LLM is reachable (a cold load costs ~6 s)."""
    delay = 10
    while True:
        try:
            t0 = time.perf_counter()
            await llm.warmup()
            log.info("LLM ready: %s via %s (warm-up %.1fs)", settings.active_model, settings.llm_provider,
                     time.perf_counter() - t0)
            if settings.profile_mode == "single":
                await companion_for(1).prime()
            return
        except Exception as e:
            if settings.llm_provider == "openai":
                log.warning("Could not reach OpenAI model %s (%s). Check OPENAI_API_KEY / OPENAI_MODEL.",
                            settings.openai_model, e)
            else:
                log.warning("Could not reach Ollama at %s (%s). Is Ollama running, listening on 0.0.0.0, and "
                            "is %s pulled? Retrying in %ds.", settings.ollama_url, e, settings.llm_model, delay)
        await asyncio.sleep(delay)
        delay = min(delay * 2, 120)


async def _backfill_embeddings() -> None:
    """Give every existing memory a vector (memories saved before embeddings, or after a model change)."""
    if embedder is None:
        return
    delay = 5
    while True:
        try:
            n = 0
            for prof in db.list_profiles():
                n += await memory.backfill_embeddings(db, prof["id"], embedder)
            if n:
                log.info("Embedded %d memories with %s", n, embedder.model)
            return
        except Exception as e:
            log.warning("Embedding memories failed (%s). Is %s pulled in Ollama (ollama pull %s)? "
                        "Using keyword matching meanwhile; retrying in %ds.", e, embedder.model, embedder.model, delay)
            await asyncio.sleep(delay)
            delay = min(delay * 2, 300)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    tasks = [
        asyncio.create_task(asyncio.to_thread(transcriber.load)),
        asyncio.create_task(asyncio.to_thread(speaker.load)),
        asyncio.create_task(_warm_llm()),
        asyncio.create_task(_reminder_loop()),
        asyncio.create_task(_calendar_loop()),
        asyncio.create_task(_backfill_embeddings()),
    ]
    if settings.caregiver_pin == "1234":
        log.warning("Caregiver PIN is the default '1234'. Set CAREGIVER_PIN before real use.")
    log.info("Profile mode: %s (%d profiles)", settings.profile_mode, len(db.list_profiles()))
    yield
    for t in tasks:
        t.cancel()
    await scheduler.close()
    await llm.aclose()
    await lookups.aclose()
    if embedder:
        await embedder.aclose()


app = FastAPI(title="Elderly Voice Companion", lifespan=lifespan)


# ---------------------------------------------------------------- voice loop
# Hands-free flow (the browser does the listening and end-of-speech detection):
#   0. The app sends {"type": "hello", "profile_id": N} to choose whose conversation this is.
#   1. Asleep: every utterance is sent with mode "wake". Unless it starts with "Hi <persona>"
#      it is ignored silently, so the TV or other people don't trigger a reply.
#   2. After waking, follow-up utterances are sent with mode "conversation" (no wake word needed)
#      until the user goes quiet for FOLLOWUP_SECONDS or says goodbye.
# Every turn logs a TIMING line showing where the time went.

class TurnTimer:
    def __init__(self, mode: str = "text") -> None:
        self.t0 = time.perf_counter()
        self.mode = mode
        self.marks: dict[str, float] = {}

    def mark(self, name: str) -> None:
        self.marks.setdefault(name, round(time.perf_counter() - self.t0, 2))

    def report(self, ws_payload: bool = True) -> dict[str, Any]:
        self.mark("total")
        data = dict(self.marks)
        stats = getattr(llm, "last_stats", None)
        if "llm_first_sentence" in data and stats:
            data["llm"] = {k: round(v, 2) for k, v in stats.items()}
        log.info("TIMING %s", " ".join(f"{k}={v}" for k, v in data.items()))
        metrics.record("turn", purpose=self.mode, ms=round(data["total"] * 1000),
                       extra={k: v for k, v in data.items() if isinstance(v, (int, float))})
        return data


async def send(ws: WebSocket, payload: dict[str, Any]) -> None:
    await ws.send_text(json.dumps(payload))


async def say(ws: WebSocket, text: str, kind: str = "say", timer: TurnTimer | None = None) -> None:
    audio = None
    if speaker.ready:
        pid = clients.get(ws)
        speed = db.profile(pid)["voice_speed"] if pid else 0.9
        sw = metrics.Stopwatch()
        wav = await asyncio.to_thread(speaker.synthesize, text, speed)
        metrics.record("tts", model=speaker.voice_path.stem, ms=sw.ms, ok=bool(wav),
                       extra={"chars": len(text), "kind": kind})
        audio = base64.b64encode(wav).decode() if wav else None
    await send(ws, {"type": kind, "text": text, "audio": audio})
    if timer:
        timer.mark("first_audio_sent")


async def finish(ws: WebSocket, timer: TurnTimer | None, next_mode: str = "conversation") -> None:
    payload: dict[str, Any] = {"type": "done", "next": next_mode}
    if timer:
        payload["timing"] = timer.report()
    await send(ws, payload)


async def stream_reply(ws: WebSocket, sentences: AsyncIterator[str], timer: TurnTimer) -> None:
    """Synthesize sentence N while the LLM is still generating sentence N+1."""
    queue: asyncio.Queue[str | None] = asyncio.Queue()

    async def produce() -> None:
        try:
            async for s in sentences:
                timer.mark("llm_first_sentence")
                await queue.put(s)
        finally:
            timer.mark("llm_done")
            await queue.put(None)

    timer.mark("llm_start")
    producer = asyncio.create_task(produce())
    while (s := await queue.get()) is not None:
        await say(ws, s, timer=timer)
    await producer


async def converse(ws: WebSocket, comp: Companion, session_id: str, text: str, confidence: float | None,
                   timer: TurnTimer) -> None:
    """Run one turn on already-transcribed text."""
    if wake.is_goodbye(text):
        name = comp.profile()["name"]
        reply = (f"Goodbye{', ' + name if name else ''}. Just say hi {settings.persona_name} "
                 "whenever you'd like a chat.")
        comp.log_exchange(session_id, text, reply)
        await say(ws, reply, timer=timer)
        await finish(ws, timer, next_mode="sleep")
        return
    await stream_reply(ws, comp.respond(session_id, text, confidence), timer)
    await finish(ws, timer)


async def handle_text(ws: WebSocket, comp: Companion, session_id: str, text: str) -> None:
    metrics.profile(comp.pid)
    timer = TurnTimer("text")
    comp.begin_turn()
    try:
        await send(ws, {"type": "status", "state": "thinking"})
        await converse(ws, comp, session_id, text, None, timer)
    finally:
        comp.end_turn()


async def handle_audio(ws: WebSocket, comp: Companion, session_id: str, audio: bytes, mode: str) -> None:
    metrics.profile(comp.pid)
    timer = TurnTimer(mode)
    comp.begin_turn()  # pauses background LLM work so this turn isn't queued behind it
    try:
        if not transcriber.ready:
            await say(ws, "I'm still waking up. Give me a moment and try again.")
            await finish(ws, None)
            return
        p = comp.profile()
        hint = f"Hi {settings.persona_name}." + (f" {p['name']}." if p["name"] else "")
        try:
            t = await asyncio.to_thread(transcriber.transcribe, audio, hint)
        except Exception:
            # A crash here is a bug, not an unclear recording, so don't disguise it as "didn't catch that".
            log.exception("Transcription failed (%d bytes of audio)", len(audio))
            await say(ws, "Sorry, something went wrong with my hearing just now. Could you try typing instead?")
            await finish(ws, None)
            return
        timer.mark("stt")
        log.info("STT [profile %d, %s] %.2f conf, %.2f no-speech, %.1fs: %s", comp.pid, mode, t.confidence,
                 t.no_speech_prob, timer.marks["stt"], t.text)
        noise = not t.text or t.no_speech_prob > settings.stt_max_no_speech
        woke = wake.find_wake(t.text, settings.persona_name, aliases=settings.wake_aliases) if not noise else None

        def heard(decision: str) -> None:  # one metrics row per utterance: numbers only, never the words
            metrics.record("stt", purpose=mode, model=transcriber.model_name, ms=round(timer.marks["stt"] * 1000),
                           extra={"audio_s": round(max(len(audio) - 44, 0) / 32000, 2),  # 16 kHz 16-bit WAV
                                  "confidence": t.confidence, "no_speech": round(t.no_speech_prob, 3),
                                  "words": len(t.text.split()), "decision": decision})

        if mode == "wake":
            if not woke or not woke.woke or wake.is_goodbye(t.text):
                heard("noise" if noise else "ignored")
                await send(ws, {"type": "ignored", "text": t.text})
                return
            await send(ws, {"type": "transcript", "text": t.text, "confidence": t.confidence})
            onboarding = p["onboarding_step"] < len(ONBOARDING)
            heard("woke")
            if onboarding or len(woke.remainder.split()) < 2:
                # Just "Hi Ronnie": greet them (or ask the next getting-to-know-you question).
                # While the greeting is spoken, pre-load the prompt so their first question is answered faster.
                background(comp.prime())
                await say(ws, comp.opening(session_id), timer=timer)
                await finish(ws, timer)
                return
            await send(ws, {"type": "status", "state": "thinking"})
            await converse(ws, comp, session_id, woke.remainder, t.confidence, timer)
            return

        # Conversation mode: no wake word needed.
        if noise:
            heard("noise")
            await send(ws, {"type": "ignored", "text": t.text})
            return
        if t.avg_logprob < settings.stt_min_logprob:
            heard("clarify")
            await send(ws, {"type": "transcript", "text": t.text, "confidence": t.confidence, "uncertain": True})
            await say(ws, CLARIFY, timer=timer)
            await finish(ws, timer)
            return
        text = woke.remainder if woke and woke.woke and woke.remainder else t.text
        heard("reply")
        await send(ws, {"type": "transcript", "text": t.text, "confidence": t.confidence})
        await send(ws, {"type": "status", "state": "thinking"})
        await converse(ws, comp, session_id, text, t.confidence, timer)
    finally:
        comp.end_turn()


@app.websocket("/ws")
async def ws_endpoint(ws: WebSocket) -> None:
    await ws.accept()
    clients[ws] = 1 if settings.profile_mode == "single" else None
    session_id = uuid.uuid4().hex
    next_mode = "wake"
    try:
        await send(ws, {"type": "ready", "persona": settings.persona_name, "profile_mode": settings.profile_mode})
        while True:
            msg = await ws.receive()
            if msg["type"] == "websocket.disconnect":
                break
            pid = clients.get(ws)
            if msg.get("bytes"):
                if pid is None:
                    await send(ws, {"type": "need_profile"})
                else:
                    await handle_audio(ws, companion_for(pid), session_id, msg["bytes"], next_mode)
                next_mode = "wake"
            elif msg.get("text"):
                data = json.loads(msg["text"])
                kind = data.get("type")
                if kind == "hello":  # choose (or switch) the profile for this connection
                    try:
                        new_pid = current_profile(int(data["profile_id"]) if data.get("profile_id") else None)
                    except (HTTPException, ValueError, TypeError):
                        await send(ws, {"type": "need_profile"})
                        continue
                    clients[ws] = new_pid
                    session_id = uuid.uuid4().hex
                    comp = companion_for(new_pid)
                    row = next(r for r in db.list_profiles() if r["id"] == new_pid)
                    await send(ws, {"type": "profile", "profile": profile_summary(row)})
                    background(comp.prime())  # the LLM cache holds the previous profile's prompt
                elif pid is None:
                    await send(ws, {"type": "need_profile"})
                elif kind == "audio":  # announces the mode of the next binary frame
                    next_mode = "conversation" if data.get("mode") == "conversation" else "wake"
                elif kind == "text" and str(data.get("text", "")).strip():
                    await handle_text(ws, companion_for(pid), session_id, str(data["text"])[:1000])
    except WebSocketDisconnect:
        pass
    finally:
        clients.pop(ws, None)


# ---------------------------------------------------------------- profiles
def require_pin(x_caregiver_pin: str = Header(default="")) -> None:
    if x_caregiver_pin != settings.caregiver_pin:
        raise HTTPException(status_code=401, detail="Wrong PIN")


@app.get("/api/profiles")
def list_profiles() -> dict[str, Any]:
    return {"mode": settings.profile_mode, "persona": settings.persona_name,
            "profiles": [profile_summary(r) for r in db.list_profiles()]}


@app.post("/api/profiles")
def create_profile() -> dict[str, Any]:
    """Start a fresh profile; the companion begins with the getting-to-know-you questions."""
    if settings.profile_mode == "single":
        raise HTTPException(status_code=409, detail="PROFILE_MODE is single: there is only one profile.")
    pid = db.create_profile()
    log.info("Created profile %d", pid)
    return profile_summary(db.profile(pid))


@app.delete("/api/profiles/{pid}", dependencies=[Depends(require_pin)])
async def delete_profile(pid: int) -> dict[str, Any]:
    """Delete a profile and everything that belongs to it (messages, memories, answers...)."""
    if not db.delete_profile(pid):
        raise HTTPException(status_code=404, detail="No such profile.")
    _companions.pop(pid, None)
    for ws, bound in list(clients.items()):
        if bound == pid:
            clients[ws] = None
            with suppress(Exception):
                await send(ws, {"type": "need_profile"})
    log.info("Deleted profile %d", pid)
    return {"ok": True}


# ---------------------------------------------------------------- user app API
class UserSettings(BaseModel):
    voice_speed: float | None = Field(default=None, ge=0.6, le=1.3)
    share_transcripts: bool | None = None


@app.get("/api/health")
def health() -> dict[str, Any]:
    return {
        "stt": transcriber.ready, "stt_error": transcriber.error,
        "tts": speaker.ready, "tts_error": speaker.error,
        "llm_provider": settings.llm_provider, "llm_model": settings.active_model,
        "persona": settings.persona_name, "profile_mode": settings.profile_mode,
    }


def _day_label(d, today) -> str:
    if d == today:
        return "Today"
    if d == today + timedelta(days=1):
        return "Tomorrow"
    return f"{d:%A} {d.day} {d:%B}"


def _event_json(e, now: datetime) -> dict[str, Any]:
    return {"id": e.id, "summary": e.summary, "time": e.time_label(), "location": e.location,
            "start": e.start.isoformat(timespec="minutes"), "end": e.end.isoformat(timespec="minutes"),
            "all_day": e.all_day, "created_by": e.created_by, "done": not e.all_day and e.end <= now,
            "day": e.start.date().isoformat(), "day_label": _day_label(e.start.date(), now.date())}


@app.get("/api/today")
def today(pid: int = Depends(current_profile), upcoming: int = 5) -> dict[str, Any]:
    """Today's reminders and events, plus the next few appointments (from the cached agenda: instant)."""
    now = datetime.now()
    agenda = companion_for(pid).agenda
    events = agenda.on(now.date()) if agenda else []
    coming = [e for e in (agenda.events if agenda else []) if e.all_day and e.start.date() >= now.date()
              or not e.all_day and e.end > now]
    coming.sort(key=lambda e: (e.start.date(), not e.all_day, e.start))
    return {"reminders": reminders.today(db, pid, now),
            "events": [_event_json(e, now) for e in events],
            "upcoming": [_event_json(e, now) for e in coming[:max(1, min(upcoming, 20))]]}


@app.get("/api/calendar")
async def calendar_range(start: str | None = None, end: str | None = None,
                         pid: int = Depends(current_profile)) -> Any:
    """Events between two dates (inclusive), for the calendar page. Defaults to this month."""
    now = datetime.now()
    try:
        first = datetime.fromisoformat(start) if start else now.replace(day=1)
        last = datetime.fromisoformat(end) if end else first + timedelta(days=41)
    except ValueError:
        raise HTTPException(status_code=400, detail="Dates must be YYYY-MM-DD")
    first = datetime.combine(first.date(), datetime.min.time())
    last = datetime.combine(last.date(), datetime.min.time()) + timedelta(days=1)
    if last <= first or (last - first).days > 62:
        raise HTTPException(status_code=400, detail="Ask for at most 62 days")
    try:
        events = await companion_for(pid).agenda.client.list_events(first, last)
    except CalendarUnavailable as e:
        return JSONResponse(status_code=503, content={"detail": str(e)})
    one_off = db.query("SELECT text, due_at FROM reminders WHERE profile_id = ? AND active = 1 AND repeat = 'none' "
                       "AND due_at >= ? AND due_at < ? ORDER BY due_at", (pid, now_str(first), now_str(last)))
    daily = db.query("SELECT text, due_at FROM reminders WHERE profile_id = ? AND active = 1 AND repeat = 'daily' "
                     "ORDER BY substr(due_at, 12)", (pid,))
    fmt = lambda ts: datetime.fromisoformat(ts).strftime("%I:%M %p").lstrip("0")
    return {"events": [_event_json(e, now) for e in sorted(events, key=lambda e: (not e.all_day, e.start))],
            "reminders": [{"text": r["text"], "day": r["due_at"][:10], "time": fmt(r["due_at"])} for r in one_off],
            "daily_reminders": [{"text": r["text"], "time": fmt(r["due_at"])} for r in daily]}


@app.get("/api/settings")
def get_settings(pid: int = Depends(current_profile)) -> dict[str, Any]:
    p = db.profile(pid)
    return {"voice_speed": p["voice_speed"], "share_transcripts": bool(p["share_transcripts"]),
            "persona": settings.persona_name,
            "end_of_speech_seconds": settings.end_of_speech_seconds,
            "followup_seconds": settings.followup_seconds}


@app.post("/api/settings")
def set_settings(body: UserSettings, pid: int = Depends(current_profile)) -> dict[str, Any]:
    fields: dict[str, Any] = {}
    if body.voice_speed is not None:
        fields["voice_speed"] = body.voice_speed
    if body.share_transcripts is not None:
        fields["share_transcripts"] = int(body.share_transcripts)
    db.update_profile(pid, **fields)
    return get_settings(pid)


# ---------------------------------------------------------------- caregiver API (all scoped to ?profile_id=N)
class NewReminder(BaseModel):
    text: str = Field(min_length=1, max_length=200)
    due_at: datetime
    repeat: str = Field(default="none", pattern="^(none|daily)$")


class NewEvent(BaseModel):
    summary: str = Field(min_length=1, max_length=200)
    start: datetime
    duration_minutes: int = Field(default=60, ge=5, le=24 * 60)
    location: str = Field(default="", max_length=200)


class Condition(BaseModel):
    condition: str = Field(pattern="^(adaptive|control)$")


@app.get("/api/caregiver/overview", dependencies=[Depends(require_pin)])
def caregiver_overview(pid: int = Depends(current_profile)) -> dict[str, Any]:
    p = db.profile(pid)
    responses = db.query("SELECT item_id, score, ts FROM questionnaire_responses WHERE profile_id = ? ORDER BY id",
                         (pid,))
    answered = {r["item_id"] for r in responses if r["score"] is not None}
    since = now_str(datetime.now().replace(hour=0, minute=0, second=0) - timedelta(days=13))
    return {
        "profile": {
            "id": pid, "name": p["name"], "onboarded": p["onboarding_step"] >= len(ONBOARDING),
            "chat_preference": p["chat_preference"], "condition": p["condition"],
            "share_transcripts": bool(p["share_transcripts"]), "created_at": p["created_at"],
            "town": p["town"], "country": p["country"],
        },
        "traits": personality.compute_traits(responses),
        "loneliness": personality.compute_loneliness(responses),
        "loneliness_history": db.query(
            "SELECT item_id, score, ts FROM questionnaire_responses WHERE profile_id = ? AND instrument = 'UCLA3' "
            "AND score IS NOT NULL ORDER BY id", (pid,)),
        "questionnaire_progress": {"answered": len(answered), "total": len(personality.ITEMS)},
        "questionnaire": db.query(
            "SELECT id, item_id, phrasing, answer_text, score, ts FROM questionnaire_responses "
            "WHERE profile_id = ? ORDER BY id DESC", (pid,)),
        "mood_by_day": db.query(
            "SELECT substr(ts, 1, 10) AS day, mood, COUNT(*) AS n FROM messages WHERE profile_id = ? "
            "AND role = 'user' AND mood IS NOT NULL AND ts >= ? GROUP BY day, mood ORDER BY day", (pid, since)),
        "activity_by_day": db.query(
            "SELECT substr(ts, 1, 10) AS day, COUNT(*) AS n FROM messages WHERE profile_id = ? "
            "AND role = 'user' AND ts >= ? GROUP BY day ORDER BY day", (pid, since)),
        "concerns": db.query("SELECT * FROM concerns WHERE profile_id = ? ORDER BY id DESC LIMIT 50", (pid,)),
        "reminders": db.query("SELECT * FROM reminders WHERE profile_id = ? AND active = 1 ORDER BY due_at", (pid,)),
        "meals": db.query("SELECT * FROM meals WHERE profile_id = ? ORDER BY id DESC LIMIT 20", (pid,)),
        "memories": db.query("SELECT id, profile_id, kind, content, evidence, ts, embedding_model FROM memories "
                             "WHERE profile_id = ? ORDER BY id DESC LIMIT 100", (pid,)),
    }


@app.get("/api/caregiver/conversations", dependencies=[Depends(require_pin)])
def caregiver_conversations(limit: int = 100, pid: int = Depends(current_profile)) -> Any:
    if not db.profile(pid)["share_transcripts"]:
        return JSONResponse(status_code=403, content={
            "detail": "The user has not agreed to share conversation transcripts."})
    rows = db.query("SELECT role, content, mood, ts FROM messages WHERE profile_id = ? ORDER BY id DESC LIMIT ?",
                    (pid, min(limit, 500)))
    return list(reversed(rows))


@app.post("/api/caregiver/reminders", dependencies=[Depends(require_pin)])
def caregiver_add_reminder(body: NewReminder, pid: int = Depends(current_profile)) -> dict[str, Any]:
    rid = reminders.add(db, pid, body.text.strip(), body.due_at, body.repeat, created_by="caregiver")
    return {"id": rid}


@app.delete("/api/caregiver/reminders/{rid}", dependencies=[Depends(require_pin)])
def caregiver_delete_reminder(rid: int, pid: int = Depends(current_profile)) -> dict[str, Any]:
    db.execute("UPDATE reminders SET active = 0 WHERE id = ? AND profile_id = ?", (rid, pid))
    return {"ok": True}


# Remove records that note-taking got wrong. Deleting only touches the selected profile's rows.
_DELETABLE = {"memories": "memories", "meals": "meals", "questionnaire": "questionnaire_responses"}


@app.delete("/api/caregiver/records/{kind}/{row_id}", dependencies=[Depends(require_pin)])
def caregiver_delete_record(kind: str, row_id: int, pid: int = Depends(current_profile)) -> dict[str, Any]:
    table = _DELETABLE.get(kind)
    if not table:
        raise HTTPException(status_code=404, detail="Unknown record type.")
    if not db.one(f"SELECT id FROM {table} WHERE id = ? AND profile_id = ?", (row_id, pid)):
        raise HTTPException(status_code=404, detail="Not found.")
    db.execute(f"DELETE FROM {table} WHERE id = ? AND profile_id = ?", (row_id, pid))
    if table == "questionnaire_responses":
        db.update_profile(pid, pending_item=None)
    return {"ok": True}


@app.get("/api/caregiver/calendar", dependencies=[Depends(require_pin)])
async def caregiver_calendar(days: int = 7, pid: int = Depends(current_profile)) -> Any:
    start = datetime.combine(datetime.now().date(), datetime.min.time())
    agenda = companion_for(pid).agenda
    try:
        events = await agenda.client.list_events(start, start + timedelta(days=min(max(days, 1), 31)))
    except CalendarUnavailable as e:
        return JSONResponse(status_code=503, content={"detail": str(e)})
    return {"provider": settings.calendar_provider, "events": [e.to_google() for e in events]}


@app.post("/api/caregiver/calendar", dependencies=[Depends(require_pin)])
async def caregiver_add_event(body: NewEvent, pid: int = Depends(current_profile)) -> Any:
    start = body.start.replace(tzinfo=None)
    agenda = companion_for(pid).agenda
    try:
        event = await agenda.client.insert_event(body.summary.strip(), start,
                                                 start + timedelta(minutes=body.duration_minutes),
                                                 body.location.strip(), created_by="caregiver")
    except CalendarUnavailable as e:
        return JSONResponse(status_code=503, content={"detail": str(e)})
    await agenda.refresh()
    return event.to_google()


@app.delete("/api/caregiver/calendar/{event_id}", dependencies=[Depends(require_pin)])
async def caregiver_delete_event(event_id: str, pid: int = Depends(current_profile)) -> Any:
    agenda = companion_for(pid).agenda
    try:
        await agenda.client.delete_event(event_id)
    except KeyError:
        raise HTTPException(status_code=404, detail="No such event")
    except CalendarUnavailable as e:
        return JSONResponse(status_code=503, content={"detail": str(e)})
    await agenda.refresh()
    return {"ok": True}


@app.post("/api/caregiver/concerns/{cid}/ack", dependencies=[Depends(require_pin)])
def caregiver_ack_concern(cid: int, pid: int = Depends(current_profile)) -> dict[str, Any]:
    db.execute("UPDATE concerns SET acknowledged = 1 WHERE id = ? AND profile_id = ?", (cid, pid))
    return {"ok": True}


@app.post("/api/caregiver/condition", dependencies=[Depends(require_pin)])
def caregiver_set_condition(body: Condition, pid: int = Depends(current_profile)) -> dict[str, Any]:
    db.update_profile(pid, condition=body.condition)
    return {"condition": body.condition}


class AboutThem(BaseModel):
    town: str | None = Field(default=None, max_length=60)
    country: str | None = Field(default=None, max_length=60)


@app.post("/api/caregiver/profile", dependencies=[Depends(require_pin)])
def caregiver_set_about(body: AboutThem, pid: int = Depends(current_profile)) -> dict[str, Any]:
    """Where they live (town level only), for weather and local lookups."""
    town = " ".join((body.town or "").split()) or None
    country = " ".join((body.country or "").split()) or None
    db.update_profile(pid, town=town, country=country)
    return {"town": town, "country": country}


@app.get("/api/caregiver/export", dependencies=[Depends(require_pin)])
def caregiver_export(pid: int = Depends(current_profile)) -> JSONResponse:
    data = db.dump(pid)
    if not db.profile(pid)["share_transcripts"]:
        data["messages"] = [{k: v for k, v in m.items() if k != "content"} for m in data["messages"]]
    return JSONResponse(content=data, headers={
        "Content-Disposition": f"attachment; filename=companion-profile{pid}-{datetime.now():%Y%m%d}.json"})


# ---------------------------------------------------------------- static frontend (local dev only)
# In Docker the separate nginx `frontend` service serves these files and the backend is API-only.
if settings.frontend_dir.is_dir():
    @app.get("/caregiver")
    def caregiver_page() -> FileResponse:
        return FileResponse(settings.frontend_dir / "caregiver.html")

    @app.get("/calendar")
    def calendar_page() -> FileResponse:
        return FileResponse(settings.frontend_dir / "calendar.html")

    app.mount("/", StaticFiles(directory=settings.frontend_dir, html=True), name="frontend")


if __name__ == "__main__":
    # Live test from backend/:  python -m app.main [--port 8000] [--reload]
    # Starts the full server (API + WebSocket, plus the frontend pages when ../frontend exists).
    import argparse

    import uvicorn

    ap = argparse.ArgumentParser(prog="python -m app.main", description="Run the companion server.")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--reload", action="store_true", help="Restart on code changes (development)")
    args = ap.parse_args()
    uvicorn.run("app.main:app", host=args.host, port=args.port, reload=args.reload)
