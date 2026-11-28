"""Calendar integration: what the user has on today and tomorrow.

The rest of the app only uses the `CalendarClient` protocol, which follows the shape of the
Google Calendar API v3 (`events.list` with timeMin/timeMax, `events.insert`, `events.delete`), so a
real Google client can replace the mock later without touching the engine.

For the proof of concept, `MockCalendar` stands in for the external service:
- It generates a plausible week for an older adult from probabilistic templates: weekly anchors
  (lunch club, church, bin day) that usually happen, plus occasional one-offs (GP, pharmacy,
  hairdresser, family visit).
- Generation is seeded by (CALENDAR_SEED, profile id, date), so a given day always has the same events
  for a profile, across restarts and on every machine, and each profile gets its own week. That keeps
  study sessions reproducible.
- Events the caregiver adds, and generated events they cancel, are stored in SQLite.
- It can simulate network latency and outages (CALENDAR_MOCK_LATENCY, CALENDAR_MOCK_FAILURE_RATE),
  so the app's handling of a slow or failing external API can be tested.

`Agenda` caches today's and tomorrow's events, because the conversation prompt is built
synchronously on every turn and must never wait on an external API.
"""
from __future__ import annotations

import asyncio
import logging
import random
import time
import uuid
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from typing import Any, Protocol

from .db import Database, now_str

log = logging.getLogger(__name__)


class CalendarUnavailable(Exception):
    """The calendar service could not be reached (network error, outage, auth failure...)."""


@dataclass(frozen=True)
class Event:
    id: str
    summary: str
    start: datetime
    end: datetime
    location: str = ""
    description: str = ""
    all_day: bool = False
    created_by: str = "calendar"  # calendar (from the external service) | caregiver | user

    def time_label(self) -> str:
        return "All day" if self.all_day else f"{self.start:%I:%M %p}".lstrip("0")

    def spoken(self) -> str:
        """'2:30 PM GP appointment at Riverside Surgery'"""
        where = f" at {self.location}" if self.location else ""
        return f"{self.time_label()} {self.summary}{where}" if not self.all_day else f"{self.summary} (all day)"

    def to_google(self) -> dict[str, Any]:
        """The event as a Google Calendar v3 event resource."""
        if self.all_day:
            start, end = {"date": self.start.date().isoformat()}, {"date": self.end.date().isoformat()}
        else:
            start, end = {"dateTime": self.start.isoformat()}, {"dateTime": self.end.isoformat()}
        return {"id": self.id, "status": "confirmed", "summary": self.summary, "location": self.location,
                "description": self.description, "start": start, "end": end,
                "extendedProperties": {"private": {"createdBy": self.created_by}}}

    @classmethod
    def from_google(cls, r: dict[str, Any]) -> Event:
        all_day = "date" in r["start"]
        key = "date" if all_day else "dateTime"
        # Google returns offsets ("+00:00"); the app works in naive local time.
        start = datetime.fromisoformat(r["start"][key]).replace(tzinfo=None)
        end = datetime.fromisoformat(r["end"][key]).replace(tzinfo=None)
        created_by = r.get("extendedProperties", {}).get("private", {}).get("createdBy", "calendar")
        return cls(r["id"], r.get("summary", "(no title)"), start, end, r.get("location", ""),
                   r.get("description", ""), all_day, created_by)


class CalendarClient(Protocol):
    async def list_events(self, time_min: datetime, time_max: datetime) -> list[Event]: ...

    async def insert_event(self, summary: str, start: datetime, end: datetime, location: str = "",
                           description: str = "", created_by: str = "caregiver") -> Event: ...

    async def delete_event(self, event_id: str) -> None: ...


# ---------------------------------------------------------------- mock data
@dataclass(frozen=True)
class Template:
    key: str
    summary: str
    days: tuple[int, ...]             # weekdays it can fall on (Mon=0 ... Sun=6)
    probability: float                # chance it happens on one of those days
    window: tuple[float, float] = (9, 17)   # earliest / latest start hour (15-minute steps)
    minutes: int = 60
    locations: tuple[str, ...] = ("",)
    description: str = ""
    all_day: bool = False


WEEKDAYS, EVERY_DAY = (0, 1, 2, 3, 4), (0, 1, 2, 3, 4, 5, 6)

# Weekly anchors first (high probability, fixed time), then occasional events.
TEMPLATES: tuple[Template, ...] = (
    Template("bins", "Bin day: put the recycling out", (2,), 1.0, all_day=True),
    Template("church", "Sunday service", (6,), 0.75, (10.5, 10.5), 75, ("St Mary's Church",)),
    Template("lunchclub", "Lunch club", (1,), 0.85, (12, 12), 120, ("the community centre",)),
    Template("aqua", "Gentle aqua aerobics", (3,), 0.6, (10, 10), 45, ("the leisure centre",)),
    Template("bingo", "Bingo afternoon", (4,), 0.5, (14, 14), 120, ("St Mary's hall",)),
    Template("gp", "GP appointment", WEEKDAYS, 0.07, (9, 16), 20, ("Riverside Surgery",),
             "Bring your list of medicines."),
    Template("pharmacy", "Collect prescription", WEEKDAYS + (5,), 0.10, (10, 16), 20, ("the pharmacy on High Street",)),
    Template("physio", "Physiotherapy", WEEKDAYS, 0.05, (9, 15), 45, ("the health centre",)),
    Template("hair", "Hairdresser", (1, 2, 3, 4, 5), 0.06, (9.5, 15), 60, ("Shear Elegance",)),
    Template("optician", "Eye test", WEEKDAYS, 0.02, (9, 16), 30, ("the optician",)),
    Template("chiropody", "Chiropodist visit", WEEKDAYS, 0.03, (9, 15), 30, ("home",)),
    Template("coffee", "Coffee with a neighbour", EVERY_DAY, 0.15, (10, 15.5), 60, ("", "the cafe in the park")),
    Template("family_visit", "Family visit", EVERY_DAY, 0.12, (11, 16), 120, ("home",)),
    Template("family_call", "Video call with the family", (5, 6), 0.35, (17, 19), 30),
    Template("shopping", "Grocery delivery", (0, 3), 0.4, (8, 12), 60, ("home",),
             "Someone needs to be in to take the bags."),
)


class MockCalendar:
    """A stand-in for an external calendar API. See the module docstring."""

    def __init__(self, db: Database, pid: int, seed: str = "demo", latency: float = 0.0, failure_rate: float = 0.0,
                 templates: tuple[Template, ...] = TEMPLATES):
        self.db = db
        self.pid = pid
        self.seed = f"{seed}:{pid}"  # each profile gets its own (reproducible) calendar
        self.latency = latency
        self.failure_rate = failure_rate
        self.templates = templates
        self._chaos = random.Random()  # unseeded: outages shouldn't repeat identically

    # -- generation (pure, deterministic per day)
    def generate_day(self, day: date) -> list[Event]:
        rng = random.Random(f"{self.seed}:{day.isoformat()}")
        events: list[Event] = []
        for t in self.templates:
            # Always draw the same numbers per template, so adding a template later doesn't
            # reshuffle every other event on existing days.
            happens, slot_draw, loc_draw = rng.random(), rng.random(), rng.random()
            if day.weekday() not in t.days or happens >= t.probability:
                continue
            location = t.locations[int(loc_draw * len(t.locations))]
            eid = f"mock-{day:%Y%m%d}-{t.key}"
            if t.all_day:
                start = datetime.combine(day, datetime.min.time())
                events.append(Event(eid, t.summary, start, start + timedelta(days=1), location, t.description, True))
                continue
            slots = int((t.window[1] - t.window[0]) * 4) + 1
            first = int(slot_draw * slots)
            for i in range(slots):  # first free 15-minute slot, starting from a random one
                start = datetime.combine(day, datetime.min.time()) + timedelta(hours=t.window[0] + ((first + i) % slots) / 4)
                end = start + timedelta(minutes=t.minutes)
                if not any(_overlaps(start, end, e, gap=30) for e in events):
                    events.append(Event(eid, t.summary, start, end, location, t.description))
                    break
        return sorted(events, key=lambda e: (not e.all_day, e.start))

    # -- the "API"
    async def _call(self) -> None:
        if self.latency:
            await asyncio.sleep(self.latency * self._chaos.uniform(0.5, 1.5))
        if self.failure_rate and self._chaos.random() < self.failure_rate:
            raise CalendarUnavailable("Mock calendar: simulated outage")

    async def list_events(self, time_min: datetime, time_max: datetime) -> list[Event]:
        await self._call()
        overrides = {r["id"]: r for r in self.db.query("SELECT * FROM calendar_events WHERE profile_id = ?", (self.pid,))}
        out: list[Event] = []
        day = time_min.date()
        while day <= time_max.date():
            out += [e for e in self.generate_day(day) if e.id not in overrides]
            day += timedelta(days=1)
        out += [_row_to_event(r) for r in overrides.values() if r["status"] == "confirmed"]
        return sorted((e for e in out if e.end > time_min and e.start < time_max),
                      key=lambda e: (e.start.date(), not e.all_day, e.start))

    async def insert_event(self, summary: str, start: datetime, end: datetime, location: str = "",
                           description: str = "", created_by: str = "caregiver") -> Event:
        await self._call()
        event = Event(f"evt-{uuid.uuid4().hex[:10]}", summary, start, end, location, description, False, created_by)
        self.db.execute(
            "INSERT INTO calendar_events (profile_id, id, summary, start, end, location, description, created_by, "
            "status, ts) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'confirmed', ?)",
            (self.pid, event.id, summary, now_str(start), now_str(end), location, description, created_by, now_str()))
        return event

    async def delete_event(self, event_id: str) -> None:
        await self._call()
        if self.db.one("SELECT id FROM calendar_events WHERE profile_id = ? AND id = ?", (self.pid, event_id)):
            self.db.execute("UPDATE calendar_events SET status = 'cancelled' WHERE profile_id = ? AND id = ?",
                            (self.pid, event_id))
        elif event_id.startswith("mock-"):  # generated event: remember that it was cancelled
            self.db.execute(
                "INSERT INTO calendar_events (profile_id, id, summary, start, end, created_by, status, ts) "
                "VALUES (?, ?, '', '', '', 'caregiver', 'cancelled', ?)", (self.pid, event_id, now_str()))
        else:
            raise KeyError(event_id)


class NoCalendar:
    """CALENDAR_PROVIDER=none: the companion simply has no calendar."""

    async def list_events(self, time_min: datetime, time_max: datetime) -> list[Event]:
        return []

    async def insert_event(self, *args: Any, **kwargs: Any) -> Event:
        raise CalendarUnavailable("No calendar is configured (CALENDAR_PROVIDER=none).")

    async def delete_event(self, event_id: str) -> None:
        raise CalendarUnavailable("No calendar is configured (CALENDAR_PROVIDER=none).")


def _overlaps(start: datetime, end: datetime, other: Event, gap: int = 0) -> bool:
    if other.all_day:
        return False
    pad = timedelta(minutes=gap)
    return start < other.end + pad and other.start < end + pad


def _row_to_event(r: dict[str, Any]) -> Event:
    return Event(r["id"], r["summary"], datetime.fromisoformat(r["start"]), datetime.fromisoformat(r["end"]),
                 r["location"] or "", r["description"] or "", False, r["created_by"])


def make_calendar(settings, db: Database, pid: int) -> CalendarClient:
    if settings.calendar_provider == "mock":
        return MockCalendar(db, pid, settings.calendar_seed, settings.calendar_mock_latency,
                            settings.calendar_mock_failure_rate)
    if settings.calendar_provider == "none":
        return NoCalendar()
    raise RuntimeError(f"Unknown CALENDAR_PROVIDER {settings.calendar_provider!r}; use 'mock' or 'none'.")


# ---------------------------------------------------------------- cached view for the conversation
@dataclass
class Agenda:
    """The coming week's events, cached so a conversation turn never waits on the calendar API.

    `refresh()` runs in the background (every few minutes, and after the caregiver changes something).
    If the calendar can't be reached, the last good copy is kept and `stale` is set.
    """
    client: CalendarClient
    ttl_seconds: float = 600
    events: list[Event] = field(default_factory=list)
    fetched_day: date | None = None
    fetched_at: float = 0.0  # time.monotonic()
    stale: bool = False
    days: int = 8  # today + the next week, so "my appointment next Tuesday" is in the notes

    def needs_refresh(self, now: datetime | None = None) -> bool:
        now = now or datetime.now()
        return self.fetched_day != now.date() or time.monotonic() - self.fetched_at > self.ttl_seconds

    async def refresh(self, now: datetime | None = None) -> bool:
        now = now or datetime.now()
        midnight = datetime.combine(now.date(), datetime.min.time())
        try:
            self.events = await self.client.list_events(midnight, midnight + timedelta(days=self.days))
        except Exception as e:  # any failure of the external service: keep what we had
            self.stale = True
            log.warning("Calendar refresh failed (%s); keeping %d cached events.", e, len(self.events))
            return False
        self.fetched_day, self.fetched_at, self.stale = now.date(), time.monotonic(), False
        return True

    def on(self, day: date) -> list[Event]:
        return [e for e in self.events if e.start.date() == day]

    def upcoming(self, now: datetime, within_minutes: float) -> list[Event]:
        """Timed events starting in the next `within_minutes`."""
        horizon = now + timedelta(minutes=within_minutes)
        return [e for e in self.events if not e.all_day and now < e.start <= horizon]

    def context_lines(self, now: datetime) -> list[str]:
        """Lines for the conversation prompt."""
        if self.fetched_day is None:
            return []
        today = self.on(now.date())
        tomorrow = self.on(now.date() + timedelta(days=1))

        def fmt(e: Event) -> str:
            done = not e.all_day and e.end <= now
            return e.spoken() + (" (already happened)" if done else "")

        lines = ["Their calendar today: " + ("; ".join(fmt(e) for e in today) if today else "nothing booked") + ".",
                 "Tomorrow: " + ("; ".join(e.spoken() for e in tomorrow) if tomorrow else "nothing booked") + "."]
        later = [e for e in self.events if e.start.date() > now.date() + timedelta(days=1)]
        if later:
            lines.append("Later this week: " + "; ".join(
                f"{e.start:%A} {e.spoken()}" for e in later[:6]) + ".")
        if self.stale:
            lines.append("(The calendar couldn't be updated just now, so this may be out of date.)")
        lines.append("Only bring up the calendar when it's relevant or they ask; never invent other appointments.")
        return lines

    def next_today(self, now: datetime) -> Event | None:
        """The next timed event later today, for the greeting."""
        later = [e for e in self.on(now.date()) if not e.all_day and e.start > now]
        return later[0] if later else None


if __name__ == "__main__":
    # Live test from backend/ (throwaway in-memory DB unless --db is given):
    #   python -m app.calendar_client                     this week from the mock calendar
    #   python -m app.calendar_client --days 14 --seed alice
    #   python -m app.calendar_client --day 2026-12-01 --google     one day as Google API JSON
    #   python -m app.calendar_client --stats 365          how often each template appears
    #   python -m app.calendar_client --failure-rate 0.5   simulated outages
    import argparse
    import json
    from collections import Counter

    from .config import Settings

    s = Settings()
    ap = argparse.ArgumentParser(prog="python -m app.calendar_client", description="Show the mock calendar.")
    ap.add_argument("--db", default=":memory:")
    ap.add_argument("--profile", type=int, default=1)
    ap.add_argument("--seed", default=s.calendar_seed)
    ap.add_argument("--day", type=date.fromisoformat, default=date.today(), help="First day (YYYY-MM-DD)")
    ap.add_argument("--days", type=int, default=7)
    ap.add_argument("--google", action="store_true", help="Print Google Calendar API v3 JSON")
    ap.add_argument("--stats", type=int, metavar="N", help="Count events per template over N days")
    ap.add_argument("--latency", type=float, default=s.calendar_mock_latency)
    ap.add_argument("--failure-rate", type=float, default=s.calendar_mock_failure_rate)
    args = ap.parse_args()

    _db = Database(args.db)
    cal = MockCalendar(_db, _db.ensure_profile(args.profile), args.seed, args.latency, args.failure_rate)

    if args.stats:
        counts = Counter(e.id.rsplit("-", 1)[1] for i in range(args.stats)
                         for e in cal.generate_day(args.day + timedelta(days=i)))
        print(f"Events per template over {args.stats} days (seed {args.seed!r}):")
        for t in TEMPLATES:
            print(f"  {t.summary:32} {counts[t.key]:4}  ({counts[t.key] / args.stats * 7:.2f} a week)")
        raise SystemExit

    async def show() -> None:
        start = datetime.combine(args.day, datetime.min.time())
        t0 = time.perf_counter()
        try:
            events = await cal.list_events(start, start + timedelta(days=args.days))
        except CalendarUnavailable as e:
            raise SystemExit(f"{e} (after {time.perf_counter() - t0:.2f}s)")
        print(f"[seed {args.seed!r}, fetched in {time.perf_counter() - t0:.2f}s]\n")
        if args.google:
            print(json.dumps({"kind": "calendar#events", "items": [e.to_google() for e in events]}, indent=2))
            return
        for i in range(args.days):
            d = args.day + timedelta(days=i)
            print(f"{d:%A %d %B}")
            for e in [e for e in events if e.start.date() == d] or [None]:
                print(f"   {e.time_label():>8}  {e.summary}{' @ ' + e.location if e.location else ''}" if e
                      else "   (nothing booked)")
        agenda = Agenda(cal)
        await agenda.refresh(start + timedelta(hours=9))
        print("\nWhat the assistant is told at 9 AM on the first day:")
        print("\n".join("   " + line for line in agenda.context_lines(start + timedelta(hours=9))))

    asyncio.run(show())
