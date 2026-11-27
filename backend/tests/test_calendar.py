from datetime import date, datetime, timedelta

import pytest

from app.calendar_client import Agenda, CalendarUnavailable, Event, MockCalendar
from app.db import Database

MONDAY = date(2026, 11, 23)


def cal(pid: int = 1, db: Database | None = None, **kw) -> MockCalendar:
    db = db or Database(":memory:")
    db.ensure_profile(pid)
    return MockCalendar(db, pid, seed="test", **kw)


def test_generation_is_deterministic_per_seed_and_day():
    a, b = cal(), cal()
    assert a.generate_day(MONDAY) == b.generate_day(MONDAY)
    other = cal(pid=2)  # another profile gets a different week
    week = [MONDAY + timedelta(days=i) for i in range(14)]
    assert [a.generate_day(d) for d in week] != [other.generate_day(d) for d in week]


def test_generated_days_are_plausible():
    c = cal()
    for i in range(120):
        day = MONDAY + timedelta(days=i)
        events = c.generate_day(day)
        timed = [e for e in events if not e.all_day]
        for e in timed:
            assert e.start.date() == day and 8 <= e.start.hour <= 19
        for x, y in zip(timed, timed[1:]):  # sorted, no overlaps
            assert x.end <= y.start
        if day.weekday() == 2:
            assert any(e.summary.startswith("Bin day") for e in events)


async def test_insert_cancel_and_list():
    c = cal()
    start = datetime.combine(MONDAY, datetime.min.time())
    generated = c.generate_day(MONDAY + timedelta(days=2))  # Wednesday: always has bin day
    added = await c.insert_event("Dentist", start + timedelta(hours=15), start + timedelta(hours=16), "High St")
    await c.delete_event(generated[0].id)
    events = await c.list_events(start, start + timedelta(days=7))
    ids = {e.id for e in events}
    assert added.id in ids and generated[0].id not in ids
    await c.delete_event(added.id)
    assert added.id not in {e.id for e in await c.list_events(start, start + timedelta(days=7))}
    with pytest.raises(KeyError):
        await c.delete_event("evt-nope")


def test_google_format_round_trip():
    e = Event("x1", "Lunch club", datetime(2026, 11, 24, 12), datetime(2026, 11, 24, 14), "community centre")
    assert Event.from_google(e.to_google()) == e
    allday = Event("x2", "Bin day", datetime(2026, 11, 25), datetime(2026, 11, 26), all_day=True)
    assert allday.to_google()["start"] == {"date": "2026-11-25"}
    assert Event.from_google(allday.to_google()) == allday


async def test_agenda_keeps_last_copy_when_api_fails():
    c = cal()
    agenda = Agenda(c)
    now = datetime.combine(MONDAY + timedelta(days=2), datetime.min.time()) + timedelta(hours=8)
    assert await agenda.refresh(now)
    before = list(agenda.events)
    c.failure_rate = 1.0
    with pytest.raises(CalendarUnavailable):
        await c.list_events(now, now)
    assert not await agenda.refresh(now)
    assert agenda.events == before and agenda.stale
    lines = agenda.context_lines(now)
    assert "Bin day" in lines[0] and any("out of date" in line for line in lines)


async def test_agenda_upcoming_and_context():
    c = cal(templates=())  # no generated events, only the one added below
    day = MONDAY + timedelta(days=1)
    start = datetime.combine(day, datetime.min.time())
    await c.insert_event("Dentist", start + timedelta(hours=15), start + timedelta(hours=16))
    agenda = Agenda(c)
    await agenda.refresh(start + timedelta(hours=14, minutes=30))
    soon = agenda.upcoming(start + timedelta(hours=14, minutes=30), 60)
    assert [e.summary for e in soon] == ["Dentist"]
    assert agenda.next_today(start + timedelta(hours=14, minutes=30)).summary == "Dentist"
    text = "\n".join(agenda.context_lines(start + timedelta(hours=16, minutes=30)))
    assert "3:00 PM Dentist (already happened)" in text


async def test_profiles_have_separate_calendars():
    db = Database(":memory:")
    a, b = cal(1, db), cal(2, db)
    start = datetime.combine(MONDAY, datetime.min.time())
    added = await a.insert_event("Dentist", start + timedelta(hours=15), start + timedelta(hours=16))
    week = (start, start + timedelta(days=7))
    assert added.id in {e.id for e in await a.list_events(*week)}
    assert added.id not in {e.id for e in await b.list_events(*week)}
    with pytest.raises(KeyError):
        await b.delete_event(added.id)
