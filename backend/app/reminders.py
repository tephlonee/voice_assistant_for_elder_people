from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any

from .db import Database, now_str


def add(db: Database, pid: int, text: str, due: datetime, repeat: str = "none", created_by: str = "user") -> int:
    """Add a reminder, ignoring exact duplicates (the extractor may report one twice)."""
    existing = db.one(
        "SELECT id FROM reminders WHERE profile_id = ? AND active = 1 AND lower(text) = lower(?) AND due_at = ?",
        (pid, text, now_str(due)),
    )
    if existing:
        return existing["id"]
    return db.execute(
        "INSERT INTO reminders (profile_id, text, due_at, repeat, created_by, ts) VALUES (?, ?, ?, ?, ?, ?)",
        (pid, text, now_str(due), repeat, created_by, now_str()),
    )


def due(db: Database, now: datetime, pid: int | None = None) -> list[dict[str, Any]]:
    """Reminders that should fire now: for one profile, or for every profile (pid=None, the server loop)."""
    if pid is None:
        return db.query("SELECT * FROM reminders WHERE active = 1 AND due_at <= ? ORDER BY due_at", (now_str(now),))
    return db.query("SELECT * FROM reminders WHERE profile_id = ? AND active = 1 AND due_at <= ? ORDER BY due_at",
                    (pid, now_str(now)))


def mark_fired(db: Database, reminder: dict[str, Any], now: datetime) -> None:
    if reminder["repeat"] == "daily":
        nxt = datetime.fromisoformat(reminder["due_at"])
        while nxt <= now:
            nxt += timedelta(days=1)
        db.execute("UPDATE reminders SET due_at = ?, last_fired = ? WHERE id = ?",
                   (now_str(nxt), now_str(now), reminder["id"]))
    else:
        db.execute("UPDATE reminders SET active = 0, last_fired = ? WHERE id = ?", (now_str(now), reminder["id"]))


def today(db: Database, pid: int, now: datetime) -> list[dict[str, Any]]:
    """Reminders falling on today's date: upcoming ones plus those already fired today."""
    day = now.strftime("%Y-%m-%d")
    rows = db.query(
        "SELECT * FROM reminders WHERE profile_id = ? AND ((active = 1 AND substr(due_at, 1, 10) <= ?) "
        "OR substr(last_fired, 1, 10) = ?) ORDER BY due_at",
        (pid, day, day),
    )
    out = []
    for r in rows:
        done = bool(r["last_fired"] and r["last_fired"][:10] == day)
        when = r["last_fired"] if done and r["repeat"] == "daily" else r["due_at"]
        if not done and r["due_at"][:10] != day:
            continue
        out.append({"id": r["id"], "text": r["text"], "time": datetime.fromisoformat(when).strftime("%I:%M %p").lstrip("0"),
                    "done": done, "repeat": r["repeat"]})
    return out


if __name__ == "__main__":
    # Live test from backend/ (uses a throwaway in-memory DB unless --db is given):
    #   python -m app.reminders add "Take tablets" "2026-11-25 09:00" --daily
    #   python -m app.reminders --db data/companion.db today
    #   python -m app.reminders --db data/companion.db fire     (fires anything due, like the server loop)
    import argparse

    ap = argparse.ArgumentParser(prog="python -m app.reminders", description="Test reminders.")
    ap.add_argument("--db", default=":memory:", help="Database file, e.g. data/companion.db")
    ap.add_argument("--profile", type=int, default=1)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("add", help="Add a reminder")
    p.add_argument("text")
    p.add_argument("when", help='"YYYY-MM-DD HH:MM"')
    p.add_argument("--daily", action="store_true")
    sub.add_parser("list", help="All active reminders")
    sub.add_parser("today", help="What the user app shows under Today")
    sub.add_parser("fire", help="Fire everything due now")
    args = ap.parse_args()

    db = Database(args.db)
    pid = db.ensure_profile(args.profile)
    now = datetime.now()
    if args.cmd == "add":
        rid = add(db, pid, args.text, datetime.fromisoformat(args.when), "daily" if args.daily else "none", "cli")
        print("Added reminder", rid)
        print("Due now:", [r["text"] for r in due(db, now, pid)])
        print("Today:", today(db, pid, now))
    elif args.cmd == "list":
        for r in db.query("SELECT * FROM reminders WHERE profile_id = ? AND active = 1 ORDER BY due_at", (pid,)):
            print(f"{r['id']:4} {r['due_at']}  {r['repeat']:5}  {r['text']}  (by {r['created_by']})")
    elif args.cmd == "today":
        for r in today(db, pid, now):
            print(f"{r['time']:>8}  {'done' if r['done'] else '    '}  {r['text']}")
    else:
        fired = due(db, now, pid)
        for r in fired:
            mark_fired(db, r, now)
            print("Fired:", r["text"])
        print(f"{len(fired)} reminder(s) fired.")
