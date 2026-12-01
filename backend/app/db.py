"""SQLite storage. Several user profiles per install; every record belongs to one profile.

Schema versions (stored in PRAGMA user_version):
  0  original single-user schema: one `profile` row (id=1), no profile column on other tables.
  1  `profiles` table; every other table has `profile_id` -> profiles(id) ON DELETE CASCADE.
  2  profiles: town, country (for weather/local lookups), pending_field/pending_query (a question Ronnie
     asked to fill a gap); memories: embedding + embedding_model (semantic retrieval).
  3  details table: things Ronnie knows about them by name (favourite team, GP surgery...), see agent.DETAILS.
Opening an older database backs it up next to itself and migrates it (v0 rows all go to profile 1).
"""
from __future__ import annotations

import logging
import sqlite3
import threading
from datetime import datetime
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)

SCHEMA_VERSION = 3

PROFILE_FK = "profile_id INTEGER NOT NULL REFERENCES profiles(id) ON DELETE CASCADE"

# Table name -> CREATE statement. Order matters: profiles first (the others reference it).
TABLE_SQL: dict[str, str] = {
    "profiles": """CREATE TABLE profiles (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        name TEXT,
        chat_preference TEXT,                       -- short | medium | long
        onboarding_step INTEGER NOT NULL DEFAULT 0,
        condition TEXT NOT NULL DEFAULT 'adaptive', -- adaptive | control (study arm)
        pending_item TEXT,                          -- questionnaire item asked last turn
        drip_date TEXT,
        drip_count INTEGER NOT NULL DEFAULT 0,
        drip_last TEXT,
        share_transcripts INTEGER NOT NULL DEFAULT 0,
        voice_speed REAL NOT NULL DEFAULT 0.9,
        created_at TEXT,
        last_active TEXT,
        town TEXT,                                  -- city level only, never the street
        country TEXT,
        pending_field TEXT,                         -- e.g. "town": Ronnie asked for it last turn
        pending_query TEXT                          -- the question that needed it, answered once known
    )""",
    "messages": f"""CREATE TABLE messages (
        id INTEGER PRIMARY KEY,
        {PROFILE_FK},
        session_id TEXT,
        role TEXT NOT NULL,
        content TEXT NOT NULL,
        mood TEXT,
        stt_confidence REAL,
        ts TEXT NOT NULL
    )""",
    "memories": f"""CREATE TABLE memories (
        id INTEGER PRIMARY KEY,
        {PROFILE_FK},
        kind TEXT NOT NULL,                         -- people | routine | interests (onboarding) | fact
        content TEXT NOT NULL,
        evidence TEXT,                              -- the user's words the fact was taken from
        ts TEXT NOT NULL,
        embedding BLOB,                             -- float32 vector for semantic retrieval
        embedding_model TEXT                        -- which model made it (re-embedded if it changes)
    )""",
    "questionnaire_responses": f"""CREATE TABLE questionnaire_responses (
        id INTEGER PRIMARY KEY,
        {PROFILE_FK},
        instrument TEXT NOT NULL,
        item_id TEXT NOT NULL,
        phrasing TEXT NOT NULL,
        answer_text TEXT NOT NULL,
        score INTEGER,                              -- NULL = asked but not answered
        ts TEXT NOT NULL
    )""",
    "reminders": f"""CREATE TABLE reminders (
        id INTEGER PRIMARY KEY,
        {PROFILE_FK},
        text TEXT NOT NULL,
        due_at TEXT NOT NULL,
        repeat TEXT NOT NULL DEFAULT 'none',        -- none | daily
        active INTEGER NOT NULL DEFAULT 1,
        created_by TEXT NOT NULL,                   -- user | caregiver
        last_fired TEXT,
        ts TEXT NOT NULL
    )""",
    "meals": f"""CREATE TABLE meals (
        id INTEGER PRIMARY KEY,
        {PROFILE_FK},
        description TEXT NOT NULL,
        ts TEXT NOT NULL
    )""",
    "concerns": f"""CREATE TABLE concerns (
        id INTEGER PRIMARY KEY,
        {PROFILE_FK},
        severity TEXT NOT NULL,                     -- low | medium | high
        category TEXT NOT NULL,
        text TEXT NOT NULL,
        acknowledged INTEGER NOT NULL DEFAULT 0,
        ts TEXT NOT NULL
    )""",
    "calendar_events": f"""CREATE TABLE calendar_events (
        {PROFILE_FK},
        id TEXT NOT NULL,                           -- evt-... (added here) or mock-... (a generated event)
        summary TEXT NOT NULL,
        start TEXT NOT NULL,
        end TEXT NOT NULL,
        location TEXT,
        description TEXT,
        created_by TEXT NOT NULL,                   -- caregiver | user
        status TEXT NOT NULL DEFAULT 'confirmed',   -- confirmed | cancelled
        ts TEXT NOT NULL,
        PRIMARY KEY (profile_id, id)
    )""",
    "calendar_notices": f"""CREATE TABLE calendar_notices (  -- events the user was already told about
        {PROFILE_FK},
        event_id TEXT NOT NULL,
        ts TEXT NOT NULL,
        PRIMARY KEY (profile_id, event_id)
    )""",
    "details": f"""CREATE TABLE details (           -- named facts the assistant can use (see agent.DETAILS)
        {PROFILE_FK},
        key TEXT NOT NULL,                          -- e.g. favourite_team
        value TEXT NOT NULL,                        -- e.g. Manchester United
        evidence TEXT,                              -- their words it came from
        ts TEXT NOT NULL,
        PRIMARY KEY (profile_id, key)
    )""",
}

INDEXES = """
CREATE INDEX IF NOT EXISTS idx_messages_profile_ts ON messages(profile_id, ts);
CREATE INDEX IF NOT EXISTS idx_memories_profile ON memories(profile_id);
CREATE INDEX IF NOT EXISTS idx_questionnaire_profile ON questionnaire_responses(profile_id);
CREATE INDEX IF NOT EXISTS idx_reminders_profile ON reminders(profile_id, active);
CREATE INDEX IF NOT EXISTS idx_meals_profile ON meals(profile_id);
CREATE INDEX IF NOT EXISTS idx_concerns_profile ON concerns(profile_id);
"""

TABLES = tuple(TABLE_SQL)
CHILD_TABLES = TABLES[1:]
PROFILE_FIELDS = ("name", "chat_preference", "onboarding_step", "condition", "pending_item", "drip_date",
                  "drip_count", "drip_last", "share_transcripts", "voice_speed", "last_active",
                  "town", "country", "pending_field", "pending_query")

# Columns added after v1: (version, table, column definition).
ADDED_COLUMNS = [
    (2, "profiles", "town TEXT"), (2, "profiles", "country TEXT"),
    (2, "profiles", "pending_field TEXT"), (2, "profiles", "pending_query TEXT"),
    (2, "memories", "embedding BLOB"), (2, "memories", "embedding_model TEXT"),
]


def now_str(dt: datetime | None = None) -> str:
    return (dt or datetime.now()).strftime("%Y-%m-%d %H:%M:%S")


class Database:
    def __init__(self, path: str | Path):
        self.path = str(path)
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self.path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._lock = threading.Lock()
        with self._lock:
            self._setup()
            # SQLite ignores REFERENCES clauses unless this is switched on for each connection.
            self._conn.execute("PRAGMA foreign_keys = ON")

    # ------------------------------------------------------------------ schema / migration
    def _tables(self) -> set[str]:
        return {r[0] for r in self._conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}

    def _setup(self) -> None:
        version = self._conn.execute("PRAGMA user_version").fetchone()[0]
        existing = self._tables()
        if version == 0 and "profile" in existing:
            self._migrate_v0_to_v1(existing)  # backs up, and leaves the database at v1
            self._add_columns(1, backup=False)
        elif 0 < version < SCHEMA_VERSION:
            self._add_columns(version)
        elif version == 0 and "profiles" not in existing:
            with self._conn:
                for sql in TABLE_SQL.values():
                    self._conn.execute(sql)
                self._conn.executescript(INDEXES)
                self._conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
        elif version > SCHEMA_VERSION:
            raise RuntimeError(f"Database {self.path} has schema version {version}; this code knows "
                               f"up to {SCHEMA_VERSION}. Update the app.")

    def _backup(self, suffix: str) -> str | None:
        if self.path == ":memory:":
            return None
        dest = f"{self.path}.bak-{suffix}-{datetime.now():%Y%m%d-%H%M%S}"
        with sqlite3.connect(dest) as out:
            self._conn.backup(out)
        return dest

    def _columns(self, table: str) -> list[str]:
        return [r[1] for r in self._conn.execute(f"PRAGMA table_info({table})")]

    def _add_columns(self, version: int, backup: bool = True) -> None:
        """v1 -> v2 and later: only new tables and new nullable columns, so CREATE TABLE and
        ALTER TABLE ADD COLUMN are enough."""
        backup = self._backup(f"v{version}") if backup else "(made before the v0 migration)"
        log.warning("Upgrading database schema v%d -> v%d. Backup: %s", version, SCHEMA_VERSION, backup)
        with self._conn:
            existing = self._tables()
            for table, sql in TABLE_SQL.items():
                if table not in existing:
                    self._conn.execute(sql)
            for v, table, column in ADDED_COLUMNS:
                if v > version and column.split()[0] not in self._columns(table):
                    self._conn.execute(f"ALTER TABLE {table} ADD COLUMN {column}")
            self._conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")

    def _migrate_v0_to_v1(self, existing: set[str]) -> None:
        """Single-user schema -> profiles. SQLite can't add a NOT NULL foreign key with ALTER TABLE, so each
        table is rebuilt: create the new table, copy the rows (giving them profile_id 1), swap it in."""
        backup = self._backup("v0")
        log.warning("Migrating database to schema v1 (multiple profiles). Backup: %s", backup)
        self._conn.execute("PRAGMA foreign_keys = OFF")  # tables are briefly inconsistent mid-rebuild
        try:
            self._conn.execute("BEGIN")
            self._conn.execute(TABLE_SQL["profiles"])
            old = set(self._columns("profile"))
            cols = [c for c in self._columns("profiles") if c in old]
            self._conn.execute(f"INSERT INTO profiles ({', '.join(cols)}) SELECT {', '.join(cols)} FROM profile")
            self._conn.execute("DROP TABLE profile")
            for table in CHILD_TABLES:
                new_sql = TABLE_SQL[table].replace(f"CREATE TABLE {table}", f"CREATE TABLE {table}__new", 1)
                self._conn.execute(new_sql)
                if table in existing:
                    old = set(self._columns(table))
                    cols = [c for c in self._columns(f"{table}__new") if c in old and c != "profile_id"]
                    self._conn.execute(f"INSERT INTO {table}__new (profile_id, {', '.join(cols)}) "
                                       f"SELECT 1, {', '.join(cols)} FROM {table}")
                    self._conn.execute(f"DROP TABLE {table}")
                self._conn.execute(f"ALTER TABLE {table}__new RENAME TO {table}")
            self._conn.execute("DROP INDEX IF EXISTS idx_messages_ts")
            for stmt in filter(str.strip, INDEXES.split(";")):
                self._conn.execute(stmt)
            problems = self._conn.execute("PRAGMA foreign_key_check").fetchall()
            if problems:
                raise RuntimeError(f"Foreign key check failed after migration: {problems[:5]}")
            self._conn.execute("PRAGMA user_version = 1")
            self._conn.execute("COMMIT")
        except Exception:
            self._conn.execute("ROLLBACK")
            raise
        log.warning("Migration done: %s", {t: self._conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
                                            for t in TABLES})

    # ------------------------------------------------------------------ queries
    def execute(self, sql: str, params: tuple | list = ()) -> int:
        with self._lock:
            cur = self._conn.execute(sql, params)
            self._conn.commit()
            return cur.lastrowid

    def query(self, sql: str, params: tuple | list = ()) -> list[dict[str, Any]]:
        with self._lock:
            return [dict(r) for r in self._conn.execute(sql, params).fetchall()]

    def one(self, sql: str, params: tuple | list = ()) -> dict[str, Any] | None:
        rows = self.query(sql, params)
        return rows[0] if rows else None

    # ------------------------------------------------------------------ profiles
    def create_profile(self, **fields: Any) -> int:
        fields = {k: v for k, v in fields.items() if k in PROFILE_FIELDS}
        cols = ["created_at", *fields]
        return self.execute(f"INSERT INTO profiles ({', '.join(cols)}) VALUES ({', '.join('?' * len(cols))})",
                            [now_str(), *fields.values()])

    def ensure_profile(self, pid: int = 1) -> int:
        """Make sure profile `pid` exists (single-user mode always uses profile 1)."""
        if not self.one("SELECT id FROM profiles WHERE id = ?", (pid,)):
            self.execute("INSERT INTO profiles (id, created_at) VALUES (?, ?)", (pid, now_str()))
        return pid

    def profile(self, pid: int) -> dict[str, Any]:
        row = self.one("SELECT * FROM profiles WHERE id = ?", (pid,))
        if row is None:
            raise KeyError(f"No profile {pid}")
        return row

    def update_profile(self, pid: int, **fields: Any) -> None:
        if not fields:
            return
        unknown = set(fields) - set(PROFILE_FIELDS)
        if unknown:
            raise ValueError(f"Unknown profile fields: {unknown}")
        cols = ", ".join(f"{k} = ?" for k in fields)
        self.execute(f"UPDATE profiles SET {cols} WHERE id = ?", [*fields.values(), pid])

    def list_profiles(self) -> list[dict[str, Any]]:
        """All profiles with a little summary, most recently used first."""
        return self.query(
            "SELECT p.id, p.name, p.onboarding_step, p.condition, p.created_at, "
            "COALESCE(p.last_active, (SELECT MAX(ts) FROM messages m WHERE m.profile_id = p.id)) AS last_active, "
            "(SELECT COUNT(*) FROM messages m WHERE m.profile_id = p.id AND m.role = 'user') AS turns "
            "FROM profiles p ORDER BY COALESCE(last_active, created_at) DESC, p.id DESC")

    def delete_profile(self, pid: int) -> bool:
        """Delete a profile and (through ON DELETE CASCADE) everything that belongs to it."""
        with self._lock:
            cur = self._conn.execute("DELETE FROM profiles WHERE id = ?", (pid,))
            self._conn.commit()
            return cur.rowcount > 0

    def dump(self, pid: int | None = None) -> dict[str, list[dict[str, Any]]]:
        """All rows as JSON-ready dicts (embedding vectors left out: they're binary and can be recomputed)."""
        if pid is None:
            data = {t: self.query(f"SELECT * FROM {t}") for t in TABLES}
        else:
            data = {"profiles": self.query("SELECT * FROM profiles WHERE id = ?", (pid,)),
                    **{t: self.query(f"SELECT * FROM {t} WHERE profile_id = ?", (pid,)) for t in CHILD_TABLES}}
        for rows in data.values():
            for r in rows:
                for k in [k for k, v in r.items() if isinstance(v, bytes)]:
                    del r[k]
        return data


if __name__ == "__main__":
    # Live test from backend/:
    #   python -m app.db profiles
    #   python -m app.db info --profile 2
    #   python -m app.db dump memories --profile 1
    #   python -m app.db set condition=control --profile 1
    #   python -m app.db --db test.db info        (any other database file)
    import argparse
    import json

    from .config import Settings

    ap = argparse.ArgumentParser(prog="python -m app.db", description="Inspect or tweak the companion database.")
    ap.add_argument("--db", default=str(Settings().db_path))
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("profiles", help="List profiles")
    p = sub.add_parser("info", help="One profile and its row counts")
    p.add_argument("--profile", type=int, default=1)
    p = sub.add_parser("dump", help="Print a table (or everything) as JSON")
    p.add_argument("table", nargs="?", choices=TABLES)
    p.add_argument("--profile", type=int, help="Only this profile's rows")
    p = sub.add_parser("set", help="Change profile fields, e.g. condition=control onboarding_step=0")
    p.add_argument("fields", nargs="+")
    p.add_argument("--profile", type=int, default=1)
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO)
    db = Database(args.db)
    print(f"Database: {args.db} (schema v{SCHEMA_VERSION})\n")
    if args.cmd == "profiles":
        for r in db.list_profiles():
            print(f"  #{r['id']:<3} {r['name'] or '(not set up)':20} {r['turns']:4} turns   last active {r['last_active']}")
    elif args.cmd == "info":
        for k, v in db.profile(args.profile).items():
            print(f"  {k:18} {v}")
        print()
        for t in CHILD_TABLES:
            n = db.one(f"SELECT COUNT(*) AS n FROM {t} WHERE profile_id = ?", (args.profile,))["n"]
            print(f"  {t:24} {n} rows")
    elif args.cmd == "dump":
        if args.table:
            where = " WHERE " + ("id" if args.table == "profiles" else "profile_id") + " = ?" if args.profile else ""
            data: Any = db.query(f"SELECT * FROM {args.table}{where}", (args.profile,) if args.profile else ())
        else:
            data = db.dump(args.profile)
        print(json.dumps(data, indent=2))
    else:
        updates = {}
        for f in args.fields:
            k, _, v = f.partition("=")
            if k not in PROFILE_FIELDS:
                raise SystemExit(f"Unknown profile field {k!r}. Fields: {', '.join(PROFILE_FIELDS)}")
            updates[k] = None if v.lower() in ("", "null", "none") else v
        db.update_profile(args.profile, **updates)
        print(f"Updated profile {args.profile}:", updates)
