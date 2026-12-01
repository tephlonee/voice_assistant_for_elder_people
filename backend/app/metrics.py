"""Observability: one row per LLM call, transcription, spoken sentence, lookup and turn.

Rows go into a small SQLite file of their own (METRICS_DB, default next to the main database), so the
companion database is never touched. Grafana can read it directly (see README "Monitoring"), and
`python -m app.metrics` prints the same numbers in the terminal.

Only numbers and labels are stored, never what anyone said: the file is safe to look at and share.

Which LLM call was for what ("planner", "reply", "extraction"...) is set where the call is made:

    with metrics.purpose("planner"):
        data = await llm.json_chat(...)

and the provider reads it when it records the call. `metrics.profile(pid)` labels a whole turn.
"""
from __future__ import annotations

import contextlib
import contextvars
import json
import logging
import queue
import sqlite3
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

log = logging.getLogger(__name__)

SCHEMA = """
CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY,
    ts REAL NOT NULL,              -- unix seconds (UTC)
    kind TEXT NOT NULL,            -- llm | stt | tts | lookup | turn
    purpose TEXT,                  -- llm: reply, speculative, planner, review, extraction, name, prime, warmup
                                   -- stt: wake | conversation; lookup: weather | search
    profile_id INTEGER,
    model TEXT,
    ms REAL,                       -- how long it took
    first_ms REAL,                 -- time to the first token (streamed LLM replies)
    input_tokens INTEGER,
    cached_tokens INTEGER,
    output_tokens INTEGER,
    reasoning_tokens INTEGER,
    cost_usd REAL,
    ok INTEGER DEFAULT 1,
    cancelled INTEGER DEFAULT 0,   -- stopped part-way (e.g. a reply written while planning, then not needed)
    extra TEXT                     -- JSON with kind-specific numbers (never conversation text)
);
CREATE INDEX IF NOT EXISTS events_ts ON events (ts);
CREATE INDEX IF NOT EXISTS events_kind ON events (kind, ts);
"""

_COLUMNS = ("kind", "purpose", "profile_id", "model", "ms", "first_ms", "input_tokens", "cached_tokens",
            "output_tokens", "reasoning_tokens", "cost_usd", "ok", "cancelled", "extra")

_purpose: contextvars.ContextVar[str | None] = contextvars.ContextVar("metrics_purpose", default=None)
_profile: contextvars.ContextVar[int | None] = contextvars.ContextVar("metrics_profile", default=None)


@dataclass(frozen=True)
class Prices:
    """USD per million tokens. All zero = cost not tracked (e.g. a local model)."""
    input: float = 0.0
    cached: float = 0.0
    output: float = 0.0

    def cost(self, input_tokens: int, cached_tokens: int, output_tokens: int) -> float:
        fresh = max(input_tokens - cached_tokens, 0)
        return (fresh * self.input + cached_tokens * self.cached + output_tokens * self.output) / 1e6


class Recorder:
    """Writes events on a background thread, so a busy file (Grafana reading, another process writing)
    never holds up a conversation. `flush()` waits until everything queued is written."""

    def __init__(self, path: Path | str, prices: Prices = Prices(), keep_days: float = 90):
        self.path = Path(path)
        self.prices = prices
        self._lock = threading.Lock()
        self._errors = 0
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self.path, check_same_thread=False, timeout=15)
        self._conn.executescript(SCHEMA)
        if keep_days > 0:
            self._conn.execute("DELETE FROM events WHERE ts < ?", (time.time() - keep_days * 86400,))
        self._conn.commit()
        self._queue: queue.Queue = queue.Queue()
        self._thread = threading.Thread(target=self._writer, name="metrics-writer", daemon=True)
        self._thread.start()

    def record(self, kind: str, *, ts: float | None = None, **fields: Any) -> None:
        """Queue one event. Never raises and never waits: metrics must not slow or break a conversation."""
        try:
            fields.setdefault("purpose", _purpose.get())
            fields.setdefault("profile_id", _profile.get())
            if kind == "llm" and "cost_usd" not in fields:
                fields["cost_usd"] = round(self.prices.cost(fields.get("input_tokens") or 0,
                                                            fields.get("cached_tokens") or 0,
                                                            fields.get("output_tokens") or 0), 8)
            extra = fields.pop("extra", None)
            row = {k: fields.get(k) for k in _COLUMNS if k not in ("kind", "extra")}
            for k in ("ok", "cancelled"):
                row[k] = int(bool(row[k])) if row[k] is not None else (1 if k == "ok" else 0)
            self._queue.put((ts or time.time(), kind, row, json.dumps(extra) if extra else None))
        except Exception:
            log.exception("Could not record a metric")

    def _writer(self) -> None:
        while True:
            items = [self._queue.get()]  # None = close
            while len(items) < 200:
                try:
                    items.append(self._queue.get_nowait())
                except queue.Empty:
                    break
            try:
                self._insert([i for i in items if i is not None])
            finally:
                for _ in items:
                    self._queue.task_done()
            if None in items:
                return

    def _insert(self, batch: list) -> None:
        for attempt in range(3):  # the file can be busy for a moment (another process writing)
            try:
                with self._lock:
                    for ts, kind, row, extra in batch:
                        self._conn.execute(
                            f"INSERT INTO events (ts, kind, {', '.join(row)}, extra) "
                            f"VALUES (?, ?, {', '.join('?' * len(row))}, ?)", (ts, kind, *row.values(), extra))
                    self._conn.commit()
                return
            except sqlite3.OperationalError as e:
                with contextlib.suppress(Exception):
                    self._conn.rollback()
                if attempt == 2:
                    self._errors += 1
                    log.warning("Metrics: %d events lost (%s); %d write failures so far", len(batch), e, self._errors)
                else:
                    time.sleep(1 + attempt)
            except Exception:
                self._errors += 1
                log.exception("Metrics: %d events lost", len(batch))
                return

    def flush(self) -> None:
        self._queue.join()

    def rows(self, since: float) -> list[sqlite3.Row]:
        self.flush()
        with self._lock:
            self._conn.row_factory = sqlite3.Row
            try:
                return self._conn.execute("SELECT * FROM events WHERE ts >= ? ORDER BY ts", (since,)).fetchall()
            finally:
                self._conn.row_factory = None

    def close(self) -> None:
        self._queue.put(None)
        self._thread.join(timeout=5)
        self._conn.close()


_recorder: Recorder | None = None


def configure(path: Path | str, prices: Prices = Prices(), keep_days: float = 90) -> Recorder | None:
    """Start recording into `path` (called once at startup). Without it, record() does nothing."""
    global _recorder
    try:
        _recorder = Recorder(path, prices, keep_days)
    except Exception:
        log.exception("Metrics disabled: could not open %s", path)
        _recorder = None
    return _recorder


def disable() -> None:
    global _recorder
    if _recorder:
        _recorder.close()
    _recorder = None


def record(kind: str, **fields: Any) -> None:
    if _recorder is not None:
        _recorder.record(kind, **fields)


def current_purpose() -> str | None:
    return _purpose.get()


@contextlib.contextmanager
def purpose(name: str) -> Iterator[None]:
    """Label the LLM calls made inside this block ("planner", "reply"...)."""
    token = _purpose.set(name)
    try:
        yield
    finally:
        _purpose.reset(token)


def profile(pid: int | None) -> None:
    """Label everything recorded from here on in this task (and tasks it starts) with this profile."""
    _profile.set(pid)


class Stopwatch:
    """`sw = Stopwatch()` ... `sw.ms` = milliseconds since it was made."""

    def __init__(self) -> None:
        self.t0 = time.perf_counter()

    @property
    def ms(self) -> float:
        return round((time.perf_counter() - self.t0) * 1000, 1)


def openai_usage(usage: Any) -> dict[str, int]:
    """Token counts from an OpenAI `usage` object (missing parts count as 0)."""
    if usage is None:
        return {}
    pt = getattr(usage, "prompt_tokens_details", None)
    ct = getattr(usage, "completion_tokens_details", None)
    return {"input_tokens": getattr(usage, "prompt_tokens", 0) or 0,
            "cached_tokens": (getattr(pt, "cached_tokens", 0) or 0) if pt else 0,
            "output_tokens": getattr(usage, "completion_tokens", 0) or 0,
            "reasoning_tokens": (getattr(ct, "reasoning_tokens", 0) or 0) if ct else 0}


# ---------------------------------------------------------------- report
def _pct(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    return s[min(len(s) - 1, int(round(p * (len(s) - 1))))]


def report(rows: list[sqlite3.Row] | list[dict], hours: float) -> str:
    """A plain-text summary of events (what `python -m app.metrics` prints)."""
    rows = [dict(r) for r in rows]
    out: list[str] = [f"Last {hours:g} hours: {len(rows)} events"]
    if not rows:
        out.append("  (nothing recorded yet: talk to Ronnie, or try --demo)")
        return "\n".join(out)

    llm = [r for r in rows if r["kind"] == "llm"]
    turns = [r for r in rows if r["kind"] == "turn"]
    if llm:
        out += ["", "LLM calls by purpose",
                f"  {'purpose':<12} {'calls':>5} {'cancel':>6} {'fail':>4} {'in tok':>8} {'cached':>8} "
                f"{'out tok':>8} {'reason':>7} {'cost $':>9} {'avg s':>6} {'p95 s':>6}"]
        by: dict[str, list[dict]] = {}
        for r in llm:
            by.setdefault(r["purpose"] or "?", []).append(r)
        tot = {"calls": 0, "cost": 0.0, "in": 0, "out": 0}
        for name, rs in sorted(by.items(), key=lambda kv: -len(kv[1])):
            ms = [r["ms"] or 0 for r in rs]
            cost = sum(r["cost_usd"] or 0 for r in rs)
            tin, tout = sum(r["input_tokens"] or 0 for r in rs), sum(r["output_tokens"] or 0 for r in rs)
            tot["calls"] += len(rs); tot["cost"] += cost; tot["in"] += tin; tot["out"] += tout
            out.append(f"  {name:<12} {len(rs):>5} {sum(r['cancelled'] or 0 for r in rs):>6} "
                       f"{sum(1 for r in rs if not r['ok']):>4} {tin:>8} {sum(r['cached_tokens'] or 0 for r in rs):>8} "
                       f"{tout:>8} {sum(r['reasoning_tokens'] or 0 for r in rs):>7} {cost:>9.4f} "
                       f"{sum(ms) / len(ms) / 1000:>6.2f} {_pct(ms, .95) / 1000:>6.2f}")
        out.append(f"  {'total':<12} {tot['calls']:>5} {'':>6} {'':>4} {tot['in']:>8} {'':>8} {tot['out']:>8} "
                   f"{'':>7} {tot['cost']:>9.4f}")
        if turns:
            out.append(f"  {tot['calls'] / len(turns):.1f} LLM calls and ${tot['cost'] / len(turns):.4f} per turn "
                       f"({len(turns)} turns)")
        spec = [json.loads(r["extra"] or "{}") for r in rows if r["kind"] == "speculative"]
        if spec:
            used = sum(1 for e in spec if e.get("used"))
            out.append(f"  Replies written while planning: {used} used, {len(spec) - used} dropped "
                       "(dropped = the planner chose a lookup or a question)")
        if not any(r["cost_usd"] for r in llm):
            out.append("  (cost is 0: set LLM_PRICE_INPUT / LLM_PRICE_CACHED / LLM_PRICE_OUTPUT to track it)")

    out += ["", "Latency (seconds)", f"  {'stage':<24} {'count':>5} {'avg':>6} {'p50':>6} {'p95':>6} {'max':>6}"]

    def line(label: str, values: list[float]) -> None:
        if values:
            v = [x / 1000 for x in values]
            out.append(f"  {label:<24} {len(v):>5} {sum(v) / len(v):>6.2f} {_pct(v, .5):>6.2f} "
                       f"{_pct(v, .95):>6.2f} {max(v):>6.2f}")

    line("speech-to-text", [r["ms"] for r in rows if r["kind"] == "stt" and r["ms"] is not None])
    line("planner", [r["ms"] for r in llm if r["purpose"] == "planner" and r["ms"] is not None])
    line("reply: first token", [r["first_ms"] for r in llm if r["purpose"] in ("reply", "speculative")
                                and r["first_ms"] is not None and not r["cancelled"]])
    line("text-to-speech/sentence", [r["ms"] for r in rows if r["kind"] == "tts" and r["ms"] is not None])
    line("lookup", [r["ms"] for r in rows if r["kind"] == "lookup" and r["ms"] is not None])
    line("first audio (turn)", [json.loads(r["extra"] or "{}").get("first_audio_sent", 0) * 1000 for r in turns
                                if json.loads(r["extra"] or "{}").get("first_audio_sent") is not None])
    line("whole turn", [r["ms"] for r in turns if r["ms"] is not None])

    stt = [r for r in rows if r["kind"] == "stt"]
    if stt:
        out += ["", "Speech-to-text outcomes"]
        decisions: dict[str, int] = {}
        conf: dict[str, list[float]] = {}
        for r in stt:
            e = json.loads(r["extra"] or "{}")
            d = e.get("decision", "?")
            decisions[d] = decisions.get(d, 0) + 1
            if e.get("confidence") is not None:
                conf.setdefault(d, []).append(e["confidence"])
        for d, n in sorted(decisions.items(), key=lambda kv: -kv[1]):
            c = conf.get(d)
            out.append(f"  {d:<12} {n:>4} ({n / len(stt):.0%})" + (f"  avg confidence {sum(c) / len(c):.2f}" if c else ""))

    lk = [r for r in rows if r["kind"] == "lookup"]
    if lk:
        out += ["", "Lookups"]
        for tool in sorted({r["purpose"] or "?" for r in lk}):
            rs = [r for r in lk if (r["purpose"] or "?") == tool]
            out.append(f"  {tool:<10} {len(rs):>4} calls, {sum(1 for r in rs if not r['ok'])} failed")

    if turns:
        out += ["", "Slowest turns"]
        for r in sorted(turns, key=lambda r: -(r["ms"] or 0))[:5]:
            e = json.loads(r["extra"] or "{}")
            stages = " ".join(f"{k}={v}" for k, v in e.items() if isinstance(v, (int, float)))
            out.append(f"  {time.strftime('%d %b %H:%M:%S', time.localtime(r['ts']))}  {(r['ms'] or 0) / 1000:5.1f}s  "
                       f"profile {r['profile_id']}  {stages}")
    return "\n".join(out)


def demo(rec: Recorder) -> None:
    """Fill a recorder with a few realistic sample turns."""
    now = time.time() - 600
    for i in range(4):
        t = now + i * 60
        profile(1)
        rec.record("stt", ts=t, purpose="conversation", model="small.en", ms=6200 + i * 300,
                   extra={"audio_s": 2.4, "confidence": 0.71, "no_speech": 0.02, "decision": "reply"})
        rec.record("llm", ts=t + 6.3, purpose="planner", model="demo-model", ms=2800, input_tokens=1900,
                   cached_tokens=1200, output_tokens=140, reasoning_tokens=60)
        rec.record("llm", ts=t + 6.3, purpose="speculative", model="demo-model", ms=1500, first_ms=900,
                   input_tokens=2400, cached_tokens=2000, output_tokens=40 if i % 2 else 12, cancelled=bool(i % 2))
        rec.record("speculative", ts=t + 9, extra={"used": not i % 2})
        if i % 2:
            rec.record("lookup", ts=t + 9, purpose="search", ms=1800, extra={"results": 4})
            rec.record("llm", ts=t + 11, purpose="reply", model="demo-model", ms=3100, first_ms=1200,
                       input_tokens=3100, cached_tokens=1800, output_tokens=70)
        for s in range(2):
            rec.record("tts", ts=t + 10 + s, ms=420 + s * 80, extra={"chars": 60})
        rec.record("turn", ts=t + 13, purpose="conversation", ms=(11 + i) * 1000,
                   extra={"stt": 6.2, "llm_first_sentence": 9.1, "first_audio_sent": 9.6, "total": 11.0 + i})
    rec.record("stt", ts=now + 300, purpose="wake", model="small.en", ms=5100,
               extra={"audio_s": 1.8, "confidence": 0.42, "no_speech": 0.3, "decision": "ignored"})
    rec.record("llm", ts=now + 320, purpose="extraction", model="demo-model", ms=4200, input_tokens=2600,
               output_tokens=220)


if __name__ == "__main__":
    # From backend/ (or: docker compose exec backend python -m app.metrics ...):
    #   python -m app.metrics                 last 24 hours from the app's metrics file
    #   python -m app.metrics --hours 1
    #   python -m app.metrics --demo          sample data in a temporary file (shows what the report looks like)
    import argparse
    import tempfile

    from .config import Settings

    s = Settings()
    ap = argparse.ArgumentParser(prog="python -m app.metrics", description="Summarise recorded metrics.")
    ap.add_argument("--hours", type=float, default=24)
    ap.add_argument("--db", help=f"Metrics file (default {s.metrics_db})")
    ap.add_argument("--demo", action="store_true", help="Use sample data in a temporary file")
    args = ap.parse_args()

    if args.demo:
        tmp = Path(tempfile.mkdtemp()) / "metrics-demo.db"
        rec = Recorder(tmp, Prices(input=1.0, cached=0.1, output=4.0))  # made-up demo prices
        demo(rec)
        print(f"(demo data in {tmp}, demo prices $1 / $0.10 / $4 per million tokens)\n")
    else:
        path = Path(args.db) if args.db else s.metrics_db
        if not path.exists():
            raise SystemExit(f"No metrics file at {path} yet. Talk to Ronnie first, or run with --demo.")
        rec = Recorder(path, keep_days=0)
    print(report(rec.rows(time.time() - args.hours * 3600), args.hours))
