"""Long-term memory: short facts about one profile's user.

Core memories from onboarding (people, routine, interests) are always included in the prompt.
Other facts are only included when they relate to what the user just said: an unrelated memory pushed
into the prompt invites the model to bring it up out of the blue (that is how "Tom" kept coming back).
Relatedness is judged by meaning, using embeddings from a small Ollama model (see embeddings.py), with
keyword overlap as the fallback when no embedder is available.

`grounded()` is the safety net for note-taking: a fact is only saved if the user's own words
support it, so a model that copies an example or invents a detail can't write it to memory.
"""
from __future__ import annotations

import re
from difflib import SequenceMatcher
import logging
from typing import Any

import numpy as np

from .db import Database, now_str
from .embeddings import from_blob, to_blob

log = logging.getLogger(__name__)

CORE_KINDS = ("people", "routine", "interests")

STOPWORDS = {
    "the", "and", "for", "are", "but", "not", "you", "all", "any", "can", "had", "her", "was", "one", "our",
    "out", "has", "him", "his", "how", "its", "may", "new", "now", "old", "see", "two", "way", "who", "did",
    "get", "let", "say", "she", "too", "use", "that", "this", "with", "have", "from", "they", "will", "would",
    "there", "their", "what", "about", "which", "when", "make", "like", "just", "know", "take", "into",
    "your", "some", "could", "them", "than", "then", "very", "been", "were", "said", "each", "much", "well",
    "also", "really", "today", "yes", "yeah", "okay", "think", "going", "it's", "i'm", "don't", "user",
    "want", "let's", "right", "talk", "chat", "mentioned", "mentions", "says", "said", "told", "likes",
    # Time words: too common to make two sentences "about the same thing" (Sunday matched Tom's visit).
    "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday", "tomorrow", "yesterday",
    "tonight", "morning", "afternoon", "evening", "week", "weekend", "next", "last", "later", "soon",
}

# Capitalised words that are not names, so they may appear in a fact without the user saying them
# (the model writes "Tuesday, December 1" when the user said "on Tuesday").
NOT_NAMES = {
    "january", "february", "march", "april", "may", "june", "july", "august", "september", "october",
    "november", "december", "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday",
    "dr", "doctor", "mr", "mrs", "ms", "miss", "gp", "am", "pm", "i", "i'm", "i've", "i'll",
}


def tokens(text: str) -> set[str]:
    words = (w.removesuffix("'s") for w in re.findall(r"[a-z0-9']+", text.lower()))
    return {w for w in words if len(w) > 2 and w not in STOPWORDS}


def _norm(text: str) -> str:
    return " ".join(re.findall(r"[a-z0-9']+", text.lower()))


def grounded(content: str, evidence: str | None, user_text: str, known_names: tuple[str, ...] = ()) -> bool:
    """True if `content` is supported by what the user actually said.

    - `evidence` (the user's words the model quotes) must really appear in `user_text`
      (word for word, or at least 80% of its meaningful words).
    - Every name in `content` (a capitalised word that doesn't start the sentence) must appear in
      `user_text`, apart from `known_names` (the user's and the assistant's names) and words that are
      never names (months, weekdays, titles: see NOT_NAMES).
    - `content` must share at least one meaningful word with `user_text`.
    """
    said, said_tokens = _norm(user_text), tokens(user_text)
    ev = _norm(evidence or "")
    if not ev:
        return False
    if ev not in said:
        ev_tokens = tokens(ev)
        if not ev_tokens or len(ev_tokens & said_tokens) / len(ev_tokens) < 0.8:
            return False
    ignore = {n.lower() for name in known_names if name for n in name.split()}
    said_words = {w.removesuffix("'s") for w in said.split()}
    for sentence in re.split(r"[.!?]\s+", content):
        for word in re.findall(r"[A-Za-z']+", sentence)[1:]:
            w = word.removesuffix("'s")
            if (w[:1].isupper() and w.lower() not in ignore and w.lower() not in NOT_NAMES
                    and w.lower() not in said_words):
                return False
    return bool((tokens(content) - ignore) & said_tokens)


def add_memory(db: Database, pid: int, content: str, kind: str = "fact", evidence: str | None = None) -> int | None:
    content = " ".join(content.split())
    if not content:
        return None
    # Skip near-duplicates: the extractor often restates a fact it already saved in other words.
    new = " ".join(sorted(tokens(content)))
    for row in db.query("SELECT id, content FROM memories WHERE profile_id = ? ORDER BY id DESC LIMIT 300", (pid,)):
        old = " ".join(sorted(tokens(row["content"])))
        if content.lower() == row["content"].lower() or (new and SequenceMatcher(None, new, old).ratio() >= 0.75):
            return row["id"]
    return db.execute("INSERT INTO memories (profile_id, kind, content, evidence, ts) VALUES (?, ?, ?, ?, ?)",
                      (pid, kind, content, evidence, now_str()))


def core_memories(db: Database, pid: int) -> list[str]:
    """Onboarding facts (people, routine, interests): always relevant, rarely change."""
    return [r["content"] for r in db.query(
        f"SELECT content FROM memories WHERE profile_id = ? AND kind IN ({','.join('?' * len(CORE_KINDS))}) "
        "ORDER BY id", (pid, *CORE_KINDS),
    )]


async def backfill_embeddings(db: Database, pid: int, embedder) -> int:
    """Embed this profile's memories that have no vector yet (new ones, or made by another model)."""
    if embedder is None:
        return 0
    rows = db.query("SELECT id, content FROM memories WHERE profile_id = ? AND "
                    "(embedding IS NULL OR embedding_model IS NOT ?)", (pid, embedder.model))
    for i in range(0, len(rows), 32):
        batch = rows[i:i + 32]
        vecs = await embedder.embed_documents([r["content"] for r in batch])
        for r, v in zip(batch, vecs):
            db.execute("UPDATE memories SET embedding = ?, embedding_model = ? WHERE id = ?",
                       (to_blob(v), embedder.model, r["id"]))
    return len(rows)


def relevant_memories(db: Database, pid: int, text: str, k: int = 6, include_core: bool = True,
                      query_vec: np.ndarray | None = None, embed_model: str | None = None,
                      min_similarity: float = 0.55, min_margin: float = 0.08) -> list[dict[str, Any]]:
    """Facts related to `text`, best match first. Nothing if nothing is related.
    Returns dicts with content, kind, ts (when it was learned) and score.

    With `query_vec` (the embedded message), a memory counts as related when its cosine similarity is at
    least `min_similarity` AND at least `min_margin` above the median similarity of this person's memories.
    The margin matters: small embedding models give every pair of sentences some similarity (0.45-0.6), so
    "We're playing on Sunday" scores 0.60 against "Tom is visiting on Sunday" but that is barely above the
    rest, while a real match ("my grandson" -> Tom) stands well clear. Memories not yet embedded, or no
    query vector, fall back to keyword overlap.
    """
    core = [{"content": c, "kind": "core", "ts": None, "score": None}
            for c in core_memories(db, pid)] if include_core else []
    rows = db.query(
        f"SELECT id, kind, content, ts, embedding, embedding_model FROM memories WHERE profile_id = ? "
        f"AND kind NOT IN ({','.join('?' * len(CORE_KINDS))}) ORDER BY id DESC LIMIT 1000",
        (pid, *CORE_KINDS),
    )
    picked: list[tuple[float, int, dict[str, Any]]] = []
    use_vectors = query_vec is not None
    embedded = [r for r in rows if use_vectors and r["embedding"] and r["embedding_model"] == embed_model]
    embedded_ids = {r["id"] for r in embedded}
    if embedded:
        sims = np.stack([from_blob(r["embedding"]) for r in embedded]) @ query_vec
        median = float(np.median(sims))
        for r, sim in zip(embedded, sims):
            if sim >= min_similarity and (len(embedded) < 5 or sim - median >= min_margin):
                picked.append((float(sim), r["id"], r))
    q = tokens(text)
    for r in rows:
        if r["id"] in embedded_ids:
            continue
        score = len(q & tokens(r["content"]))
        if score:
            picked.append((0.5 + score / 10, r["id"], r))  # keyword fallback
    picked.sort(key=lambda x: x[:2], reverse=True)
    out = [{"content": r["content"], "kind": r["kind"], "ts": r["ts"], "score": round(sc, 3)}
           for sc, _, r in picked[:k]]
    if out:
        log.info("Memories for %r: %s", text[:60], [(m["content"][:40], m["score"]) for m in out])
    return core + out


def forget_last(db: Database, pid: int) -> str | None:
    row = db.one(f"SELECT id, content FROM memories WHERE profile_id = ? AND kind NOT IN "
                 f"({','.join('?' * len(CORE_KINDS))}) ORDER BY id DESC LIMIT 1", (pid, *CORE_KINDS))
    if not row:
        return None
    db.execute("DELETE FROM memories WHERE id = ?", (row["id"],))
    return row["content"]


if __name__ == "__main__":
    # Live test from backend/ (uses a throwaway in-memory DB unless --db is given):
    #   python -m app.memory --seed search "Tom has a football match"
    #   python -m app.memory --db data/companion.db --profile 1 list
    #   python -m app.memory check "Margaret's grandson Tom visits on Sunday" "Tom" "I'm going to the shops"
    import argparse

    ap = argparse.ArgumentParser(prog="python -m app.memory", description="Test memory storage and retrieval.")
    ap.add_argument("--db", default=":memory:", help="Database file (default: throwaway in-memory)")
    ap.add_argument("--profile", type=int, default=1)
    ap.add_argument("--seed", action="store_true", help="Add sample memories first")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("add", help="Store a memory")
    p.add_argument("text")
    p.add_argument("--kind", default="fact", choices=["fact", *CORE_KINDS])
    p = sub.add_parser("search", help="Show what would be put in the prompt for this user message")
    p.add_argument("text")
    p.add_argument("-k", type=int, default=6)
    sub.add_parser("list", help="List all memories")
    sub.add_parser("forget", help="Delete the most recent non-core memory")
    p = sub.add_parser("check", help="Would note-taking be allowed to save this memory?")
    p.add_argument("memory")
    p.add_argument("evidence")
    p.add_argument("user_text")
    p.add_argument("--names", default="", help="Comma-separated names to ignore, e.g. Margaret,Ronnie")
    args = ap.parse_args()

    if args.cmd == "check":
        ok = grounded(args.memory, args.evidence, args.user_text, tuple(args.names.split(",")))
        print("SAVE" if ok else "REJECT (not supported by what the user said)")
        raise SystemExit
    db = Database(args.db)
    pid = db.ensure_profile(args.profile)
    if args.seed:
        for kind, text in [("people", "Important people: daughter Sue, grandson Tom, cat Whiskers"),
                           ("routine", "Usual day: tea at 7, walk to the park, crossword after lunch"),
                           ("fact", "Their grandson Tom plays football on Saturdays"),
                           ("fact", "They have a hospital appointment on Friday"),
                           ("fact", "They grow tomatoes and roses"),
                           ("fact", "Their late husband was called Arthur")]:
            add_memory(db, pid, text, kind)
    if args.cmd == "add":
        print("Stored with id", add_memory(db, pid, args.text, args.kind))
    elif args.cmd == "search":
        print(f"Query tokens: {sorted(tokens(args.text))}\n")
        for m in relevant_memories(db, pid, args.text, args.k):
            print(f" - [{m['kind']}] {m['content']}")
    elif args.cmd == "list":
        for r in db.query("SELECT id, kind, content, ts FROM memories WHERE profile_id = ? ORDER BY id", (pid,)):
            print(f"{r['id']:4} {r['kind']:10} {r['ts']}  {r['content']}")
    else:
        print("Forgot:", forget_last(db, pid))
