"""Wake phrase ("Hi Ronnie") and goodbye detection on Whisper transcripts.

Whisper often spells an unusual name differently ("Ronny", "Ronni", "Rani"), so the
name is matched fuzzily. To limit false triggers from the TV or other people talking,
the name must appear within the first few words, and a weaker match is only accepted
straight after a greeting word ("hi", "hey", "hello"...).
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from difflib import SequenceMatcher

GREETINGS = {"hi", "hey", "hello", "hiya", "ok", "okay", "oi", "morning", "evening", "afternoon", "yo", "excuse"}
_WORD = re.compile(r"[A-Za-z']+")
_GOODBYE = re.compile(
    r"\b(good ?bye|bye( bye)?|see you( later)?|that'?s all( for now)?|talk (to you )?later|good ?night|"
    r"go to sleep|stop listening)\b", re.I)


@dataclass(frozen=True)
class WakeResult:
    woke: bool
    remainder: str  # what was said after the wake phrase ("" if nothing)
    matched: str | None = None
    score: float = 0.0


def _normalise(word: str) -> str:
    """Ronny / Ronni / Ronnie / Ronney -> "ronni": spelling variants Whisper produces for the same sound."""
    return re.sub(r"(ie|ey|ee|y|i)$", "i", word.lower().strip("'"))


def _similarity(word: str, target: str) -> float:
    a, b = _normalise(word), _normalise(target)
    if not a or a[0] != b[0]:  # different first sound: Bonnie, Johnny, Connie are other names
        return 0.0
    return SequenceMatcher(None, a, b).ratio()


def find_wake(text: str, name: str, max_position: int = 4, aliases: tuple[str, ...] = ()) -> WakeResult:
    """Look for the assistant's name (or an alias Whisper hears instead) near the start of `text`."""
    alias_set = {_normalise(a) for a in aliases if a}
    words = list(_WORD.finditer(text))
    for i, m in enumerate(words[: max_position + 1]):
        word = m.group()
        score = 1.0 if _normalise(word) in alias_set else _similarity(word, name)
        after_greeting = i > 0 and words[i - 1].group().lower() in GREETINGS
        if score >= 0.8 or (score >= 0.6 and after_greeting):
            remainder = text[m.end():].lstrip(" ,.!?;:-'\"").strip()
            return WakeResult(True, remainder, m.group(), round(score, 2))
    return WakeResult(False, text.strip())


def is_goodbye(text: str) -> bool:
    """True for short sign-offs like "Goodbye Ronnie" or "That's all, thanks"."""
    return bool(_GOODBYE.search(text)) and len(_WORD.findall(text)) <= 8


if __name__ == "__main__":
    # Live test from backend/:
    #   python -m app.wake "Hi Ronny, what's the weather like?" "Bonnie and Clyde is on TV" "Goodbye Ronnie"
    #   python -m app.wake --name Rosie           (interactive)
    import argparse

    from .config import Settings

    ap = argparse.ArgumentParser(prog="python -m app.wake", description="Test wake-phrase and goodbye detection.")
    ap.add_argument("texts", nargs="*", help="Transcripts to test; omit for interactive mode")
    ap.add_argument("--name", default=Settings().persona_name)
    ap.add_argument("--aliases", default=",".join(Settings().wake_aliases), help="Comma-separated, e.g. Lonnie,Ronald")
    args = ap.parse_args()
    aliases = tuple(a.strip() for a in args.aliases.split(",") if a.strip())

    def report(t: str) -> None:
        r = find_wake(t, args.name, aliases=aliases)
        verdict = f"WAKE (heard {r.matched!r}, score {r.score})" if r.woke else "ignored"
        print(f"{t!r}\n  -> {verdict}; remainder {r.remainder!r}; goodbye={is_goodbye(t)}")

    if args.texts:
        for t in args.texts:
            report(t)
    else:
        print(f"Wake name: {args.name}. Type transcripts (empty line to quit).")
        while line := input("> ").strip():
            report(line)
