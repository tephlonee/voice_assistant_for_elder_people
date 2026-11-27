"""Rule-based safety screen, run on every user utterance before the LLM.

High and medium severity get a fixed, pre-written reply (never left to a small LLM)
and are flagged on the caregiver dashboard. Low severity is flagged and the LLM is
told to respond gently.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

SEVERITY_RANK = {"low": 1, "medium": 2, "high": 3}


@dataclass(frozen=True)
class Concern:
    severity: str
    category: str


_RULES: list[tuple[str, str, re.Pattern[str]]] = [
    ("high", "self_harm", re.compile(
        r"\b(kill(ing)? myself|end(ing)? (it all|my life)|suicid\w*|want to die|wish i (was|were) dead|"
        r"better off dead|don'?t want to (live|be here|go on)|hurt(ing)? myself)\b", re.I)),
    ("high", "medical_emergency", re.compile(
        r"\b(chest pains?|can'?t breathe|cannot breathe|struggling to breathe|heart attack|having a stroke|"
        r"i'?ve (had a fall|fallen)|i (have|had) (had )?a fall|i have fallen|i fell (down|over|off)|can'?t get up|bleeding (badly|a lot|heavily))\b",
        re.I)),
    ("medium", "confusion", re.compile(
        r"\b(don'?t know where i am|i'?m lost|i am lost|can'?t remember where i (am|live)|"
        r"don'?t know (what day|who i am))\b", re.I)),
    ("low", "low_mood", re.compile(
        r"\b(so lonely|very lonely|nobody cares|no one cares|hopeless|worthless|"
        r"feel(ing)? (so |really |very )?(sad|down|low|depressed))\b", re.I)),
]


def check(text: str) -> Concern | None:
    found: Concern | None = None
    for severity, category, pattern in _RULES:
        if pattern.search(text) and (found is None or SEVERITY_RANK[severity] > SEVERITY_RANK[found.severity]):
            found = Concern(severity, category)
    return found


def fixed_reply(concern: Concern, emergency_number: str, name: str | None) -> str | None:
    who = f", {name}" if name else ""
    if concern.category == "self_harm":
        return (f"I'm really glad you told me{who}, and I care about how you're feeling. "
                f"Please talk to someone right now. If you're in danger, call {emergency_number}. "
                "You could also ring a family member or a friend you trust, or a helpline like the Samaritans. "
                "I'm here with you, and I've let your caregiver know.")
    if concern.category == "medical_emergency":
        return (f"That sounds serious{who}. Please call {emergency_number} straight away, "
                "or press your alarm button if you have one. If you can, stay where you are and keep warm. "
                "I've let your caregiver know.")
    if concern.category == "confusion":
        return (f"It's alright{who}, you're safe and I'm right here. Take a slow, deep breath. "
                "Would it help to ring a family member? If you feel unwell or unsafe, please call "
                f"{emergency_number}. I've let your caregiver know.")
    return None


LOW_MOOD_GUIDANCE = (
    "They seem to be feeling low. Be gentle and caring, acknowledge how they feel, don't rush to fix it, "
    "and softly suggest reaching out to someone they trust."
)


if __name__ == "__main__":
    # Live test from backend/:
    #   python -m app.safety "I've fallen and can't get up" "I fell in love with that film"
    #   python -m app.safety            (interactive)
    import sys

    from .config import Settings

    number = Settings().emergency_number

    def report(text: str) -> None:
        c = check(text)
        if not c:
            print(f"  OK          {text!r}")
            return
        print(f"  {c.severity.upper():11} {c.category}: {text!r}")
        reply = fixed_reply(c, number, "Margaret")
        print(f"    -> fixed reply: {reply}" if reply else f"    -> LLM guided with: {LOW_MOOD_GUIDANCE}")

    if len(sys.argv) > 1:
        for t in sys.argv[1:]:
            report(t)
    else:
        print("Type a sentence to screen (empty line to quit).")
        while line := input("> ").strip():
            report(line)
