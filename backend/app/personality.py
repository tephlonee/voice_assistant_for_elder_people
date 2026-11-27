"""Personality index: questionnaire items, scoring and tone policy.

Instruments
- TIPI (Gosling, Rentfrow & Swann, 2003): 10 items, 1-7 agreement, Big Five.
- UCLA-3 (Hughes et al., 2004): 3 items, 1-3 frequency, loneliness (sum 3-9).

Items are drip-fed one at a time, reworded conversationally. Every phrasing is
worded so that agreeing with it means agreeing with the original statement.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any

TRAITS = ("extraversion", "agreeableness", "conscientiousness", "neuroticism", "openness")
UCLA_REPEAT_DAYS = 21
MAX_ATTEMPTS = 2


@dataclass(frozen=True)
class Item:
    id: str
    instrument: str  # TIPI | UCLA3
    construct: str  # Big Five trait or "loneliness"
    statement: str  # original wording, used for scoring
    phrasing: str  # how the companion asks it
    reverse: bool = False
    scale_min: int = 1
    scale_max: int = 7

    def scoring_instructions(self) -> str:
        if self.instrument == "TIPI":
            return (
                f'Rate how strongly the answer agrees with the statement "I see myself as {self.statement}" '
                "on a 1-7 scale: 1 = disagree strongly, 2 = disagree moderately, 3 = disagree a little, "
                "4 = neither, 5 = agree a little, 6 = agree moderately, 7 = agree strongly."
            )
        return (
            f'The question was: "{self.statement}" Rate the answer on a 1-3 scale: '
            "1 = hardly ever, 2 = some of the time, 3 = often."
        )


def _tipi(n: int, trait: str, statement: str, phrasing: str, reverse: bool = False) -> Item:
    return Item(f"tipi{n}", "TIPI", trait, statement, phrasing, reverse)


def _ucla(n: int, statement: str, phrasing: str) -> Item:
    return Item(f"ucla{n}", "UCLA3", "loneliness", statement, phrasing, False, 1, 3)


TIPI = [
    _tipi(1, "extraversion", "extraverted, enthusiastic",
          "Would you say you're a sociable, lively sort of person who enjoys company?"),
    _tipi(2, "agreeableness", "critical, quarrelsome",
          "Do you find you're quite quick to disagree with people, or to tell them when they're wrong?", True),
    _tipi(3, "conscientiousness", "dependable, self-disciplined",
          "Are you someone who likes to stick to a routine and get things done properly?"),
    _tipi(4, "neuroticism", "anxious, easily upset",
          "Do you tend to worry about things, or get upset fairly easily?"),
    _tipi(5, "openness", "open to new experiences, complex",
          "Do you enjoy trying new things and hearing about new ideas?"),
    _tipi(6, "extraversion", "reserved, quiet",
          "Would you describe yourself as more of a quiet, reserved person?", True),
    _tipi(7, "agreeableness", "sympathetic, warm",
          "Would people say you're a warm, caring sort of person?"),
    _tipi(8, "conscientiousness", "disorganized, careless",
          "Would you say things tend to get a bit disorganised around you?", True),
    _tipi(9, "neuroticism", "calm, emotionally stable",
          "Would you say you're generally a calm, steady sort of person?", True),
    _tipi(10, "openness", "conventional, uncreative",
          "Do you prefer things done the familiar, traditional way rather than trying something different?", True),
]

UCLA3 = [
    _ucla(1, "How often do you feel that you lack companionship?",
          "How often do you feel you don't have enough company?"),
    _ucla(2, "How often do you feel left out?",
          "Do you ever feel a bit left out of things? How often would you say?"),
    _ucla(3, "How often do you feel isolated from others?",
          "How often do you feel cut off from other people?"),
]

ITEMS: dict[str, Item] = {i.id: i for i in TIPI + UCLA3}

# Interleaved so every trait and loneliness get a first estimate early.
DRIP_ORDER = ["tipi1", "ucla1", "tipi6", "tipi3", "tipi4", "ucla2", "tipi8",
              "tipi9", "tipi7", "ucla3", "tipi2", "tipi5", "tipi10"]


def _latest_scored(responses: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Most recent scored response per item. `responses` must be in chronological order."""
    return {r["item_id"]: r for r in responses if r.get("score") is not None}


def item_value(item: Item, score: int) -> float:
    """Normalise a raw score to 0-1, reversing reverse-keyed items."""
    x = (score - item.scale_min) / (item.scale_max - item.scale_min)
    return 1 - x if item.reverse else x


def compute_traits(responses: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    latest = _latest_scored(responses)
    out: dict[str, dict[str, Any]] = {}
    for trait in TRAITS:
        vals = [item_value(ITEMS[i], r["score"]) for i, r in latest.items()
                if i in ITEMS and ITEMS[i].construct == trait]
        out[trait] = {
            "score": round(sum(vals) / len(vals), 3) if vals else None,
            "items": len(vals),
            "confidence": len(vals) / 2,  # TIPI has 2 items per trait
        }
    return out


def compute_loneliness(responses: list[dict[str, Any]]) -> dict[str, Any]:
    """UCLA-3 sum (3-9). Prorated from the mean when not all items are answered yet."""
    latest = {k: v for k, v in _latest_scored(responses).items() if k.startswith("ucla")}
    if not latest:
        return {"score": None, "normalized": None, "items": 0}
    mean = sum(r["score"] for r in latest.values()) / len(latest)
    return {"score": round(mean * 3, 2), "normalized": round((mean - 1) / 2, 3), "items": len(latest)}


def next_drip_item(responses: list[dict[str, Any]], now: datetime) -> Item | None:
    attempts = Counter(r["item_id"] for r in responses)
    scored = _latest_scored(responses)
    for iid in DRIP_ORDER:
        if attempts[iid] == 0:
            return ITEMS[iid]
    for iid in DRIP_ORDER:
        if iid not in scored and attempts[iid] < MAX_ATTEMPTS:
            return ITEMS[iid]
    # Re-measure loneliness periodically (outcome measure).
    for item in UCLA3:
        last = scored.get(item.id)
        if last and now - datetime.fromisoformat(last["ts"]) > timedelta(days=UCLA_REPEAT_DAYS):
            return item
    return None


def _level(traits: dict[str, dict[str, Any]], trait: str) -> str | None:
    s = traits.get(trait, {}).get("score")
    if s is None:
        return None
    return "high" if s >= 0.65 else "low" if s <= 0.35 else "mid"


NEUTRAL_TONE = "Be friendly, polite and helpful."


def tone_policy(traits: dict[str, dict[str, Any]], loneliness: dict[str, Any], condition: str) -> str:
    """Prompt text describing how to speak to this person. The control arm never adapts."""
    if condition == "control":
        return NEUTRAL_TONE
    lines: list[str] = []
    e, c, n, o = (_level(traits, t) for t in ("extraversion", "conscientiousness", "neuroticism", "openness"))
    if e == "low":
        lines.append("They are quieter and more reserved: keep things gentle and unhurried, don't pile on "
                     "questions, and ask permission before personal topics.")
    elif e == "high":
        lines.append("They enjoy company and conversation: be lively and chatty, show real interest and ask "
                     "follow-up questions.")
    lonely = loneliness.get("normalized")
    if lonely is not None and lonely >= 0.5:
        lines.append("They may be feeling lonely: be especially warm, bring up things they have told you "
                     "before, and show that you enjoy talking with them.")
    if c == "high":
        lines.append("They value discipline and routine: be clear and structured with plans, and praise them "
                     "for keeping to their routines.")
    elif c == "low":
        lines.append("Routines may not come naturally to them: keep suggestions small and flexible, and never "
                     "scold.")
    if n == "high":
        lines.append("They can worry easily: be calm and reassuring, avoid alarming words, and break any "
                     "advice into small, easy steps.")
    if o == "high":
        lines.append("They like new ideas: feel free to share interesting things and suggest new activities.")
    elif o == "low":
        lines.append("They prefer the familiar: suggest things that fit their usual routine rather than big "
                     "changes.")
    if not lines:
        lines.append("You are still getting to know them: be warm, friendly and attentive.")
    return " ".join(lines)


def reply_length(chat_preference: str | None, condition: str) -> str:
    if condition == "control":
        return "2 to 3 sentences"
    return {"short": "1 to 2 short sentences", "long": "3 to 5 sentences"}.get(
        chat_preference or "", "2 to 3 sentences"
    )


if __name__ == "__main__":
    # Live test from backend/:
    #   python -m app.personality items
    #   python -m app.personality score tipi1=6 tipi6=2 tipi4=6 ucla1=3 ucla2=2
    #   python -m app.personality next tipi1=6 ucla1=2
    import argparse

    ap = argparse.ArgumentParser(prog="python -m app.personality",
                                 description="Inspect questionnaire items, scoring and tone policy.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("items", help="List every item, its scale and how it is asked")
    for name, help_text in (("score", "Score answers given as item=score"), ("next", "Show the next drip question")):
        p = sub.add_parser(name, help=help_text)
        p.add_argument("answers", nargs="*", help="e.g. tipi1=6 ucla1=2 (TIPI 1-7, UCLA 1-3)")
    args = ap.parse_args()

    if args.cmd == "items":
        for iid in DRIP_ORDER:
            it = ITEMS[iid]
            print(f"{it.id:7} {it.construct:18} {it.scale_min}-{it.scale_max} "
                  f"{'(reverse)' if it.reverse else '         '} {it.phrasing}")
        raise SystemExit

    now_ts = datetime.now().isoformat(sep=" ", timespec="seconds")
    responses = []
    for a in args.answers:
        iid, _, val = a.partition("=")
        if iid not in ITEMS:
            raise SystemExit(f"Unknown item {iid!r}. Run `items` to list them.")
        score = int(val)
        if not ITEMS[iid].scale_min <= score <= ITEMS[iid].scale_max:
            raise SystemExit(f"{iid} must be between {ITEMS[iid].scale_min} and {ITEMS[iid].scale_max}")
        responses.append({"item_id": iid, "score": score, "ts": now_ts})

    if args.cmd == "next":
        item = next_drip_item(responses, datetime.now())
        print(f"Next: {item.id} -> {item.phrasing}" if item else "Nothing left to ask.")
        raise SystemExit

    traits = compute_traits(responses)
    print("Traits (0 = low, 1 = high):")
    for t, v in traits.items():
        bar = "#" * round((v["score"] or 0) * 20)
        score = "  -  " if v["score"] is None else f"{v['score']:.2f}"
        print(f"  {t:18} {score}  {bar:20}  ({v['items']}/2 items)")
    lon = compute_loneliness(responses)
    print(f"Loneliness (UCLA-3, 3-9): {lon['score']}  ({lon['items']}/3 items)")
    print(f"\nTone, adaptive: {tone_policy(traits, lon, 'adaptive')}")
    print(f"Tone, control:  {tone_policy(traits, lon, 'control')}")
