"""Live lookups: current information the model can't know (weather, news, football results, prices).

The engine decides up front what to look up (agent.plan: one LLM call that resolves "today" and
follow-ups into real dates; plan_lookup below: keyword rules, the fallback), fetches, and puts a few
short, dated results into the prompt's <context> block with the instruction to answer only from them.

Providers
- Weather: Open-Meteo (https://open-meteo.com), free, no API key. The town is geocoded with its
  geocoding API. Needs the user's town.
- Search: Tavily (default), a hosted search API made for AI apps: it returns clean snippets and a short
  answer, and has a news mode with publication dates. Needs TAVILY_API_KEY.
  SearXNG, a self-hosted metasearch engine (optional `search` service in docker-compose), is the
  no-account alternative. "mock" returns canned results for tests and offline work.

Privacy: queries contain only the topic of the user's question (their name, the assistant's name and
filler words are removed), plus their town for local questions. Never the conversation.
"""
from __future__ import annotations

import asyncio
import logging
import re
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from email.utils import parsedate_to_datetime
from typing import Any, Protocol

import httpx

from . import metrics

log = logging.getLogger(__name__)

_QUESTION = re.compile(
    r"\?|^\s*(what|what's|whats|how|when|who|where|which|did|does|do|is|are|was|were|will|can you|could you|"
    r"would you|tell me|any news|have you heard)\b|\b(look (it |that )?up|search|find out|check (for|on|what|if|the))\b",
    re.I)
_WEATHER = re.compile(r"\b(weather|forecast|rain(ing|y)?|snow(ing)?|temperature|umbrella|sunny|how (cold|warm|hot)|"
                      r"cold (out|outside)|warm (out|outside))\b", re.I)
_SEARCH = re.compile(
    r"\b(news|latest|headlines|score|scores|result|results|match|game|fixture|fixtures|league|table|"
    r"won|win|lost|lose|draw|beat|price|prices|cost|costs|how much|cheap|on (tv|telly)|showing|cinema|"
    r"film times|opening (times|hours)|open (today|now|on)|happened|happening|election|recipe for|"
    r"get on|got on|getting on|kick ?off|playing|play next|who scored|transfer)\b|\bhow did .{2,40} do\b", re.I)
_NEWS = re.compile(r"\b(news|latest|headlines|score|scores|result|results|match|game|fixture|fixtures|league|"
                   r"won|win|lost|lose|draw|beat|happened|election|get on|got on|getting on|playing|play next|"
                   r"who scored|transfer)\b|\bhow did .{2,40} do\b", re.I)
_LOCAL = re.compile(r"\b(near (me|here)|nearby|local|around here|in town|price|prices|cost|how much|cheap|shop|shops|"
                    r"supermarket|cinema|pharmacy|chemist|opening (times|hours)|open (today|now|on))\b", re.I)
_FILLER = re.compile(r"\b(hi|hey|hello|please|could you|can you|would you|tell me|let me know|i want to know|"
                     r"i'd like to know|do you know|look (it |that )?up|search for|find out|for me|now|okay|ok|so)\b",
                     re.I)


@dataclass(frozen=True)
class LookupRequest:
    kind: str               # "weather" | "search"
    query: str              # what to search for (topic only)
    needs_location: bool    # weather and local questions need the user's town
    news: bool = False      # news/sports: search news sites (recent first), not the general web
    queries: tuple[str, ...] = ()   # 1-2 searches run together (default: just `query`)
    date_from: date | None = None   # the day(s) the question is about
    date_to: date | None = None

    @property
    def all_queries(self) -> tuple[str, ...]:
        return self.queries or (self.query,)


@dataclass
class LookupResult:
    kind: str
    ok: bool
    lines: list[str] = field(default_factory=list)   # short, ready for the prompt
    sources: list[str] = field(default_factory=list)
    error: str = ""
    date_from: date | None = None   # the day(s) the question was about (copied from the request)
    date_to: date | None = None
    queries: tuple[str, ...] = ()

    def context(self, question: str, today: date | None = None) -> str:
        if not self.ok:
            return (f'You tried to look up "{question}" but the lookup failed ({self.error}). Tell them kindly '
                    "that you couldn't check just now and that they can ask you again in a little while. "
                    "Don't guess.")
        today = today or date.today()
        lines = [f'Live lookup results for their question "{question}" (searched just now). Answer only from '
                 "these, and mention the source in a few words."]
        if self.kind == "search":
            if self.date_from:
                when = _day(self.date_from, today)
                if self.date_to and self.date_to != self.date_from:
                    when += f" to {_day(self.date_to, today)}"
                lines.append(f"They are asking about {when}.")
            lines.append(
                "Each result shows the date it was published, if known. Check dates against today's date: a page "
                "published before the day they ask about that says \"today\", \"tonight\" or \"next\" is about an "
                "earlier day, so it does not answer the question. An undated result can't confirm a date. If the "
                "results don't confirm the answer, say so plainly, then say what they do show (for example the "
                "most recent result and the next fixture with its date).")
        return "\n".join(lines) + "\n" + "\n".join(f"- {line}" for line in self.lines)

    def merged_with(self, other: "LookupResult") -> "LookupResult":
        """This result plus a follow-up search's (other first: it was searched to fill the gap)."""
        if not other.ok:
            return self
        if not self.ok:
            return other
        lines = other.lines + [x for x in self.lines if x not in other.lines]
        return LookupResult(self.kind, True, lines[:6], other.sources + self.sources, "",
                            self.date_from, self.date_to, self.queries + other.queries)


def _day(d: date, today: date) -> str:
    """'today, Tuesday 1 December 2026' / 'Wednesday 2 December 2026'."""
    rel = {0: "today, ", 1: "tomorrow, ", -1: "yesterday, "}.get((d - today).days, "")
    return f"{rel}{d:%A} {d.day} {d:%B %Y}"


def plan_lookup(text: str, ignore_words: tuple[str, ...] = ()) -> LookupRequest | None:
    """Decide whether the message needs current information. Only questions/requests count:
    "I watched the match" is chat, "how did the match go?" is a lookup."""
    if not _QUESTION.search(text):
        return None
    if _WEATHER.search(text):
        return LookupRequest("weather", "weather", True)
    if _SEARCH.search(text):
        query = _FILLER.sub(" ", text)
        for w in ignore_words:
            if w:
                query = re.sub(rf"\b{re.escape(w)}\b", " ", query, flags=re.I)
        query = " ".join(re.sub(r"[?!.,]", " ", query).split())
        local = bool(_LOCAL.search(text))
        # Fixtures are on club/league pages, not in the news: general search works better for them.
        news = bool(_NEWS.search(text)) and not local and not _FIXTURE.search(text)
        return LookupRequest("search", (news_topic(query) if news else query)[:120], local, news=news)
    return None


# Words that make a question but not a topic: "How did Manchester United get on at the weekend" -> "Manchester United".
_QUESTION_WORDS = {
    "how", "did", "do", "does", "what", "what's", "whats", "when", "who", "where", "which", "is", "are", "was",
    "were", "will", "the", "a", "an", "at", "on", "in", "of", "to", "get", "got", "getting", "go", "went",
    "weekend", "today", "yesterday", "tonight", "last", "this", "night", "week", "any", "there", "been", "have",
    "has", "i", "me", "my", "you", "about", "with", "game", "match", "result", "results", "score", "scores",
    "play", "playing", "played", "next", "against", "won", "win", "lost", "lose", "draw", "beat", "they",
    "their", "them", "it", "be", "going", "know", "heard", "tell", "happened", "happening", "monday", "tuesday",
    "wednesday", "thursday", "friday", "saturday", "sunday",
}
_SPORT = re.compile(r"\bget on\b|\bgot on\b|\b(game|match|result|results|score|scores|won|win|lost|lose|draw|beat)\b|"
                    r"\bhow did .{2,40} do\b", re.I)
_FIXTURE = re.compile(r"\b(playing|play next|fixture|fixtures|kick ?off)\b", re.I)


def news_topic(query: str) -> str:
    """The topic of a news question, plus "result" or "next fixture" for sport, which searches far better."""
    words = [w for w in query.split() if w.lower().strip("'") not in _QUESTION_WORDS]
    topic = " ".join(words) or query
    if _FIXTURE.search(query):
        return f"{topic} next fixture"
    if _SPORT.search(query):
        return f"{topic} result"
    return f"{topic} news" if "news" not in topic.lower() else topic


class SearchProvider(Protocol):
    async def search(self, query: str, news: bool = False, date_from: date | None = None,
                     date_to: date | None = None, country: str | None = None) -> list[dict[str, str]]: ...


def _time_range(date_from: date | None, today: date) -> str | None:
    """A recency window ("day", "week"...) that covers pages written about `date_from`."""
    if not date_from:
        return None
    gap = abs((today - date_from).days)
    return "day" if gap == 0 else "week" if gap <= 6 else "month" if gap <= 30 else "year"


class SearxngSearch:
    def __init__(self, base_url: str, timeout: float = 8.0):
        self._client = httpx.AsyncClient(base_url=base_url, timeout=timeout)

    async def search(self, query: str, news: bool = False, date_from: date | None = None,
                     date_to: date | None = None, country: str | None = None) -> list[dict[str, str]]:
        # News questions: news sites from the past week first (general web results rarely contain a score).
        window = _time_range(date_from, date.today())
        if news:
            attempts = [{"categories": "news", "time_range": window or "week"}, {"categories": "news"}, {}]
        else:
            attempts = [{"time_range": window}, {}] if window else [{}]
        results: list[dict] = []
        for extra in attempts:
            r = await self._client.get("/search", params={"q": query, "format": "json", "language": "en",
                                                          "safesearch": 1, **extra})
            r.raise_for_status()
            results = r.json().get("results", [])
            if results:
                break
        out = []
        for item in results[:5]:
            out.append({"title": item.get("title", ""), "snippet": (item.get("content") or "")[:220],
                        "url": item.get("url", ""), "date": (item.get("publishedDate") or "")[:10]})
        return out

    async def aclose(self) -> None:
        await self._client.aclose()


# Common ways people name their country -> the name Tavily's `country` option expects.
TAVILY_COUNTRIES = {
    **{k: "united kingdom" for k in ("uk", "u.k.", "united kingdom", "great britain", "britain", "gb", "england",
                                     "scotland", "wales", "northern ireland")},
    **{k: "united states" for k in ("us", "u.s.", "usa", "united states", "united states of america", "america")},
    **{k: k for k in ("ireland", "canada", "australia", "new zealand", "nigeria", "ghana", "kenya", "south africa",
                      "india", "pakistan", "jamaica", "france", "germany", "spain", "italy", "netherlands", "sweden",
                      "norway", "denmark", "finland", "poland", "portugal", "belgium", "switzerland")},
}


class TavilySearch:
    """https://docs.tavily.com: POST /search with a bearer key."""

    def __init__(self, api_key: str, timeout: float = 10.0):
        if not api_key:
            raise RuntimeError("SEARCH_PROVIDER=tavily needs TAVILY_API_KEY (or use searxng, mock or none).")
        self._client = httpx.AsyncClient(base_url="https://api.tavily.com", timeout=timeout,
                                         headers={"Authorization": f"Bearer {api_key}"})

    async def search(self, query: str, news: bool = False, date_from: date | None = None,
                     date_to: date | None = None, country: str | None = None) -> list[dict[str, str]]:
        # No include_answer: Tavily's one-line summary has no date and can come from a stale page (it once
        # called a match four days old "today"). Only real results, with their publication dates, are used.
        body: dict[str, Any] = {"query": query, "search_depth": "basic", "max_results": 6}
        today = date.today()
        if news:
            body["topic"] = "news"
        if date_from:
            # Pages about a day are published around it: previews up to a week before, reports a few days
            # after. Never later than today: nothing is published in the future.
            start = min(date_from - timedelta(days=7), today)
            end = min((date_to or date_from) + timedelta(days=3), today)
            body |= {"start_date": start.isoformat(), "end_date": max(start, end).isoformat()}
        elif news:
            body["time_range"] = "week"
        tavily_country = TAVILY_COUNTRIES.get((country or "").strip().lower())
        if tavily_country and not news:  # Tavily's country boost only applies to general search
            body["country"] = tavily_country
        r = await self._client.post("/search", json=body)
        if r.status_code == 400 and {"start_date", "country"} & body.keys():
            log.warning("Tavily rejected the request (%s); retrying without dates/country", r.text[:200])
            for k in ("start_date", "end_date", "country"):
                body.pop(k, None)
            r = await self._client.post("/search", json=body)
        r.raise_for_status()
        data = r.json()
        out = []
        for item in data.get("results", [])[:6]:
            snippet = clean_snippet(item.get("content") or "")
            if not snippet or _site(item.get("url", "")) == "tavily.com":  # no text, or Tavily's company cards
                continue
            out.append({"title": clean_snippet(item.get("title", ""), min_length=1) or _site(item.get("url", "")), "snippet": snippet[:220],
                        "url": item.get("url", ""), "date": item.get("published_date") or ""})
        return out

    async def aclose(self) -> None:
        await self._client.aclose()


class MockSearch:
    """Canned results, so the lookup flow works in tests and without the search service."""

    async def search(self, query: str, news: bool = False, date_from: date | None = None,
                     date_to: date | None = None, country: str | None = None) -> list[dict[str, str]]:
        return [{"title": f"Example result about {query}", "snippet": f"This is a made-up result for “{query}”.",
                 "url": "https://example.org/mock", "date": ""}]

    async def aclose(self) -> None:
        pass


# WMO weather codes (Open-Meteo) -> plain words.
WEATHER_WORDS = {0: "clear sky", 1: "mainly clear", 2: "partly cloudy", 3: "overcast", 45: "fog", 48: "freezing fog",
                 51: "light drizzle", 53: "drizzle", 55: "heavy drizzle", 56: "freezing drizzle", 57: "freezing drizzle",
                 61: "light rain", 63: "rain", 65: "heavy rain", 66: "freezing rain", 67: "freezing rain",
                 71: "light snow", 73: "snow", 75: "heavy snow", 77: "snow grains", 80: "light showers",
                 81: "showers", 82: "heavy showers", 85: "snow showers", 86: "heavy snow showers",
                 95: "thunderstorms", 96: "thunderstorms with hail", 99: "thunderstorms with hail"}


class OpenMeteoWeather:
    def __init__(self, timeout: float = 8.0):
        self._client = httpx.AsyncClient(timeout=timeout)
        self._places: dict[str, tuple[float, float, str] | None] = {}

    async def geocode(self, town: str, country: str | None = None) -> tuple[float, float, str] | None:
        key = f"{town}|{country or ''}".lower()
        if key not in self._places:
            r = await self._client.get("https://geocoding-api.open-meteo.com/v1/search",
                                       params={"name": town, "count": 5, "language": "en"})
            r.raise_for_status()
            results = r.json().get("results") or []
            if country:
                results = [x for x in results if country.lower() in (x.get("country", "").lower(),
                                                                     x.get("country_code", "").lower())] or results
            best = results[0] if results else None
            self._places[key] = (best["latitude"], best["longitude"], f"{best['name']}, {best.get('country', '')}") \
                if best else None
        return self._places[key]

    async def forecast(self, town: str, country: str | None = None) -> list[str]:
        place = await self.geocode(town, country)
        if not place:
            raise LookupError(f"couldn't find a place called {town}")
        lat, lon, label = place
        r = await self._client.get("https://api.open-meteo.com/v1/forecast", params={
            "latitude": lat, "longitude": lon, "timezone": "auto", "forecast_days": 3,
            "current": "temperature_2m,weather_code,wind_speed_10m",
            "daily": "temperature_2m_max,temperature_2m_min,precipitation_probability_max,weather_code"})
        r.raise_for_status()
        d = r.json()
        cur, day = d["current"], d["daily"]
        lines = [f"Weather in {label} right now: {round(cur['temperature_2m'])}°C, "
                 f"{WEATHER_WORDS.get(cur['weather_code'], 'mixed')}, wind {round(cur['wind_speed_10m'])} km/h."]
        for i, iso in enumerate(day["time"][:3]):
            d = date.fromisoformat(iso)
            name = ("Today", "Tomorrow")[i] + f" ({d:%A})" if i < 2 else f"{d:%A}"
            lines.append(f"{name}: {round(day['temperature_2m_min'][i])} to {round(day['temperature_2m_max'][i])}°C, "
                         f"{WEATHER_WORDS.get(day['weather_code'][i], 'mixed')}, "
                         f"chance of rain {day['precipitation_probability_max'][i]}%.")
        return lines + ["(Source: Open-Meteo)"]

    async def aclose(self) -> None:
        await self._client.aclose()


class Lookups:
    """Runs a planned lookup with the configured providers."""

    def __init__(self, search: SearchProvider | None, weather: OpenMeteoWeather | None, timeout: float = 10.0):
        self.search_provider = search
        self.weather = weather
        self.timeout = timeout

    async def run(self, req: LookupRequest, town: str | None = None, country: str | None = None) -> LookupResult:
        sw = metrics.Stopwatch()
        try:
            res = await asyncio.wait_for(self._run(req, town, country), self.timeout)
        except Exception as e:  # network down, service missing, timeout...
            log.warning("Lookup failed (%s %r): %s", req.kind, req.all_queries, e)
            res = LookupResult(req.kind, False, error="the service didn't answer" if isinstance(
                e, (asyncio.TimeoutError, httpx.HTTPError)) else str(e))
        res.date_from, res.date_to, res.queries = req.date_from, req.date_to, req.all_queries
        metrics.record("lookup", purpose=req.kind, ms=sw.ms, ok=res.ok,
                       extra={"results": len(res.lines), "queries": len(req.all_queries) if req.kind == "search" else 0,
                              "dated": req.date_from is not None})
        return res

    async def _run(self, req: LookupRequest, town: str | None, country: str | None) -> LookupResult:
        if req.kind == "weather":
            if not self.weather:
                return LookupResult("weather", False, error="weather lookups are switched off")
            # The planner names the place (anywhere: "Los Angeles"); the keyword fallback means "where they live".
            named = req.query if req.query and req.query.lower() != "weather" else None
            place = named or town or ""
            home = not named or (town or "").lower() == named.lower()
            return LookupResult("weather", True, await self.weather.forecast(place, country if home else None))
        if not self.search_provider:
            return LookupResult("search", False, error="search is switched off")
        queries = [f"{q} {town}" if req.needs_location and town and town.lower() not in q.lower() else q
                   for q in req.all_queries[:2]]
        # The first query is precise (news sites, pages from around the day asked about); a second one is broad
        # (the whole web, any date), because fixture lists and opening times live on undated club/shop pages.
        # The reply still has to check the dates (see LookupResult.context).
        batches = await asyncio.gather(*(self.search_provider.search(
            q, news=req.news and i == 0, date_from=req.date_from if i == 0 else None,
            date_to=req.date_to if i == 0 else None, country=country) for i, q in enumerate(queries)))
        for q, b in zip(queries, batches):
            log.info("Search %r -> %d results", q, len(b))
        top = merge_results(list(batches), keep=4)
        if not top:
            return LookupResult("search", False, error="no results")
        lines = [f"{r['title']}: {r['snippet']} (published {published(r.get('date'))}) [{_site(r['url'])}]"
                 for r in top]
        return LookupResult("search", True, lines, [r["url"] for r in top])

    async def aclose(self) -> None:
        for p in (self.search_provider, self.weather):
            if p is not None:
                await p.aclose()


def merge_results(batches: list[list[dict[str, str]]], keep: int = 4) -> list[dict[str, str]]:
    """Interleave the searches' results (each search's best first), drop repeated pages, then put dated
    results newest first: for "is X playing today" the newest page is the most likely to be right."""
    seen: set[str] = set()
    merged: list[dict[str, str]] = []
    for i in range(max((len(b) for b in batches), default=0)):
        for b in batches:
            if i < len(b) and b[i].get("url") not in seen:
                seen.add(b[i].get("url", ""))
                merged.append(b[i])
    return sorted(merged[:keep], key=lambda r: _as_datetime(r.get("date")) or datetime.min, reverse=True)


def _as_datetime(value: str | None) -> datetime | None:
    """Tavily dates look like 'Sat, 28 Nov 2026 15:04:00 GMT', SearXNG's like '2026-11-28T15:04:00'."""
    if not value:
        return None
    try:
        return parsedate_to_datetime(value).replace(tzinfo=None)
    except (TypeError, ValueError, IndexError):
        pass
    try:
        return datetime.fromisoformat(value.strip()[:19])
    except ValueError:
        return None


def published(value: str | None) -> str:
    d = _as_datetime(value)
    return f"{d:%a} {d.day} {d:%B %Y}" if d else "date unknown"


_JUNK = re.compile(r"javascript is disabled|verify that you're not a robot|enable cookies|access denied|"
                   r"captcha|subscribe to continue", re.I)


def clean_snippet(text: str, min_length: int = 15) -> str:
    """Page text as plain words: no HTML entities or tags, markdown marks, or bot-check pages."""
    import html
    t = html.unescape(html.unescape(text))
    t = re.sub(r"<[^>]+>|[#*_`|>]+|\[|\]\([^)]*\)", " ", t)
    t = " ".join(t.split())
    return "" if _JUNK.search(t) or len(t) < min_length else t


def _site(url: str) -> str:
    m = re.match(r"https?://(?:www\.)?([^/]+)", url or "")
    return m.group(1) if m else "web"


def make_lookups(settings) -> Lookups:
    if settings.search_provider == "tavily" and not settings.tavily_api_key:
        log.warning("SEARCH_PROVIDER=tavily but TAVILY_API_KEY is empty: web search is off "
                    "(weather still works). Add the key to .env, or use SEARCH_PROVIDER=searxng.")
        return Lookups(None, OpenMeteoWeather() if settings.weather_provider == "open-meteo" else None)
    search: Any = {"tavily": lambda: TavilySearch(settings.tavily_api_key),
                   "searxng": lambda: SearxngSearch(settings.search_url), "mock": MockSearch,
                   "none": lambda: None}.get(settings.search_provider)
    if search is None:
        raise RuntimeError(f"Unknown SEARCH_PROVIDER {settings.search_provider!r}; use tavily, searxng, mock or none.")
    weather = OpenMeteoWeather() if settings.weather_provider == "open-meteo" else None
    return Lookups(search(), weather)


if __name__ == "__main__":
    # Live test from backend/:
    #   python -m app.lookup "What's the weather like?" --town Leeds
    #   python -m app.lookup "How did Manchester United get on at the weekend?"
    #   python -m app.lookup "How much is bread at the supermarket?" --town York --search mock
    #   python -m app.lookup --plan-only "I watched the match yesterday"
    import argparse
    import dataclasses

    from .config import Settings

    ap = argparse.ArgumentParser(prog="python -m app.lookup", description="Test live lookups.")
    ap.add_argument("text")
    ap.add_argument("--town")
    ap.add_argument("--country")
    ap.add_argument("--search", choices=["tavily", "searxng", "mock", "none"], help="Override SEARCH_PROVIDER")
    ap.add_argument("--plan-only", action="store_true", help="Only show whether a lookup would happen")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="   [%(name)s] %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)

    s = Settings()
    if args.search:
        s = dataclasses.replace(s, search_provider=args.search)
    req = plan_lookup(args.text, (s.persona_name,))
    print("Plan:", req or "no lookup (not a question about current information)")
    if req and not args.plan_only:
        if req.needs_location and not args.town:
            print("This needs the user's town: Ronnie would ask for it first (try --town).")
        else:
            async def run() -> None:
                lk = make_lookups(s)
                try:
                    res = await lk.run(req, args.town, args.country)
                    print("\n" + res.context(args.text))
                finally:
                    await lk.aclose()
            asyncio.run(run())
