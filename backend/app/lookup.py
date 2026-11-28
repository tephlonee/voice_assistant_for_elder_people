"""Live lookups: current information the model can't know (weather, news, football results, prices).

Small models are unreliable at native tool calling, so instead of letting the model call tools, the
engine decides up front (plan_lookup: keyword rules), fetches, and puts a few short results into the
prompt's <context> block with the instruction to answer only from them.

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
from typing import Any, Protocol

import httpx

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


@dataclass
class LookupResult:
    kind: str
    ok: bool
    lines: list[str] = field(default_factory=list)   # short, ready for the prompt
    sources: list[str] = field(default_factory=list)
    error: str = ""

    def context(self, question: str) -> str:
        if not self.ok:
            return (f'You tried to look up "{question}" but the lookup failed ({self.error}). Tell them kindly '
                    "that you couldn't check just now. Don't guess.")
        return ("Live lookup results for their question (fetched just now). Answer only from these; mention the "
                "source in a few words; if they don't answer the question, say you couldn't find it. Results can "
                "be out of date: compare any dates with today's date, and never call something past \"next\":\n"
                + "\n".join(f"- {line}" for line in self.lines))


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
    async def search(self, query: str, news: bool = False) -> list[dict[str, str]]: ...


class SearxngSearch:
    def __init__(self, base_url: str, timeout: float = 8.0):
        self._client = httpx.AsyncClient(base_url=base_url, timeout=timeout)

    async def search(self, query: str, news: bool = False) -> list[dict[str, str]]:
        # News questions: news sites from the past week first (general web results rarely contain a score).
        attempts = [{"categories": "news", "time_range": "week"}, {"categories": "news"}, {}] if news else [{}]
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


class TavilySearch:
    """https://docs.tavily.com: POST /search with a bearer key."""

    def __init__(self, api_key: str, timeout: float = 10.0):
        if not api_key:
            raise RuntimeError("SEARCH_PROVIDER=tavily needs TAVILY_API_KEY (or use searxng, mock or none).")
        self._client = httpx.AsyncClient(base_url="https://api.tavily.com", timeout=timeout,
                                         headers={"Authorization": f"Bearer {api_key}"})

    async def search(self, query: str, news: bool = False) -> list[dict[str, str]]:
        body: dict[str, Any] = {"query": query, "search_depth": "basic", "max_results": 5, "include_answer": "basic"}
        if news:
            body |= {"topic": "news", "time_range": "week"}
        r = await self._client.post("/search", json=body)
        r.raise_for_status()
        data = r.json()
        out = []
        if data.get("answer"):  # Tavily's own one-line summary of the results
            out.append({"title": "Summary", "snippet": data["answer"][:300], "url": "https://tavily.com", "date": ""})
        for item in data.get("results", [])[:5]:
            snippet = clean_snippet(item.get("content") or "")
            if not snippet:
                continue
            out.append({"title": clean_snippet(item.get("title", "")), "snippet": snippet[:220],
                        "url": item.get("url", ""), "date": (item.get("published_date") or "")[:16]})
        return out

    async def aclose(self) -> None:
        await self._client.aclose()


class MockSearch:
    """Canned results, so the lookup flow works in tests and without the search service."""

    async def search(self, query: str, news: bool = False) -> list[dict[str, str]]:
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
            "latitude": lat, "longitude": lon, "timezone": "auto", "forecast_days": 2,
            "current": "temperature_2m,weather_code,wind_speed_10m",
            "daily": "temperature_2m_max,temperature_2m_min,precipitation_probability_max,weather_code"})
        r.raise_for_status()
        d = r.json()
        cur, day = d["current"], d["daily"]
        lines = [f"Weather in {label} right now: {round(cur['temperature_2m'])}°C, "
                 f"{WEATHER_WORDS.get(cur['weather_code'], 'mixed')}, wind {round(cur['wind_speed_10m'])} km/h."]
        for i, name in enumerate(("Today", "Tomorrow")):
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
        try:
            return await asyncio.wait_for(self._run(req, town, country), self.timeout)
        except Exception as e:  # network down, service missing, timeout...
            log.warning("Lookup failed (%s %r): %s", req.kind, req.query, e)
            return LookupResult(req.kind, False, error="the service didn't answer" if isinstance(
                e, (asyncio.TimeoutError, httpx.HTTPError)) else str(e))

    async def _run(self, req: LookupRequest, town: str | None, country: str | None) -> LookupResult:
        if req.kind == "weather":
            if not self.weather:
                return LookupResult("weather", False, error="weather lookups are switched off")
            return LookupResult("weather", True, await self.weather.forecast(town or "", country))
        if not self.search_provider:
            return LookupResult("search", False, error="search is switched off")
        query = f"{req.query} {town}" if req.needs_location and town else req.query
        results = await self.search_provider.search(query, news=req.news)
        if not results:
            return LookupResult("search", False, error="no results")
        top = results[:4] if results[0]["title"] == "Summary" else results[:3]  # summary + 3 results
        lines = [f"{r['title']}: {r['snippet']}" + (f" ({r['date']})" if r.get("date") else "")
                 + f" [{_site(r['url'])}]" for r in top]
        log.info("Search %r -> %d results", query, len(results))
        return LookupResult("search", True, lines, [r["url"] for r in top])

    async def aclose(self) -> None:
        for p in (self.search_provider, self.weather):
            if p is not None:
                await p.aclose()


_JUNK = re.compile(r"javascript is disabled|verify that you're not a robot|enable cookies|access denied|"
                   r"captcha|subscribe to continue", re.I)


def clean_snippet(text: str) -> str:
    """Page text as plain words: no HTML entities or tags, markdown marks, or bot-check pages."""
    import html
    t = html.unescape(html.unescape(text))
    t = re.sub(r"<[^>]+>|[#*_`|>]+|\[|\]\([^)]*\)", " ", t)
    t = " ".join(t.split())
    return "" if _JUNK.search(t) or len(t) < 15 else t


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
