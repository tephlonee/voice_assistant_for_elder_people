"""Runtime settings. Override any value with an environment variable of the same name (upper-case)."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent.parent
ROOT_DIR = BACKEND_DIR.parent


def _env(name: str, default: str) -> str:
    return os.environ.get(name, default)


@dataclass(frozen=True)
class Settings:
    # The persona's name is also the wake word: "Hi Ronnie".
    persona_name: str = field(default_factory=lambda: _env("PERSONA_NAME", "Ronnie"))

    # Other words Whisper hears for the name with this user's accent, e.g. "Lonnie,Ronald".
    wake_aliases: tuple[str, ...] = field(default_factory=lambda: tuple(
        a.strip() for a in _env("WAKE_ALIASES", "").split(",") if a.strip()))

    # Hands-free conversation (values are sent to the browser).
    end_of_speech_seconds: float = field(default_factory=lambda: float(_env("END_OF_SPEECH_SECONDS", "1.8")))
    followup_seconds: float = field(default_factory=lambda: float(_env("FOLLOWUP_SECONDS", "20")))

    # LLM backend: "ollama" (local, private) or "openai" (cloud).
    llm_provider: str = field(default_factory=lambda: _env("LLM_PROVIDER", "ollama").lower())

    # Local LLM via Ollama. A small model keeps CPU-only latency acceptable.
    ollama_url: str = field(default_factory=lambda: _env("OLLAMA_URL", "http://localhost:11434"))
    llm_model: str = field(default_factory=lambda: _env("LLM_MODEL", "qwen2.5:3b"))
    # How long Ollama keeps the model in memory. Reloading costs ~6 s on CPU, so keep it long.
    ollama_keep_alive: str = field(default_factory=lambda: _env("OLLAMA_KEEP_ALIVE", "24h"))
    # Background note-taking (memories, reminders, mood) waits until the conversation has been quiet
    # this long. It must be longer than FOLLOWUP_SECONDS: Ollama cannot stop part-way through reading a
    # prompt, so extraction that starts while the user is still chatting delays the reply by ~5 s.
    # If the user speaks while it is generating, it is cancelled (that part stops at once) and retried,
    # because Ollama on CPU handles one request at a time and would otherwise delay the reply.
    extraction_delay_seconds: float = field(default_factory=lambda: float(_env("EXTRACTION_DELAY_SECONDS", "30")))

    # OpenAI (or any OpenAI-compatible endpoint via OPENAI_BASE_URL).
    openai_api_key: str = field(default_factory=lambda: _env("OPENAI_API_KEY", ""))
    openai_model: str = field(default_factory=lambda: _env("OPENAI_MODEL", "gpt-4.1-mini"))
    openai_base_url: str = field(default_factory=lambda: _env("OPENAI_BASE_URL", ""))

    # Speech-to-text (faster-whisper). base.en is a good accuracy/speed balance on CPU;
    # try small.en for better accent handling if the PC is fast enough.
    whisper_model: str = field(default_factory=lambda: _env("WHISPER_MODEL", "base.en"))
    whisper_compute_type: str = field(default_factory=lambda: _env("WHISPER_COMPUTE_TYPE", "int8"))
    # Where Whisper models are cached. Empty = Hugging Face default cache.
    whisper_download_root: str = field(default_factory=lambda: _env("WHISPER_DOWNLOAD_ROOT", ""))
    # Below this average log-probability the assistant asks the user to repeat themselves.
    stt_min_logprob: float = field(default_factory=lambda: float(_env("STT_MIN_LOGPROB", "-1.0")))
    stt_max_no_speech: float = field(default_factory=lambda: float(_env("STT_MAX_NO_SPEECH", "0.6")))

    # Text-to-speech (Piper). If the voice file is missing the browser's built-in voice is used.
    piper_voice: Path = field(
        default_factory=lambda: Path(
            _env("PIPER_VOICE", str(BACKEND_DIR / "models" / "piper" / "en_US-lessac-medium.onnx"))
        )
    )

    # Calendar: "mock" (generated, see calendar_client.py) or "none". A real Google Calendar client can
    # be added behind the same interface later.
    calendar_provider: str = field(default_factory=lambda: _env("CALENDAR_PROVIDER", "mock").lower())
    # Same seed = same generated events for a given date, on every machine and after restarts.
    calendar_seed: str = field(default_factory=lambda: _env("CALENDAR_SEED", "demo"))
    # Spoken heads-up this many minutes before a calendar event (0 = off).
    calendar_lead_minutes: float = field(default_factory=lambda: float(_env("CALENDAR_LEAD_MINUTES", "60")))
    # Make the mock behave like a remote API: average delay per call, and chance a call fails.
    calendar_mock_latency: float = field(default_factory=lambda: float(_env("CALENDAR_MOCK_LATENCY", "0.3")))
    calendar_mock_failure_rate: float = field(
        default_factory=lambda: float(_env("CALENDAR_MOCK_FAILURE_RATE", "0")))

    db_path: Path = field(default_factory=lambda: Path(_env("DB_PATH", str(BACKEND_DIR / "data" / "companion.db"))))
    frontend_dir: Path = field(default_factory=lambda: Path(_env("FRONTEND_DIR", str(ROOT_DIR / "frontend"))))

    # Memory retrieval with embeddings (a small Ollama model; works with either LLM provider).
    # "none" falls back to keyword matching.
    embed_provider: str = field(default_factory=lambda: _env("EMBED_PROVIDER", "ollama").lower())
    embed_model: str = field(default_factory=lambda: _env("EMBED_MODEL", "nomic-embed-text"))
    embed_url: str = field(default_factory=lambda: _env("EMBED_URL", "") or _env("OLLAMA_URL", "http://localhost:11434"))
    # A memory is used only if it is similar enough to the message AND clearly more similar than the person's
    # other memories (median + margin). Calibrated on nomic-embed-text; see memory.relevant_memories.
    memory_min_similarity: float = field(default_factory=lambda: float(_env("MEMORY_MIN_SIMILARITY", "0.55")))
    memory_min_margin: float = field(default_factory=lambda: float(_env("MEMORY_MIN_MARGIN", "0.08")))

    # Live lookups. Search: "tavily" (hosted search API for AI apps, needs TAVILY_API_KEY), "searxng"
    # (self-hosted, optional service in docker-compose), "mock" (canned) or "none".
    search_provider: str = field(default_factory=lambda: _env("SEARCH_PROVIDER", "tavily").lower())
    tavily_api_key: str = field(default_factory=lambda: _env("TAVILY_API_KEY", ""), repr=False)
    search_url: str = field(default_factory=lambda: _env("SEARCH_URL", "http://localhost:8888"))
    # Weather from Open-Meteo (free, no key). "none" turns it off.
    weather_provider: str = field(default_factory=lambda: _env("WEATHER_PROVIDER", "open-meteo").lower())
    # How Ronnie decides what it needs before replying (see agent.py): "llm" = a planning call that resolves
    # dates and follow-ups, asks for missing details and picks the tool; "keywords" = the old keyword rules only.
    lookup_planner: str = field(default_factory=lambda: _env("LOOKUP_PLANNER", "llm").lower())

    # "multi": several people share this device (testing); the app starts with a profile picker.
    # "single": one person per device; profile 1 is always used and the picker is never shown.
    profile_mode: str = field(default_factory=lambda: _env("PROFILE_MODE", "multi").lower())

    caregiver_pin: str = field(default_factory=lambda: _env("CAREGIVER_PIN", "1234"))
    emergency_number: str = field(
        default_factory=lambda: _env(
            "EMERGENCY_NUMBER", "your local emergency number, like 999 in the UK or 911 in the US"
        )
    )

    # Observability (metrics.py): one row per LLM call, transcription, spoken sentence, lookup and turn.
    # Empty METRICS_DB = metrics.db next to the main database. Rows older than METRICS_DAYS are removed.
    metrics_db_path: str = field(default_factory=lambda: _env("METRICS_DB", ""))
    metrics_days: float = field(default_factory=lambda: float(_env("METRICS_DAYS", "90")))
    # LLM prices in USD per million tokens, to estimate cost (0 = not tracked). Take them from the
    # provider's pricing page for OPENAI_MODEL; cached = price for cached input tokens.
    llm_price_input: float = field(default_factory=lambda: float(_env("LLM_PRICE_INPUT", "0")))
    llm_price_cached: float = field(default_factory=lambda: float(_env("LLM_PRICE_CACHED", "0")))
    llm_price_output: float = field(default_factory=lambda: float(_env("LLM_PRICE_OUTPUT", "0")))

    @property
    def metrics_db(self) -> Path:
        return Path(self.metrics_db_path) if self.metrics_db_path else self.db_path.parent / "metrics.db"

    @property
    def active_model(self) -> str:
        return self.openai_model if self.llm_provider == "openai" else self.llm_model

    # Conversation behaviour
    history_messages: int = 8  # prompt holds 8-15 recent messages (see Companion._history)
    history_hours: int = 6
    max_drip_per_day: int = 2
    drip_min_gap_minutes: int = 10
    drip_min_user_turns: int = 3


if __name__ == "__main__":
    # Live test from backend/:  python -m app.config
    # Shows the effective settings (after environment overrides) and checks paths exist.
    import dataclasses

    s = Settings()
    for k, v in dataclasses.asdict(s).items():
        if k == "openai_api_key":
            v = f"{v[:7]}...({len(v)} chars)" if v else "(not set)"
        elif k == "caregiver_pin":
            v = "(default 1234!)" if v == "1234" else "(set)"
        print(f"{k:24} {v}")
    print(f"{'active_model':24} {s.active_model}")
    print()
    print(f"Piper voice exists:      {s.piper_voice.exists()}")
    print(f"Frontend dir exists:     {s.frontend_dir.is_dir()}  (False is expected inside Docker)")
    print(f"Database exists:         {s.db_path.exists()}")
