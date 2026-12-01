# Elderly Voice Companion

A local, voice-first companion for older adults. It learns their personality through
short questions dropped into normal conversation, and adapts its tone to suit them.
It also comes with a caregiver dashboard. See [plan.md](plan.md) for the research design.

By default everything runs on one PC. OpenAI can optionally be used for the language model:

| Part | Tool |
|---|---|
| Speech-to-text | faster-whisper `base.en` (CPU, int8) |
| Language model | Ollama running `qwen2.5:3b` (local), **or** OpenAI (`LLM_PROVIDER=openai`) |
| Text-to-speech | Piper `en_US-lessac-medium`. If it's missing, the browser's own voice is used. |
| Storage | SQLite, kept in a Docker volume (`/srv/data/companion.db`) |

## Run with Docker (recommended)

```powershell
copy .env.example .env      # then edit: CAREGIVER_PIN, and the LLM settings below
ollama pull nomic-embed-text   # small model for memory retrieval (needed with either LLM provider)
docker compose up -d --build
```

- **User app:** http://localhost:8000
- **Caregiver dashboard:** http://localhost:8000/caregiver

There are two services (plus an optional third):

| Service | What it does |
|---|---|
| `frontend` | nginx serves the user app and the caregiver dashboard, and forwards `/api` and `/ws` to the backend. It's the only published port. |
| `backend` | FastAPI handles the voice loop, speech-to-text and text-to-speech, and the database. It's only reachable through the frontend. It uses the Ollama running on your host PC. |
| `search` | Optional: SearXNG, a self-hosted search engine, if you'd rather not use Tavily. Starts only with `docker compose --profile searxng up -d` and `SEARCH_PROVIDER=searxng`. |

The backend image downloads the Piper voice and the Whisper model at build time, so it starts without needing the internet. Conversations and profiles are stored in the `companion-data` volume and survive rebuilds.

**Choosing the language model** (set in `.env`):

| Option | `.env` settings | Notes |
|---|---|---|
| Ollama on the host (default) | `LLM_PROVIDER=ollama`, `OLLAMA_URL=http://host.docker.internal:11434`, `LLM_MODEL=qwen2.5:3b` | Use any model you've pulled (`ollama list`). If the container can't connect, set the Windows environment variable `OLLAMA_HOST=0.0.0.0` and restart Ollama. |
| OpenAI | `LLM_PROVIDER=openai`, `OPENAI_API_KEY=sk-...`, `OPENAI_MODEL=gpt-4.1-mini` | Faster and better replies. **Conversation text is sent to OpenAI**, so mention this in your consent form and ethics application. Speech-to-text and text-to-speech stay local either way. |

Useful commands: `docker compose logs -f backend`, and `docker compose down` to stop it (`-v` also deletes all data).

The Docker app keeps its database inside the `companion-data` volume, **not** in `backend/data/companion.db` (that copy is only used when running without Docker). To inspect it: `docker compose exec backend python -m app.db profiles`.

## Local development without Docker (Windows, PowerShell)

```powershell
# 1. Language model
ollama pull qwen2.5:3b

# 2. Python environment (Python 3.12)
cd backend
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install -r requirements-dev.txt

# 3. Piper voice (optional, but sounds much better than the browser voice)
.venv\Scripts\python -m piper.download_voices en_US-lessac-medium --download-dir models\piper

# 4. Run
$env:CAREGIVER_PIN = "choose-a-pin"
.venv\Scripts\python -m uvicorn app.main:app --host 0.0.0.0 --port 8000
```

- **User app:** http://localhost:8000
- **Caregiver dashboard:** http://localhost:8000/caregiver

The Whisper model downloads automatically the first time the server starts.

## Testing on a phone or tablet

Browsers only allow microphone access on `localhost` or over HTTPS. To use a phone on the same Wi-Fi:

```powershell
# one-time setup: install mkcert (e.g. `winget install FiloSottile.mkcert`)
mkcert -install
mkcert -cert-file cert.pem -key-file key.pem <your-PC-LAN-IP> localhost
.venv\Scripts\python -m uvicorn app.main:app --host 0.0.0.0 --port 8443 --ssl-certfile cert.pem --ssl-keyfile key.pem
```

The phone also needs to trust mkcert's root certificate. Run `mkcert -CAROOT` to find it, then install `rootCA.pem` on the phone.

## Settings (environment variables)

| Variable | Default | |
|---|---|---|
| `LLM_PROVIDER` | `ollama` | `ollama` or `openai` |
| `OPENAI_API_KEY` / `OPENAI_MODEL` | – / `gpt-4.1-mini` | Used when `LLM_PROVIDER=openai` |
| `LLM_MODEL` | `qwen2.5:3b` | `llama3.2:3b` is a good alternative. `qwen2.5:1.5b` is faster but gives weaker replies. |
| `WHISPER_MODEL` | `base.en` | `small.en` handles accents better but is slower |
| `STT_MIN_LOGPROB` | `-1.0` | Below this confidence the assistant asks the user to repeat |
| `PERSONA_NAME` | `Ronnie` | Also the wake word |
| `PROFILE_MODE` | `multi` | `multi`: several people share the device (testing), and the app starts with a profile picker. `single`: one person per device, always profile 1. |
| `CAREGIVER_PIN` | `1234` | **Change this** |
| `EMBED_PROVIDER` / `EMBED_MODEL` | `ollama` / `nomic-embed-text` | Memory retrieval by meaning (`ollama pull nomic-embed-text`). `none`: keyword matching. Uses `OLLAMA_URL` unless `EMBED_URL` is set, so it also works with `LLM_PROVIDER=openai`. |
| `MEMORY_MIN_SIMILARITY` / `MEMORY_MIN_MARGIN` | `0.55` / `0.08` | How related a memory must be to be used (see "Memory retrieval") |
| `SEARCH_PROVIDER` | `tavily` | Live search: `tavily` (needs `TAVILY_API_KEY`), `searxng` (the optional `search` service), `mock` (canned results) or `none` |
| `TAVILY_API_KEY` | | Key from https://tavily.com |
| `WEATHER_PROVIDER` | `open-meteo` | Free, no key. `none` turns weather off. |
| `LOOKUP_PLANNER` | `llm` | `llm`: a planning call decides what a question needs (dates, follow-ups, missing details, which tool). `keywords`: the older keyword rules only (faster, less clever) |
| `LLM_PRICE_INPUT` / `LLM_PRICE_CACHED` / `LLM_PRICE_OUTPUT` | `0` | USD per million tokens, to estimate LLM cost in the metrics (0 = tokens counted, cost not shown) |
| `METRICS_DB` / `METRICS_DAYS` | next to `DB_PATH` / `90` | Where metrics are recorded, and how long they are kept |
| `GRAFANA_PASSWORD` / `GRAFANA_PORT` | `change-me` / `3000` | The optional Grafana dashboard (see "Monitoring") |
| `SEARXNG_SECRET` | `change-me` | Secret for the SearXNG service, if you use it |
| `EMERGENCY_NUMBER` | UK/US text | Spoken in safety replies |
| `DB_PATH` | `backend/data/companion.db` | |

## Tests

```powershell
cd backend
.venv\Scripts\python -m pytest
```

## Testing modules live from the command line

Every module in `backend/app/` can be run on its own. Run them as modules from `backend/`; `python app/speech.py` won't work because of the package imports. Add `--help` to any of them for the options.

| Command | What it tests |
|---|---|
| `python -m app.config` | Settings after environment overrides, and whether the model and data paths exist |
| `python -m app.speech` | **Live speech-to-text from your microphone.** Press Enter and speak; it stops when you go quiet. Shows what Whisper heard, its confidence, the speed, and whether the app would ask you to repeat. Loops until Ctrl+C. |
| `python -m app.speech --expect "remind me at nine"` | The same, but also scores accuracy (word error rate) against what you meant to say. Good for testing accents. |
| `python -m app.speech --model small.en --save clips/` | Try a different Whisper model, and keep each recording as a WAV |
| `python -m app.speech file recording.wav` | Transcribe an existing file (wav, mp3, m4a, webm) |
| `python -m app.speech tts "Hello" -o hello.wav` | Piper voice (text-to-speech) |
| `python -m app.speech make-clips /tmp/stt_bench` | Speak six built-in test sentences with Piper into a folder (`.wav` plus the expected words in `.txt`) |
| `python -m app.speech bench /tmp/stt_bench --models base.en,small.en,medium.en,large-v3-turbo` | **Compare Whisper models** on every `.wav` in a folder: load time, seconds per clip, speed vs real time, confidence and word error rate (against the `.txt` next to each clip). Run it in the container for real speeds: `docker compose exec backend python -m app.speech bench ...` |
| `python -m app.llm "Hello"` / `--provider openai` / `--json` | Talks to the language model directly. Leave out the prompt for an interactive chat. |
| `python -m app.engine --name Margaret --drip-now` | Full conversation in the terminal, showing extracted memories, reminders, appointments, meals, mood and questionnaire items. `/profile`, `/prompt`, `/memories` and `/calendar` show what's going on inside. `--town Leeds`, `--search mock`, `--no-embed` change the lookups and retrieval. |
| `python -m app.embeddings "my grandson is coming" "Tom visits on Sunday" "Johnny likes pizza"` | How similar a message is to some memories, and which would be used |
| `python -m app.lookup "What's the weather like?" --town Leeds` / `"How did United get on?"` / `--plan-only "..."` | Keyword lookups (the fallback): whether a message triggers one, the search query sent, and the results Ronnie would get |
| `python -m app.agent "Is Manchester United playing today?" --profile 1` | **The planning step**, on a copy of the real database (nothing real changes): what Ronnie knew, the plan (resolved question, dates, queries), the results, and whether it searched again |
| `python -m app.agent "What about tomorrow?" --profile 1 --history "Is Manchester United playing today?" --reply` | A follow-up, with the whole turn: Ronnie's spoken reply and every step. `--history "ronnie: ..."` adds Ronnie's lines |
| `python -m app.agent "Is my team playing tonight?" --name Ann --town York --reply` | Fresh test profile: Ronnie asks which team. Then `--waiting favourite_team "Is Ann's team playing tonight?"` with the answer as the text shows it being remembered and the question resumed |
| `python -m app.metrics --demo` / `--hours 1` | **Monitoring report:** LLM calls, tokens and cost by purpose (planner, reply, review...), latency of each stage, speech ignored vs answered, slowest turns. `--demo` uses sample data in a temporary file |
| `python -m app.calendar_client` / `--days 14 --seed alice` / `--google` / `--stats 365` | The simulated calendar: a week of events, the same events as Google API JSON, or how often each kind of event occurs |
| `python -m app.wake "Hi Ronny, what's on today?" "Bonnie and Clyde is on"` | Whether a transcript would wake the assistant, and what's left after the name |
| `python -m app.personality score tipi1=6 ucla1=3` | Trait scoring and the tone instructions for both study conditions |
| `python -m app.safety "I've fallen"` | The safety screen and its fixed replies |
| `python -m app.memory --seed search "Tom's match"` | Which memories get picked for a message (nothing, if nothing matches) |
| `python -m app.memory check "<fact>" "<evidence>" "<what the user said>" --names Johnny,Ronnie` | Whether note-taking would be allowed to save a fact |
| `python -m app.reminders add "Tablets" "2026-11-25 09:00" --daily` | Reminder scheduling |
| `python -m app.db profiles` / `info --profile 2` / `dump memories --profile 1` / `set condition=control --profile 1` | Inspect or change the database |
| `python -m app.main --reload` | Runs the full server |

`memory`, `reminders` and `engine` use a throwaway in-memory database unless you pass `--db data/companion.db`. `db` uses the real database by default.

Inside Docker: `docker compose exec backend python -m app.speech roundtrip "Good morning"`.

## Talking to Ronnie (hands-free)

1. Open the app and tap **Start** once. Browsers need one tap before they allow the microphone.
2. Say **"Hi Ronnie"**. You can carry straight on: "Hi Ronnie, remind me to call Sue at six." Anything that doesn't start with the name is ignored, such as the TV or other people talking.
3. After Ronnie replies, keep talking without saying her name. A pause of about 1.8 s means you've finished.
4. Say "goodbye", or stay quiet for 20 s, and she goes back to waiting for "Hi Ronnie".

The big circle shows the state: outlined means waiting for the name, breathing means listening, red means hearing you, orange means speaking. You can still tap it to talk without the name, or to stop Ronnie speaking.

| Setting | Default | |
|---|---|---|
| `PERSONA_NAME` | `Ronnie` | Also sets the wake phrase |
| `WAKE_ALIASES` | – | Other spellings Whisper hears for the name with your accent, e.g. `Lonnie,Ronald`. Check with `python -m app.speech`. |
| `END_OF_SPEECH_SECONDS` | `1.8` | Quiet time that ends what you're saying |
| `FOLLOWUP_SECONDS` | `20` | How long she keeps listening without the name after replying |

**Response times:** turn on Settings → *Show how long each reply takes*, or open the app with `?debug`. The backend log has a `TIMING` line for every turn (`docker compose logs -f backend`). These were measured on this PC (CPU only) with `qwen2.5:3b`:

| Step | Time |
|---|---|
| Speech-to-text (Whisper `base.en`) | ~1.5 s |
| Language model, until the first sentence is ready | ~3 s, or ~6 s when a personality question is added |
| Text-to-speech for the first sentence | ~0.5 s |

What keeps it fast:
- The model stays loaded (`OLLAMA_KEEP_ALIVE=24h`). Reloading it costs about 6 s.
- The prompt is arranged so Ollama can reuse its cache from the previous turn. Without the cache, reading the prompt costs about 8 s on this CPU.
- After "Hi Ronnie", the prompt is preloaded while she says hello.
- Background note-taking (memories, reminders, mood) waits until the chat has been quiet for 30 s (`EXTRACTION_DELAY_SECONDS`), so it never holds up a reply. One consequence: a reminder you ask for is saved about 30 s after the chat ends.

For faster or smarter replies, use a smaller model (`LLM_MODEL=qwen2.5:1.5b`) or OpenAI.

## Calendar (simulated)

Ronnie knows what's on the user's calendar for the coming week (today and tomorrow in detail). She can answer "What am I doing tomorrow?", mentions the next event when greeting, and gives a spoken heads-up an hour before each one (`CALENDAR_LEAD_MINUTES`). The **Calendar** panel next to the conversation shows today's reminders and the next five appointments; **See the full calendar** opens a month view (`/calendar`) where tapping a day lists everything on it. Appointments the user mentioned in conversation are marked. The caregiver dashboard shows the next 7 days, and the caregiver can add or cancel events there.

For now the calendar is a **mock of an external calendar API** (`backend/app/calendar_client.py`):
- **Interface:** it uses the same shape as Google Calendar API v3 (`events.list` with a time range, `events.insert`, `events.delete`, and Google's event JSON). A real Google client can replace it later without changes to the rest of the app.
- **Generated events:** a plausible week for an older adult. Weekly anchors usually happen (lunch club on Tuesdays, Sunday service, bin day), and occasional one-offs are drawn by chance (GP, pharmacy, hairdresser, family visit). Events don't overlap.
- **Reproducible:** events are seeded by `CALENDAR_SEED` and the date, so a given day always has the same events, on every machine and after restarts. Give each study participant a different seed.
- **Caregiver changes** (added or cancelled events) are stored in the database.
- **Appointments from conversation:** when the user says "I've got the doctor next Tuesday at 3", note-taking adds it to the calendar (`created_by = user`), after the same check as memories that they really said it. It's skipped if a similar event is already there at that time.
- **Behaves like a remote API:** each call takes about `CALENDAR_MOCK_LATENCY` seconds, and `CALENDAR_MOCK_FAILURE_RATE` makes some calls fail. The conversation reads from a cached copy that refreshes every 10 minutes, so a slow or failed calendar call never delays a reply. If the calendar can't be reached, Ronnie keeps the last copy and is told it may be out of date.

## Profiles

Each person using the app has a profile. Everything Ronnie stores belongs to one profile, through a `profile_id` foreign key to `profiles(id)`: messages, memories, questionnaire answers, reminders, meals, alerts and calendar changes. Deleting a profile deletes all of its data.

- **User app** (`PROFILE_MODE=multi`, the default): it opens on "Who's talking today?". Tap a name to carry on that person's conversation, memories and questionnaire. Tap **Start a new profile** to begin fresh with the getting-to-know-you questions. **Switch profile** is in the top bar.
- **Caregiver dashboard:** choose the profile at the top. You can remove individual memories, meals and questionnaire answers that note-taking got wrong. **Delete profile** removes a profile and everything in it.
- **One person per device later:** set `PROFILE_MODE=single`. Profile 1 is always used and the picker never appears.
- **Older databases:** a database from before profiles is migrated automatically the first time the backend opens it. A backup is saved next to it (`companion.db.bak-v0-<date>`), and all existing data becomes profile 1.

**Why note-taking saves less now:** a fact is only stored if the user's own words support it.
- The model must quote the user's words as evidence, and the quote has to appear in what they said.
- Any name in the fact must also appear in what they said.
- Meals must be things the user mentioned, and reminders are only saved if the user asked to be reminded.
- Rejected notes are logged as `Rejected memory ...` in `docker compose logs backend`.
- Memories are only given to the model when they relate to what the user just said, and each is shown with the date it was learned.

## Memory retrieval

Only memories related to what the user just said are given to the model; unrelated ones invite it to bring them up out of the blue.
- **By meaning:** each memory is embedded with a small Ollama model (`nomic-embed-text`, about 65 ms per message). Existing memories are embedded at startup and new ones after note-taking.
- **The rule:** a memory is used if its similarity to the message is at least `MEMORY_MIN_SIMILARITY` **and** at least `MEMORY_MIN_MARGIN` above the median for that person's memories. Small embedding models rate most sentence pairs 0.45 to 0.6, so the margin is what separates "my grandson is coming round" (finds Tom) from "we're playing on Sunday" (doesn't).
- **Fallback:** if the embedding model isn't available, keyword overlap is used, ignoring weekday and time words.
- `docker compose logs backend` shows `Memories for '...'` with the scores of what was used.

## Live lookups and location

Ronnie can look up the weather, news, football fixtures and results, prices and opening times. Before replying to a question, a short **planning step** (`backend/app/agent.py`) works out what the answer needs:

1. **Gather what's known** (code, every time): today's date and time, their town and other named details (favourite team, GP surgery...), memories that match the message, the last few messages, and what Ronnie last looked up.
2. **Plan** (one LLM call, JSON): rewrite the message as a complete question with real dates ("today" becomes "Tuesday 1 December 2026", "what about tomorrow?" after a football question becomes that team on 2 December), allowing for misheard words. Then pick one:
   - **answer**: nothing to look up (chat, or it's in the calendar or memories);
   - **ask**: a detail is missing ("Which team do you support?"). Ronnie asks, remembers the answer, and comes back to the original question;
   - **look up**: weather for a place the model names (anywhere: "Los Angeles"; for a country it picks the main city; for "here" it uses their town), or a web search with one precise, dated query and one broad query (the place is added if the question names one).

   The model's choices stand. Code only removes what isn't allowed: unknown detail names, details the person's words don't support, their name in a search, and asking the same question twice in a row. The only thing it fills in is a place for the weather (their town, or a question asking for it).
3. **Review** (at most once): if the results don't answer the question for the right date, one more search with better queries. Never more, so there's no long silence.
4. **Answer** from the results only. Each result shows its publication date, and Ronnie is told which day was asked about, so an old page saying "today" isn't taken as today.

With OpenAI the planner sees **every** turn, so "Yes, check" after Ronnie offered to look something up works. To avoid slowing down ordinary chat, the normal reply is started at the same time as the plan and used when no lookup is needed. Ollama answers one request at a time, so with Ollama ordinary chat skips the planner (it still runs for questions, answers to Ronnie's questions, and follow-ups to a lookup or an offer). If the planning call fails, or `LOOKUP_PLANNER=keywords`, the keyword rules in `backend/app/lookup.py` decide instead. To watch it think: `docker compose logs -f backend | Select-String Agent`, or `python -m app.agent` (see the CLI table).

- **Weather:** Open-Meteo, for the user's town (today and the next two days).
- **Everything else:** [Tavily](https://tavily.com), a search API built for AI apps. The precise query uses its news mode with a date range around the day asked about; the broad query searches the whole web (fixture lists live on undated club pages). Tavily's one-line "answer" is not used: it has no date and once called a four-day-old match "today". Without an account, use the self-hosted [SearXNG](https://docs.searxng.org) service instead (`SEARCH_PROVIDER=searxng`, `docker compose --profile searxng up -d`).
- **Named details:** what Ronnie can know by name is a fixed list (`DETAILS` in `agent.py`: town, country, favourite team, favourite sport, GP surgery, pharmacy, place of worship). The model can only propose values; code saves one only if the person's own words contain it, or sound like it ("I live in Troll Hetan" supports Trollhättan: letters at least 75% alike, for names of 6 letters or more). The model's correct spelling is what gets saved. Town and country are on the profile (and in **About them**), the rest in the `details` table. Details are also picked up from ordinary chat by the background note-taking.
- **Privacy:** only the topic is sent (names and filler words removed), plus the town for local questions. Never the conversation. With Tavily the query leaves the device; with SearXNG it goes to the search engines SearXNG asks.
- **Location:** the caregiver can set the town in **About them** on the dashboard. If it isn't set and a question needs it, Ronnie asks which town and says why, then answers the original question.
- **No invented abilities:** Ronnie is told what the app can really do. Sentences promising anything else ("I'll call the surgery", "I've saved that" when nothing was asked) are removed from the reply.

## Monitoring

Every LLM call, transcription, spoken sentence, lookup and whole turn is recorded as one row in a small SQLite file (`backend/app/metrics.py`; in Docker the `metrics-data` volume). Only numbers and labels are stored, never what anyone said.

| Recorded | What you learn |
|---|---|
| **LLM calls**, labelled by purpose: `planner`, `reply`, `speculative` (reply written while planning), `review` (second search), `extraction` (note-taking), `name`, `prime` | How many calls each turn makes and why; tokens in (and how many were cached), out and hidden reasoning; estimated cost; time to first token; failures; replies stopped part-way |
| **Early replies**: used or dropped | How often the reply written while planning was wasted |
| **Speech-to-text**: time, audio length, confidence, no-speech, decision (`reply`, `woke`, `ignored`, `noise`, `clarify`) | Speed of the Whisper model; how often background speech is heard and ignored |
| **Text-to-speech**: time and length of each sentence | Piper speed |
| **Lookups**: tool, time, results, failures | Search and weather speed; Tavily credits used |
| **Turns**: total and each stage (`stt`, `llm_first_sentence`, `first_audio_sent`) | Where a slow reply spent its time |

**In the terminal:** `docker compose exec backend python -m app.metrics --hours 1`.

**In Grafana** (optional, about 200 MB of memory):

```
docker compose --profile monitoring up -d
```

Open http://localhost:3000 and log in as `admin` with `GRAFANA_PASSWORD` from `.env`. The **Ronnie** dashboard shows:
- cost, calls per turn, turn time, time to first audio, % of speech ignored, % of early replies used
- LLM calls by purpose and tokens over time
- latency of each stage
- the confidence of every utterance (answered vs ignored)
- the slowest turns and lookups

Grafana reads the metrics file read-only and never sees the main database.

Cost needs `LLM_PRICE_INPUT`, `LLM_PRICE_CACHED` and `LLM_PRICE_OUTPUT` in `.env`, from your provider's pricing page. With Ollama the cost is 0.

## Questionnaire delivery

The model never words the questionnaire items. It replies to the user as usual (told not to end with a question), then the app adds a short lead-in ("Can I ask you something? I like getting to know you better.") and the item in its fixed wording, so every participant hears the same question. Items are skipped when the user is asking something, upset, or correcting Ronnie. After an answer, Ronnie is asked to respond to it warmly instead of "Got it".

## How it works

- **Onboarding:** five friendly questions: name, important people, daily routine, interests, and whether they like long or short chats.
- **Each turn:**
  1. A safety screen runs first. Emergencies get a fixed reply, written in advance, plus a dashboard alert.
  2. The system prompt is built from the persona, the tone policy, relevant memories and today's reminders.
  3. The reply is streamed one sentence at a time, and each sentence is turned into speech while the next is generated.
- **After each turn,** a background JSON-mode LLM call extracts memories, reminders, meals, mood, and the score for any questionnaire item that was asked.
- **Personality questions:** items from the TIPI and UCLA-3 questionnaires are drip-fed. That means at most 2 a day, only after a few turns of conversation, and never right after a safety alert.
- **Study conditions:** the `adaptive` and `control` conditions can be switched from the caregiver dashboard (Research settings).
- **Privacy:** conversation transcripts are only visible to the caregiver if the user turns that on in Settings.
