# Companion backend: API, WebSocket voice loop, speech-to-text and text-to-speech (CPU only).
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DEFAULT_TIMEOUT=120

# tzdata: reminders run on local time, set with the TZ environment variable.
RUN apt-get update \
 && apt-get install -y --no-install-recommends tzdata \
 && rm -rf /var/lib/apt/lists/*

RUN useradd --create-home --uid 1000 app \
 && mkdir -p /srv/models/piper /srv/models/whisper /srv/data \
 && chown -R app:app /srv

WORKDIR /srv/backend

# Dependencies first so code changes don't invalidate this layer.
COPY requirements.txt .
RUN pip install --retries 10 -r requirements.txt

USER app

# Text-to-speech voice (Piper).
ARG PIPER_VOICE_NAME=en_US-lessac-medium
RUN python -m piper.download_voices ${PIPER_VOICE_NAME} --download-dir /srv/models/piper

# Speech-to-text model (Whisper), downloaded at build time so the container starts offline.
ARG WHISPER_MODEL=base.en
RUN python -c "from faster_whisper import WhisperModel; WhisperModel('${WHISPER_MODEL}', device='cpu', compute_type='int8', download_root='/srv/models/whisper')"

# Metrics (metrics.py) go in their own volume so Grafana can read them without the main database.
# Made here, owned by the app user, so a new volume starts with the right owner.
RUN mkdir -p /srv/metrics

COPY --chown=app:app app ./app

ENV PIPER_VOICE=/srv/models/piper/${PIPER_VOICE_NAME}.onnx \
    WHISPER_MODEL=${WHISPER_MODEL} \
    WHISPER_DOWNLOAD_ROOT=/srv/models/whisper \
    HF_HUB_OFFLINE=1 \
    DB_PATH=/srv/data/companion.db \
    FRONTEND_DIR=/nonexistent

VOLUME ["/srv/data"]
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/api/health', timeout=4)"

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
