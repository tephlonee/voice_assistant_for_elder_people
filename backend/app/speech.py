"""Local speech: faster-whisper for STT, Piper for TTS. Both load lazily so the
server starts quickly and still works (text-only / browser voice) without them."""
from __future__ import annotations

import io
import logging
import math
import threading
import wave
from dataclasses import dataclass
from pathlib import Path

log = logging.getLogger(__name__)


def decode_audio(data: bytes):
    """Decode any container/codec (browser webm/opus, wav, mp3, m4a) to 16 kHz mono float32.

    faster-whisper ships its own decode_audio, but it passes an argument newer PyAV
    releases removed, so we decode with PyAV directly.
    """
    import av
    import numpy as np

    resampler = av.AudioResampler(format="s16", layout="mono", rate=16000)
    chunks = []
    with av.open(io.BytesIO(data), mode="r") as container:
        for frame in container.decode(audio=0):
            for out in resampler.resample(frame):
                chunks.append(out.to_ndarray().reshape(-1))
        for out in resampler.resample(None):  # flush
            chunks.append(out.to_ndarray().reshape(-1))
    if not chunks:
        return np.zeros(0, dtype=np.float32)
    return np.concatenate(chunks).astype(np.float32) / 32768.0


@dataclass
class Transcript:
    text: str
    avg_logprob: float  # mean over segments; closer to 0 = more confident
    no_speech_prob: float

    @property
    def confidence(self) -> float:
        return round(math.exp(self.avg_logprob), 3)


class Transcriber:
    def __init__(self, model_name: str, compute_type: str = "int8", download_root: str | None = None):
        self.model_name = model_name
        self.compute_type = compute_type
        self.download_root = download_root
        self._model = None
        self._lock = threading.Lock()
        self.error: str | None = None

    @property
    def ready(self) -> bool:
        return self._model is not None

    def load(self) -> None:
        try:
            from faster_whisper import WhisperModel

            self._model = WhisperModel(self.model_name, device="cpu", compute_type=self.compute_type,
                                       download_root=self.download_root)
            log.info("Whisper model %s loaded", self.model_name)
        except Exception as e:  # pragma: no cover - depends on local install
            self.error = str(e)
            log.exception("Could not load Whisper model")

    def transcribe(self, audio, prompt: str | None = None) -> Transcript:
        """`audio` is encoded file bytes (webm, wav, mp3...) or a float32 numpy array of 16 kHz mono samples."""
        samples = decode_audio(audio) if isinstance(audio, (bytes, bytearray)) else audio
        with self._lock:  # CTranslate2 model is not safe for concurrent calls here
            segments, _info = self._model.transcribe(
                samples,
                language="en",
                beam_size=5,
                vad_filter=True,
                vad_parameters={"min_silence_duration_ms": 700},
                initial_prompt=prompt,
                condition_on_previous_text=False,
            )
            segments = list(segments)
        if not segments:
            return Transcript("", -10.0, 1.0)
        text = " ".join(s.text.strip() for s in segments).strip()
        total = sum(max(s.end - s.start, 0.01) for s in segments)
        avg = sum(s.avg_logprob * max(s.end - s.start, 0.01) for s in segments) / total
        no_speech = max(s.no_speech_prob for s in segments)
        return Transcript(text, avg, no_speech)


class Speaker:
    def __init__(self, voice_path: Path):
        self.voice_path = voice_path
        self._voice = None
        self._lock = threading.Lock()
        self.error: str | None = None

    @property
    def ready(self) -> bool:
        return self._voice is not None

    def load(self) -> None:
        if not self.voice_path.exists():
            self.error = f"Piper voice not found at {self.voice_path}; using the browser voice instead."
            log.warning(self.error)
            return
        try:
            from piper import PiperVoice

            self._voice = PiperVoice.load(str(self.voice_path))
            log.info("Piper voice loaded")
        except Exception as e:  # pragma: no cover
            self.error = str(e)
            log.exception("Could not load Piper voice")

    def synthesize(self, text: str, speed: float = 0.9) -> bytes | None:
        """Return WAV bytes. speed < 1 is slower (clearer for many older listeners)."""
        if not self._voice:
            return None
        length_scale = 1.0 / max(0.5, min(speed, 1.5))
        buf = io.BytesIO()
        with self._lock, wave.open(buf, "wb") as wav:
            try:  # piper-tts >= 1.3
                from piper import SynthesisConfig

                self._voice.synthesize_wav(text, wav, syn_config=SynthesisConfig(length_scale=length_scale))
            except ImportError:  # piper-tts 1.2
                self._voice.synthesize(text, wav, length_scale=length_scale)
        return buf.getvalue()


def _word_error_rate(reference: str, hypothesis: str) -> float:
    import re

    ref = re.findall(r"[a-z']+", reference.lower())
    hyp = re.findall(r"[a-z']+", hypothesis.lower())
    d = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        prev, d[0] = d[0], i
        for j, h in enumerate(hyp, 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (r != h))
    return d[len(hyp)] / max(len(ref), 1)


def _record_from_mic(seconds: float | None, silence_s: float, max_s: float, device=None):
    """Record 16 kHz mono from the microphone. Stops after `seconds`, or (when None) once speech
    has been followed by `silence_s` of quiet, like the app's talk button. Returns float32 samples."""
    import numpy as np
    import sounddevice as sd

    rate, block = 16000, 1600  # 100 ms blocks
    chunks: list[np.ndarray] = []
    with sd.InputStream(samplerate=rate, channels=1, dtype="float32", blocksize=block, device=device) as stream:
        if seconds:
            for _ in range(int(seconds * rate / block)):
                chunks.append(stream.read(block)[0][:, 0].copy())
            return np.concatenate(chunks)
        # Learn the room's background noise for 0.5 s, then wait for speech.
        noise = float(np.mean([np.sqrt(np.mean(stream.read(block)[0] ** 2)) for _ in range(5)]))
        threshold = max(0.01, noise * 3)
        heard, quiet, elapsed = False, 0.0, 0.0
        while elapsed < max_s:
            data = stream.read(block)[0][:, 0].copy()
            elapsed += 0.1
            loud = float(np.sqrt(np.mean(data ** 2))) > threshold
            if loud and not heard:
                heard = True
                print("  ...hearing you", flush=True)
            if heard:
                chunks.append(data)
                quiet = 0.0 if loud else quiet + 0.1
                if quiet >= silence_s:
                    break
            elif elapsed > 10:
                return None  # nothing said
    return np.concatenate(chunks) if chunks else None


def _save_wav(path: str, samples) -> None:
    import numpy as np

    pcm = (np.clip(samples, -1, 1) * 32767).astype("<i2")
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(pcm.tobytes())


if __name__ == "__main__":
    # Live speech-to-text test from backend/:
    #   python -m app.speech                         speak into the mic, see what Whisper hears (loops)
    #   python -m app.speech --expect "remind me to take my tablets at nine"   also scores accuracy
    #   python -m app.speech --model small.en --save clips/   compare models / keep recordings
    #   python -m app.speech file recording.wav      transcribe an existing file instead
    #   python -m app.speech tts "Hello" -o hello.wav            (text-to-speech check)
    import argparse
    import sys
    import time

    from .config import Settings

    s = Settings()
    ap = argparse.ArgumentParser(prog="python -m app.speech",
                                 description="Live speech-to-text test (microphone by default).")
    ap.add_argument("--model", default=s.whisper_model, help="Whisper model, e.g. tiny.en, base.en, small.en")
    ap.add_argument("--prompt", help="Hint words for Whisper, e.g. names: 'Margaret, Whiskers'")
    ap.add_argument("--expect", help="What you are going to say; prints the word error rate")
    ap.add_argument("--seconds", type=float, help="Record a fixed length instead of stopping on silence")
    ap.add_argument("--silence", type=float, default=1.5, help="Seconds of quiet that end a recording")
    ap.add_argument("--once", action="store_true", help="Record one clip and exit")
    ap.add_argument("--save", metavar="DIR", help="Save every clip as a WAV in this folder")
    ap.add_argument("--device", help="Microphone name or index (see --list-devices)")
    ap.add_argument("--list-devices", action="store_true")
    sub = ap.add_subparsers(dest="cmd")
    p = sub.add_parser("file", help="Transcribe an audio file (wav, mp3, m4a, webm, ...)")
    p.add_argument("audio")
    p = sub.add_parser("tts", help="Text-to-speech: speak text into a WAV file")
    p.add_argument("text")
    p.add_argument("-o", "--out", default="tts_test.wav")
    p.add_argument("--speed", type=float, default=0.9)
    args = ap.parse_args()
    logging.basicConfig(level=logging.WARNING)

    if args.list_devices:
        import sounddevice as sd

        print(sd.query_devices())
        sys.exit()

    if args.cmd == "tts":
        sp = Speaker(s.piper_voice)
        sp.load()
        if not sp.ready:
            sys.exit(f"Piper failed to load: {sp.error}")
        t0 = time.perf_counter()
        wav = sp.synthesize(args.text, args.speed)
        Path(args.out).write_bytes(wav)
        sys.exit(print(f"Wrote {args.out} ({len(wav) / 1024:.0f} KB) in {time.perf_counter() - t0:.2f}s"))

    stt = Transcriber(args.model, s.whisper_compute_type, s.whisper_download_root or None)
    print(f"Loading Whisper '{args.model}' (downloads on first use)...")
    t0 = time.perf_counter()
    stt.load()
    if not stt.ready:
        sys.exit(f"Whisper failed to load: {stt.error}")
    print(f"Loaded in {time.perf_counter() - t0:.1f}s\n")

    def report(audio, seconds_of_audio: float | None) -> None:
        t0 = time.perf_counter()
        r = stt.transcribe(audio, args.prompt)
        took = time.perf_counter() - t0
        repeat = not r.text or r.avg_logprob < s.stt_min_logprob or r.no_speech_prob > s.stt_max_no_speech
        print(f"  Heard:       {r.text!r}")
        print(f"  Confidence:  {r.confidence:.2f}  (avg_logprob {r.avg_logprob:.2f}; app asks to repeat below "
              f"{s.stt_min_logprob})   no-speech {r.no_speech_prob:.2f}")
        if args.expect:
            print(f"  Word error rate vs expected: {_word_error_rate(args.expect, r.text):.0%}")
        speed = f"  ({seconds_of_audio:.1f}s of audio, {took / seconds_of_audio:.2f}x real time)" if seconds_of_audio else ""
        print(f"  Transcribed in {took:.2f}s{speed}")
        print(f"  App would {'ASK YOU TO REPEAT' if repeat else 'accept this'}\n")

    if args.cmd == "file":
        report(Path(args.audio).read_bytes(), None)
        sys.exit()

    device = int(args.device) if args.device and args.device.isdigit() else args.device
    if args.save:
        Path(args.save).mkdir(parents=True, exist_ok=True)
    clip = 0
    try:
        while True:
            if args.expect:
                print(f'Say: "{args.expect}"')
            input("Press Enter, then speak (Ctrl+C to quit)... ")
            print("  Listening" + (f" for {args.seconds:.0f}s" if args.seconds else " (stops when you go quiet)"))
            samples = _record_from_mic(args.seconds, args.silence, 60, device)
            if samples is None:
                print("  Didn't hear anything. Is the right microphone selected? Try --list-devices.\n")
            else:
                if args.save:
                    clip += 1
                    path = str(Path(args.save) / f"clip_{time.strftime('%Y%m%d_%H%M%S')}_{clip}.wav")
                    _save_wav(path, samples)
                    print(f"  Saved {path}")
                report(samples, len(samples) / 16000)
            if args.once:
                break
    except KeyboardInterrupt:
        print()

