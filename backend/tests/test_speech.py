import io
import math
import struct
import wave

import pytest

pytest.importorskip("av")

from app.speech import _word_error_rate, decode_audio  # noqa: E402


def _tone_wav(seconds: float = 1.0, rate: int = 44100) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(rate)
        frames = b"".join(struct.pack("<hh", v, v) for v in
                          (int(8000 * math.sin(2 * math.pi * 440 * i / rate)) for i in range(int(seconds * rate))))
        w.writeframes(frames)
    return buf.getvalue()


def test_decode_audio_resamples_to_16k_mono_float():
    samples = decode_audio(_tone_wav(1.0))
    assert samples.dtype.name == "float32"
    assert abs(len(samples) - 16000) < 400  # 1 s at 16 kHz, mono
    assert 0.1 < float(abs(samples).max()) <= 1.0


def test_word_error_rate():
    assert _word_error_rate("call Sue at ten", "call Sue at ten") == 0
    assert _word_error_rate("call Sue at ten", "call Sue at 10") == 0.25
