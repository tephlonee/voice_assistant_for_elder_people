from __future__ import annotations

from types import SimpleNamespace

import pytest

from app.config import Settings
from app.llm import OllamaProvider, OpenAIProvider, make_provider


class FakeCompletions:
    def __init__(self):
        self.calls = []

    async def create(self, **kwargs):
        self.calls.append(kwargs)
        if kwargs.get("stream"):
            async def gen():
                for piece in ["Hello ", "there.", None]:
                    yield SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content=piece))])
            return gen()
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content='{"mood": "positive"}'))])


def fake_client():
    completions = FakeCompletions()
    return SimpleNamespace(chat=SimpleNamespace(completions=completions)), completions


async def test_openai_stream_and_json():
    client, completions = fake_client()
    p = OpenAIProvider("key", "gpt-4.1-mini", client=client)
    assert "".join([c async for c in p.stream_chat([{"role": "user", "content": "hi"}])]) == "Hello there."
    assert await p.json_chat([{"role": "user", "content": "JSON please"}]) == {"mood": "positive"}
    assert completions.calls[0]["temperature"] == 0.7
    assert completions.calls[1]["response_format"] == {"type": "json_object"}


async def test_reasoning_models_omit_temperature():
    client, completions = fake_client()
    p = OpenAIProvider("key", "gpt-5-mini", client=client)
    await p.json_chat([{"role": "user", "content": "JSON"}])
    assert "temperature" not in completions.calls[0]


def test_make_provider(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "ollama")
    assert isinstance(make_provider(Settings()), OllamaProvider)
    monkeypatch.setenv("LLM_PROVIDER", "openai")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(RuntimeError):
        make_provider(Settings())
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    p = make_provider(Settings())
    assert isinstance(p, OpenAIProvider) and Settings().active_model == "gpt-4.1-mini"
