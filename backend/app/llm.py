"""LLM providers. The engine only depends on the LLMProvider protocol, so a cloud
model can be swapped in later for comparison."""
from __future__ import annotations

import json
import logging
from typing import Any, AsyncIterator, Protocol

import httpx

log = logging.getLogger(__name__)

Message = dict[str, str]


class LLMProvider(Protocol):
    def stream_chat(self, messages: list[Message]) -> AsyncIterator[str]: ...

    async def json_chat(self, messages: list[Message], schema: dict[str, Any] | None = None) -> dict[str, Any]: ...


class OllamaProvider:
    def __init__(self, base_url: str, model: str, timeout: float = 180.0, keep_alive: str = "24h"):
        self.model = model
        self.keep_alive = keep_alive
        self._client = httpx.AsyncClient(base_url=base_url, timeout=timeout)
        # Ollama's timing breakdown for the most recent call (seconds / token counts).
        self.last_stats: dict[str, float] = {}

    def _record_stats(self, chunk: dict[str, Any]) -> None:
        ns = 1e9
        self.last_stats = {
            "load_s": chunk.get("load_duration", 0) / ns,
            "prompt_tokens": chunk.get("prompt_eval_count", 0),
            "prompt_s": chunk.get("prompt_eval_duration", 0) / ns,
            "output_tokens": chunk.get("eval_count", 0),
            "output_s": chunk.get("eval_duration", 0) / ns,
        }

    async def stream_chat(self, messages: list[Message]) -> AsyncIterator[str]:
        payload = {
            "model": self.model,
            "messages": messages,
            "stream": True,
            "keep_alive": self.keep_alive,
            "options": {"temperature": 0.7, "num_ctx": 4096, "num_predict": 220},
        }
        async with self._client.stream("POST", "/api/chat", json=payload) as r:
            r.raise_for_status()
            async for line in r.aiter_lines():
                if not line:
                    continue
                chunk = json.loads(line)
                if "error" in chunk:
                    raise RuntimeError(chunk["error"])
                content = chunk.get("message", {}).get("content", "")
                if content:
                    yield content
                if chunk.get("done"):
                    self._record_stats(chunk)
                    break

    async def json_chat(self, messages: list[Message], schema: dict[str, Any] | None = None) -> dict[str, Any]:
        # With a JSON schema, Ollama's structured outputs force the reply into that exact shape.
        # Streamed even though we want the whole answer: if this call is cancelled (the user started
        # talking), closing the stream makes Ollama stop generating at once. A non-streamed request
        # keeps Ollama busy until the full answer is done, delaying the user's reply by seconds.
        payload = {
            "model": self.model,
            "messages": messages,
            "stream": True,
            "format": schema or "json",
            "keep_alive": self.keep_alive,
            "options": {"temperature": 0, "num_ctx": 4096, "num_predict": 320},
        }
        parts: list[str] = []
        async with self._client.stream("POST", "/api/chat", json=payload) as r:
            r.raise_for_status()
            async for line in r.aiter_lines():
                if not line:
                    continue
                chunk = json.loads(line)
                if "error" in chunk:
                    raise RuntimeError(chunk["error"])
                parts.append(chunk.get("message", {}).get("content", ""))
                if chunk.get("done"):
                    self._record_stats(chunk)
                    break
        content = "".join(parts)
        try:
            data = json.loads(content)
        except json.JSONDecodeError:
            log.warning("LLM returned invalid JSON: %r", content[:200])
            return {}
        return data if isinstance(data, dict) else {}

    async def prime(self, messages: list[Message]) -> None:
        """Pre-read a prompt into Ollama's cache (generates 1 token), so the next real call that starts
        with the same messages only has to read what's new."""
        r = await self._client.post("/api/chat", json={
            "model": self.model, "messages": messages, "stream": False, "keep_alive": self.keep_alive,
            "options": {"num_predict": 1, "num_ctx": 4096},
        })
        r.raise_for_status()

    async def warmup(self) -> None:
        """Load the model into memory so the first real reply isn't slow."""
        # Same num_ctx as real calls: a different context size would force Ollama to reload the model.
        r = await self._client.post(
            "/api/generate",
            json={"model": self.model, "prompt": "Hi", "stream": False, "keep_alive": self.keep_alive,
                  "options": {"num_predict": 1, "num_ctx": 4096}},
        )
        r.raise_for_status()

    async def aclose(self) -> None:
        await self._client.aclose()


def _is_reasoning_model(model: str) -> bool:
    """o-series and gpt-5 models reject `temperature` and spend tokens on hidden reasoning."""
    m = model.lower()
    return m.startswith(("o1", "o3", "o4", "gpt-5" , "gpt-6-luna"))


class OpenAIProvider:
    """OpenAI Chat Completions. Works with any OpenAI-compatible server via base_url."""

    def __init__(self, api_key: str, model: str, base_url: str | None = None, timeout: float = 60.0, client=None):
        if client is None:
            from openai import AsyncOpenAI

            client = AsyncOpenAI(api_key=api_key, base_url="https://api.openai.com/v1" or None, timeout=timeout)
        self._client = client
        self.model = model
        self.last_stats: dict[str, float] = {}  # OpenAI doesn't report a timing breakdown

    def _params(self, temperature: float, max_tokens: int | None) -> dict[str, Any]:
        if _is_reasoning_model(self.model):
            return {}
        params: dict[str, Any] = {"temperature": temperature}
        if max_tokens:
            params["max_completion_tokens"] = max_tokens
        return params

    async def stream_chat(self, messages: list[Message]) -> AsyncIterator[str]:
        stream = await self._client.chat.completions.create(
            model=self.model, messages=messages, stream=True, **self._params(0.7, 300)
        )
        async for chunk in stream:
            if chunk.choices and chunk.choices[0].delta.content:
                yield chunk.choices[0].delta.content

    async def json_chat(self, messages: list[Message], schema: dict[str, Any] | None = None) -> dict[str, Any]:
        # The schema is described in the prompt; plain JSON mode is used because OpenAI's strict schema
        # mode needs every property required and additionalProperties false.
        # JSON mode requires the word "JSON" somewhere in the messages; all our prompts include it.
        r = await self._client.chat.completions.create(
            model=self.model, messages=messages, response_format={"type": "json_object"}, **self._params(0, None)
        )
        content = r.choices[0].message.content or ""
        try:
            data = json.loads(content)
        except json.JSONDecodeError:
            log.warning("LLM returned invalid JSON: %r", content[:200])
            return {}
        return data if isinstance(data, dict) else {}

    async def prime(self, messages: list[Message]) -> None:
        """OpenAI caches prompts automatically; nothing to do."""

    async def warmup(self) -> None:
        """Nothing to load; listing models just verifies the key works."""
        await self._client.models.retrieve(self.model)

    async def aclose(self) -> None:
        await self._client.close()


def make_provider(settings) -> OllamaProvider | OpenAIProvider:
    if settings.llm_provider == "openai":
        if not settings.openai_api_key:
            raise RuntimeError("LLM_PROVIDER=openai but OPENAI_API_KEY is not set.")
        return OpenAIProvider(settings.openai_api_key, settings.openai_model , base_url="https://openai.com")
    if settings.llm_provider == "ollama":
        return OllamaProvider(settings.ollama_url, settings.llm_model, keep_alive=settings.ollama_keep_alive)
    raise RuntimeError(f"Unknown LLM_PROVIDER {settings.llm_provider!r}; use 'ollama' or 'openai'.")


if __name__ == "__main__":
    # Live test from backend/:
    #   python -m app.llm "Tell me a fun fact about gardening"
    #   python -m app.llm --provider openai                      (interactive chat)
    #   python -m app.llm --json "Extract JSON with key 'mood' from: I feel great today"
    import argparse
    import asyncio
    import dataclasses
    import sys
    import time

    from .config import Settings

    ap = argparse.ArgumentParser(prog="python -m app.llm", description="Talk to the configured LLM directly.")
    ap.add_argument("prompt", nargs="?", help="Single prompt; omit for an interactive chat")
    ap.add_argument("--provider", choices=["ollama", "openai"])
    ap.add_argument("--model", help="Overrides LLM_MODEL / OPENAI_MODEL")
    ap.add_argument("--system", default="You are a warm, patient companion for an older adult. Keep replies short.")
    ap.add_argument("--json", action="store_true", help="Use JSON mode (json_chat) instead of streaming")
    args = ap.parse_args()

    s = Settings()
    if args.provider:
        s = dataclasses.replace(s, llm_provider=args.provider)
    if args.model:
        s = dataclasses.replace(s, **({"openai_model": args.model} if s.llm_provider == "openai" else {"llm_model": args.model}))

    async def run() -> None:
        try:
            llm = make_provider(s)
        except RuntimeError as e:
            sys.exit(str(e))
        print(f"Provider: {s.llm_provider}  Model: {s.active_model}\n")
        history: list[Message] = [{"role": "system", "content": args.system}]
        try:
            while True:
                text = args.prompt or await asyncio.to_thread(input, "You: ")
                if text.strip().lower() in ("", "quit", "exit"):
                    break
                history.append({"role": "user", "content": text})
                t0 = time.perf_counter()
                if args.json:
                    data = await llm.json_chat(history)
                    print(json.dumps(data, indent=2))
                    reply = json.dumps(data)
                else:
                    print("Bot: ", end="", flush=True)
                    first, parts = None, []
                    async for chunk in llm.stream_chat(history):
                        first = first or time.perf_counter() - t0
                        parts.append(chunk)
                        print(chunk, end="", flush=True)
                    reply = "".join(parts)
                    print(f"\n   (first token {first or 0:.2f}s)", end="")
                print(f"  [total {time.perf_counter() - t0:.2f}s]\n")
                history.append({"role": "assistant", "content": reply})
                if args.prompt:
                    break
        finally:
            await llm.aclose()

    asyncio.run(run())
