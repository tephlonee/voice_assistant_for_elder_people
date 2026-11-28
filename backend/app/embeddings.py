"""Text embeddings for memory retrieval, from a small model served by Ollama (nomic-embed-text by default).

Vectors are unit-length float32, so cosine similarity is a dot product. nomic-embed-text expects a task
prefix ("search_query: " for what the user just said, "search_document: " for stored memories); other
models are used without one.
"""
from __future__ import annotations

import logging

import httpx
import numpy as np

log = logging.getLogger(__name__)

PREFIXES = {"nomic-embed-text": ("search_query: ", "search_document: ")}


class OllamaEmbedder:
    def __init__(self, base_url: str, model: str, timeout: float = 30.0, keep_alive: str = "24h"):
        self.model = model
        self.keep_alive = keep_alive
        self._client = httpx.AsyncClient(base_url=base_url, timeout=timeout)  # reused: new connections are slow
        self._query_prefix, self._doc_prefix = PREFIXES.get(model.split(":")[0], ("", ""))

    async def _embed(self, texts: list[str]) -> np.ndarray:
        r = await self._client.post("/api/embed", json={"model": self.model, "input": texts,
                                                        "keep_alive": self.keep_alive})
        r.raise_for_status()
        v = np.asarray(r.json()["embeddings"], dtype=np.float32)
        return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9)

    async def embed_query(self, text: str) -> np.ndarray:
        return (await self._embed([self._query_prefix + text]))[0]

    async def embed_documents(self, texts: list[str]) -> np.ndarray:
        return await self._embed([self._doc_prefix + t for t in texts])

    async def aclose(self) -> None:
        await self._client.aclose()


def to_blob(vec: np.ndarray) -> bytes:
    return np.asarray(vec, dtype=np.float32).tobytes()


def from_blob(blob: bytes) -> np.ndarray:
    return np.frombuffer(blob, dtype=np.float32)


def make_embedder(settings) -> OllamaEmbedder | None:
    if settings.embed_provider == "ollama":
        return OllamaEmbedder(settings.embed_url, settings.embed_model)
    if settings.embed_provider == "none":
        return None
    raise RuntimeError(f"Unknown EMBED_PROVIDER {settings.embed_provider!r}; use 'ollama' or 'none'.")


if __name__ == "__main__":
    # Live test from backend/:
    #   python -m app.embeddings "My grandson is coming round" "Johnny's grandson Tom visits on Sunday" "Johnny likes pizza"
    # The first text is the query; the rest are compared with it.
    import argparse
    import asyncio
    import time

    from .config import Settings

    ap = argparse.ArgumentParser(prog="python -m app.embeddings", description="Compare texts by meaning.")
    ap.add_argument("query")
    ap.add_argument("documents", nargs="+")
    args = ap.parse_args()
    s = Settings()

    async def run() -> None:
        emb = OllamaEmbedder(s.embed_url, s.embed_model)
        try:
            docs = await emb.embed_documents(args.documents)
            t0 = time.perf_counter()
            q = await emb.embed_query(args.query)
            print(f"{s.embed_model} via {s.embed_url}: query embedded in {(time.perf_counter() - t0) * 1000:.0f} ms\n")
            sims = docs @ q
            median = float(np.median(sims))
            for doc, sim in sorted(zip(args.documents, sims), key=lambda x: -x[1]):
                used = sim >= s.memory_min_similarity and (len(sims) < 5 or sim - median >= s.memory_min_margin)
                print(f"  {sim:.3f}  {'USED   ' if used else 'skipped'}  {doc}")
        finally:
            await emb.aclose()

    asyncio.run(run())
