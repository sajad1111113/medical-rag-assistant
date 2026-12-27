"""Embedding service supporting cloud APIs (OpenAI/Gemini) and local deterministic fallback."""

import hashlib
import math
import httpx

from app.core.config import get_settings
from app.services.ingestion import tokenize_bilingual


class EmbeddingService:
    """Generates dense embeddings with model/version provenance."""

    LOCAL_DIM = 128

    def __init__(self, model_name: str | None = None, model_version: str = "v1") -> None:
        self._settings = get_settings()
        self.model_name = model_name or self._settings.embedding_model
        self.model_version = model_version

    def _local_embed(self, text: str) -> list[float]:
        tokens = tokenize_bilingual(text)
        vec = [0.0] * self.LOCAL_DIM
        if not tokens:
            return vec
        for tok in tokens:
            digest = hashlib.blake2b(tok.encode("utf-8"), digest_size=8).digest()
            idx = int.from_bytes(digest[:4], "big") % self.LOCAL_DIM
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            vec[idx] += sign
        norm = math.sqrt(sum(v * v for v in vec))
        return [v / norm for v in vec] if norm > 0.0 else vec

    def _cloud_embed_batch(self, texts: list[str]) -> list[list[float]]:
        """Call OpenAI or Gemini Embeddings API when AI_PROVIDER_MODE=cloud."""
        if self._settings.openai_api_key:
            resp = httpx.post(
                "https://api.openai.com/v1/embeddings",
                headers={"Authorization": f"Bearer {self._settings.openai_api_key}"},
                json={"model": self.model_name, "input": texts},
                timeout=30.0,
            )
            resp.raise_for_status()
            return [item["embedding"] for item in resp.json()["data"]]

        if self._settings.gemini_api_key:
            vectors: list[list[float]] = []
            for text in texts:
                resp = httpx.post(
                    f"https://generativelanguage.googleapis.com/v1beta/models/text-embedding-004:embedContent?key={self._settings.gemini_api_key}",
                    json={"content": {"parts": [{"text": text}]}},
                    timeout=30.0,
                )
                resp.raise_for_status()
                vectors.append(resp.json()["embedding"]["values"])
            return vectors

        return [self._local_embed(t) for t in texts]

    def embed_text(self, text: str) -> list[float]:
        """Embed a single text using cloud provider (only if embedding_provider_mode=cloud) or local fallback."""
        if self._settings.embedding_provider_mode == "cloud":
            return self._cloud_embed_batch([text])[0]
        return self._local_embed(text)

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        """Batch embed multiple chunks."""
        if not texts:
            return []
        if self._settings.embedding_provider_mode == "cloud":
            return self._cloud_embed_batch(texts)
        return [self._local_embed(t) for t in texts]
