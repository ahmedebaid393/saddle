import asyncio
import hashlib
import math
import re
from collections.abc import Sequence
from functools import lru_cache
from typing import Any, Protocol

EMBEDDING_DIMENSION = 384
_TOKEN_PATTERN = re.compile(r"[a-z0-9]+")


class EmbeddingProvider(Protocol):
    """Embedding contract decoupling RAG & guardrails from concrete ML models (DIP)."""

    @property
    def dimension(self) -> int: ...

    def embed_texts(self, texts: Sequence[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


def cosine_similarity(vec_a: Sequence[float], vec_b: Sequence[float]) -> float:
    dot = sum(a * b for a, b in zip(vec_a, vec_b, strict=True))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


class HashEmbedder:
    """Fast, zero-download deterministic 384-dim feature-hashing embedder for CI/unit tests."""

    def __init__(self, dimension: int = EMBEDDING_DIMENSION) -> None:
        self._dimension = dimension

    @property
    def dimension(self) -> int:
        return self._dimension

    def _embed_one(self, text: str) -> list[float]:
        vec = [0.0] * self._dimension
        tokens = _TOKEN_PATTERN.findall(text.lower())
        features = list(tokens)
        for idx in range(len(tokens) - 1):
            features.append(f"{tokens[idx]}_{tokens[idx + 1]}")

        for feat in features:
            digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
            bucket = int.from_bytes(digest[:4], "big") % self._dimension
            sign = 1.0 if digest[4] % 2 == 0 else -1.0
            vec[bucket] += sign

        norm = math.sqrt(sum(v * v for v in vec))
        if norm > 0.0:
            vec = [v / norm for v in vec]
        return vec

    def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        return [self._embed_one(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed_one(text)


class SentenceTransformerEmbedder:
    """Local PyTorch sentence-transformers embedder (default: all-MiniLM-L6-v2, 384 dims)."""

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2") -> None:
        self._model_name = model_name
        self._model: Any = None

    @property
    def dimension(self) -> int:
        return EMBEDDING_DIMENSION

    def _get_model(self) -> Any:
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self._model_name)
        return self._model

    def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        embeddings = self._get_model().encode(
            list(texts),
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        return [row.tolist() for row in embeddings]

    def embed_query(self, text: str) -> list[float]:
        return self.embed_texts([text])[0]


async def aembed_texts(
    embedder: EmbeddingProvider,
    texts: Sequence[str],
) -> list[list[float]]:
    return await asyncio.to_thread(embedder.embed_texts, texts)


async def aembed_query(embedder: EmbeddingProvider, text: str) -> list[float]:
    return await asyncio.to_thread(embedder.embed_query, text)


@lru_cache
def get_default_embedder() -> SentenceTransformerEmbedder:
    return SentenceTransformerEmbedder()
