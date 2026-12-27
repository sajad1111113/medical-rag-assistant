"""Vector store abstraction supporting in-memory cosine similarity and pgvector."""

from array import array
import math
from dataclasses import dataclass, field
from typing import Sequence


def cosine_similarity(vec_a: Sequence[float], vec_b: Sequence[float]) -> float:
    """Compute cosine similarity between two equal-length vectors."""
    if not vec_a or not vec_b or len(vec_a) != len(vec_b):
        return 0.0
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


@dataclass
class VectorRecord:
    """Stored vector record with compact float32 array and model provenance."""

    chunk_id: str
    source_id: str
    embedding: Sequence[float]
    embedding_model: str
    embedding_version: str
    metadata: dict = field(default_factory=dict)
    norm: float = 0.0

    def __post_init__(self) -> None:
        if not isinstance(self.embedding, array):
            self.embedding = array("f", self.embedding)
        if self.norm == 0.0 and self.embedding:
            self.norm = math.sqrt(sum(v * v for v in self.embedding))


class InMemoryVectorStore:
    """Fast local vector store with pgvector-compatible interface."""

    def __init__(self) -> None:
        self._records: dict[str, VectorRecord] = {}

    def upsert(self, record: VectorRecord) -> None:
        self._records[record.chunk_id] = record

    def search(
        self,
        query_vector: list[float],
        allowed_source_ids: set[str],
        top_k: int = 30,
    ) -> list[tuple[str, float]]:
        """Return (chunk_id, similarity_score) filtered to allowed operational sources."""
        q_norm = math.sqrt(sum(a * a for a in query_vector))
        if q_norm == 0.0:
            return []
        scored: list[tuple[str, float]] = []
        for rec in self._records.values():
            if rec.source_id not in allowed_source_ids or rec.norm == 0.0:
                continue
            dot = sum(a * b for a, b in zip(query_vector, rec.embedding))
            sim = dot / (q_norm * rec.norm)
            if sim > 0.0:
                scored.append((rec.chunk_id, sim))
        scored.sort(key=lambda item: item[1], reverse=True)
        return scored[:top_k]
