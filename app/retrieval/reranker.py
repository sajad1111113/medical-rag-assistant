"""Medical-aware reranker that promotes clinical prose & chapter matches and demotes bibliography noise."""

import re
from dataclasses import dataclass

from app.models.source import KnowledgeChunk
from app.services.ingestion import normalize_medical_text, tokenize_bilingual

_BIBLIO_PATTERN = re.compile(r"(\bet al\b|\bLancet\b|\bNEJM\b|\bJAMA\b|\bCirculation\b|\d+:\d+,\s*\d{4})")


@dataclass
class RerankCandidate:
    chunk: KnowledgeChunk
    rrf_score: float
    final_score: float = 0.0


class MedicalReranker:
    """Reranks top-N RRF candidates using clinical relevance signals."""

    def rerank(
        self,
        expanded_queries: list[str],
        candidates: list[RerankCandidate],
        top_k: int = 5,
    ) -> list[RerankCandidate]:
        if not candidates:
            return []

        query_terms = set(tokenize_bilingual(" ".join(expanded_queries)))
        lowered_phrases = [
            normalize_medical_text(q).lower()
            for q in expanded_queries
            if len(q.strip()) >= 4
        ]

        reranked: list[RerankCandidate] = []
        for cand in candidates:
            text_norm = normalize_medical_text(cand.chunk.text).lower()
            title_norm = normalize_medical_text(cand.chunk.chapter_title).lower()

            # 1. Base RRF score (scaled)
            score = cand.rrf_score * 100.0

            # 2. Exact phrase match bonus in clinical text
            phrase_hits = sum(1 for p in lowered_phrases if p in text_norm)
            score += phrase_hits * 1.5

            # 3. Chapter title alignment bonus
            title_tokens = set(tokenize_bilingual(title_norm))
            title_overlap = len(query_terms & title_tokens)
            score += title_overlap * 1.2

            # 4. Demote bibliography / reference lists that merely cite journal titles
            biblio_matches = len(_BIBLIO_PATTERN.findall(cand.chunk.text))
            if biblio_matches >= 2:
                score *= 0.45

            reranked.append(
                RerankCandidate(
                    chunk=cand.chunk,
                    rrf_score=cand.rrf_score,
                    final_score=round(score, 4),
                )
            )

        reranked.sort(key=lambda item: item.final_score, reverse=True)
        return reranked[:top_k]
