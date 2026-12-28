"""Bilingual Hybrid Retrieval (Semantic + Keyword + RRF + Reranking) with strict governance."""

import math
from collections import Counter

from app.database.sqlite_fts import SQLiteFTStore
from app.database.vector_store import InMemoryVectorStore, VectorRecord
from app.embeddings.embedding_service import EmbeddingService
from app.models.clinical import EvidenceCitation, RetrievalQuery
from app.models.source import KnowledgeChunk
from app.processing.terminology_mapper import expand_with_terminology
from app.retrieval.reranker import MedicalReranker, RerankCandidate
from app.services.governance import SourceGovernanceService
from app.services.ingestion import IngestionService, tokenize_bilingual


def reciprocal_rank_fusion(
    ranked_lists: list[list[str]],
    k: int = 60,
) -> dict[str, float]:
    """Combine multiple ranked chunk-ID lists using Reciprocal Rank Fusion (RRF)."""
    scores: dict[str, float] = {}
    for ranked in ranked_lists:
        for rank, doc_id in enumerate(ranked, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + (1.0 / (k + rank))
    return scores


class HybridRetrievalService:
    """Combines vector similarity, BM25 keyword search, and RRF over governed chunks."""

    def __init__(
        self,
        governance: SourceGovernanceService,
        ingestion: IngestionService,
        embeddings: EmbeddingService | None = None,
        vector_store: InMemoryVectorStore | None = None,
        reranker: MedicalReranker | None = None,
        sqlite_store: SQLiteFTStore | None = None,
    ) -> None:
        self._governance = governance
        self._ingestion = ingestion
        self._embeddings = embeddings or EmbeddingService()
        self._vector_store = vector_store or InMemoryVectorStore()
        self._reranker = reranker or MedicalReranker()
        self._sqlite_store = sqlite_store
        self._indexed_ids: set[str] = set()
        self._inverted: dict[str, dict[str, int]] = {}

    def _sync_vectors(self) -> None:
        """Ensure all newly ingested chunks are embedded and indexed incrementally."""
        for chunk in self._ingestion.chunks:
            if chunk.chunk_id not in self._indexed_ids:
                vec = self._embeddings.embed_text(chunk.contextual_text)
                self._vector_store.upsert(
                    VectorRecord(
                        chunk_id=chunk.chunk_id,
                        source_id=chunk.source_id,
                        embedding=vec,
                        embedding_model=self._embeddings.model_name,
                        embedding_version=self._embeddings.model_version,
                    )
                )
                for token, count in Counter(chunk.tokens).items():
                    self._inverted.setdefault(token, {})[chunk.chunk_id] = count
                self._indexed_ids.add(chunk.chunk_id)

    def _is_chunk_operational(self, chunk: KnowledgeChunk) -> bool:
        source = self._governance.get_source(chunk.source_id)
        return source.is_operational()

    def search(self, request: RetrievalQuery) -> tuple[list[str], list[EvidenceCitation]]:
        """Run bilingual terminology expansion, semantic + keyword search, RRF fusion, and reranking."""
        self._sync_vectors()
        expanded = expand_with_terminology(request.query)
        combined_query = " ".join(expanded)
        query_tokens = tokenize_bilingual(combined_query)
        if not query_tokens:
            return expanded, []

        candidates: list[RerankCandidate] = []
        if self._sqlite_store and self._sqlite_store.is_available():
            allowed_srcs = {
                s.source_id for s in self._governance.list_sources(operational_only=True)
            }
            fts_hits = self._sqlite_store.search_fts(
                query_tokens=query_tokens,
                allowed_source_ids=allowed_srcs,
                specialties=request.specialties,
                languages=request.languages,
                limit=40,
            )
            if fts_hits:
                max_bm25 = max(score for _, score in fts_hits) or 1.0
                for chunk, bm25_score in fts_hits:
                    candidates.append(
                        RerankCandidate(chunk=chunk, rrf_score=0.03 * (bm25_score / max_bm25))
                    )

        operational_chunks = [
            c for c in self._ingestion.chunks if self._is_chunk_operational(c)
        ]
        if request.specialties:
            allowed_specs = set(request.specialties)
            operational_chunks = [c for c in operational_chunks if c.specialty in allowed_specs]
        if request.languages:
            allowed_langs = set(request.languages)
            operational_chunks = [c for c in operational_chunks if c.language in allowed_langs]

        if not operational_chunks and not candidates:
            return expanded, []

        if operational_chunks:
            chunk_map = {c.chunk_id: c for c in operational_chunks}
            allowed_source_ids = {c.source_id for c in operational_chunks}

            # A. Semantic vector search
            query_vec = self._embeddings.embed_text(combined_query)
            semantic_hits = self._vector_store.search(
                query_vec, allowed_source_ids=allowed_source_ids, top_k=30
            )
            semantic_ranked = [cid for cid, _ in semantic_hits if cid in chunk_map]

            # B. Keyword BM25-style search via incremental inverted index
            doc_count = len(operational_chunks)
            query_token_set = set(query_tokens)
            kw_acc: dict[str, float] = {}
            for token in query_token_set:
                postings = self._inverted.get(token)
                if not postings:
                    continue
                op_postings = [(cid, tf) for cid, tf in postings.items() if cid in chunk_map]
                if not op_postings:
                    continue
                idf = math.log(1.0 + (doc_count / (1.0 + len(op_postings))))
                for cid, tf in op_postings:
                    kw_acc[cid] = kw_acc.get(cid, 0.0) + (1.0 + math.log(tf)) * idf

            keyword_scored = [
                (cid, score / math.sqrt(max(1, len(chunk_map[cid].tokens))))
                for cid, score in kw_acc.items()
            ]
            keyword_scored.sort(key=lambda item: item[1], reverse=True)
            keyword_ranked = [cid for cid, _ in keyword_scored[:30]]

            # C. Reciprocal Rank Fusion (RRF)
            rrf_scores = reciprocal_rank_fusion([semantic_ranked, keyword_ranked])
            keyword_set = set(keyword_ranked)
            fused = [
                (cid, score)
                for cid, score in rrf_scores.items()
                if cid in keyword_set or score >= (1.0 / 62.0)
            ]
            fused.sort(key=lambda item: item[1], reverse=True)
            seen_ids = {cand.chunk.chunk_id for cand in candidates}
            for cid, score in fused[:30]:
                if cid not in seen_ids:
                    candidates.append(RerankCandidate(chunk=chunk_map[cid], rrf_score=score))

        # D. Medical Reranking (top candidates -> top_k)
        reranked = self._reranker.rerank(expanded, candidates[:40], top_k=request.top_k)

        citations = [
            EvidenceCitation(
                chunk_id=item.chunk.chunk_id,
                source_id=item.chunk.source_id,
                full_title=item.chunk.full_title,
                edition=item.chunk.edition,
                language=item.chunk.language,
                specialty=item.chunk.specialty,
                chapter_number=item.chunk.chapter_number,
                chapter_title=item.chunk.chapter_title,
                page_number=item.chunk.page_number,
                score=item.final_score,
                excerpt=item.chunk.text,
            )
            for item in reranked
        ]
        return expanded, citations
