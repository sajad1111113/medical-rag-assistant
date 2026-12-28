"""SQLite FTS5 disk-backed knowledge store for low-RAM production RAG."""

from __future__ import annotations

from datetime import datetime, timezone
import json
import os
import sqlite3
from pathlib import Path

from app.models.source import KnowledgeChunk, Language, MedicalSource, Specialty

DEFAULT_SQLITE_DB = Path("data/processed/knowledge_base.db")


class SQLiteFTStore:
    """Disk-backed FTS5 store that queries tens of thousands of chunks with minimal RAM."""

    def __init__(self, db_path: Path = DEFAULT_SQLITE_DB) -> None:
        self.db_path = db_path

    def is_available(self) -> bool:
        if os.getenv("PYTEST_CURRENT_TEST"):
            return False
        return self.db_path.is_file() and self.db_path.stat().st_size > 0

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        return conn

    def load_sources(self) -> list[MedicalSource]:
        if not self.is_available():
            return []
        with self._connect() as conn:
            rows = conn.execute("SELECT source_json FROM sources").fetchall()
            return [MedicalSource(**json.loads(r["source_json"])) for r in rows]

    def search_fts(
        self,
        query_tokens: list[str],
        allowed_source_ids: set[str],
        specialties: list[Specialty] | None = None,
        languages: list[Language] | None = None,
        limit: int = 40,
    ) -> list[tuple[KnowledgeChunk, float]]:
        """Query FTS5 with OR-joined sanitized tokens and BM25 ranking."""
        if not self.is_available() or not query_tokens or not allowed_source_ids:
            return []

        # Deduplicate tokens and cap at 24 high-signal terms for fast FTS5 OR matching
        seen: set[str] = set()
        clean_terms: list[str] = []
        for tok in query_tokens:
            safe = "".join(ch for ch in tok if ch.isalnum() or ch in ("_", "-"))
            if len(safe) >= 2 and safe not in seen:
                seen.add(safe)
                clean_terms.append(f'"{safe}"')
            if len(clean_terms) >= 24:
                break
        if not clean_terms:
            return []

        fts_expr = " OR ".join(clean_terms)
        src_placeholders = ",".join("?" for _ in allowed_source_ids)
        params: list[object] = [fts_expr, *allowed_source_ids]
        filters = [f"c.source_id IN ({src_placeholders})"]

        if specialties:
            spec_vals = [s.value for s in specialties]
            filters.append(f"c.specialty IN ({','.join('?' for _ in spec_vals)})")
            params.extend(spec_vals)
        if languages:
            lang_vals = [l.value for l in languages]
            filters.append(f"c.language IN ({','.join('?' for _ in lang_vals)})")
            params.extend(lang_vals)

        params.append(limit)
        sql = f"""
            SELECT c.chunk_id, c.source_id, c.full_title, c.edition, c.language,
                   c.specialty, c.chapter_number, c.chapter_title, c.page_number,
                   c.text, c.contextual_text, bm25(chunks_fts) AS rank_score
            FROM chunks_fts
            JOIN chunks c ON chunks_fts.rowid = c.id
            WHERE chunks_fts MATCH ? AND {' AND '.join(filters)}
            ORDER BY rank_score
            LIMIT ?
        """
        with self._connect() as conn:
            src_rows = conn.execute("SELECT source_id, source_json FROM sources").fetchall()
            src_map = {
                sr["source_id"]: MedicalSource(**json.loads(sr["source_json"]))
                for sr in src_rows
            }
            rows = conn.execute(sql, params).fetchall()

        results: list[tuple[KnowledgeChunk, float]] = []
        for r in rows:
            src = src_map.get(r["source_id"])
            if src is None:
                continue
            chunk = KnowledgeChunk(
                chunk_id=r["chunk_id"],
                source_id=r["source_id"],
                full_title=r["full_title"],
                author_or_publisher=src.author_or_publisher,
                publication_year=src.publication_year,
                edition=r["edition"],
                language=Language(r["language"]),
                specialty=Specialty(r["specialty"]),
                scientific_validity=src.scientific_validity,
                license_status=src.license_status,
                review_status=src.review_status,
                is_active=src.is_active,
                ingested_at=getattr(src, "created_at", None) or datetime.now(timezone.utc),
                chapter_number=r["chapter_number"],
                chapter_title=r["chapter_title"],
                page_number=r["page_number"],
                text=r["text"],
                contextual_text=r["contextual_text"],
                tokens=[],
            )
            # bm25() in SQLite FTS5 is negative (more negative = better match)
            score = max(0.001, -float(r["rank_score"]))
            results.append((chunk, score))
        return results
