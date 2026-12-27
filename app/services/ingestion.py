"""Medical-aware bilingual document chunking and ingestion pipeline."""

import re
import uuid

from app.core.config import get_settings
from app.models.source import KnowledgeChunk, SourceSectionInput
from app.services.governance import SourceGovernanceService


def normalize_medical_text(text: str) -> str:
    """Normalize Persian/Arabic characters and whitespace for consistent indexing."""
    normalized = text.replace("ي", "ی").replace("ك", "ک").replace("\u200c", " ")
    return re.sub(r"\s+", " ", normalized).strip()


def tokenize_bilingual(text: str) -> list[str]:
    """Tokenize Persian and English medical terms, preserving alphanumeric tokens."""
    normalized = normalize_medical_text(text).lower()
    return re.findall(r"[a-z0-9\u0600-\u06ff]+", normalized)


def chunk_text(text: str, max_chars: int, overlap_chars: int) -> list[str]:
    """Split text into overlapping chunks without breaking words."""
    clean_text = text.strip()
    if len(clean_text) <= max_chars:
        return [clean_text]

    chunks: list[str] = []
    start = 0
    step = max(1, max_chars - overlap_chars)
    while start < len(clean_text):
        end = min(len(clean_text), start + max_chars)
        if end < len(clean_text):
            last_space = clean_text.rfind(" ", start, end)
            if last_space > start + max_chars // 2:
                end = last_space
        chunk = clean_text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(clean_text):
            break
        start += step
    return chunks


class IngestionService:
    """Validates source governance and indexes medical sections into chunks."""

    def __init__(self, governance: SourceGovernanceService) -> None:
        self._governance = governance
        self._chunks: list[KnowledgeChunk] = []
        self._settings = get_settings()

    @property
    def chunks(self) -> list[KnowledgeChunk]:
        """Return all indexed chunks."""
        return list(self._chunks)

    def ingest_sections(
        self,
        source_id: str,
        sections: list[SourceSectionInput],
    ) -> list[KnowledgeChunk]:
        """Validate source license/registration and create governed knowledge chunks."""
        source = self._governance.assert_ingestable(source_id)
        created: list[KnowledgeChunk] = []

        for section in sections:
            text_parts = chunk_text(
                section.content,
                max_chars=self._settings.chunk_size_chars,
                overlap_chars=self._settings.chunk_overlap_chars,
            )
            for part in text_parts:
                header = (
                    f"[{source.full_title} ({source.edition}) | "
                    f"Ch. {section.chapter_number}: {section.chapter_title} | "
                    f"p. {section.page_number}]"
                )
                contextual = f"{header}\n{part}"
                chunk = KnowledgeChunk(
                    chunk_id=f"CHK-{uuid.uuid4().hex[:10]}",
                    source_id=source.source_id,
                    full_title=source.full_title,
                    author_or_publisher=source.author_or_publisher,
                    publication_year=source.publication_year,
                    edition=source.edition,
                    language=source.language,
                    specialty=source.specialty,
                    chapter_number=section.chapter_number,
                    chapter_title=section.chapter_title,
                    page_number=section.page_number,
                    ingested_at=source.ingested_at,
                    scientific_validity=source.scientific_validity,
                    license_status=source.license_status,
                    review_status=source.review_status,
                    is_active=source.is_active,
                    text=part,
                    contextual_text=contextual,
                    tokens=tokenize_bilingual(contextual),
                )
                self._chunks.append(chunk)
                created.append(chunk)

        return created
