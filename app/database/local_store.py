"""Local JSONL persistence for governed sources and indexed chunks in data/processed/."""

import json
from pathlib import Path

from app.database.sqlite_fts import DEFAULT_SQLITE_DB, SQLiteFTStore
from app.models.source import KnowledgeChunk, MedicalSource, MedicalSourceCreate, SourceSectionInput
from app.services.governance import SourceGovernanceService
from app.services.ingestion import IngestionService

DEFAULT_PROCESSED_DIR = Path("data/processed")
DEFAULT_SAMPLE_SOURCES = Path("data/sample_sources.json")


def save_knowledge_base(
    governance: SourceGovernanceService,
    ingestion: IngestionService,
    output_dir: Path = DEFAULT_PROCESSED_DIR,
) -> tuple[Path, Path]:
    """Persist registered sources and chunks to JSON/JSONL files."""
    output_dir.mkdir(parents=True, exist_ok=True)
    sources_path = output_dir / "sources.json"
    chunks_path = output_dir / "chunks.jsonl"

    sources_data = [s.model_dump(mode="json") for s in governance.list_sources()]
    sources_path.write_text(
        json.dumps(sources_data, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    with chunks_path.open("w", encoding="utf-8") as fh:
        for chunk in ingestion.chunks:
            fh.write(chunk.model_dump_json() + "\n")

    return sources_path, chunks_path


def load_knowledge_base(
    governance: SourceGovernanceService,
    ingestion: IngestionService,
    input_dir: Path = DEFAULT_PROCESSED_DIR,
) -> tuple[int, int]:
    """Load persisted sources and chunks if present on disk."""
    sources_path = input_dir / "sources.json"
    chunks_path = input_dir / "chunks.jsonl"
    loaded_sources = 0
    loaded_chunks = 0

    if DEFAULT_SQLITE_DB.is_file():
        for src in SQLiteFTStore(DEFAULT_SQLITE_DB).load_sources():
            if src.source_id not in {s.source_id for s in governance.list_sources()}:
                governance._sources[src.source_id] = src
                loaded_sources += 1
        return loaded_sources, loaded_chunks

    if sources_path.exists():
        raw_sources = json.loads(sources_path.read_text(encoding="utf-8"))
        for item in raw_sources:
            src = MedicalSource(**item)
            if src.source_id not in {s.source_id for s in governance.list_sources()}:
                governance._sources[src.source_id] = src
                loaded_sources += 1

    if chunks_path.exists():
        existing_ids = {c.chunk_id for c in ingestion._chunks}
        with chunks_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                chunk = KnowledgeChunk(**json.loads(line))
                if chunk.chunk_id not in existing_ids:
                    ingestion._chunks.append(chunk)
                    existing_ids.add(chunk.chunk_id)
                    loaded_chunks += 1

    return loaded_sources, loaded_chunks


def seed_sample_sources_if_empty(
    governance: SourceGovernanceService,
    ingestion: IngestionService,
    sample_path: Path = DEFAULT_SAMPLE_SOURCES,
) -> int:
    """Seed baseline sample sources when no persisted knowledge base is present."""
    if governance.list_sources() or not sample_path.exists():
        return 0
    items = json.loads(sample_path.read_text(encoding="utf-8"))
    seeded = 0
    for entry in items:
        src = MedicalSourceCreate(**entry["source"])
        governance.register_source(src)
        sections = [SourceSectionInput(**sec) for sec in entry["sections"]]
        ingestion.ingest_sections(src.source_id, sections)
        seeded += 1
    return seeded
