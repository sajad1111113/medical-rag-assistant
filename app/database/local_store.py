"""Local JSONL persistence for governed sources and indexed chunks in data/processed/."""

import json
from pathlib import Path

from app.models.source import KnowledgeChunk, MedicalSource
from app.services.governance import SourceGovernanceService
from app.services.ingestion import IngestionService

DEFAULT_PROCESSED_DIR = Path("data/processed")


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
