"""CLI script to ingest a governed medical PDF into the RAG knowledge base."""

import argparse
from pathlib import Path

from app.database.local_store import load_knowledge_base, save_knowledge_base
from app.ingestion.pdf_loader import PDFLoader
from app.models.source import (
    Language,
    LicenseStatus,
    MedicalSourceCreate,
    ReviewStatus,
    ScientificValidity,
    SourceSectionInput,
    Specialty,
)
from app.processing.text_cleaner import clean_medical_text
from app.services.governance import SourceGovernanceService
from app.services.ingestion import IngestionService


def ingest_pdf_cli(
    pdf_path: Path,
    source_id: str,
    title: str,
    author_or_publisher: str,
    year: int,
    edition: str,
    language: Language,
    specialty: Specialty,
    max_pages: int | None = None,
) -> None:
    governance = SourceGovernanceService()
    ingestion = IngestionService(governance)
    loader = PDFLoader()

    loaded_src, loaded_chk = load_knowledge_base(governance, ingestion)
    if loaded_src or loaded_chk:
        print(f"Loaded existing knowledge base: {loaded_src} sources, {loaded_chk} chunks.")

    existing_ids = {s.source_id for s in governance.list_sources()}
    if source_id not in existing_ids:
        governance.register_source(
            MedicalSourceCreate(
                source_id=source_id,
                full_title=title,
                author_or_publisher=author_or_publisher,
                publication_year=year,
                edition=edition,
                language=language,
                specialty=specialty,
                scientific_validity=ScientificValidity.TEXTBOOK,
                license_status=LicenseStatus.LICENSED,
                review_status=ReviewStatus.APPROVED,
                is_active=True,
            )
        )
    else:
        print(f"Source {source_id} already registered; appending new chunks.")

    print(f"Extracting pages from {pdf_path}...")
    pages = loader.extract_pages(pdf_path, max_pages=max_pages)
    scanned_count = sum(1 for p in pages if p.is_scanned_candidate)
    print(f"Extracted {len(pages)} pages ({scanned_count} scanned/empty candidates).")

    sections = [
        SourceSectionInput(
            chapter_number=p.chapter_number,
            chapter_title=p.chapter_title,
            page_number=str(p.pdf_page_number),
            content=clean_medical_text(p.text),
        )
        for p in pages
        if len(clean_medical_text(p.text)) >= 30
    ]

    print(f"Chunking and indexing {len(sections)} non-empty pages...")
    chunks = ingestion.ingest_sections(source_id, sections)
    sources_path, chunks_path = save_knowledge_base(governance, ingestion)
    print(
        f"Done! Created {len(chunks)} chunks.\n"
        f"Saved sources -> {sources_path}\n"
        f"Saved chunks  -> {chunks_path}"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ingest a governed medical PDF.")
    parser.add_argument("pdf_path", type=Path)
    parser.add_argument("--source-id", required=True)
    parser.add_argument("--title", required=True)
    parser.add_argument("--publisher", default="McGraw Hill")
    parser.add_argument("--year", type=int, default=2022)
    parser.add_argument("--edition", default="21st Edition")
    parser.add_argument("--language", default="en")
    parser.add_argument("--specialty", default="internal_medicine")
    parser.add_argument("--max-pages", type=int, default=None)
    args = parser.parse_args()

    ingest_pdf_cli(
        pdf_path=args.pdf_path,
        source_id=args.source_id,
        title=args.title,
        author_or_publisher=args.publisher,
        year=args.year,
        edition=args.edition,
        language=Language(args.language),
        specialty=Specialty(args.specialty),
        max_pages=args.max_pages,
    )
