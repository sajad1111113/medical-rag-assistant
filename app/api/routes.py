"""REST API endpoints for source governance, PDF documents, ingestion, RAG, and clinical AI."""

import os

from fastapi import APIRouter, File, Form, Header, HTTPException, Response, UploadFile, status
from pydantic import BaseModel

from app.core.config import get_settings
from app.database.sqlite_fts import SQLiteFTStore

from app.ingestion.document_manager import (
    DocumentManager,
    DocumentManagerError,
    DocumentRecord,
    IngestionJobRecord,
    ProcessingStatus,
)
from app.ingestion.pdf_loader import PDFLoader
from app.models.anatomy import ANATOMICAL_REGIONS, AnatomicalRegion
from app.models.clinical import PatientIntake, PreVisitPdfRequest, PreVisitReport, RetrievalQuery
from app.models.source import (
    LicenseStatus,
    MedicalSource,
    MedicalSourceCreate,
    MedicalSourceUpdate,
    SourceSectionInput,
)
from app.processing.text_cleaner import clean_medical_text
from app.services.clinical_ai import ClinicalAIService
from app.services.governance import SourceGovernanceError, SourceGovernanceService
from app.services.ingestion import IngestionService
from app.services.pdf_report import generate_physician_report_pdf
from app.services.retrieval import HybridRetrievalService

# Shared service singletons
governance_service = SourceGovernanceService()
document_manager = DocumentManager(governance_service)
pdf_loader = PDFLoader()
ingestion_service = IngestionService(governance_service)
retrieval_service = HybridRetrievalService(
    governance_service,
    ingestion_service,
    sqlite_store=None if os.getenv("PYTEST_CURRENT_TEST") else SQLiteFTStore(),
)
clinical_ai_service = ClinicalAIService(retrieval_service)

router = APIRouter()


@router.get("/health")
def health_check() -> dict[str, str]:
    """Health check endpoint."""
    return {"status": "ok"}


@router.get("/anatomy/regions", response_model=list[AnatomicalRegion])
def list_anatomical_regions() -> list[AnatomicalRegion]:
    """Return standardized medical anatomical regions for the 3D body avatar."""
    return ANATOMICAL_REGIONS


@router.post("/sources", response_model=MedicalSource, status_code=status.HTTP_201_CREATED)
def register_source(payload: MedicalSourceCreate) -> MedicalSource:
    """Register a medical source with mandatory governance metadata."""
    try:
        return governance_service.register_source(payload)
    except SourceGovernanceError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc


@router.get("/sources", response_model=list[MedicalSource])
def list_sources(operational_only: bool = False) -> list[MedicalSource]:
    """List registered sources, optionally filtered to operational ones."""
    return governance_service.list_sources(operational_only=operational_only)


@router.patch("/sources/{source_id}", response_model=MedicalSource)
def update_source(source_id: str, patch: MedicalSourceUpdate) -> MedicalSource:
    """Update source metadata or active/review status."""
    try:
        return governance_service.update_source(source_id, patch)
    except SourceGovernanceError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc


@router.post("/sources/{source_id}/approve", response_model=MedicalSource)
def approve_source(
    source_id: str,
    license_status: LicenseStatus = LicenseStatus.LICENSED,
) -> MedicalSource:
    """Approve a licensed or open-access source for operational retrieval."""
    try:
        return governance_service.approve_for_operation(source_id, license_status=license_status)
    except SourceGovernanceError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc


@router.post("/sources/{source_id}/deactivate", response_model=MedicalSource)
def deactivate_source(source_id: str) -> MedicalSource:
    """Deactivate a source without deleting audit records."""
    try:
        return governance_service.deactivate_source(source_id)
    except SourceGovernanceError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc


@router.post("/documents/upload", response_model=DocumentRecord, status_code=status.HTTP_201_CREATED)
async def upload_document(
    source_id: str = Form(...),
    file: UploadFile = File(...),
) -> DocumentRecord:
    """Upload a PDF for a licensed source with SHA-256 deduplication."""
    content = await file.read()
    try:
        return document_manager.register_document(
            source_id=source_id,
            filename=file.filename or "document.pdf",
            content=content,
        )
    except (SourceGovernanceError, DocumentManagerError) as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc


@router.get("/documents", response_model=list[DocumentRecord])
def list_documents() -> list[DocumentRecord]:
    """List uploaded medical documents."""
    return document_manager.list_documents()


@router.get("/documents/{document_id}", response_model=DocumentRecord)
def get_document(document_id: str) -> DocumentRecord:
    """Get metadata and processing status of a specific document."""
    try:
        return document_manager.get_document(document_id)
    except DocumentManagerError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc


@router.post("/ingestion/{document_id}", response_model=IngestionJobRecord)
def ingest_pdf_document(
    document_id: str,
    chapter_number: str = "1",
    chapter_title: str = "Extracted PDF Content",
) -> IngestionJobRecord:
    """Extract PDF pages with PyMuPDF, clean text, chunk, and index into RAG."""
    try:
        doc = document_manager.get_document(document_id)
    except DocumentManagerError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc

    job = document_manager.create_job(document_id)
    document_manager.update_status(document_id, ProcessingStatus.PROCESSING)
    try:
        pages = pdf_loader.extract_pages(doc.storage_path)
        sections = [
            SourceSectionInput(
                chapter_number=chapter_number,
                chapter_title=chapter_title,
                page_number=str(p.pdf_page_number),
                content=clean_medical_text(p.text),
            )
            for p in pages
            if len(clean_medical_text(p.text)) >= 20
        ]
        if sections:
            ingestion_service.ingest_sections(doc.source_id, sections)
        document_manager.update_status(
            document_id, ProcessingStatus.INDEXED, total_pages=len(pages)
        )
        return document_manager.complete_job(job.job_id, ProcessingStatus.INDEXED)
    except Exception as exc:
        document_manager.update_status(document_id, ProcessingStatus.FAILED)
        return document_manager.complete_job(
            job.job_id, ProcessingStatus.FAILED, error_message=str(exc)
        )


@router.get("/ingestion/{job_id}", response_model=IngestionJobRecord)
def get_ingestion_job(job_id: str) -> IngestionJobRecord:
    """Get status of a PDF ingestion job."""
    try:
        return document_manager.get_job(job_id)
    except DocumentManagerError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc


@router.post("/sources/{source_id}/ingest")
def ingest_sections(source_id: str, sections: list[SourceSectionInput]) -> dict[str, int | str]:
    """Ingest structured chapter/page sections directly for a licensed source."""
    try:
        chunks = ingestion_service.ingest_sections(source_id, sections)
        return {"source_id": source_id, "chunks_created": len(chunks)}
    except SourceGovernanceError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc


@router.post("/search")
@router.post("/rag/search")
def search_knowledge_base(query: RetrievalQuery) -> dict:
    """Search operational medical knowledge with bilingual RRF hybrid retrieval."""
    expanded, citations = retrieval_service.search(query)
    return {
        "expanded_queries": expanded,
        "count": len(citations),
        "citations": citations,
    }


@router.post("/rag/query")
def rag_query(query: RetrievalQuery) -> dict:
    """Standard Section-14 RAG JSON response grounded strictly in retrieved sources."""
    expanded, citations = retrieval_service.search(query)
    insufficient = len(citations) == 0
    return {
        "query": query.query,
        "expanded_queries": expanded,
        "retrieval_status": "insufficient_evidence" if insufficient else "success",
        "answer": (
            "شواهد کافی در منابع تأییدشده یافت نشد."
            if insufficient
            else f"بر اساس {len(citations)} قطعه بازیابیشده از منابع معتبر: {citations[0].excerpt}"
        ),
        "sources": [
            {
                "book": c.full_title,
                "edition": c.edition,
                "chapter": f"{c.chapter_number}: {c.chapter_title}",
                "page": c.page_number,
                "chunk_id": c.chunk_id,
            }
            for c in citations
        ],
        "evidence_status": "needs_clinician_review",
        "limitations": [] if not insufficient else ["No operational evidence matched query"],
        "conflicting_sources": [],
        "insufficient_evidence": insufficient,
    }


@router.post("/clinical/pre-visit-report", response_model=PreVisitReport)
async def create_pre_visit_report(intake: PatientIntake) -> PreVisitReport:
    """Generate a multi-agent clinical pre-visit report grounded in RAG evidence."""
    return await clinical_ai_service.generate_pre_visit_report(intake)


class MedGemmaEndpointUpdate(BaseModel):
    """Payload to register or clear a live MedGemma 2 Colab/Ollama tunnel URL."""

    base_url: str = ""
    model_name: str = "medgemma2:e4b"


@router.post("/clinical/medgemma-endpoint")
def register_medgemma_endpoint(
    payload: MedGemmaEndpointUpdate,
    x_admin_token: str = Header(default=""),
) -> dict[str, str | bool]:
    """Dynamically register a running MedGemma 2 OpenAI-compatible endpoint (e.g. from Colab)."""
    expected = get_settings().medgemma_admin_token.strip()
    if not expected or x_admin_token.strip() != expected:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Invalid or unconfigured MEDGEMMA_ADMIN_TOKEN.",
        )
    clinical_ai_service.set_medgemma_endpoint(payload.base_url, payload.model_name)
    base, _, model = clinical_ai_service.get_medgemma_config()
    return {
        "medgemma_active": bool(base),
        "base_url": base,
        "model_name": model,
    }


@router.get("/clinical/agents-status")
def get_agents_status() -> dict[str, object]:
    """Return configured clinical AI agents and whether MedGemma 2 is currently attached."""
    s = get_settings()
    med_base, _, med_model = clinical_ai_service.get_medgemma_config()
    return {
        "ai_provider_mode": s.ai_provider_mode,
        "extractor": s.model_1_name,
        "specialist_a": s.model_2_name,
        "specialist_b": s.model_3_name,
        "specialist_b_provider": s.model_3_base_url or s.openai_base_url,
        "auditor": s.model_4_name or s.model_3_name,
        "medgemma_active": bool(med_base),
        "medgemma_model": med_model if med_base else None,
    }


@router.post("/clinical/pre-visit-report/pdf")
async def export_pre_visit_report_pdf(payload: PreVisitPdfRequest) -> Response:
    """Generate a structured, RTL Persian PDF clinical report for the physician."""
    report = payload.report or await clinical_ai_service.generate_pre_visit_report(payload.intake)
    pdf_bytes = await generate_physician_report_pdf(
        intake=payload.intake,
        report=report,
        report_id=payload.report_id,
    )
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={
            "Content-Disposition": 'attachment; filename="physician-previsit-report.pdf"'
        },
    )
