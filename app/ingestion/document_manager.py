"""Document management, SHA-256 deduplication, and processing lifecycle."""

import hashlib
import uuid
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from pydantic import BaseModel, Field

from app.services.governance import SourceGovernanceService


class ProcessingStatus(str, Enum):
    UPLOADED = "uploaded"
    QUEUED = "queued"
    PROCESSING = "processing"
    EXTRACTED = "extracted"
    REVIEWED = "reviewed"
    INDEXED = "indexed"
    FAILED = "failed"
    DEPRECATED = "deprecated"


class DocumentRecord(BaseModel):
    document_id: str
    source_id: str
    filename: str
    file_hash: str
    storage_path: str
    total_pages: int = 0
    processing_status: ProcessingStatus = ProcessingStatus.UPLOADED
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class IngestionJobRecord(BaseModel):
    job_id: str
    document_id: str
    status: ProcessingStatus = ProcessingStatus.QUEUED
    started_at: datetime | None = None
    completed_at: datetime | None = None
    error_message: str | None = None


class DocumentManagerError(ValueError):
    """Raised on duplicate document or invalid lifecycle transition."""


class DocumentManager:
    """Manages PDF registration, SHA-256 deduplication, and ingestion jobs."""

    def __init__(self, governance: SourceGovernanceService, storage_dir: Path | None = None) -> None:
        self._governance = governance
        self._storage_dir = storage_dir or Path("data/raw")
        self._storage_dir.mkdir(parents=True, exist_ok=True)
        self._documents: dict[str, DocumentRecord] = {}
        self._hashes: dict[str, str] = {}
        self._jobs: dict[str, IngestionJobRecord] = {}

    @staticmethod
    def compute_sha256(content: bytes) -> str:
        return hashlib.sha256(content).hexdigest()

    def register_document(self, source_id: str, filename: str, content: bytes) -> DocumentRecord:
        """Validate source license, deduplicate by SHA-256, and store file."""
        self._governance.assert_ingestable(source_id)
        file_hash = self.compute_sha256(content)
        if file_hash in self._hashes:
            existing_id = self._hashes[file_hash]
            raise DocumentManagerError(
                f"Duplicate file detected (SHA-256={file_hash[:12]}...); already registered as '{existing_id}'."
            )

        doc_id = f"DOC-{uuid.uuid4().hex[:10]}"
        safe_name = f"{doc_id}_{Path(filename).name}"
        dest_path = self._storage_dir / safe_name
        dest_path.write_bytes(content)

        record = DocumentRecord(
            document_id=doc_id,
            source_id=source_id,
            filename=filename,
            file_hash=file_hash,
            storage_path=str(dest_path),
            processing_status=ProcessingStatus.UPLOADED,
        )
        self._documents[doc_id] = record
        self._hashes[file_hash] = doc_id
        return record

    def get_document(self, document_id: str) -> DocumentRecord:
        doc = self._documents.get(document_id)
        if not doc:
            raise DocumentManagerError(f"Document '{document_id}' not found.")
        return doc

    def list_documents(self) -> list[DocumentRecord]:
        return list(self._documents.values())

    def update_status(
        self,
        document_id: str,
        status: ProcessingStatus,
        total_pages: int | None = None,
    ) -> DocumentRecord:
        doc = self.get_document(document_id)
        updates: dict = {"processing_status": status}
        if total_pages is not None:
            updates["total_pages"] = total_pages
        updated = doc.model_copy(update=updates)
        self._documents[document_id] = updated
        return updated

    def create_job(self, document_id: str) -> IngestionJobRecord:
        self.get_document(document_id)
        job = IngestionJobRecord(
            job_id=f"JOB-{uuid.uuid4().hex[:10]}",
            document_id=document_id,
            status=ProcessingStatus.QUEUED,
            started_at=datetime.now(timezone.utc),
        )
        self._jobs[job.job_id] = job
        return job

    def complete_job(self, job_id: str, status: ProcessingStatus, error_message: str | None = None) -> IngestionJobRecord:
        job = self._jobs.get(job_id)
        if not job:
            raise DocumentManagerError(f"Job '{job_id}' not found.")
        updated = job.model_copy(
            update={
                "status": status,
                "completed_at": datetime.now(timezone.utc),
                "error_message": error_message,
            }
        )
        self._jobs[job_id] = updated
        return updated

    def get_job(self, job_id: str) -> IngestionJobRecord:
        job = self._jobs.get(job_id)
        if not job:
            raise DocumentManagerError(f"Job '{job_id}' not found.")
        return job
