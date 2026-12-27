"""Source governance, metadata, and knowledge chunk schemas."""

from datetime import datetime, timezone
from enum import Enum
from typing import Optional
from pydantic import BaseModel, Field


class Language(str, Enum):
    FA = "fa"
    EN = "en"


class Specialty(str, Enum):
    INTERNAL_MEDICINE = "internal_medicine"
    SURGERY = "surgery"
    CARDIOLOGY = "cardiology"
    PHARMACOLOGY = "pharmacology"
    GUIDELINE = "guideline"
    GENERAL = "general"


class ScientificValidity(str, Enum):
    TEXTBOOK = "textbook"
    GUIDELINE = "guideline"
    PEER_REVIEWED = "peer_reviewed"
    PENDING_REVIEW = "pending_review"


class LicenseStatus(str, Enum):
    LICENSED = "licensed"
    OPEN_ACCESS = "open_access"
    RESTRICTED = "restricted"
    UNLICENSED = "unlicensed"


class ReviewStatus(str, Enum):
    PENDING = "pending"
    APPROVED = "approved"
    REJECTED = "rejected"


class MedicalSourceCreate(BaseModel):
    """Required metadata before any medical source can enter the knowledge base."""

    source_id: str = Field(..., min_length=3, description="Unique source identifier")
    full_title: str = Field(..., min_length=2, description="Full book or guideline title")
    author_or_publisher: str = Field(..., min_length=2)
    publication_year: int = Field(..., ge=1300, le=2100)
    edition: str = Field(..., min_length=1, description="Exact edition number or label")
    language: Language
    specialty: Specialty
    scientific_validity: ScientificValidity = ScientificValidity.TEXTBOOK
    license_status: LicenseStatus = LicenseStatus.UNLICENSED
    review_status: ReviewStatus = ReviewStatus.PENDING
    is_active: bool = True


class MedicalSource(MedicalSourceCreate):
    """Stored medical source record with lifecycle and audit timestamps."""

    ingested_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    replaced_by_source_id: Optional[str] = None

    def is_operational(self) -> bool:
        """Return True only when the source is licensed, approved, and active."""
        return (
            self.is_active
            and self.review_status == ReviewStatus.APPROVED
            and self.license_status in {LicenseStatus.LICENSED, LicenseStatus.OPEN_ACCESS}
        )


class MedicalSourceUpdate(BaseModel):
    """Partial update payload for source metadata or lifecycle status."""

    full_title: Optional[str] = None
    author_or_publisher: Optional[str] = None
    publication_year: Optional[int] = Field(default=None, ge=1300, le=2100)
    edition: Optional[str] = None
    scientific_validity: Optional[ScientificValidity] = None
    license_status: Optional[LicenseStatus] = None
    review_status: Optional[ReviewStatus] = None
    is_active: Optional[bool] = None


class SourceSectionInput(BaseModel):
    """A chapter/page section belonging to a registered source."""

    chapter_number: str = Field(..., min_length=1)
    chapter_title: str = Field(..., min_length=1)
    page_number: str = Field(..., min_length=1, description="Page or page range, e.g. '1920-1922'")
    content: str = Field(..., min_length=20)


class KnowledgeChunk(BaseModel):
    """Indexed knowledge chunk linked back to its governed source and exact citation."""

    chunk_id: str
    source_id: str
    full_title: str
    author_or_publisher: str
    publication_year: int
    edition: str
    language: Language
    specialty: Specialty
    chapter_number: str
    chapter_title: str
    page_number: str
    ingested_at: datetime
    scientific_validity: ScientificValidity
    license_status: LicenseStatus
    review_status: ReviewStatus
    is_active: bool
    text: str
    contextual_text: str
    tokens: list[str] = Field(default_factory=list)
