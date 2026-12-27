"""Clinical intake, 3D avatar symptom mapping, RAG evidence, and tri-model analysis schemas."""

from typing import Optional
from pydantic import BaseModel, Field

from app.models.source import Language, Specialty


class AvatarSymptomLocation(BaseModel):
    """Pain or symptom location mapped from the 3D human body avatar."""

    body_region: str = Field(..., description="e.g. chest_substernal, abdomen_rlq")
    side: Optional[str] = Field(default=None, description="left, right, bilateral, central")
    severity_1_to_10: Optional[int] = Field(default=None, ge=1, le=10)
    character: Optional[str] = Field(default=None, description="e.g. crushing, sharp, burning")


class PatientIntake(BaseModel):
    """Structured patient intake payload (PII-free for AI processing)."""

    age: int = Field(..., ge=0, le=120)
    sex: str = Field(..., pattern="^(male|female|other)$")
    chief_complaint: str = Field(..., min_length=2)
    history_of_present_illness: str = Field(..., min_length=5)
    avatar_locations: list[AvatarSymptomLocation] = Field(default_factory=list)
    past_medical_history: list[str] = Field(default_factory=list)
    current_medications: list[str] = Field(default_factory=list)
    allergies: list[str] = Field(default_factory=list)
    preferred_specialties: list[Specialty] = Field(default_factory=list)


class RetrievalQuery(BaseModel):
    """Direct RAG search request."""

    query: str = Field(..., min_length=2)
    top_k: int = Field(default=5, ge=1, le=20)
    specialties: list[Specialty] = Field(default_factory=list)
    languages: list[Language] = Field(default_factory=list)


class EvidenceCitation(BaseModel):
    """Traceable medical evidence returned by the RAG engine."""

    chunk_id: str
    source_id: str
    full_title: str
    edition: str
    language: Language
    specialty: Specialty
    chapter_number: str
    chapter_title: str
    page_number: str
    score: float
    excerpt: str


class ModelClinicalOpinion(BaseModel):
    """Structured output from a single AI model in the 3-model ensemble."""

    model_name: str
    role: str
    differential_diagnoses: list[str]
    recommended_questions: list[str]
    recommended_workup: list[str]
    red_flags: list[str]
    cited_chunk_ids: list[str]
    summary: str


class PreVisitReport(BaseModel):
    """Comprehensive pre-visit clinical decision support report for the physician."""

    clinical_disclaimer: str = (
        "هشدار ایمنی بالینی: این گزارش صرفاً پشتیبان تصمیم‌گیری پزشک است و نباید به‌تنهایی "
        "به‌عنوان تشخیص قطعی یا تجویز مستقل استفاده شود. تصمیم نهایی با پزشک است."
    )
    expanded_queries: list[str]
    retrieved_evidence: list[EvidenceCitation]
    model_opinions: list[ModelClinicalOpinion]
    consensus_differentials: list[str]
    diagnostic_conflicts: list[str] = Field(default_factory=list)
    aggregated_red_flags: list[str]
    drug_interaction_notice: str
    potential_medications: list[str] = Field(default_factory=list)
    clinical_conclusion: str = ""


class PreVisitPdfRequest(BaseModel):
    """Request payload to export a structured RTL Persian physician PDF report."""

    intake: PatientIntake
    report: Optional[PreVisitReport] = None
    report_id: Optional[str] = None
