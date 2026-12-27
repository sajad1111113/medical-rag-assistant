"""Automated tests for source governance, bilingual RAG retrieval, and 3-model clinical API."""

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.models.clinical import RetrievalQuery
from app.models.source import (
    Language,
    LicenseStatus,
    MedicalSourceCreate,
    ReviewStatus,
    ScientificValidity,
    SourceSectionInput,
    Specialty,
)
from app.services.governance import SourceGovernanceError, SourceGovernanceService
from app.services.ingestion import IngestionService
from app.services.retrieval import HybridRetrievalService

SAMPLE_DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "sample_sources.json"


def _load_sample_bundle(
    governance: SourceGovernanceService,
    ingestion: IngestionService,
) -> None:
    items = json.loads(SAMPLE_DATA_PATH.read_text(encoding="utf-8"))
    for entry in items:
        source = MedicalSourceCreate(**entry["source"])
        governance.register_source(source)
        sections = [SourceSectionInput(**sec) for sec in entry["sections"]]
        ingestion.ingest_sections(source.source_id, sections)


def test_unlicensed_source_cannot_be_ingested() -> None:
    governance = SourceGovernanceService()
    ingestion = IngestionService(governance)

    governance.register_source(
        MedicalSourceCreate(
            source_id="SRC-UNLICENSED-1",
            full_title="Restricted Textbook",
            author_or_publisher="Unknown",
            publication_year=2023,
            edition="1st",
            language=Language.EN,
            specialty=Specialty.GENERAL,
            license_status=LicenseStatus.UNLICENSED,
            review_status=ReviewStatus.PENDING,
        )
    )

    with pytest.raises(SourceGovernanceError):
        ingestion.ingest_sections(
            "SRC-UNLICENSED-1",
            [
                SourceSectionInput(
                    chapter_number="1",
                    chapter_title="Intro",
                    page_number="1-2",
                    content="This content must not be ingested without a valid license.",
                )
            ],
        )


def test_deactivated_and_superseded_sources_are_excluded_from_retrieval() -> None:
    governance = SourceGovernanceService()
    ingestion = IngestionService(governance)
    retrieval = HybridRetrievalService(governance, ingestion)
    _load_sample_bundle(governance, ingestion)

    _, initial_hits = retrieval.search(RetrievalQuery(query="appendicitis", top_k=5))
    assert any(c.source_id == "SRC-SABISTON-21E" for c in initial_hits)

    # Deactivate Sabiston and verify it immediately disappears from operational retrieval
    governance.deactivate_source("SRC-SABISTON-21E")
    _, after_deactivate = retrieval.search(RetrievalQuery(query="appendicitis", top_k=5))
    assert all(c.source_id != "SRC-SABISTON-21E" for c in after_deactivate)

    # Supersede Harrison with a newer edition
    old_src, new_src = governance.supersede_source(
        "SRC-HARRISON-21E",
        MedicalSourceCreate(
            source_id="SRC-HARRISON-22E",
            full_title="Harrison's Principles of Internal Medicine",
            author_or_publisher="McGraw Hill",
            publication_year=2025,
            edition="22nd Edition",
            language=Language.EN,
            specialty=Specialty.INTERNAL_MEDICINE,
            scientific_validity=ScientificValidity.TEXTBOOK,
            license_status=LicenseStatus.LICENSED,
            review_status=ReviewStatus.APPROVED,
            is_active=True,
        ),
    )
    assert old_src.is_active is False
    assert old_src.replaced_by_source_id == "SRC-HARRISON-22E"
    assert new_src.is_operational() is True


def test_bilingual_query_retrieves_persian_and_english_sources() -> None:
    governance = SourceGovernanceService()
    ingestion = IngestionService(governance)
    retrieval = HybridRetrievalService(governance, ingestion)
    _load_sample_bundle(governance, ingestion)

    expanded, citations = retrieval.search(
        RetrievalQuery(query="درد قفسه سینه و تنگی نفس", top_k=5)
    )
    assert len(expanded) > 1
    source_ids = {c.source_id for c in citations}
    assert "SRC-CARDIO-NEMATPOUR-SAMPLE" in source_ids
    assert "SRC-HARRISON-21E" in source_ids


def test_api_end_to_end_pre_visit_report() -> None:
    client = TestClient(app)
    health = client.get("/api/v1/health")
    assert health.status_code == 200
    assert health.json() == {"status": "ok"}

    items = json.loads(SAMPLE_DATA_PATH.read_text(encoding="utf-8"))
    for entry in items:
        reg_resp = client.post("/api/v1/sources", json=entry["source"])
        assert reg_resp.status_code == 201
        ing_resp = client.post(
            f"/api/v1/sources/{entry['source']['source_id']}/ingest",
            json=entry["sections"],
        )
        assert ing_resp.status_code == 200
        assert ing_resp.json()["chunks_created"] >= 1

    report_resp = client.post(
        "/api/v1/clinical/pre-visit-report",
        json={
            "age": 58,
            "sex": "male",
            "chief_complaint": "درد قفسه سینه و تنگی نفس",
            "history_of_present_illness": "درد فشاری پشت جناغ از ۲ ساعت پیش با تعریق سرد",
            "avatar_locations": [
                {
                    "body_region": "chest_substernal",
                    "side": "central",
                    "severity_1_to_10": 8,
                    "character": "crushing",
                }
            ],
            "past_medical_history": ["hypertension"],
            "current_medications": ["losartan 50mg", "aspirin 80mg"],
            "allergies": [],
        },
    )
    assert report_resp.status_code == 200
    data = report_resp.json()
    assert "تصمیم نهایی با پزشک است" in data["clinical_disclaimer"]
    assert len(data["model_opinions"]) == 4
    assert len(data["retrieved_evidence"]) >= 2
    assert "losartan 50mg" in data["drug_interaction_notice"]


def test_pdf_upload_deduplication_ingestion_and_rag_query() -> None:
    import fitz

    client = TestClient(app)
    # Register an open-access guideline source
    src_id = "SRC-WHO-PDF-TEST"
    resp = client.post(
        "/api/v1/sources",
        json={
            "source_id": src_id,
            "full_title": "WHO Clinical Guideline Sample",
            "author_or_publisher": "WHO",
            "publication_year": 2024,
            "edition": "1st Edition",
            "language": "en",
            "specialty": "guideline",
            "scientific_validity": "guideline",
            "license_status": "open_access",
            "review_status": "approved",
            "is_active": True,
        },
    )
    assert resp.status_code == 201

    # Generate a real in-memory PDF using PyMuPDF
    pdf_doc = fitz.open()
    page = pdf_doc.new_page()
    page.insert_text(
        (72, 72),
        "Hypertension management requires blood pressure monitoring and lifestyle modification.",
    )
    pdf_bytes = pdf_doc.tobytes()
    pdf_doc.close()

    # Upload PDF
    up_resp = client.post(
        "/api/v1/documents/upload",
        data={"source_id": src_id},
        files={"file": ("who_htn.pdf", pdf_bytes, "application/pdf")},
    )
    assert up_resp.status_code == 201
    doc_id = up_resp.json()["document_id"]

    # Duplicate upload must be rejected by SHA-256 deduplication
    dup_resp = client.post(
        "/api/v1/documents/upload",
        data={"source_id": src_id},
        files={"file": ("who_htn_copy.pdf", pdf_bytes, "application/pdf")},
    )
    assert dup_resp.status_code == 400

    # Ingest the uploaded PDF
    job_resp = client.post(f"/api/v1/ingestion/{doc_id}")
    assert job_resp.status_code == 200
    assert job_resp.json()["status"] == "indexed"

    # Query via Section 14 standard /rag/query endpoint using Persian query
    rag_resp = client.post(
        "/api/v1/rag/query",
        json={"query": "فشار خون بالا", "top_k": 3},
    )
    assert rag_resp.status_code == 200
    rag_data = rag_resp.json()
    assert rag_data["retrieval_status"] == "success"
    assert rag_data["insufficient_evidence"] is False
    assert any(s["book"] == "WHO Clinical Guideline Sample" for s in rag_data["sources"])


def test_reranker_demotes_bibliography_and_promotes_clinical_chapter() -> None:
    governance = SourceGovernanceService()
    ingestion = IngestionService(governance)
    retrieval = HybridRetrievalService(governance, ingestion)

    governance.register_source(
        MedicalSourceCreate(
            source_id="SRC-RERANK-TEST",
            full_title="Internal Medicine Test",
            author_or_publisher="Test",
            publication_year=2024,
            edition="1st",
            language=Language.EN,
            specialty=Specialty.INTERNAL_MEDICINE,
            license_status=LicenseStatus.LICENSED,
            review_status=ReviewStatus.APPROVED,
            is_active=True,
        )
    )
    ingestion.ingest_sections(
        "SRC-RERANK-TEST",
        [
            SourceSectionInput(
                chapter_number="10",
                chapter_title="Further Readings",
                page_number="100",
                content="Smith J et al: Myocardial infarction. Lancet 391:2449, 2018. Doe A et al: Chest pain. NEJM 380:120, 2019.",
            ),
            SourceSectionInput(
                chapter_number="274",
                chapter_title="Acute Coronary Syndrome and Myocardial Infarction",
                page_number="2087",
                content="Patients with acute myocardial infarction present with substernal chest pain and require immediate ECG and troponin.",
            ),
        ],
    )

    _, hits = retrieval.search(RetrievalQuery(query="درد قفسه سینه و سکته قلبی", top_k=2))
    assert len(hits) == 2
    assert hits[0].chapter_number == "274"


def test_anatomy_regions_and_3d_avatar_page() -> None:
    client = TestClient(app)
    reg_resp = client.get("/api/v1/anatomy/regions")
    assert reg_resp.status_code == 200
    regions = reg_resp.json()
    assert len(regions) == 60
    region_ids = {r["region_id"] for r in regions}
    for expected in (
        "head_frontal",
        "head_occipital",
        "face_orbital_nasal",
        "neck_anterior_midline",
        "neck_posterior_cervical",
        "chest_substernal",
        "chest_xiphoid_subxiphoid",
        "chest_lateral_axillary_left",
        "abdomen_epigastric",
        "abdomen_periumbilical",
        "abdomen_rlq",
        "groin_inguinal_right",
        "back_interscapular",
        "back_cva_renal_right",
        "back_sacral_coccyx",
        "gluteal_left",
    ):
        assert expected in region_ids

    avatar_resp = client.get("/avatar")
    assert avatar_resp.status_code == 200
    assert "human_body.glb" in avatar_resp.text
    assert "classifyRegion" in avatar_resp.text


@pytest.mark.asyncio
async def test_cloud_tri_model_clinical_ai_with_mocked_openai(monkeypatch) -> None:
    from app.models.clinical import AvatarSymptomLocation, PatientIntake
    from app.services.clinical_ai import ClinicalAIService

    governance = SourceGovernanceService()
    ingestion = IngestionService(governance)
    retrieval = HybridRetrievalService(governance, ingestion)
    _load_sample_bundle(governance, ingestion)

    service = ClinicalAIService(retrieval)
    monkeypatch.setattr(service, "_use_cloud", lambda: True)

    async def fake_openai_json(model_name: str, system_prompt: str, user_prompt: str, max_tokens: int = 1600) -> dict:
        if "Stage 1" in system_prompt:
            return {
                "english_queries": ["acute coronary syndrome chest pain myocardial infarction"],
                "persian_queries": ["درد قفسه سینه نارسایی قلبی"],
                "extracted_red_flags": ["درد فشاری قفسه سینه در فرد مسن"],
                "clarifying_questions": ["آیا درد به بازو یا فک انتشار دارد؟"],
                "summary_fa": "بیمار با درد حاد قفسه سینه مراجعه کرده است.",
            }
        if "Stage 2" in system_prompt:
            return {
                "differential_diagnoses": ["سندرم حاد کرونری (Acute Coronary Syndrome)"],
                "recommended_questions": ["مدت دقیق درد چند دقیقه است؟"],
                "recommended_workup": ["نوار قلب ۱۲ لیدی فوری و تروپونین سریال"],
                "red_flags": ["رد فوری STEMI/NSTEMI"],
                "drug_interaction_notice": "مصرف همزمان آسپرین و لوزارتان در وضعیت همودینامیک پایدار بررسی شود.",
                "cited_chunk_ids": [c.chunk_id for c in ingestion.chunks[:2]] + ["FAKE-UNGROUNDED-ID"],
                "summary": "مبتنی بر منابع هاریسون و کتاب قلب.",
            }
        if "Second-Opinion" in system_prompt:
            return {
                "differential_diagnoses": ["آنفارکتوس میوکارد (MI)", "دیسکسیون آئورت (Aortic Dissection)"],
                "recommended_questions": ["آیا درد به پشت یا بین دو کتف تیر می‌کشد؟"],
                "recommended_workup": ["CT آنژیوگرافی آئورت در صورت شک به دیسکسیون"],
                "red_flags": ["اختلاف فشار خون دو دست"],
                "cited_chunk_ids": [c.chunk_id for c in ingestion.chunks[:1]],
                "summary": "نظر دوم مستقل بر رد دیسکسیون آئورت در کنار ACS تأکید دارد.",
            }
        return {
            "differential_diagnoses": ["سندرم حاد کرونری (Acute Coronary Syndrome)"],
            "diagnostic_conflicts": [
                "متخصص اول بر ACS تمرکز داشت و متخصص دوم دیسکسیون آئورت را نیز در اولویت بالا قرار داد؛ هر دو با ECG و بررسی بالینی فوری پوشش داده می‌شوند."
            ],
            "recommended_questions": ["آیا تنگی نفس یا تعریق سرد وجود دارد؟"],
            "recommended_workup": ["ECG فوری در ۱۰ دقیقه اول"],
            "red_flags": ["رد فوری STEMI/NSTEMI"],
            "cited_chunk_ids": [c.chunk_id for c in ingestion.chunks[:1]],
            "summary": "ممیزی ایمنی، تضاد نظرها و استنادها تأیید شد.",
        }

    monkeypatch.setattr(service, "_call_openai_json", fake_openai_json)

    report = await service.generate_pre_visit_report(
        PatientIntake(
            age=60,
            sex="male",
            chief_complaint="درد قفسه سینه",
            history_of_present_illness="درد فشاری پشت جناغ از ۱ ساعت پیش",
            avatar_locations=[AvatarSymptomLocation(body_region="chest_substernal", severity_1_to_10=9, character="crushing")],
            current_medications=["aspirin 80mg", "losartan 50mg"],
        )
    )
    assert len(report.model_opinions) == 4
    assert report.model_opinions[1].role == "Medical Evidence Assistant"
    assert report.model_opinions[2].role == "Second Opinion Clinical Specialist"
    assert report.model_opinions[3].role == "Medical Quality Reviewer"
    assert len(report.diagnostic_conflicts) == 1
    assert "FAKE-UNGROUNDED-ID" not in report.model_opinions[1].cited_chunk_ids
    assert "سندرم حاد کرونری" in report.consensus_differentials[0]
    assert "لوزارتان" in report.drug_interaction_notice
    assert len(report.potential_medications) >= 1
    assert len(report.clinical_conclusion) >= 10


def test_consensus_differential_normalization_merges_parenthetical_variants() -> None:
    from app.models.clinical import ModelClinicalOpinion
    from app.services.clinical_ai import _build_consensus_differentials

    ops = [
        ModelClinicalOpinion(
            model_name="m2",
            role="Medical Evidence Assistant",
            differential_diagnoses=["سندرم حاد کرونری (ACS)", "آمبولی ریه (PE)"],
            recommended_questions=[],
            recommended_workup=[],
            red_flags=[],
            cited_chunk_ids=[],
            summary="",
        ),
        ModelClinicalOpinion(
            model_name="m3",
            role="Medical Quality Reviewer",
            differential_diagnoses=["سندرم حاد کرونری (Acute Coronary Syndrome)", "دیسکسیون آئورت"],
            recommended_questions=[],
            recommended_workup=[],
            red_flags=[],
            cited_chunk_ids=[],
            summary="",
        ),
    ]
    consensus = _build_consensus_differentials(ops)
    assert consensus[0] == "سندرم حاد کرونری (Acute Coronary Syndrome)"


def test_rtl_persian_physician_pdf_export_endpoint() -> None:
    import pymupdf
    from app.models.clinical import AvatarSymptomLocation, PatientIntake
    from app.services.pdf_report import render_physician_report_html

    client = TestClient(app)
    items = json.loads(SAMPLE_DATA_PATH.read_text(encoding="utf-8"))
    for entry in items:
        client.post("/api/v1/sources", json=entry["source"])
        client.post(f"/api/v1/sources/{entry['source']['source_id']}/ingest", json=entry["sections"])

    intake_payload = {
        "age": 56,
        "sex": "male",
        "chief_complaint": "درد قفسه سینه و تنگی نفس",
        "history_of_present_illness": "درد فشاری پشت جناغ از ۲ ساعت پیش با تعریق سرد و انتشار به شانه چپ",
        "avatar_locations": [
            {
                "body_region": "chest_substernal",
                "side": "central",
                "severity_1_to_10": 9,
                "character": "crushing",
            }
        ],
        "past_medical_history": ["پرفشاری خون", "دیابت نوع ۲"],
        "current_medications": ["losartan 50mg", "aspirin 80mg"],
        "allergies": ["پنی‌سیلین"],
    }

    pdf_resp = client.post(
        "/api/v1/clinical/pre-visit-report/pdf",
        json={"intake": intake_payload},
    )
    assert pdf_resp.status_code == 200
    assert pdf_resp.headers["content-type"] == "application/pdf"
    assert pdf_resp.content.startswith(b"%PDF-")

    doc = pymupdf.open(stream=pdf_resp.content, filetype="pdf")
    full_text = "\n".join(page.get_text() for page in doc)
    doc.close()
    assert "گزارش بالینی پیش‌ویزیت" in full_text or "احتمالات بالینی" in full_text

    # Also verify HTML structure directly for strict RTL and required clinical sections
    report_data = client.post("/api/v1/clinical/pre-visit-report", json=intake_payload).json()
    from app.models.clinical import PreVisitReport

    html_doc = render_physician_report_html(
        PatientIntake(**intake_payload),
        PreVisitReport(**report_data),
        report_id="RPT-TEST01",
    )
    assert 'lang="fa" dir="rtl"' in html_doc
    assert "احتمالات بالینی و تشخیص‌های افتراقی اولویت‌دار" in html_doc
    assert "مشخصات بالینی و توضیحات بیمار" in html_doc
    assert "نتیجه‌گیری بالینی و جمع‌بندی نهایی برای پزشک" in html_doc
    assert "داروهای احتمالی و بررسی ایمنی دارویی" in html_doc
    assert "RPT-TEST01" in html_doc

