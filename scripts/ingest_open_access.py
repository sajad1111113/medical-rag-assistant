"""Download and ingest prioritized open-access medical resources (Tier 1: Iranian MOHME, Tier 2: WHO/NIH)."""

from pathlib import Path
import urllib.request

from app.database.local_store import load_knowledge_base, save_knowledge_base
from app.ingestion.nxml_loader import extract_sections_from_litarch_tarball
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

MOHME_DIR = Path("data/raw/mohme")
OA_DIR = Path("data/raw/open_access")

PRIORITIZED_SOURCES: list[dict] = [
    # ─── TIER 1: Iranian Ministry of Health (وزارت بهداشت، درمان و آموزش پزشکی) ───
    {
        "tier": 1,
        "kind": "local_pdf",
        "path": MOHME_DIR / "mohme_irapen_doctor.pdf",
        "source_id": "SRC-MOHME-IRAPEN-DOC",
        "title": "برنامه ایراپن (مجموعه مداخلات اساسی بیماری‌های غیرواگیر ویژه پزشک: قلبی-عروقی، فشارخون، دیابت، چربی خون)",
        "publisher": "وزارت بهداشت، درمان و آموزش پزشکی - معاونت بهداشت",
        "year": 2021,
        "edition": "نسخه رسمی پزشکان (IraPEN)",
        "language": Language.FA,
        "specialty": Specialty.INTERNAL_MEDICINE,
        "validity": ScientificValidity.GUIDELINE,
    },
    {
        "tier": 1,
        "kind": "local_pdf",
        "path": MOHME_DIR / "mohme_er_triage.pdf",
        "source_id": "SRC-MOHME-ER-TRIAGE",
        "title": "دستورالعمل کشوری تریاژ بخش اورژانس بیمارستانی",
        "publisher": "وزارت بهداشت، درمان و آموزش پزشکی - معاونت درمان",
        "year": 2022,
        "edition": "ویرایش چهارم",
        "language": Language.FA,
        "specialty": Specialty.GUIDELINE,
        "validity": ScientificValidity.GUIDELINE,
    },
    {
        "tier": 1,
        "kind": "local_pdf",
        "path": MOHME_DIR / "mohme_code724_iums.pdf",
        "source_id": "SRC-MOHME-CODE724-STROKE",
        "title": "دستورالعمل کشوری مدیریت درمان بیماران سکته حاد مغزی (کد ۷۲۴)",
        "publisher": "وزارت بهداشت، درمان و آموزش پزشکی - معاونت درمان",
        "year": 2023,
        "edition": "پروتکل کد ۷۲۴",
        "language": Language.FA,
        "specialty": Specialty.GUIDELINE,
        "validity": ScientificValidity.GUIDELINE,
    },
    {
        "tier": 1,
        "kind": "local_pdf",
        "path": MOHME_DIR / "mohme_cpr_medilam.pdf",
        "source_id": "SRC-MOHME-CPR-NAT",
        "title": "دستورالعمل احیای قلبی-ریوی پایه و پیشرفته بزرگسالان (BLS/ACLS)",
        "publisher": "وزارت بهداشت، درمان و آموزش پزشکی - سازمان اورژانس کشور",
        "year": 2022,
        "edition": "دستورالعمل کشوری اورژانس",
        "language": Language.FA,
        "specialty": Specialty.CARDIOLOGY,
        "validity": ScientificValidity.GUIDELINE,
    },
    {
        "tier": 1,
        "kind": "local_pdf",
        "path": MOHME_DIR / "mohme_cpr_rhc.pdf",
        "source_id": "SRC-MOHME-CPR-RHC",
        "title": "پروتکل احیای قلبی-ریوی مرکز تحقیقات و درمان قلب و عروق شهید رجایی",
        "publisher": "انستیتو قلب و عروق شهید رجایی / وزارت بهداشت",
        "year": 2021,
        "edition": "پروتکل بالینی",
        "language": Language.FA,
        "specialty": Specialty.CARDIOLOGY,
        "validity": ScientificValidity.GUIDELINE,
    },
    {
        "tier": 1,
        "kind": "local_pdf",
        "path": MOHME_DIR / "mohme_asthma_bpums.pdf",
        "source_id": "SRC-MOHME-ASTHMA",
        "title": "راهنمای ملی آسم (دستورالعمل پیشگیری، تشخیص و درمان)",
        "publisher": "وزارت بهداشت، درمان و آموزش پزشکی - معاونت بهداشت",
        "year": 2020,
        "edition": "راهنمای کشوری",
        "language": Language.FA,
        "specialty": Specialty.GUIDELINE,
        "validity": ScientificValidity.GUIDELINE,
    },
    {
        "tier": 1,
        "kind": "local_pdf",
        "path": MOHME_DIR / "mohme_cardio_preg.pdf",
        "source_id": "SRC-MOHME-CARDIO-PREG",
        "title": "دستورالعمل کشوری مراقبت از بیماران قلبی در بارداری، زایمان و پس از زایمان",
        "publisher": "وزارت بهداشت، درمان و آموزش پزشکی",
        "year": 2021,
        "edition": "دستورالعمل کشوری",
        "language": Language.FA,
        "specialty": Specialty.CARDIOLOGY,
        "validity": ScientificValidity.GUIDELINE,
    },
    {
        "tier": 1,
        "kind": "local_pdf",
        "path": MOHME_DIR / "mohme_cvd_risk_2026.pdf",
        "source_id": "SRC-MOHME-CVD-RISK-2026",
        "title": "شیوه‌نامه خدمت خطرسنجی قلبی-عروقی و فشار خون (به‌روزرسانی چارت خطر WHO/IRA)",
        "publisher": "وزارت بهداشت، درمان و آموزش پزشکی - دفتر مدیریت بیماری‌های غیرواگیر",
        "year": 2026,
        "edition": "شیوه‌نامه ۱۴۰۵",
        "language": Language.FA,
        "specialty": Specialty.CARDIOLOGY,
        "validity": ScientificValidity.GUIDELINE,
    },
    {
        "tier": 1,
        "kind": "local_pdf",
        "path": MOHME_DIR / "mohme_mana_lums.pdf",
        "source_id": "SRC-MOHME-MANA",
        "title": "دستورالعمل اجرایی بسته خدمت مانا (مراقبت‌های ادغام‌یافته ناخوشی‌های اطفال)",
        "publisher": "وزارت بهداشت، درمان و آموزش پزشکی - معاونت بهداشت",
        "year": 2021,
        "edition": "بسته خدمت مانا",
        "language": Language.FA,
        "specialty": Specialty.GUIDELINE,
        "validity": ScientificValidity.GUIDELINE,
    },
    {
        "tier": 1,
        "kind": "local_pdf",
        "path": MOHME_DIR / "mohme_infection_control.pdf",
        "source_id": "SRC-MOHME-INFECTION",
        "title": "دستورالعمل ایزولاسیون، جداسازی بیماران و کنترل عفونت بیمارستانی",
        "publisher": "وزارت بهداشت، درمان و آموزش پزشکی - کنترل عفونت",
        "year": 2020,
        "edition": "راهنمای کنترل عفونت",
        "language": Language.FA,
        "specialty": Specialty.GUIDELINE,
        "validity": ScientificValidity.GUIDELINE,
    },

    # ─── TIER 2: Compact High-Yield International Guidelines & Open-Access Books ───
    {
        "tier": 2,
        "kind": "litarch",
        "filename": "who_hypertension_2021_NBK573631.tar.gz",
        "url": "https://ftp.ncbi.nlm.nih.gov/pub/litarch/d2/25/who344424_NBK573631.tar.gz",
        "source_id": "SRC-WHO-HTN-2021",
        "title": "WHO Guideline for the Pharmacological Treatment of Hypertension in Adults",
        "publisher": "World Health Organization (CC BY-NC-SA 3.0 IGO)",
        "year": 2021,
        "edition": "2021 Guideline",
        "language": Language.EN,
        "specialty": Specialty.CARDIOLOGY,
        "validity": ScientificValidity.GUIDELINE,
    },
    {
        "tier": 2,
        "kind": "litarch",
        "filename": "who_insulin_2026_NBK626092.tar.gz",
        "url": "https://ftp.ncbi.nlm.nih.gov/pub/litarch/f5/0c/who388024_NBK626092.tar.gz",
        "source_id": "SRC-WHO-INSULIN-2026",
        "title": "WHO Guidelines on Insulin Use for Type 1 Diabetes in Adults, including in Emergencies",
        "publisher": "World Health Organization (CC BY-NC-SA 3.0 IGO)",
        "year": 2026,
        "edition": "2026 Guideline",
        "language": Language.EN,
        "specialty": Specialty.GUIDELINE,
        "validity": ScientificValidity.GUIDELINE,
    },
    {
        "tier": 2,
        "kind": "litarch",
        "filename": "who_meningitis_2025_NBK614847.tar.gz",
        "url": "https://ftp.ncbi.nlm.nih.gov/pub/litarch/6c/8b/who381006_NBK614847.tar.gz",
        "source_id": "SRC-WHO-MENINGITIS-2025",
        "title": "WHO Guidelines on Meningitis Diagnosis, Treatment and Care",
        "publisher": "World Health Organization (CC BY-NC-SA 3.0 IGO)",
        "year": 2025,
        "edition": "2025 Guideline",
        "language": Language.EN,
        "specialty": Specialty.GUIDELINE,
        "validity": ScientificValidity.GUIDELINE,
    },
    {
        "tier": 2,
        "kind": "litarch",
        "filename": "who_pneumonia_2024_NBK611556.tar.gz",
        "url": "https://ftp.ncbi.nlm.nih.gov/pub/litarch/59/5f/who380059_NBK611556.tar.gz",
        "source_id": "SRC-WHO-PNEUMONIA-2024",
        "title": "WHO Guideline on Management of Pneumonia and Diarrhoea in Children up to 10 Years",
        "publisher": "World Health Organization (CC BY-NC-SA 3.0 IGO)",
        "year": 2024,
        "edition": "2024 Guideline",
        "language": Language.EN,
        "specialty": Specialty.GUIDELINE,
        "validity": ScientificValidity.GUIDELINE,
    },
    {
        "tier": 2,
        "kind": "litarch",
        "filename": "nhlbi_asthma_epr3_NBK7232.tar.gz",
        "url": "https://ftp.ncbi.nlm.nih.gov/pub/litarch/6e/fc/asthma3_NBK7232.tar.gz",
        "source_id": "SRC-NHLBI-ASTHMA3",
        "title": "NHLBI Expert Panel Report 3: Guidelines for the Diagnosis and Management of Asthma",
        "publisher": "National Heart, Lung, and Blood Institute (US Gov PD)",
        "year": 2007,
        "edition": "EPR-3",
        "language": Language.EN,
        "specialty": Specialty.GUIDELINE,
        "validity": ScientificValidity.GUIDELINE,
    },
    {
        "tier": 2,
        "kind": "litarch",
        "filename": "dcp3v1_surgery_NBK333500.tar.gz",
        "url": "https://ftp.ncbi.nlm.nih.gov/pub/litarch/2a/af/dcp3v1_NBK333500.tar.gz",
        "source_id": "SRC-DCP3-SURGERY",
        "title": "Essential Surgery: Disease Control Priorities (DCP3 Volume 1)",
        "publisher": "World Bank (CC BY 3.0 IGO)",
        "year": 2015,
        "edition": "3rd Edition",
        "language": Language.EN,
        "specialty": Specialty.SURGERY,
        "validity": ScientificValidity.TEXTBOOK,
    },
]


def _download_file(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 10_000:
        return dest
    print(f"  Downloading {url} -> {dest.name}...")
    req = urllib.request.Request(url, headers={"User-Agent": "MedicalRAG-OpenAccess/1.0"})
    with urllib.request.urlopen(req, timeout=180) as resp, dest.open("wb") as out:
        while True:
            buf = resp.read(1024 * 256)
            if not buf:
                break
            out.write(buf)
    return dest


def ingest_prioritized_sources(max_tier: int = 2) -> None:
    governance = SourceGovernanceService()
    ingestion = IngestionService(governance)
    pdf_loader = PDFLoader()

    loaded_s, loaded_c = load_knowledge_base(governance, ingestion)
    print(f"Loaded existing knowledge base: {loaded_s} sources, {loaded_c} chunks.")
    existing_ids = {s.source_id for s in governance.list_sources()}

    total_added = 0
    for item in PRIORITIZED_SOURCES:
        if item["tier"] > max_tier:
            continue
        sid = item["source_id"]
        if sid in existing_ids:
            print(f"[SKIP] {sid} already indexed.")
            continue

        print(f"\n=== [Tier {item['tier']}] {sid}: {item['title']} ===")
        try:
            if item["kind"] == "local_pdf":
                pdf_path = Path(item["path"])
                if not pdf_path.exists():
                    print(f"[WARN] Missing local file {pdf_path}; skipping.")
                    continue
                pages = pdf_loader.extract_pages(pdf_path)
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
            else:
                local_path = _download_file(item["url"], OA_DIR / item["filename"])
                sections = extract_sections_from_litarch_tarball(local_path)

            if not sections:
                print(f"[WARN] No extractable sections for {sid}; skipping.")
                continue

            governance.register_source(
                MedicalSourceCreate(
                    source_id=sid,
                    full_title=item["title"],
                    author_or_publisher=item["publisher"],
                    publication_year=item["year"],
                    edition=item["edition"],
                    language=item["language"],
                    specialty=item["specialty"],
                    scientific_validity=item["validity"],
                    license_status=LicenseStatus.OPEN_ACCESS,
                    review_status=ReviewStatus.APPROVED,
                    is_active=True,
                )
            )
            chunks = ingestion.ingest_sections(sid, sections)
            total_added += len(chunks)
            existing_ids.add(sid)
            print(f"[OK] {sid}: {len(sections)} sections -> {len(chunks)} chunks")
            save_knowledge_base(governance, ingestion)
        except Exception as exc:
            print(f"[ERR] Failed {sid}: {exc}")

    print(f"\nDone! Added {total_added} prioritized chunks. Grand total: {len(ingestion.chunks)} chunks across {len(governance.list_sources())} sources.")


if __name__ == "__main__":
    ingest_prioritized_sources(max_tier=2)
