# سامانه هوشمند دانش پزشکی و پشتیبان تصمیم‌گیری بالینی (Medical RAG & Multi-Agent Clinical AI)

> **گزارش جامع معماری، مهندسی و پیاده‌سازی (Senior-to-Senior Technical Handoff)**  
> **سرویس آنلاین:** `https://medical-rag-assistant-yhli.onrender.com/avatar`  
> **مستندات تعاملی API:** `https://medical-rag-assistant-yhli.onrender.com/docs`  
> **مخزن گیت‌هاب:** `https://github.com/sajad1111113/medical-rag-assistant`

---

## ۱. اهداف کلان و فلسفه طراحی سیستم

این پروژه یک **هسته پشتیبان تصمیم‌گیری بالینی (Clinical Decision Support System - CDSS)** مبتنی بر RAG دوزبانه (فارسی/انگلیسی) و ارکستراسیون چندایجنته است که با چهار هدف مهندسی و بالینی سخت‌گیرانه طراحی شده است:

1. **مستندسازی اجباری و ضدتوهم (Strict Grounding & Anti-Hallucination):**  
   هیچ ادعای بالینی بدون استناد به شناسه دقیق قطعه (`chunk_id`)، نام کتاب، ویرایش، فصل و شماره صفحه تولید نمی‌شود. در صورت نبود شواهد کافی در پایگاه دانش، سیستم به‌جای حدس‌زدن، صریحاً کمبود شاهد را گزارش می‌دهد.
2. **حاکمیت منابع علمی (Source Governance):**  
   فقط منابع دارای مجوز معتبر (`licensed` یا `open_access`)، تأییدشده (`approved`) و فعال (`is_active=True`) وارد چرخه بازیابی می‌شوند. غیرفعال‌سازی یا جایگزینی ویرایش قدیمی با نسخه جدید (`supersede_source`) به‌صورت آنی در جستجو اعمال می‌شود.
3. **اجماع چندمدله مستقل و کشف تضادهای بالینی (Multi-Agent Parallel Consensus & Conflict Auditing):**  
   تکیه بر یک مدل زبانی واحد در پزشکی پرریسک است. بنابراین تحلیل بالینی توسط متخصصان مستقل از **خانواده‌های مدلی متفاوت** به‌صورت **موازی** انجام می‌شود و یک ایجنت داور (`Auditor`) نقاط اتفاق‌نظر و **تضادهای تشخیصی (`diagnostic_conflicts`)** را استخراج و حل‌وفصل می‌کند.
4. **حریم خصوصی بیمار (PII-Free Intake) و تجربه کاربری بالینی:**  
   ورودی بیمار فاقد نام، کد ملی یا شماره تماس است؛ علائم به‌جای متن آزاد صرف، روی یک **آواتار سه‌بعدی آناتومیک ۶۰ ناحیه‌ای** نگاشت می‌شوند و خروجی نهایی علاوه بر پیش‌نمایش وب، در قالب **گزارش PDF راست‌چین A4 آماده چاپ برای پزشک** صادر می‌شود.

---

## ۲. معماری کلی و جریان داده (End-to-End Pipeline)

```
Patient Intake (3D Avatar 60 Regions + HPI + PMH + Meds + Allergies)
   │
   ▼
[Stage 1] Medical Information Extractor (gemini-3.5-flash-lite)
   ├── استخراج Red Flags اولیه و سؤالات تکمیلی
   └── تولید ۳ کوئری انگلیسی (Harrison/Cecil/Sabiston) + ۲ کوئری فارسی (پروتکل‌های وزارت بهداشت)
   │
   ▼
[Hybrid Bilingual RAG Engine] (app/services/retrieval.py + app/database/sqlite_fts.py)
   ├── بسط اصطلاحات پزشکی دوزبانه (terminology_mapper.py)
   ├── جستجوی دیسک‌محور SQLite FTS5 BM25 روی ۵۹,۰۷۶ چانک از ۲۰ منبع (~۲۰–۷۰ms، مصرف RAM ناچیز)
   ├── ترکیب با چانک‌های درون‌حافظه‌ای + برداری (در صورت افزوده‌شدن PDF جدید در زمان اجرا)
   └── بازرتبه‌بندی پزشکی (MedicalReranker): تنزیل کتاب‌نامه/فهرست و ارتقای فصول بالینی
   │
   ▼  (Top 8 Grounded Evidence Chunks)
┌─────────────────────────────────────────────────────────────────────────┐
│ اجرای موازی و مستقل متخصصان (asyncio.gather — بدون دیدن پاسخ یکدیگر)  │
├──────────────────────────────┬───────────────────────────┬──────────────┤
│ [Specialist A]               │ [Specialist B]            │ [Specialist C - Optional] │
│ Medical Evidence Assistant   │ Second Opinion Specialist │ MedGemma 2 Specialist     │
│ (gemini-3.6-flash)           │ (openai/gpt-oss-120b/Groq)│ (medgemma2:e4b via Colab) │
└──────────────────────────────┴───────────────────────────┴──────────────┘
   │
   ▼
[Stage 4] Medical Quality & Conflict Auditor (gemini-3.5-flash-lite)
   ├── مقایسه نظرات متخصصان و ثبت اختلاف‌ها در diagnostic_conflicts
   ├── ممیزی ایمنی دارویی و تداخلات (current_medications / potential_medications)
   ├── اعتبارسنجی chunk_idها در برابر شواهد واقعی
   └── تولید clinical_conclusion نهایی برای پزشک
   │
   ▼
PreVisitReport JSON  ──►  Web Preview (/avatar)  &  RTL A4 Physician PDF (/pre-visit-report/pdf)
```

---

## ۳. کارهای مهندسی انجام‌شده در هر لایه

### الف) لایه پایگاه دانش، حاکمیت و RAG کم‌مصرف برای محیط Production
- **چالش زیرساختی:** پایگاه دانش کامل شامل **۲۰ منبع رسمی و ۵۹,۰۷۶ چانک** (`data/processed/chunks.jsonl` به حجم ۲۶۵ MB) بود که بارگذاری کامل آن در RAM روی پلن رایگان Render (محدودیت ۵۱۲ MB RAM) باعث خطای OOM می‌شد و به‌خاطر محدودیت حجم ۱۰۰ MB گیت‌هاب نیز قابل پوش مستقیم در مخزن نبود.
- **راه‌حل مهندسی:**
  1. طراحی [`app/database/sqlite_fts.py`](app/database/sqlite_fts.py) (`SQLiteFTStore`) با ایندکس `FTS5 (unicode61)` روی دیسک و فیلترینگ حاکمیتی (`source_id`های فعال، تخصص و زبان).
  2. اسکریپت [`scripts/build_sqlite_kb.py`](scripts/build_sqlite_kb.py) برای ساخت دیتابیس `knowledge_base.db` (۲۴۸.۹ MB) و فشرده‌سازی آن به `knowledge_base.db.gz` (**۴۵.۴ MB**).
  3. انتشار فایل فشرده در GitHub Release (`v1.0-kb`) و دریافت خودکار آن در [`Dockerfile`](Dockerfile) هنگام بیلد.
  4. افزودن [`load_knowledge_base`](app/database/local_store.py) و [`seed_sample_sources_if_empty`](app/database/local_store.py) برای لود بدون تأخیر متادیتای منابع در `lifespan` و ایزوله‌سازی کامل تست‌های خودکار (`PYTEST_CURRENT_TEST`) از دیتابیس دیسکی.

### ب) لایه ارکستراسیون چندایجنته، تاب‌آوری و مسیریابی چندارائه‌دهنده‌ای
- **پشتیبانی هم‌زمان از چند ارائه‌دهنده (`app/core/config.py` و `app/services/clinical_ai.py`):**
  - قابلیت تعریف `BASE_URL` و `API_KEY` اختصاصی برای هر ایجنت (مثلاً `MODEL_3_BASE_URL=https://api.groq.com/openai/v1` برای **`openai/gpt-oss-120b`** در کنار Google AI Studio).
  - **زنجیره Fallback خودکار (`FALLBACK_MODELS`):** در صورت بروز خطاهای `404`، `429`، `503` یا `ReadTimeout` روی یک مدل، سیستم بدون سقوط به حالت Mock به‌صورت خودکار مدل‌های جایگزین را امتحان می‌کند.
  - **مدیریت مدل‌های استدلالی (Reasoning Models):** در `_call_single_model_json` اگر مدلی توکن‌های خروجی را صرف `reasoning` کرده و با `finish_reason == "length"` متوقف شود، سقف `max_tokens` به‌صورت خودکار به `max(max_tokens * 4, 8192)` افزایش یافته و درخواست تکرار می‌شود.
  - **نرمال‌سازی خروجی (`_coerce_str_list`):** تبدیل ساختارهای `dict` برگردانده‌شده توسط مدل‌های سبک‌تر (مانند `medgemma2:e4b`) به لیست رشته‌های تمیز تا ولیدیشن Pydantic دچار خطا نشود.
  - **حفظ خروجی در خطای جزئی:** اگر داور نهایی (Stage 4) به خطا بخورد، خروجی‌های واقعی Stage 1 و متخصصان موازی حفظ می‌شوند.

### ج) اتصال داینامیک MedGemma 2 (بدون نیاز به سرور GPU دائمی)
- برای بهره‌برداری از **`medgemma2:e4b`** در پروژه‌های دانشجویی-پژوهشی:
  - نوت‌بوک [`scripts/medgemma2_colab_server.ipynb`](scripts/medgemma2_colab_server.ipynb) با تشخیص خودکار VRAM (`medgemma2:26b` روی VRAM >= 20GB و `medgemma2:e4b` روی T4 15GB)، نصب Ollama، تنظیم `OLLAMA_ORIGINS=*` و ایجاد تانل Cloudflare (`--http-host-header 127.0.0.1:11434`).
  - اندپوینت امن `POST /api/v1/clinical/medgemma-endpoint` (محافظت‌شده با `x-admin-token` در [`app/api/routes.py`](app/api/routes.py)) و اسکریپت تک‌دستوری [`scripts/connect_medgemma.py`](scripts/connect_medgemma.py) برای ثبت آنلاین آدرس تانل روی Render.
  - اندپوینت مانیتورینگ `GET /api/v1/clinical/agents-status` برای بررسی وضعیت زنده ایجنت‌ها.

### د) گزارش‌گیری PDF راست‌چین پزشک (`app/services/pdf_report.py`)
- رندر HTML/CSS کاملاً راست‌چین (A4) شامل مشخصات بیمار، نواحی آواتار، Red Flags، تشخیص‌های افتراقی، نتیجه‌گیری بالینی، **کادر تضادهای تشخیصی**، داروهای پیشنهادی و تداخلات، اقدامات تشخیصی، سؤالات تکمیلی و فهرست منابع RAG.
- نصب `chromium` و `fonts-noto-core` در [`Dockerfile`](Dockerfile) برای رندر دقیق فارسی در لینوکس Render، همراه با اصلاح تابع جایگزین `_render_pdf_fallback_pymupdf` با استفاده از `pymupdf.DocumentWriter` (رفع باگ `FzDevice`).

### هـ) رابط کاربری سه‌بعدی (`app/static/avatar.html` و `app/models/anatomy.py`)
- بارگذاری مدل سه‌بعدی `human_body.glb` با Three.js (`OrbitControls` + `GLTFLoader`) و نگاشت **۶۰ ناحیه آناتومیک بالینی استاندارد** (دارای نام فارسی، انگلیسی، سمت، گروه سه‌گانه و کلیدواژه‌های جستجوی بالینی).
- مسیر ریشه `/` در [`app/main.py`](app/main.py) مستقیم به `/avatar` ریدایرکت می‌شود.

---

## ۴. ارزیابی تجربی و بنچمارک بالینی (`MedQA-USMLE`)

اسکریپت [`scripts/evaluate_clinical_benchmark.py`](scripts/evaluate_clinical_benchmark.py) روی **۱۲ کیس واقعی امتحان برد پزشکی آمریکا (`GBaker/MedQA-USMLE-4-options`)** به‌صورت زنده روی سرور Render اجرا و با داور مستقل (`openai/gpt-oss-120b`) ارزیابی شد ([`data/benchmark_results.json`](data/benchmark_results.json)):

| معیار ارزیابی | با ۴ بخش نمونه (`sample_sources.json`) | با پایگاه دانش کامل (**۲۰ کتاب / ۵۹,۰۷۶ چانک**) | تغییر |
|---|---|---|---|
| **دقت تشخیص اول (Top-1 Consensus)** | `5 / 12` (**41.7%**) | **`9 / 12` (`75.0%`)** | **+۳۳.۳٪ افزایش** |
| **دقت در ۵ تشخیص اول (Top-5 Consensus)** | `11 / 12` (`91.7%`) | `10 / 12` (`83.3%`) | *(۱ کیس افت موقت ابری)* |
| **نرخ خطای سرور (`HTTP != 200`)** | `0 / 12` | **`0 / 12`** | ۱۰۰٪ پایدار |
| **پوشش بازیابی شاهد (`RAG > 0`)** | ۱۰۰٪ (فقط قلب/شکم مرتبط بود) | **۱۰۰٪ (تا ۸ سند تخصصی مرتبط)** | پوشش ۲۰ منبع |

**تأثیر مشخص چندایجنته بودن و RAG کامل:**
- کیس `USMLE-36` (سندرم پارانئوپلاستیک لامبرت-ایتون ناشی از سرطان سلول کوچک ریه) در حالت نمونه کامل **MISS** بود، اما پس از اتصال ۵۹K چانک به **Top-1 دقیق** تبدیل شد.
- کیس‌های `USMLE-2` (آمبولی کلسترول)، `USMLE-58` (HUS)، `USMLE-71` (کوفتگی قلبی) و `USMLE-92` (دلیریوم) از رده‌های پایین‌تر به **Top-1** ارتقا یافتند.

---

## ۵. ساختار پوشه‌های کلیدی پروژه

- `app/main.py` — نقطه ورود FastAPI، `lifespan` و ریدایرکت `/` به `/avatar`
- `app/core/config.py` — تنظیمات Pydantic (`Settings`) شامل کلیدها و مدل‌های هر ایجنت
- `app/models/` — مدل‌های داده (`clinical.py`, `source.py`, `anatomy.py`)
- `app/database/` — لایه ذخیره‌سازی (`sqlite_fts.py`, `local_store.py`, `vector_store.py`, `models.py`)
- `app/services/` — هسته منطق تجاری (`clinical_ai.py`, `retrieval.py`, `governance.py`, `ingestion.py`, `pdf_report.py`)
- `app/api/routes.py` — اندپوینت‌های REST (`/health`, `/sources`, `/documents`, `/rag/query`, `/clinical/pre-visit-report`, `/clinical/pre-visit-report/pdf`, `/clinical/medgemma-endpoint`, `/clinical/agents-status`)
- `app/static/` — رابط کاربری وب سه‌بعدی (`avatar.html` و دارایی‌های Three.js)
- `scripts/` — ابزارهای عملیاتی (`build_sqlite_kb.py`, `connect_medgemma.py`, `evaluate_clinical_benchmark.py`, `medgemma2_colab_server.ipynb`, اسکریپت‌های ingestion)
- `tests/test_medical_rag.py` — تست‌های خودکار واحد و یکپارچگی (**۱۰ تست فعال**)
- `Dockerfile`, `render.yaml`, `.dockerignore` — پیکربندی استقرار کانتینری روی Render Free Tier

---

## ۶. راه‌اندازی محلی و اجرای تست‌ها

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -e ".[dev]"

# اجرای تست‌های خودکار (در حالت ایزوله Mock)
set AI_PROVIDER_MODE=mock
pytest -v

# اجرای سرور توسعه
uvicorn app.main:app --reload
```

> **محدودیت‌ها و نکات عملیاتی برای توسعه‌دهنده بعدی:**  
> 1. در Render Free Tier، با خوابیدن کانتینر (حدود ۱۵ دقیقه بی‌کاری)، ثبت پویای `MedGemma 2` در حافظه ریست می‌شود و نیاز به اجرای مجدد `connect_medgemma.py` یا Colab دارد.  
> 2. متغیرهای محیطی حساس (`OPENAI_API_KEY`, `MODEL_3_API_KEY`, `MEDGEMMA_ADMIN_TOKEN`) هرگز در کد یا گیت ذخیره نمی‌شوند و فقط در `.env` محلی یا Environment Variables سرور تنظیم می‌شوند.  
> 3. این سامانه ابزار کمک‌تصمیم پزشک است و مسئولیت نهایی تشخیص و تجویز بر عهده پزشک معالج است.
