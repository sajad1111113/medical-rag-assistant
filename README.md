# سامانه هوشمند دانش پزشکی و پشتیبان تصمیمگیری بالینی (Medical RAG)

هسته دانشی مبتنی بر RAG برای بازیابی شواهد پزشکی از منابع معتبر (انگلیسی و فارسی) و تحلیل همزمان توسط سه مدل هوش مصنوعی، همراه با حاکمیت سختگیرانه منابع (Source Governance).

## مستندات معماری
- [سند جامع طراحی و پیادهسازی](docs/medical-rag-architecture.md)

## ساختار پروژه
- `app/models/`: اسکیمای کامل منابع علمی، قطعات دانش (Chunks)، شرح حال بیمار و خروجی تحلیل ۳ مدله.
- `app/services/governance.py`: ثبت، تأیید، کنترل مجوز، غیرفعالسازی و جایگزینی نسخه منابع.
- `app/services/ingestion.py`: قطعهبندی (Chunking) با حفظ شماره صفحه/فصل و هدر زمینه.
- `app/services/retrieval.py`: بازیابی هیبریدی (معنایی + لغوی) دوزبانه (فارسی/انگلیسی) با فیلتر حاکمیتی.
- `app/services/clinical_ai.py`: لایه تحلیل موازی توسط ۳ مدل هوش مصنوعی (با حالت Mock برای تست بدون کلید API و ساختار آماده اتصال به Gemini / OpenAI / Claude).
- `app/api/routes.py`: اندپوینتهای REST API.
- `data/sample_sources.json`: دادههای نمونه از Harrison، Sabiston و کتاب قلب دکتر ابراهیم نعمتپور برای تست سرتاسری.

## نصب و اجرا

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -e ".[dev]"
uvicorn app.main:app --reload
```

## اجرای تستها

```bash
pytest -v
```
