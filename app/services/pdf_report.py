"""Generate structured, RTL Persian clinical PDF reports for physicians."""

from __future__ import annotations

import asyncio
from datetime import datetime
import html
import io
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import uuid

import pymupdf

from app.models.anatomy import ANATOMY_BY_ID
from app.models.clinical import PatientIntake, PreVisitReport

_PERSIAN_DIGITS = str.maketrans("0123456789", "۰۱۲۳۴۵۶۷۸۹")

_SEX_LABELS = {
    "male": "مرد",
    "female": "زن",
    "other": "سایر",
}

_SIDE_LABELS = {
    "left": "چپ",
    "right": "راست",
    "bilateral": "دوطرفه",
    "central": "مرکزی",
}

_CHARACTER_LABELS = {
    "crushing": "فشاری (Crushing)",
    "sharp": "تیز / خنجری (Sharp)",
    "burning": "سوزشی (Burning)",
    "dull": "مبهم / سنگینی (Dull)",
    "colicky": "کولیکی / پیچشی (Colicky)",
    "throbbing": "ضربان‌دار (Throbbing)",
    "radiating": "تیرکشنده (Radiating)",
}


def to_persian_digits(value: str | int | float) -> str:
    """Convert ASCII digits inside Persian labels to Persian digits."""
    return str(value).translate(_PERSIAN_DIGITS)


def _esc(text: object) -> str:
    return html.escape(str(text or ""), quote=True)


def _severity_badge(sev: int | None) -> str:
    if sev is None:
        return '<span class="badge badge-muted">نامشخص</span>'
    if sev >= 8:
        cls = "badge-danger"
    elif sev >= 6:
        cls = "badge-warn"
    elif sev >= 4:
        cls = "badge-info"
    else:
        cls = "badge-ok"
    return f'<span class="badge {cls}">{to_persian_digits(sev)} از ۱۰</span>'


def _unique_nonempty(items: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        s = item.strip()
        if s and s not in seen:
            seen.add(s)
            out.append(s)
    return out


def find_chromium_executable() -> str | None:
    """Locate Microsoft Edge or Google Chrome executable for crisp RTL CSS-to-PDF rendering."""
    candidates = [
        os.environ.get("PDF_BROWSER_PATH", ""),
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
        shutil.which("msedge") or "",
        shutil.which("chrome") or "",
        shutil.which("google-chrome") or "",
        shutil.which("chromium") or "",
    ]
    for path in candidates:
        if path and Path(path).is_file():
            return path
    return None


def render_physician_report_html(
    intake: PatientIntake,
    report: PreVisitReport,
    report_id: str | None = None,
    generated_at: str | None = None,
) -> str:
    """Build a self-contained, strictly RTL Persian HTML document styled for A4 PDF printing."""
    rpt_id = report_id or f"RPT-{uuid.uuid4().hex[:8].upper()}"
    timestamp = generated_at or datetime.now().strftime("%Y-%m-%d  %H:%M")

    sex_fa = _SEX_LABELS.get(intake.sex, intake.sex)
    pmh_text = "، ".join(intake.past_medical_history) if intake.past_medical_history else "موردی ثبت نشده است"
    meds_text = "، ".join(intake.current_medications) if intake.current_medications else "داروی فعلی ثبت نشده است"
    allergies_text = "، ".join(intake.allergies) if intake.allergies else "حساسیت شناخته‌شده‌ای گزارش نشده است"

    # Avatar body regions rows
    avatar_rows_html = ""
    if intake.avatar_locations:
        rows = []
        for idx, loc in enumerate(intake.avatar_locations, start=1):
            meta = ANATOMY_BY_ID.get(loc.body_region)
            fa_name = meta.persian_name if meta else loc.body_region
            en_name = meta.english_name if meta else loc.body_region
            side_fa = _SIDE_LABELS.get(loc.side or "", "—")
            char_fa = _CHARACTER_LABELS.get(loc.character or "", loc.character or "—")
            rows.append(
                f"""
                <tr>
                  <td class="num-col">{to_persian_digits(idx)}</td>
                  <td><strong>{_esc(fa_name)}</strong><div class="sub-en" dir="ltr">{_esc(en_name)}</div></td>
                  <td>{_esc(side_fa)}</td>
                  <td>{_esc(char_fa)}</td>
                  <td>{_severity_badge(loc.severity_1_to_10)}</td>
                </tr>
                """
            )
        avatar_rows_html = f"""
        <table class="data-table">
          <thead>
            <tr>
              <th style="width:36px;">#</th>
              <th>ناحیه آناتومیک (آواتار سه‌بعدی)</th>
              <th style="width:76px;">سمت</th>
              <th style="width:145px;">ماهیت درد / علامت</th>
              <th style="width:88px;">شدت</th>
            </tr>
          </thead>
          <tbody>{''.join(rows)}</tbody>
        </table>
        """
    else:
        avatar_rows_html = '<div class="empty-note">ناحیه خاصی روی آواتار سه‌بعدی انتخاب نشده است (تحلیل بر اساس شرح حال متنی انجام شد).</div>'

    # Differentials
    diffs = report.consensus_differentials or []
    if not diffs:
        for op in report.model_opinions:
            diffs.extend(op.differential_diagnoses)
        diffs = _unique_nonempty(diffs)

    diffs_html = ""
    if diffs:
        diff_cards = []
        for i, diff in enumerate(diffs, start=1):
            priority_badge = (
                '<span class="badge badge-danger">اولویت بالا</span>'
                if i == 1
                else ('<span class="badge badge-warn">احتمال مهم</span>' if i <= 3 else '<span class="badge badge-info">بررسی تکمیلی</span>')
            )
            diff_cards.append(
                f"""
                <div class="diff-row">
                  <div class="diff-rank">{to_persian_digits(i)}</div>
                  <div class="diff-text"><bdi>{_esc(diff)}</bdi></div>
                  <div>{priority_badge}</div>
                </div>
                """
            )
        diffs_html = "".join(diff_cards)
    else:
        diffs_html = '<div class="empty-note">تشخیص افتراقی اولویت‌دار ثبت نشد؛ نیازمند معاینه بالینی مستقیم.</div>'

    # Red flags
    red_flags = _unique_nonempty(report.aggregated_red_flags)
    red_flags_html = ""
    if red_flags:
        items = "".join(f"<li><bdi>{_esc(rf)}</bdi></li>" for rf in red_flags)
        red_flags_html = f"""
        <section class="section card alert-card avoid-break">
          <div class="section-header alert-header">
            <span class="sec-num alert-num">!</span>
            <h2>علائم هشدار و موارد اورژانسی (Red Flags)</h2>
          </div>
          <ul class="bullet-list red-list">{items}</ul>
        </section>
        """

    # Conclusion
    conclusion_text = report.clinical_conclusion.strip() or (
        f"بیمار {to_persian_digits(intake.age)} ساله ({sex_fa}) با شکایت اصلی «{intake.chief_complaint}» بررسی شد. "
        "ارزیابی بالینی مستقیم، کنترل علائم حیاتی و پیگیری تشخیص‌های افتراقی اولویت‌دار توسط پزشک معالج توصیه می‌شود."
    )

    # Potential medications
    potential_meds = _unique_nonempty(report.potential_medications)
    if potential_meds:
        meds_list_html = "".join(
            f'<li><bdi>{_esc(med)}</bdi></li>' for med in potential_meds
        )
    else:
        meds_list_html = '<li>گزینه دارویی پیشنهادی منوط به معاینه مستقیم و تأیید تشخیص قطعی توسط پزشک است.</li>'

    # Workup & clarifying questions
    workup_items = _unique_nonempty(
        [w for op in report.model_opinions for w in op.recommended_workup]
    )
    question_items = _unique_nonempty(
        [q for op in report.model_opinions for q in op.recommended_questions]
    )

    workup_html = (
        "".join(f"<li><bdi>{_esc(w)}</bdi></li>" for w in workup_items)
        if workup_items
        else "<li>آزمایش‌ها و تصویربرداری پایه متناسب با معاینه بالینی</li>"
    )
    questions_html = (
        "".join(f"<li><bdi>{_esc(q)}</bdi></li>" for q in question_items)
        if question_items
        else "<li>شروع دقیق علائم، شدت، عوامل تشدیدکننده و سوابق خانوادگی بررسی شود.</li>"
    )

    # 3-model summary
    role_fa_map = {
        "Medical Information Extractor": "۱. استخراج‌کننده اطلاعات و مترجم کوئری",
        "Medical Evidence Assistant": "۲. دستیار استدلال بالینی مبتنی بر شواهد",
        "Medical Quality Reviewer": "۳. ممیز کیفیت، ایمنی و استنادها",
    }
    models_rows = "".join(
        f"""
        <tr>
          <td><strong>{_esc(role_fa_map.get(op.role, op.role))}</strong><div class="sub-en" dir="ltr">{_esc(op.model_name)}</div></td>
          <td><bdi>{_esc(op.summary)}</bdi></td>
          <td style="text-align:center;">{to_persian_digits(len(op.cited_chunk_ids))}</td>
        </tr>
        """
        for op in report.model_opinions
    )

    # Evidence citations
    if report.retrieved_evidence:
        ev_cards = []
        for idx, ev in enumerate(report.retrieved_evidence, start=1):
            excerpt_clean = ev.excerpt.strip()
            if len(excerpt_clean) > 360:
                excerpt_clean = excerpt_clean[:357] + "..."
            lang_badge = "فارسی (وزارت بهداشت/مرجع)" if ev.language.value == "fa" else "انگلیسی (Textbooks / WHO)"
            ev_cards.append(
                f"""
                <div class="evidence-box avoid-break">
                  <div class="ev-top">
                    <span class="ev-title">{to_persian_digits(idx)}. <bdi>{_esc(ev.full_title)}</bdi> ({_esc(ev.edition)})</span>
                    <span class="badge badge-info">{_esc(lang_badge)}</span>
                  </div>
                  <div class="ev-meta">
                    فصل <bdi>{_esc(ev.chapter_number)}: {_esc(ev.chapter_title)}</bdi> | صفحه <bdi>{_esc(ev.page_number)}</bdi> | شناسه: <span class="mono" dir="ltr">{_esc(ev.chunk_id)}</span>
                  </div>
                  <div class="ev-excerpt" dir="auto">{_esc(excerpt_clean)}</div>
                </div>
                """
            )
        evidence_html = "".join(ev_cards)
    else:
        evidence_html = '<div class="empty-note">شاهد متنی از پایگاه دانش بازیابی نشد.</div>'

    return f"""<!DOCTYPE html>
<html lang="fa" dir="rtl">
<head>
  <meta charset="UTF-8" />
  <title>گزارش بالینی پزشک — {_esc(rpt_id)}</title>
  <style>
    @page {{
      size: A4;
      margin: 12mm 13mm 14mm 13mm;
    }}
    * {{
      box-sizing: border-box;
    }}
    body {{
      margin: 0;
      padding: 0;
      direction: rtl;
      text-align: right;
      font-family: Tahoma, "Segoe UI", Arial, sans-serif;
      font-size: 10.5pt;
      line-height: 1.65;
      color: #1e293b;
      background: #ffffff;
      -webkit-print-color-adjust: exact;
      print-color-adjust: exact;
    }}
    .report-header {{
      background: linear-gradient(135deg, #0f2942 0%, #154c79 100%);
      color: #ffffff;
      border-radius: 10px;
      padding: 14px 18px;
      margin-bottom: 12px;
      border-right: 6px solid #38bdf8;
    }}
    .header-top {{
      display: flex;
      justify-content: space-between;
      align-items: flex-start;
      gap: 12px;
    }}
    .header-title {{
      margin: 0;
      font-size: 15.5pt;
      font-weight: bold;
      letter-spacing: 0;
    }}
    .header-sub {{
      margin: 3px 0 0 0;
      font-size: 9pt;
      color: #bae6fd;
    }}
    .meta-pills {{
      display: flex;
      flex-wrap: wrap;
      gap: 6px;
      justify-content: flex-end;
      font-size: 8.5pt;
    }}
    .meta-pill {{
      background: rgba(255, 255, 255, 0.14);
      border: 1px solid rgba(255, 255, 255, 0.25);
      border-radius: 999px;
      padding: 3px 10px;
      white-space: nowrap;
    }}
    .disclaimer-bar {{
      background: #fffbeb;
      border: 1px solid #f59e0b;
      border-right: 5px solid #d97706;
      color: #92400e;
      border-radius: 8px;
      padding: 8px 12px;
      font-size: 9pt;
      margin-bottom: 12px;
      font-weight: bold;
    }}
    .section {{
      margin-bottom: 12px;
    }}
    .card {{
      background: #ffffff;
      border: 1px solid #cbd5e1;
      border-radius: 9px;
      padding: 11px 14px;
    }}
    .avoid-break {{
      break-inside: avoid;
      page-break-inside: avoid;
    }}
    .section-header {{
      display: flex;
      align-items: center;
      gap: 8px;
      border-bottom: 1px solid #e2e8f0;
      padding-bottom: 6px;
      margin-bottom: 9px;
    }}
    .sec-num {{
      width: 22px;
      height: 22px;
      border-radius: 6px;
      background: #0284c7;
      color: #ffffff;
      font-size: 9.5pt;
      font-weight: bold;
      display: inline-flex;
      align-items: center;
      justify-content: center;
      flex-shrink: 0;
    }}
    .section-header h2 {{
      margin: 0;
      font-size: 11.5pt;
      color: #0f2942;
      font-weight: bold;
    }}
    .alert-card {{
      background: #fef2f2;
      border-color: #fecaca;
      border-right: 5px solid #dc2626;
    }}
    .alert-header {{
      border-bottom-color: #fecaca;
    }}
    .alert-header h2 {{
      color: #991b1b;
    }}
    .alert-num {{
      background: #dc2626;
    }}
    .conclusion-card {{
      background: #f0f9ff;
      border-color: #bae6fd;
      border-right: 5px solid #0284c7;
    }}
    .conclusion-text {{
      margin: 0;
      font-size: 10.5pt;
      color: #0c4a6e;
      line-height: 1.75;
      font-weight: bold;
    }}
    .meds-card {{
      background: #f8fafc;
      border-color: #cbd5e1;
      border-right: 5px solid #0d9488;
    }}
    .info-grid {{
      display: grid;
      grid-template-columns: repeat(3, 1fr);
      gap: 8px;
      margin-bottom: 9px;
    }}
    .info-cell {{
      background: #f8fafc;
      border: 1px solid #e2e8f0;
      border-radius: 7px;
      padding: 6px 9px;
    }}
    .info-label {{
      font-size: 8.2pt;
      color: #64748b;
      margin-bottom: 2px;
    }}
    .info-value {{
      font-size: 9.8pt;
      color: #0f172a;
      font-weight: bold;
      word-break: break-word;
    }}
    .hpi-box {{
      background: #f8fafc;
      border: 1px solid #e2e8f0;
      border-right: 4px solid #64748b;
      border-radius: 7px;
      padding: 8px 11px;
      font-size: 10pt;
      color: #1e293b;
    }}
    .hpi-title {{
      font-size: 8.5pt;
      color: #475569;
      font-weight: bold;
      margin-bottom: 3px;
    }}
    .data-table {{
      width: 100%;
      border-collapse: collapse;
      font-size: 9.3pt;
    }}
    .data-table th {{
      background: #f1f5f9;
      color: #0f2942;
      font-weight: bold;
      padding: 6px 8px;
      border: 1px solid #cbd5e1;
      text-align: right;
    }}
    .data-table td {{
      padding: 6px 8px;
      border: 1px solid #e2e8f0;
      vertical-align: middle;
    }}
    .num-col {{
      text-align: center !important;
      font-weight: bold;
      color: #475569;
    }}
    .sub-en {{
      font-size: 8pt;
      color: #64748b;
      text-align: right;
      margin-top: 1px;
    }}
    .badge {{
      display: inline-block;
      padding: 2px 8px;
      border-radius: 999px;
      font-size: 8.2pt;
      font-weight: bold;
      white-space: nowrap;
    }}
    .badge-danger {{ background: #fee2e2; color: #991b1b; border: 1px solid #fca5a5; }}
    .badge-warn   {{ background: #fef3c7; color: #92400e; border: 1px solid #fcd34d; }}
    .badge-info   {{ background: #e0f2fe; color: #075985; border: 1px solid #7dd3fc; }}
    .badge-ok     {{ background: #dcfce7; color: #166534; border: 1px solid #86efac; }}
    .badge-muted  {{ background: #f1f5f9; color: #475569; border: 1px solid #cbd5e1; }}
    .diff-row {{
      display: flex;
      align-items: center;
      gap: 10px;
      padding: 7px 10px;
      background: #f8fafc;
      border: 1px solid #e2e8f0;
      border-radius: 7px;
      margin-bottom: 6px;
    }}
    .diff-rank {{
      width: 22px;
      height: 22px;
      border-radius: 50%;
      background: #0f2942;
      color: #ffffff;
      font-size: 9pt;
      font-weight: bold;
      display: inline-flex;
      align-items: center;
      justify-content: center;
      flex-shrink: 0;
    }}
    .diff-text {{
      flex: 1;
      font-weight: bold;
      font-size: 10pt;
      color: #0f172a;
    }}
    .bullet-list {{
      margin: 4px 0 0 0;
      padding-right: 18px;
      padding-left: 0;
    }}
    .bullet-list li {{
      margin-bottom: 5px;
      font-size: 9.8pt;
    }}
    .red-list li {{
      color: #7f1d1d;
      font-weight: bold;
    }}
    .two-col {{
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 10px;
    }}
    .sub-box {{
      background: #ffffff;
      border: 1px solid #e2e8f0;
      border-radius: 8px;
      padding: 9px 11px;
    }}
    .sub-box h3 {{
      margin: 0 0 6px 0;
      font-size: 10pt;
      color: #0f2942;
      border-bottom: 1px solid #f1f5f9;
      padding-bottom: 4px;
    }}
    .drug-warning-box {{
      margin-top: 8px;
      background: #fff7ed;
      border: 1px solid #fed7aa;
      border-right: 4px solid #ea580c;
      border-radius: 7px;
      padding: 8px 11px;
      font-size: 9.5pt;
      color: #7c2d12;
    }}
    .evidence-box {{
      background: #f8fafc;
      border: 1px solid #cbd5e1;
      border-right: 4px solid #0284c7;
      border-radius: 7px;
      padding: 8px 11px;
      margin-bottom: 7px;
    }}
    .ev-top {{
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 8px;
      margin-bottom: 3px;
    }}
    .ev-title {{
      font-weight: bold;
      font-size: 9.5pt;
      color: #0f2942;
    }}
    .ev-meta {{
      font-size: 8.3pt;
      color: #475569;
      margin-bottom: 4px;
    }}
    .ev-excerpt {{
      font-size: 8.8pt;
      color: #334155;
      background: #ffffff;
      border: 1px solid #e2e8f0;
      border-radius: 5px;
      padding: 5px 8px;
      line-height: 1.55;
      text-align: start;
    }}
    .mono {{
      font-family: Consolas, monospace;
      font-size: 8pt;
    }}
    .empty-note {{
      font-size: 9.3pt;
      color: #64748b;
      background: #f8fafc;
      border: 1px dashed #cbd5e1;
      border-radius: 6px;
      padding: 8px 10px;
    }}
    .sign-footer {{
      margin-top: 14px;
      border-top: 1.5px solid #cbd5e1;
      padding-top: 10px;
      display: flex;
      justify-content: space-between;
      align-items: flex-end;
      font-size: 9pt;
      color: #475569;
    }}
    .sign-box {{
      width: 220px;
      border-top: 1px dashed #94a3b8;
      padding-top: 4px;
      text-align: center;
      font-size: 8.5pt;
      color: #64748b;
    }}
  </style>
</head>
<body>
  <header class="report-header">
    <div class="header-top">
      <div>
        <h1 class="header-title">گزارش بالینی پیش‌ویزیت و خلاصه وضعیت بیمار</h1>
        <p class="header-sub">سامانه پشتیبان تصمیم‌گیری پزشک مبتنی بر پایگاه دانش پزشکی (Medical RAG + 3-Stage AI)</p>
      </div>
      <div class="meta-pills">
        <span class="meta-pill">شناسه: <bdi>{_esc(rpt_id)}</bdi></span>
        <span class="meta-pill">تاریخ: <bdi>{_esc(timestamp)}</bdi></span>
        <span class="meta-pill">شواهد علمی: {to_persian_digits(len(report.retrieved_evidence))} سند</span>
      </div>
    </div>
  </header>

  <div class="disclaimer-bar">
    {_esc(report.clinical_disclaimer)}
  </div>

  <!-- Section 1: Patient Description & History -->
  <section class="section card avoid-break">
    <div class="section-header">
      <span class="sec-num">۱</span>
      <h2>مشخصات بالینی و توضیحات بیمار</h2>
    </div>
    <div class="info-grid">
      <div class="info-cell">
        <div class="info-label">سن و جنس</div>
        <div class="info-value">{to_persian_digits(intake.age)} ساله — {_esc(sex_fa)}</div>
      </div>
      <div class="info-cell">
        <div class="info-label">شکایت اصلی (Chief Complaint)</div>
        <div class="info-value"><bdi>{_esc(intake.chief_complaint)}</bdi></div>
      </div>
      <div class="info-cell">
        <div class="info-label">حساسیت دارویی / غذایی</div>
        <div class="info-value"><bdi>{_esc(allergies_text)}</bdi></div>
      </div>
      <div class="info-cell" style="grid-column: span 2;">
        <div class="info-label">سوابق بیماری قبلی (PMH)</div>
        <div class="info-value"><bdi>{_esc(pmh_text)}</bdi></div>
      </div>
      <div class="info-cell">
        <div class="info-label">داروهای فعلی بیمار</div>
        <div class="info-value"><bdi>{_esc(meds_text)}</bdi></div>
      </div>
    </div>
    <div class="hpi-box">
      <div class="hpi-title">شرح حال و توضیحات کامل بیمار (History of Present Illness):</div>
      <div><bdi>{_esc(intake.history_of_present_illness)}</bdi></div>
    </div>
  </section>

  <!-- Section 2: 3D Anatomical Symptom Locations -->
  <section class="section card avoid-break">
    <div class="section-header">
      <span class="sec-num">۲</span>
      <h2>نواحی آناتومیک ثبت‌شده روی آواتار سه‌بعدی</h2>
    </div>
    {avatar_rows_html}
  </section>

  <!-- Section 3: Urgent Red Flags -->
  {red_flags_html}

  <!-- Section 4: Differentials / Probabilities -->
  <section class="section card avoid-break">
    <div class="section-header">
      <span class="sec-num">۳</span>
      <h2>احتمالات بالینی و تشخیص‌های افتراقی اولویت‌دار</h2>
    </div>
    {diffs_html}
  </section>

  <!-- Section 5: Clinical Conclusion -->
  <section class="section card conclusion-card avoid-break">
    <div class="section-header">
      <span class="sec-num">۴</span>
      <h2>نتیجه‌گیری بالینی و جمع‌بندی نهایی برای پزشک</h2>
    </div>
    <p class="conclusion-text"><bdi>{_esc(conclusion_text)}</bdi></p>
    {"".join(f'<div style="margin-top:6px; padding:6px 8px; background:#fffbeb; border:1px solid #fcd34d; border-right:3px solid #d97706; border-radius:4px; font-size:8.6pt; color:#92400e;"><strong>تضادهای تشخیصی و رأی داور:</strong> <bdi>{_esc(c)}</bdi></div>' for c in (report.diagnostic_conflicts or []))}
  </section>

  <!-- Section 6: Potential Medications & Drug Interactions -->
  <section class="section card meds-card avoid-break">
    <div class="section-header">
      <span class="sec-num">۵</span>
      <h2>داروهای احتمالی و بررسی ایمنی دارویی (صرفاً جهت بررسی پزشک)</h2>
    </div>
    <div style="font-size:8.8pt; color:#0f766e; font-weight:bold; margin-bottom:4px;">
      گزینه‌های دارویی محتمل مطابق شواهد علمی (نیازمند تأیید تشخیص، دوز دقیق و بررسی منع مصرف توسط پزشک):
    </div>
    <ul class="bullet-list">{meds_list_html}</ul>
    <div class="drug-warning-box">
      <strong>بررسی تداخلات و داروهای فعلی بیمار:</strong> <bdi>{_esc(report.drug_interaction_notice)}</bdi>
    </div>
  </section>

  <!-- Section 7: Recommended Workup & Clarifying Questions -->
  <section class="section card avoid-break">
    <div class="section-header">
      <span class="sec-num">۶</span>
      <h2>اقدامات تشخیصی و سؤالات تکمیلی پیشنهادی در ویزیت</h2>
    </div>
    <div class="two-col">
      <div class="sub-box">
        <h3>آزمایش‌ها، نوار قلب و تصویربرداری پیشنهادی</h3>
        <ul class="bullet-list">{workup_html}</ul>
      </div>
      <div class="sub-box">
        <h3>سؤالات تکمیلی جهت پرسش از بیمار</h3>
        <ul class="bullet-list">{questions_html}</ul>
      </div>
    </div>
  </section>

  <!-- Section 8: Tri-Model Audit & RAG Evidence -->
  <section class="section card avoid-break">
    <div class="section-header">
      <span class="sec-num">۷</span>
      <h2>خلاصه ارزیابی پایپ‌لاین ۳ ایجنتی</h2>
    </div>
    <table class="data-table">
      <thead>
        <tr>
          <th style="width:190px;">نقش و مدل هوش مصنوعی</th>
          <th>خلاصه تحلیل و ممیزی</th>
          <th style="width:72px;">تعداد استناد</th>
        </tr>
      </thead>
      <tbody>{models_rows}</tbody>
    </table>
  </section>

  <section class="section card">
    <div class="section-header">
      <span class="sec-num">۸</span>
      <h2>مستندات و منابع علمی بازیابی‌شده از RAG</h2>
    </div>
    {evidence_html}
  </section>

  <footer class="sign-footer avoid-break">
    <div>
      <div>این گزارش به‌صورت خودکار برای تسهیل ویزیت پزشکی تولید شده است و فاقد هویت اسمی بیمار است.</div>
      <div>تکیه‌گاه علمی: کتب مرجع پزشکی و پروتکل‌های وزارت بهداشت بارگذاری‌شده در پایگاه دانش.</div>
    </div>
    <div class="sign-box">مهر و امضای پزشک معالج</div>
  </footer>
</body>
</html>
"""


def _render_pdf_with_chromium(html_content: str, browser_exe: str) -> bytes:
    """Render HTML to A4 PDF synchronously via headless Edge/Chrome."""
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        html_path = tmp / "physician_report.html"
        pdf_path = tmp / "physician_report.pdf"
        html_path.write_text(html_content, encoding="utf-8")

        cmd = [
            browser_exe,
            "--headless=new",
            "--disable-gpu",
            "--no-sandbox",
            "--disable-dev-shm-usage",
            "--no-pdf-header-footer",
            f"--print-to-pdf={pdf_path}",
            html_path.as_uri(),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
        if not pdf_path.is_file() or pdf_path.stat().st_size == 0:
            raise RuntimeError(
                f"Chromium PDF rendering failed (rc={proc.returncode}): {proc.stderr.strip()}"
            )
        return pdf_path.read_bytes()


def _render_pdf_fallback_pymupdf(
    intake: PatientIntake,
    report: PreVisitReport,
    report_id: str,
) -> bytes:
    """Minimal fallback PDF renderer using PyMuPDF Story + DocumentWriter if no Chromium browser is available."""
    simple_html = render_physician_report_html(intake, report, report_id=report_id)
    buf = io.BytesIO()
    writer = pymupdf.DocumentWriter(buf)
    story = pymupdf.Story(html=simple_html)
    mediabox = pymupdf.paper_rect("a4")
    where = mediabox + (36, 36, -36, -36)
    more = True
    while more:
        dev = writer.begin_page(mediabox)
        more, _ = story.place(where)
        story.draw(dev, None)
        writer.end_page()
    writer.close()
    return buf.getvalue()


async def generate_physician_report_pdf(
    intake: PatientIntake,
    report: PreVisitReport,
    report_id: str | None = None,
    generated_at: str | None = None,
) -> bytes:
    """Render an RTL Persian clinical PDF report asynchronously."""
    rpt_id = report_id or f"RPT-{uuid.uuid4().hex[:8].upper()}"
    html_content = render_physician_report_html(
        intake, report, report_id=rpt_id, generated_at=generated_at
    )
    browser_exe = find_chromium_executable()
    if browser_exe:
        return await asyncio.to_thread(_render_pdf_with_chromium, html_content, browser_exe)
    return await asyncio.to_thread(_render_pdf_fallback_pymupdf, intake, report, rpt_id)
