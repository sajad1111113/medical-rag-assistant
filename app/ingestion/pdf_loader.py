"""Page-by-page PDF extraction with TOC chapter mapping and scanned-page detection."""

from pathlib import Path
import pymupdf
from pydantic import BaseModel


class ExtractedPage(BaseModel):
    pdf_page_number: int
    printed_page_number: str | None = None
    chapter_number: str = "0"
    chapter_title: str = "Front Matter"
    text: str
    is_scanned_candidate: bool = False
    ocr_status: str = "not_needed"
    has_images: bool = False


def build_page_chapter_map(toc: list[list]) -> list[tuple[int, str, str]]:
    """Build a sorted list of (start_page, chapter_number, chapter_title) from PDF TOC."""
    entries: list[tuple[int, str, str]] = []
    for level, title, page in toc:
        clean_title = str(title).strip()
        if not clean_title:
            continue
        lower = clean_title.lower()
        if level <= 2 or lower.startswith("chapter "):
            parts = clean_title.split(" ", 1)
            lead_num = parts[0].rstrip(":.-")
            if lead_num.isdigit() and len(parts) == 2:
                entries.append((int(page), lead_num, parts[1].lstrip(" -:.\u2013\u2014").strip()))
            elif lower.startswith("chapter ") and len(parts) == 2:
                sub = parts[1].strip().split(" ", 1)
                ch_num = sub[0].rstrip(":.-") if sub[0].rstrip(":.-").isdigit() else "0"
                ch_title = (
                    sub[1].lstrip(" -:.\u2013\u2014").strip()
                    if len(sub) == 2 and ch_num != "0"
                    else parts[1].strip()
                )
                entries.append((int(page), ch_num, ch_title))
            elif level == 1 or (level == 2 and len(clean_title) > 2):
                entries.append((int(page), "0", clean_title))
    entries.sort(key=lambda item: item[0])
    return entries


class PDFLoader:
    """Extracts structured page text from medical PDFs using PyMuPDF."""

    MIN_TEXT_CHARS_THRESHOLD = 30

    def extract_pages(
        self,
        pdf_path: str | Path,
        max_pages: int | None = None,
    ) -> list[ExtractedPage]:
        path = Path(pdf_path)
        if not path.exists():
            raise FileNotFoundError(f"PDF file not found: {path}")

        pages: list[ExtractedPage] = []
        with pymupdf.open(path) as doc:
            chapter_map = build_page_chapter_map(doc.get_toc())
            ch_idx = 0
            current_ch_num, current_ch_title = "0", "Front Matter"

            total = len(doc) if max_pages is None else min(len(doc), max_pages)
            for idx in range(total):
                page_num = idx + 1
                while ch_idx < len(chapter_map) and chapter_map[ch_idx][0] <= page_num:
                    _, current_ch_num, current_ch_title = chapter_map[ch_idx]
                    ch_idx += 1

                page = doc[idx]
                raw_text = page.get_text("text") or ""
                clean_len = len(raw_text.strip())
                images = page.get_images(full=False)
                is_scanned = clean_len < self.MIN_TEXT_CHARS_THRESHOLD
                pages.append(
                    ExtractedPage(
                        pdf_page_number=page_num,
                        printed_page_number=str(page_num),
                        chapter_number=current_ch_num,
                        chapter_title=current_ch_title,
                        text=raw_text.strip(),
                        is_scanned_candidate=is_scanned,
                        ocr_status="ocr_pending" if is_scanned else "not_needed",
                        has_images=len(images) > 0,
                    )
                )
        return pages
