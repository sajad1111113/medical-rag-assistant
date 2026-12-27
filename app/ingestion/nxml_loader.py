"""NCBI Bookshelf BITS/NXML archive extractor for open-access medical textbooks & guidelines."""

from pathlib import Path
import re
import tarfile
import xml.etree.ElementTree as ET

from app.models.source import SourceSectionInput
from app.processing.text_cleaner import clean_medical_text

_CHAPTER_NUM_RE = re.compile(r"^(?:chapter|ch\.?)\s*(\d+)", re.IGNORECASE)
_LEAD_NUM_RE = re.compile(r"^(\d+)[\s.:-]+(.+)$")
_SKIP_FILENAME_PREFIXES = ("rl.", "rl_", "fm.", "fm_", "toc", "cover", "glossary", "gl.")


def _extract_text(elem: ET.Element | None) -> str:
    if elem is None:
        return ""
    return " ".join("".join(elem.itertext()).split()).strip()


def _strip_noise_elements(root: ET.Element) -> None:
    """Remove bibliography/reference lists and figure-only metadata before text extraction."""
    for parent in root.iter():
        to_remove = [
            child for child in list(parent)
            if child.tag in {"ref-list", "back", "fn-group", "ack", "contrib-group", "permissions"}
        ]
        for child in to_remove:
            parent.remove(child)


def _extract_nxml_sections(xml_bytes: bytes, fallback_idx: int) -> list[SourceSectionInput]:
    try:
        root = ET.fromstring(xml_bytes)
    except ET.ParseError:
        return []

    _strip_noise_elements(root)

    # Check if this is a book-part-wrapper (per-chapter file) or a full book
    parts = root.findall(".//book-part")
    if not parts:
        # Fallback for single-document XML articles
        body = root.find(".//body")
        title_el = root.find(".//title-group/title") or root.find(".//book-title")
        title = _extract_text(title_el) or f"Section {fallback_idx}"
        content = clean_medical_text(_extract_text(body))
        if len(content) >= 60:
            return [
                SourceSectionInput(
                    chapter_number=str(fallback_idx),
                    chapter_title=title[:200],
                    page_number=str(fallback_idx),
                    content=content,
                )
            ]
        return []

    sections: list[SourceSectionInput] = []
    for p_idx, part in enumerate(parts, start=1):
        # Skip nested child book-parts if they share the same body
        label_el = part.find("./book-part-meta/label")
        title_el = part.find("./book-part-meta/title-group/title")
        label_txt = _extract_text(label_el)
        title_txt = _extract_text(title_el) or f"Section {fallback_idx}.{p_idx}"

        if title_txt.lower() in {"glossary", "references", "abbreviations", "acknowledgments", "preface"}:
            continue

        ch_num = str(fallback_idx)
        m = _CHAPTER_NUM_RE.search(label_txt) or _CHAPTER_NUM_RE.search(title_txt)
        if m:
            ch_num = m.group(1)
        else:
            m2 = _LEAD_NUM_RE.match(title_txt)
            if m2:
                ch_num = m2.group(1)
                title_txt = m2.group(2).strip()

        body = part.find("./body")
        if body is None:
            continue

        # Collect prose paragraphs cleanly, preserving section headings
        paragraphs: list[str] = []
        for elem in body.iter():
            if elem.tag in {"title", "p", "li"}:
                txt = _extract_text(elem)
                if len(txt) >= 15:
                    paragraphs.append(txt)

        joined = clean_medical_text("\n".join(paragraphs))
        if len(joined) >= 80:
            sections.append(
                SourceSectionInput(
                    chapter_number=ch_num,
                    chapter_title=title_txt[:220],
                    page_number=f"sec-{fallback_idx}.{p_idx}",
                    content=joined,
                )
            )
    return sections


def extract_sections_from_litarch_tarball(
    tar_path: Path,
    max_chapters: int | None = None,
) -> list[SourceSectionInput]:
    """Extract clean clinical sections from an NCBI LitArch .tar.gz archive."""
    sections: list[SourceSectionInput] = []
    idx = 0
    with tarfile.open(tar_path, mode="r:gz") as tf:
        for member in tf:
            if not member.isfile():
                continue
            name_lower = Path(member.name).name.lower()
            if not name_lower.endswith((".nxml", ".xml")):
                continue
            if name_lower.startswith(_SKIP_FILENAME_PREFIXES):
                continue
            fh = tf.extractfile(member)
            if fh is None:
                continue
            idx += 1
            extracted = _extract_nxml_sections(fh.read(), fallback_idx=idx)
            sections.extend(extracted)
            if max_chapters and len(sections) >= max_chapters:
                break
    return sections[:max_chapters] if max_chapters else sections
