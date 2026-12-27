"""Medical text cleaning and bilingual terminology mapping."""

import re
import unicodedata


def clean_medical_text(text: str) -> str:
    """Clean broken characters and normalize Persian/Arabic letters while preserving medical terms and units."""
    # Convert Arabic Presentation Forms (e.g., from Persian PDF fonts) into standard Unicode letters
    cleaned = unicodedata.normalize("NFKC", text)
    # Normalize Arabic Yeh/Kaf and remove decorative Kashida/Tatweel
    cleaned = cleaned.replace("ي", "ی").replace("ك", "ک").replace("ـ", "")
    # Remove zero-width non-breaking/control junk except standard ZWNJ
    cleaned = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", cleaned)
    # Collapse excessive spaces/newlines without destroying paragraph breaks
    cleaned = re.sub(r"[ \t]+", " ", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def detect_language(text: str) -> str:
    """Detect whether text is primarily Persian ('fa'), English ('en'), or mixed ('mixed')."""
    fa_chars = len(re.findall(r"[\u0600-\u06ff]", text))
    en_chars = len(re.findall(r"[A-Za-z]", text))
    if fa_chars > 0 and en_chars > 0:
        ratio = fa_chars / max(1, fa_chars + en_chars)
        if 0.2 <= ratio <= 0.8:
            return "mixed"
    return "fa" if fa_chars >= en_chars else "en"
