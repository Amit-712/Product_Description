"""Load product descriptions from uploaded PDF or TXT files."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path

from pypdf import PdfReader

from src.import_raw import normalize_whitespace, parse_numbered_lines

ALLOWED_EXTENSIONS: frozenset[str] = frozenset({".pdf", ".txt"})
MAX_UPLOAD_BYTES: int = 5 * 1024 * 1024  # 5 MB


def _descriptions_from_plain_text(raw: str) -> list[str]:
    """Parse TXT content into individual descriptions."""
    numbered = parse_numbered_lines(raw)
    if numbered:
        return numbered

    lines = [
        normalize_whitespace(line)
        for line in raw.splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    return lines


def _extract_pdf_text(content: bytes) -> str:
    """Extract text from PDF bytes."""
    reader = PdfReader(BytesIO(content))
    pages = [page.extract_text() or "" for page in reader.pages]
    return "\n".join(pages)


def validate_upload(filename: str, content: bytes) -> None:
    """Validate uploaded file type and size."""
    suffix = Path(filename).suffix.lower()
    if suffix not in ALLOWED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file type '{suffix}'. Upload a .pdf or .txt file."
        )
    if not content:
        raise ValueError("Uploaded file is empty.")
    if len(content) > MAX_UPLOAD_BYTES:
        raise ValueError(
            f"File exceeds maximum upload size of {MAX_UPLOAD_BYTES // (1024 * 1024)} MB."
        )


def load_descriptions_from_upload(filename: str, content: bytes) -> list[str]:
    """Return product descriptions parsed from an uploaded PDF or TXT file."""
    validate_upload(filename, content)

    suffix = Path(filename).suffix.lower()
    if suffix == ".txt":
        raw = content.decode("utf-8-sig")
        descriptions = _descriptions_from_plain_text(raw)
    else:
        raw = _extract_pdf_text(content)
        descriptions = _descriptions_from_plain_text(raw)

    descriptions = [d for d in descriptions if d.strip()]
    if not descriptions:
        raise ValueError("No product descriptions found in the uploaded file.")

    return descriptions
