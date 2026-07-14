"""Tests for PDF/TXT file loading."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.file_loader import load_descriptions_from_upload, validate_upload


def test_load_descriptions_from_txt():
    content = b"Floor length chiffon evening dress with A line silhouette, V neckline.\n"
    descriptions = load_descriptions_from_upload("sample.txt", content)
    assert len(descriptions) == 1
    assert "chiffon" in descriptions[0]


def test_load_descriptions_from_numbered_txt():
    content = b"1. Mini tulle cocktail dress with sheath silhouette.\n2. Midi velvet prom gown with fit and flare silhouette.\n"
    descriptions = load_descriptions_from_upload("sample.txt", content)
    assert len(descriptions) == 2


def test_validate_upload_rejects_csv():
    with pytest.raises(ValueError, match="Unsupported file type"):
        validate_upload("data.csv", b"a,b,c")


def test_load_descriptions_from_pdf_if_available():
    pdf_path = Path("Product_Description_Dataset_150_Samples.pdf")
    if not pdf_path.exists():
        pytest.skip("PDF dataset not found.")
    content = pdf_path.read_bytes()
    descriptions = load_descriptions_from_upload(pdf_path.name, content)
    assert len(descriptions) == 150
