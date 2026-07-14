"""Tests for file upload extraction endpoint."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient

from api.dependencies import reset_extractor, set_extractor
from api.main import app
from src.labels import ATTRIBUTE_KEYS


@pytest.fixture
def mock_extractor():
    mock = MagicMock()

    def _extract(text: str) -> dict[str, list[str]]:
        return {
            "category": ["evening dress"],
            "silhouette": ["A line silhouette"],
            "fabric": ["chiffon"],
            "neckline": ["V neckline"],
            "sleeve": ["long sleeves"],
            "length": ["Floor length"],
            "embellishment": ["beaded bodice"],
            "color": ["navy blue"],
        }

    mock.extract.side_effect = _extract
    set_extractor(mock)
    yield mock
    reset_extractor()


@pytest.fixture
def client(mock_extractor):
    with TestClient(app) as test_client:
        yield test_client


def test_extract_file_txt(client, mock_extractor):
    content = (
        "Floor length chiffon evening dress with A line silhouette, V neckline, "
        "long sleeves, beaded bodice, available in navy blue.\n"
        "Tea length satin bridesmaid dress with mermaid silhouette, sweetheart neckline, "
        "cap sleeves, floral embroidery, available in sage."
    )
    response = client.post(
        "/extract/file",
        files={"file": ("descriptions.txt", content.encode("utf-8"), "text/plain")},
    )
    assert response.status_code == 200
    data = response.json()
    assert data["filename"] == "descriptions.txt"
    assert data["count"] == 2
    assert len(data["results"]) == 2
    assert set(data["results"][0].keys()) == set(ATTRIBUTE_KEYS) | {"text"}
    assert mock_extractor.extract.call_count == 2


def test_extract_file_pdf(client, mock_extractor):
    pdf_path = "G:/product description/Product_Description_Dataset_150_Samples.pdf"
    try:
        pdf_bytes = open(pdf_path, "rb").read()
    except FileNotFoundError:
        pytest.skip("PDF dataset not found on disk.")

    response = client.post(
        "/extract/file",
        files={"file": ("Product_Description_Dataset_150_Samples.pdf", pdf_bytes, "application/pdf")},
    )
    assert response.status_code == 200
    data = response.json()
    assert data["count"] == 150
    assert len(data["results"]) == 150
    assert mock_extractor.extract.call_count == 150


def test_extract_file_empty(client):
    response = client.post(
        "/extract/file",
        files={"file": ("empty.txt", b"", "text/plain")},
    )
    assert response.status_code == 422


def test_extract_file_unsupported_type(client):
    response = client.post(
        "/extract/file",
        files={"file": ("data.csv", b"a,b,c", "text/csv")},
    )
    assert response.status_code == 422


def test_extract_file_response_structure(client, mock_extractor):
    content = "Mini tulle cocktail dress with sheath silhouette, boat neckline, puff sleeves, ruffle hem, available in emerald green."
    response = client.post(
        "/extract/file",
        files={"file": ("one.txt", content.encode("utf-8"), "text/plain")},
    )
    assert response.status_code == 200
    item = response.json()["results"][0]
    assert item["text"] == content
    assert item["fabric"] == ["chiffon"]
