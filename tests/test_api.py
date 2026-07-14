"""Tests for FastAPI extraction endpoints."""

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
    mock.extract.return_value = {
        "category": ["gown"],
        "silhouette": ["A line"],
        "fabric": ["satin"],
        "neckline": ["sweetheart neckline"],
        "sleeve": [],
        "length": [],
        "embellishment": [],
        "color": ["Red"],
    }
    set_extractor(mock)
    yield mock
    reset_extractor()


@pytest.fixture
def client(mock_extractor):
    with TestClient(app) as test_client:
        yield test_client


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert data["model_loaded"] is True


def test_extract_valid_request(client, mock_extractor):
    response = client.post(
        "/extract",
        json={"text": "Red satin A line gown with sweetheart neckline"},
    )
    assert response.status_code == 200
    data = response.json()
    assert data["category"] == ["gown"]
    assert data["fabric"] == ["satin"]
    assert data["color"] == ["Red"]
    mock_extractor.extract.assert_called_once()


def test_extract_response_has_all_attribute_keys(client, mock_extractor):
    response = client.post("/extract", json={"text": "Velvet midi dress in teal"})
    data = response.json()
    assert set(data.keys()) == set(ATTRIBUTE_KEYS)


def test_extract_multiple_values(client, mock_extractor):
    mock_extractor.extract.return_value = {
        key: [] for key in ATTRIBUTE_KEYS
    } | {"color": ["sage", "dusty blue"]}
    response = client.post("/extract", json={"text": "Dress in sage and dusty blue"})
    assert response.status_code == 200
    assert response.json()["color"] == ["sage", "dusty blue"]


def test_extract_missing_text(client):
    response = client.post("/extract", json={})
    assert response.status_code == 422


def test_extract_empty_text(client):
    response = client.post("/extract", json={"text": ""})
    assert response.status_code == 422


def test_extract_whitespace_only(client):
    response = client.post("/extract", json={"text": "   "})
    assert response.status_code == 422


def test_extract_text_too_long(client):
    response = client.post("/extract", json={"text": "x" * 513})
    assert response.status_code == 422


def test_extract_unknown_description(client, mock_extractor):
    mock_extractor.extract.return_value = {key: [] for key in ATTRIBUTE_KEYS}
    response = client.post(
        "/extract",
        json={"text": "Completely unknown product phrase with no fashion terms"},
    )
    assert response.status_code == 200
    assert all(response.json()[key] == [] for key in ATTRIBUTE_KEYS)


def test_model_loading_behavior(mock_extractor):
    """Verify singleton extractor is used without reload per request."""
    with TestClient(app) as test_client:
        test_client.post("/extract", json={"text": "Satin gown in red"})
        test_client.post("/extract", json={"text": "Lace dress in blue"})
        assert mock_extractor.extract.call_count == 2
