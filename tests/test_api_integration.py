"""Integration tests using the real trained model."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from api.dependencies import reset_extractor
from api.main import app
from src.config import BEST_MODEL_DIR
from src.inference import ProductAttributeExtractor
from src.labels import ATTRIBUTE_KEYS


@pytest.fixture(scope="module")
def real_client():
    if not (BEST_MODEL_DIR / "config.json").exists():
        pytest.skip("Trained model not found.")
    reset_extractor()
    with TestClient(app) as client:
        yield client
    reset_extractor()


@pytest.mark.integration
def test_real_model_health(real_client):
    response = real_client.get("/health")
    assert response.status_code == 200
    assert response.json()["model_loaded"] is True


@pytest.mark.integration
def test_real_model_extract(real_client):
    text = "Floor length chiffon bridesmaid dress with pleated bodice and V neckline available in sage"
    response = real_client.post("/extract", json={"text": text})
    assert response.status_code == 200
    data = response.json()
    assert set(data.keys()) == set(ATTRIBUTE_KEYS)
    assert data["fabric"]
    assert data["color"]
