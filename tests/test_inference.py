"""Tests for inference pipeline."""

from __future__ import annotations

import pytest

from src.config import BEST_MODEL_DIR
from src.inference import (
    ProductAttributeExtractor,
    attributes_from_bio,
    empty_attribute_dict,
    repair_bio_sequence,
)
from src.labels import ATTRIBUTE_KEYS


@pytest.fixture(scope="module")
def extractor() -> ProductAttributeExtractor:
    if not (BEST_MODEL_DIR / "config.json").exists():
        pytest.skip("Trained model not found.")
    return ProductAttributeExtractor(model_path=BEST_MODEL_DIR)


def test_empty_attribute_dict_has_all_keys():
    result = empty_attribute_dict()
    assert set(result.keys()) == set(ATTRIBUTE_KEYS)
    assert all(value == [] for value in result.values())


def test_repair_bio_sequence_fixes_orphan_i_tag():
    repaired = repair_bio_sequence(["O", "I-COLOR", "B-FABRIC"])
    assert repaired == ["O", "B-COLOR", "B-FABRIC"]


def test_repair_bio_sequence_fixes_type_switch():
    repaired = repair_bio_sequence(["B-FABRIC", "I-COLOR"])
    assert repaired == ["B-FABRIC", "B-COLOR"]


def test_attributes_from_bio_groups_entities():
    text = "Red satin gown"
    bio = ["B-COLOR", "B-FABRIC", "B-CATEGORY"]
    offsets = [(0, 3), (4, 9), (10, 14)]
    result = attributes_from_bio(text, bio, offsets, normalize=False)
    assert result["color"] == ["Red"]
    assert result["fabric"] == ["satin"]
    assert result["category"] == ["gown"]


def test_extractor_returns_all_keys(extractor: ProductAttributeExtractor):
    result = extractor.extract("Red satin A line gown with sweetheart neckline")
    assert set(result.keys()) == set(ATTRIBUTE_KEYS)


def test_extractor_example_description(extractor: ProductAttributeExtractor):
    text = "Floor length chiffon bridesmaid dress with pleated bodice and V neckline available in sage"
    result = extractor.extract(text)
    assert "chiffon" in result["fabric"] or "chiffon" in [f.lower() for f in result["fabric"]]
    assert len(result["category"]) >= 1
    assert "sage" in result["color"]


def test_extractor_unseen_template_structure(extractor: ProductAttributeExtractor):
    """Test on held-out template from test split (organza maxi dress pattern)."""
    text = (
        "Tea length organza maxi dress with bodycon silhouette, one shoulder neckline, "
        "spaghetti straps, open back, available in burgundy."
    )
    result = extractor.extract(text)
    assert result["length"]
    assert result["fabric"]
    assert result["category"]
    assert result["color"]
