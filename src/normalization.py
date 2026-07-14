"""Lightweight post-processing normalization for extracted attribute values."""

from __future__ import annotations

import re

# Selected normalization rules (post-processing only; does not replace the model).
_NORMALIZATION_RULES: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"^a\s*line$", re.IGNORECASE), "a-line"),
    (re.compile(r"^a-line$", re.IGNORECASE), "a-line"),
    (re.compile(r"^v\s*neck(line)?$", re.IGNORECASE), "v-neck"),
    (re.compile(r"^v-neck(line)?$", re.IGNORECASE), "v-neck"),
    (re.compile(r"^sweetheart\s*neckline$", re.IGNORECASE), "sweetheart neckline"),
    (re.compile(r"^off\s*shoulder\s*neckline$", re.IGNORECASE), "off-shoulder neckline"),
    (re.compile(r"^three\s*quarter\s*sleeves$", re.IGNORECASE), "three-quarter sleeves"),
    (re.compile(r"^fit\s*and\s*flare\s*silhouette$", re.IGNORECASE), "fit-and-flare silhouette"),
)


def normalize_value(value: str) -> str:
    """Normalize a single extracted attribute string."""
    cleaned = value.strip()
    for pattern, replacement in _NORMALIZATION_RULES:
        if pattern.match(cleaned):
            return replacement
    return cleaned


def normalize_attribute_dict(attributes: dict[str, list[str]]) -> dict[str, list[str]]:
    """Normalize all attribute values while preserving list order and removing dupes."""
    normalized: dict[str, list[str]] = {}
    for key, values in attributes.items():
        seen: set[str] = set()
        result: list[str] = []
        for value in values:
            norm = normalize_value(value)
            if norm not in seen:
                seen.add(norm)
                result.append(norm)
        normalized[key] = result
    return normalized
