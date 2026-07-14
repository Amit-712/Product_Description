"""Entity reconstruction and attribute extraction from BIO predictions."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForTokenClassification, PreTrainedModel, PreTrainedTokenizerBase

from src.config import BEST_MODEL_DIR, MAX_SEQ_LENGTH
from src.labels import ATTRIBUTE_KEYS, ID2LABEL, O_LABEL, entity_type_from_bio
from src.normalization import normalize_attribute_dict
from src.tokenization import load_tokenizer

logger = logging.getLogger(__name__)


@dataclass
class EntitySpan:
    """A reconstructed entity with character offsets."""

    start: int
    end: int
    label: str
    text: str


def repair_bio_sequence(bio_labels: list[str]) -> list[str]:
    """Repair invalid BIO transitions deterministically.

    Rules:
    - ``I-X`` following ``O`` or start-of-sequence becomes ``B-X``.
    - ``I-X`` following an entity of a different type becomes ``B-X``.
    """
    repaired: list[str] = []
    prev_type: str | None = None

    for label in bio_labels:
        if label == O_LABEL:
            repaired.append(O_LABEL)
            prev_type = None
            continue

        entity_type = entity_type_from_bio(label)
        if entity_type is None:
            repaired.append(label)
            prev_type = None
            continue

        if label.startswith("I-"):
            if prev_type is None or prev_type != entity_type:
                label = f"B-{entity_type}"

        repaired.append(label)
        prev_type = entity_type_from_bio(label)

    return repaired


def bio_sequence_to_entities(
    text: str,
    bio_labels: list[str],
    offset_mapping: list[tuple[int, int]],
) -> list[EntitySpan]:
    """Convert BIO labels and token offsets to character-level entity spans."""
    repaired = repair_bio_sequence(bio_labels)

    entities: list[EntitySpan] = []
    current_type: str | None = None
    current_start: int | None = None
    current_end: int | None = None

    def flush() -> None:
        nonlocal current_type, current_start, current_end
        if current_type is not None and current_start is not None and current_end is not None:
            entities.append(
                EntitySpan(
                    start=current_start,
                    end=current_end,
                    label=current_type,
                    text=text[current_start:current_end],
                )
            )
        current_type = None
        current_start = None
        current_end = None

    for bio_label, (start, end) in zip(repaired, offset_mapping):
        if start == 0 and end == 0:
            continue

        entity_type = entity_type_from_bio(bio_label)

        if entity_type is None:
            flush()
            continue

        if bio_label.startswith("B-"):
            flush()
            current_type = entity_type
            current_start = start
            current_end = end
        elif bio_label.startswith("I-") and current_type == entity_type:
            current_end = end
        else:
            flush()
            current_type = entity_type
            current_start = start
            current_end = end

    flush()
    return entities


def entities_to_attribute_dict(entities: list[EntitySpan]) -> dict[str, list[str]]:
    """Group entity spans by attribute key (lowercase)."""
    attributes: dict[str, list[str]] = {key: [] for key in ATTRIBUTE_KEYS}
    seen: dict[str, set[str]] = {key: set() for key in ATTRIBUTE_KEYS}

    for entity in entities:
        key = entity.label.lower()
        if key not in attributes:
            continue
        if entity.text not in seen[key]:
            seen[key].add(entity.text)
            attributes[key].append(entity.text)

    return attributes


def empty_attribute_dict() -> dict[str, list[str]]:
    """Return attribute dict with all eight keys and empty lists."""
    return {key: [] for key in ATTRIBUTE_KEYS}


def attributes_from_bio(
    text: str,
    bio_labels: list[str],
    offset_mapping: list[tuple[int, int]],
    normalize: bool = True,
) -> dict[str, list[str]]:
    """Full pipeline: BIO sequence -> entity spans -> grouped attributes."""
    entities = bio_sequence_to_entities(text, bio_labels, offset_mapping)
    attributes = entities_to_attribute_dict(entities)
    if normalize:
        attributes = normalize_attribute_dict(attributes)
    return attributes


class ProductAttributeExtractor:
    """Load a trained DistilBERT NER model and extract product attributes."""

    def __init__(self, model_path: str | Path = BEST_MODEL_DIR) -> None:
        self.model_path = Path(model_path)
        self.tokenizer: PreTrainedTokenizerBase = load_tokenizer(str(self.model_path))
        self.model: PreTrainedModel = AutoModelForTokenClassification.from_pretrained(
            str(self.model_path)
        )
        self.model.eval()
        logger.info("Loaded model from %s", self.model_path)

    def extract(self, text: str, normalize: bool = True) -> dict[str, list[str]]:
        """Extract all eight attribute types from a product description."""
        encoding = self.tokenizer(
            text,
            truncation=True,
            max_length=MAX_SEQ_LENGTH,
            padding=False,
            return_offsets_mapping=True,
            return_tensors="pt",
        )

        offset_mapping = encoding.pop("offset_mapping")[0].tolist()
        offsets = [(int(s), int(e)) for s, e in offset_mapping]

        with torch.no_grad():
            outputs = self.model(
                input_ids=encoding["input_ids"],
                attention_mask=encoding["attention_mask"],
            )

        pred_ids = outputs.logits.argmax(dim=-1)[0].tolist()
        bio_labels: list[str] = []
        valid_offsets: list[tuple[int, int]] = []

        for pred_id, (start, end) in zip(pred_ids, offsets):
            if start == 0 and end == 0:
                continue
            bio_labels.append(ID2LABEL[pred_id])
            valid_offsets.append((start, end))

        attributes = attributes_from_bio(
            text,
            bio_labels,
            valid_offsets,
            normalize=normalize,
        )
        return _ensure_all_keys(attributes)


def _ensure_all_keys(attributes: dict[str, list[str]]) -> dict[str, list[str]]:
    """Return dict containing all eight attribute keys."""
    result = empty_attribute_dict()
    for key in ATTRIBUTE_KEYS:
        result[key] = attributes.get(key, [])
    return result


def ground_truth_attributes(record: dict[str, Any], normalize: bool = True) -> dict[str, list[str]]:
    """Extract ground-truth attributes from annotated record."""
    entities = [
        EntitySpan(
            start=e["start"],
            end=e["end"],
            label=e["label"],
            text=record["text"][e["start"] : e["end"]],
        )
        for e in record["entities"]
    ]
    attributes = entities_to_attribute_dict(entities)
    if normalize:
        attributes = normalize_attribute_dict(attributes)
    return attributes
