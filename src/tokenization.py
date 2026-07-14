"""DistilBERT tokenization and character-span-to-BIO label alignment.

Subword labeling policy
-----------------------
For each subword token with character offset ``[start, end)``:

1. **Special tokens** (offset ``(0, 0)``) → ``IGNORE_LABEL_ID`` (-100).
2. **Padding tokens** → ``IGNORE_LABEL_ID`` (-100).
3. If ``start`` falls inside an entity span:
   - ``start == entity.start`` → ``B-{ENTITY}``
   - otherwise → ``I-{ENTITY}``
4. If ``start`` is outside all entities but the token overlaps an entity
   (rare WordPiece edge case) → ``I-{ENTITY}`` of the overlapping entity.
5. Otherwise → ``O``.

CrossEntropyLoss ignores positions labeled -100.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from transformers import AutoTokenizer, PreTrainedTokenizerBase

from src.config import MAX_SEQ_LENGTH, MODEL_NAME
from src.labels import ID2LABEL, IGNORE_LABEL_ID, LABEL2ID, O_LABEL


@dataclass
class TokenizedExample:
    """Tokenized text with aligned label IDs and metadata for debugging."""

    input_ids: list[int]
    attention_mask: list[int]
    labels: list[int]
    offset_mapping: list[tuple[int, int]]
    tokens: list[str]
    label_names: list[str]


def _entity_at_position(
    entities: list[dict[str, Any]], char_index: int
) -> dict[str, Any] | None:
    """Return entity whose half-open span contains char_index."""
    for entity in entities:
        if entity["start"] <= char_index < entity["end"]:
            return entity
    return None


def _entity_overlapping_token(
    entities: list[dict[str, Any]], token_start: int, token_end: int
) -> dict[str, Any] | None:
    """Return entity overlapping token span when token_start is outside entities."""
    for entity in entities:
        if token_start < entity["end"] and token_end > entity["start"]:
            return entity
    return None


def assign_bio_label_for_token(
    token_start: int,
    token_end: int,
    entities: list[dict[str, Any]],
) -> str:
    """Assign a single BIO label string for one token offset."""
    entity = _entity_at_position(entities, token_start)
    if entity is None:
        entity = _entity_overlapping_token(entities, token_start, token_end)

    if entity is None:
        return O_LABEL

    entity_type = entity["label"]
    if token_start == entity["start"]:
        return f"B-{entity_type}"
    return f"I-{entity_type}"


def align_labels_with_offsets(
    offset_mapping: list[tuple[int, int]],
    entities: list[dict[str, Any]],
) -> list[int]:
    """Map character-level entities to per-token label IDs."""
    label_ids: list[int] = []

    for token_start, token_end in offset_mapping:
        if token_start == 0 and token_end == 0:
            label_ids.append(IGNORE_LABEL_ID)
            continue

        bio_label = assign_bio_label_for_token(token_start, token_end, entities)
        label_ids.append(LABEL2ID[bio_label])

    return label_ids


def tokenize_and_align(
    text: str,
    entities: list[dict[str, Any]],
    tokenizer: PreTrainedTokenizerBase,
    max_length: int = MAX_SEQ_LENGTH,
) -> TokenizedExample:
    """Tokenize text and align BIO labels using offset mapping."""
    encoding = tokenizer(
        text,
        truncation=True,
        max_length=max_length,
        padding=False,
        return_offsets_mapping=True,
    )

    offsets: list[tuple[int, int]] = [tuple(pair) for pair in encoding["offset_mapping"]]
    labels = align_labels_with_offsets(offsets, entities)
    tokens = tokenizer.convert_ids_to_tokens(encoding["input_ids"])
    label_names = [
        "IGN" if label_id == IGNORE_LABEL_ID else ID2LABEL[label_id] for label_id in labels
    ]

    return TokenizedExample(
        input_ids=encoding["input_ids"],
        attention_mask=encoding["attention_mask"],
        labels=labels,
        offset_mapping=offsets,
        tokens=tokens,
        label_names=label_names,
    )


def tokenize_batch_for_training(
    examples: list[dict[str, Any]],
    tokenizer: PreTrainedTokenizerBase,
    max_length: int = MAX_SEQ_LENGTH,
) -> list[dict[str, Any]]:
    """Tokenize a batch of annotated examples for Hugging Face Dataset."""
    batch: list[dict[str, Any]] = []
    for example in examples:
        tokenized = tokenize_and_align(
            example["text"],
            example["entities"],
            tokenizer,
            max_length=max_length,
        )
        batch.append(
            {
                "input_ids": tokenized.input_ids,
                "attention_mask": tokenized.attention_mask,
                "labels": tokenized.labels,
            }
        )
    return batch


def load_tokenizer(model_name: str = MODEL_NAME) -> PreTrainedTokenizerBase:
    """Load fast DistilBERT tokenizer."""
    return AutoTokenizer.from_pretrained(model_name, use_fast=True)


def format_tokenized_example(example: TokenizedExample) -> str:
    """Pretty-print token-label pairs for manual verification."""
    lines = ["Token\tLabel\tOffset"]
    for token, label, offset in zip(example.tokens, example.label_names, example.offset_mapping):
        lines.append(f"{token}\t{label}\t{offset}")
    return "\n".join(lines)
