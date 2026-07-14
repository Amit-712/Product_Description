"""Tests for dataset validation, splitting, and token-label alignment."""

from __future__ import annotations

import json

import pytest

from src.config import ANNOTATED_PRODUCTS_FILE, PROCESSED_DIR, TRAIN_FILE
from src.import_raw import template_key
from src.labels import IGNORE_LABEL_ID, LABEL2ID, O_LABEL
from src.prepare_data import group_by_template, prepare_splits
from src.tokenization import (
    align_labels_with_offsets,
    assign_bio_label_for_token,
    load_tokenizer,
    tokenize_and_align,
)
from src.validate_dataset import load_annotated_file, validate_dataset


@pytest.fixture(scope="module")
def annotated_records() -> list[dict]:
    return load_annotated_file(ANNOTATED_PRODUCTS_FILE)


@pytest.fixture(scope="module")
def tokenizer():
    return load_tokenizer()


def test_annotated_dataset_passes_validation(annotated_records):
    report = validate_dataset(annotated_records)
    assert report.is_valid, report.summary()


def test_template_groups_do_not_overlap_across_splits():
    prepare_splits()
    train = json.loads((PROCESSED_DIR / "train.json").read_text(encoding="utf-8"))
    val = json.loads((PROCESSED_DIR / "validation.json").read_text(encoding="utf-8"))
    test = json.loads((PROCESSED_DIR / "test.json").read_text(encoding="utf-8"))

    train_templates = {template_key(r["text"]) for r in train}
    val_templates = {template_key(r["text"]) for r in val}
    test_templates = {template_key(r["text"]) for r in test}

    assert not train_templates & val_templates
    assert not train_templates & test_templates
    assert not val_templates & test_templates
    assert len(train) + len(val) + len(test) == 150


def test_split_sizes_approximate_70_15_15():
    prepare_splits()
    train = json.loads(TRAIN_FILE.read_text(encoding="utf-8"))
    val = json.loads((PROCESSED_DIR / "validation.json").read_text(encoding="utf-8"))
    test = json.loads((PROCESSED_DIR / "test.json").read_text(encoding="utf-8"))

    assert len(train) == 105
    assert len(val) == 20
    assert len(test) == 25


def test_special_tokens_receive_ignore_label(tokenizer):
    example = {
        "text": "Red satin gown",
        "entities": [
            {"start": 0, "end": 3, "label": "COLOR"},
            {"start": 4, "end": 9, "label": "FABRIC"},
            {"start": 10, "end": 14, "label": "CATEGORY"},
        ],
    }
    tokenized = tokenize_and_align(example["text"], example["entities"], tokenizer)
    assert tokenized.labels[0] == IGNORE_LABEL_ID
    assert tokenized.labels[-1] == IGNORE_LABEL_ID


def test_first_entity_token_gets_b_label(tokenizer):
    text = "Floor length chiffon evening dress with V neckline."
    entities = [
        {"start": 0, "end": 12, "label": "LENGTH"},
        {"start": 13, "end": 20, "label": "FABRIC"},
        {"start": 21, "end": 34, "label": "CATEGORY"},
        {"start": 40, "end": 50, "label": "NECKLINE"},
    ]
    tokenized = tokenize_and_align(text, entities, tokenizer)

    non_ignore = [
        (tok, lbl)
        for tok, lbl, label_id in zip(tokenized.tokens, tokenized.label_names, tokenized.labels)
        if label_id != IGNORE_LABEL_ID
    ]
    assert any(lbl == "B-LENGTH" for _, lbl in non_ignore)
    assert any(lbl == "B-FABRIC" for _, lbl in non_ignore)
    assert any(lbl == "B-CATEGORY" for _, lbl in non_ignore)
    assert any(lbl == "B-NECKLINE" for _, lbl in non_ignore)


def test_multi_token_entity_uses_i_label(tokenizer):
    text = "fit and flare silhouette"
    entities = [{"start": 0, "end": 24, "label": "SILHOUETTE"}]
    tokenized = tokenize_and_align(text, entities, tokenizer)

    entity_labels = [
        lbl
        for lbl, label_id in zip(tokenized.label_names, tokenized.labels)
        if label_id != IGNORE_LABEL_ID and lbl != O_LABEL
    ]
    assert entity_labels[0].startswith("B-")
    assert all(lbl.startswith("I-") for lbl in entity_labels[1:])


def test_outside_tokens_labeled_o(tokenizer):
    text = "gown with sleeves"
    entities = [{"start": 0, "end": 4, "label": "CATEGORY"}]
    tokenized = tokenize_and_align(text, entities, tokenizer)

    with_label = [
        (tok, lbl)
        for tok, lbl, off, label_id in zip(
            tokenized.tokens,
            tokenized.label_names,
            tokenized.offset_mapping,
            tokenized.labels,
        )
        if label_id != IGNORE_LABEL_ID and off != (0, 0)
    ]
    assert any(lbl == "O" for _, lbl in with_label)


def test_assign_bio_label_for_token_boundaries():
    entities = [{"start": 5, "end": 12, "label": "FABRIC"}]
    assert assign_bio_label_for_token(5, 8, entities) == "B-FABRIC"
    assert assign_bio_label_for_token(8, 12, entities) == "I-FABRIC"
    assert assign_bio_label_for_token(0, 4, entities) == O_LABEL


def test_align_labels_with_offsets_special_tokens():
    offsets = [(0, 0), (0, 3), (4, 9), (0, 0)]
    entities = [{"start": 0, "end": 3, "label": "COLOR"}]
    labels = align_labels_with_offsets(offsets, entities)
    assert labels == [IGNORE_LABEL_ID, LABEL2ID["B-COLOR"], LABEL2ID["O"], IGNORE_LABEL_ID]


def test_all_annotated_examples_tokenize_without_error(tokenizer, annotated_records):
    for record in annotated_records[:20]:
        tokenized = tokenize_and_align(record["text"], record["entities"], tokenizer)
        assert len(tokenized.input_ids) == len(tokenized.labels)
        assert len(tokenized.input_ids) == len(tokenized.offset_mapping)


def test_group_by_template_count(annotated_records):
    groups = group_by_template(annotated_records)
    assert len(groups) == 30
