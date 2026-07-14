"""Prepare train/validation/test splits with template-group leakage prevention."""

from __future__ import annotations

import argparse
import json
import logging
import random
import sys
from collections import defaultdict
from pathlib import Path

from src.config import (
    ANNOTATED_PRODUCTS_FILE,
    RANDOM_SEED,
    TEST_FILE,
    TRAIN_FILE,
    TRAIN_RATIO,
    VALIDATION_FILE,
    VALIDATION_RATIO,
)
from src.import_raw import deduplicate_exact, template_key
from src.validate_dataset import load_annotated_file, validate_dataset

logger = logging.getLogger(__name__)


def group_by_template(records: list[dict]) -> dict[str, list[dict]]:
    """Group annotated records by structural template (color stripped)."""
    groups: dict[str, list[dict]] = defaultdict(list)
    for record in records:
        key = template_key(record["text"])
        if key is None:
            raise ValueError(f"Could not derive template key for: {record['text'][:80]}")
        groups[key].append(record)
    return dict(groups)


def split_template_groups(
    groups: dict[str, list[dict]],
    train_ratio: float = TRAIN_RATIO,
    val_ratio: float = VALIDATION_RATIO,
    seed: int = RANDOM_SEED,
) -> tuple[list[dict], list[dict], list[dict]]:
    """Split by template group so color variants never cross splits."""
    template_keys = sorted(groups.keys())
    rng = random.Random(seed)
    rng.shuffle(template_keys)

    n = len(template_keys)
    n_train = max(1, round(n * train_ratio))
    n_val = max(1, round(n * val_ratio))
    if n_train + n_val >= n:
        n_train = max(1, n - 2)
        n_val = 1

    train_keys = template_keys[:n_train]
    val_keys = template_keys[n_train : n_train + n_val]
    test_keys = template_keys[n_train + n_val :]

    if not test_keys:
        test_keys = [val_keys.pop()]
    if not val_keys:
        val_keys = [train_keys.pop()]

    def flatten(keys: list[str]) -> list[dict]:
        result: list[dict] = []
        for key in keys:
            result.extend(groups[key])
        return result

    return flatten(train_keys), flatten(val_keys), flatten(test_keys)


def split_records_random(
    records: list[dict],
    train_ratio: float = TRAIN_RATIO,
    val_ratio: float = VALIDATION_RATIO,
    seed: int = RANDOM_SEED,
) -> tuple[list[dict], list[dict], list[dict]]:
    """Deterministic random split for diverse (non-template) datasets."""
    rng = random.Random(seed)
    shuffled = records.copy()
    rng.shuffle(shuffled)

    n = len(shuffled)
    n_train = max(1, round(n * train_ratio))
    n_val = max(1, round(n * val_ratio))
    if n_train + n_val >= n:
        n_train = max(1, n - 2)
        n_val = 1

    train = shuffled[:n_train]
    val = shuffled[n_train : n_train + n_val]
    test = shuffled[n_train + n_val :]
    if not test:
        test = [val.pop()]
    return train, val, test


def _use_random_split(records: list[dict]) -> bool:
    """Use random split when descriptions do not share a rigid template."""
    template_keys = [template_key(r["text"]) for r in records]
    parsed = sum(1 for key in template_keys if key is not None)
    return parsed < len(records) * 0.5


def save_split(records: list[dict], path: Path) -> None:
    """Write split JSON file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8")


def prepare_splits(
    input_path: Path = ANNOTATED_PRODUCTS_FILE,
    dedupe: bool = False,
) -> dict[str, int | str]:
    """Validate, optionally dedupe, split, and save processed files."""
    records = load_annotated_file(input_path)
    report = validate_dataset(records)
    if not report.is_valid:
        raise ValueError(f"Dataset validation failed with {len(report.issues)} issues.")

    if dedupe:
        seen: set[str] = set()
        deduped: list[dict] = []
        for record in records:
            if record["text"] not in seen:
                seen.add(record["text"])
                deduped.append(record)
        records = deduped
        logger.info("Exact deduplication: %d unique records", len(records))

    if _use_random_split(records):
        logger.info("Using random split (diverse dataset detected).")
        train, val, test = split_records_random(records)
        split_info: dict[str, int | str] = {
            "split_strategy": "random",
            "total_records": len(records),
            "train_records": len(train),
            "validation_records": len(val),
            "test_records": len(test),
        }
    else:
        groups = group_by_template(records)
        train, val, test = split_template_groups(groups)
        split_info = {
            "split_strategy": "template_group",
            "total_records": len(records),
            "template_groups": len(groups),
            "train_records": len(train),
            "validation_records": len(val),
            "test_records": len(test),
            "train_templates": len({template_key(r["text"]) for r in train}),
            "validation_templates": len({template_key(r["text"]) for r in val}),
            "test_templates": len({template_key(r["text"]) for r in test}),
        }

    save_split(train, TRAIN_FILE)
    save_split(val, VALIDATION_FILE)
    save_split(test, TEST_FILE)

    logger.info("Split complete: %s", split_info)
    return split_info


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Create train/val/test splits.")
    parser.add_argument("--input", type=Path, default=ANNOTATED_PRODUCTS_FILE)
    parser.add_argument("--dedupe", action="store_true")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    try:
        split_info = prepare_splits(args.input, dedupe=args.dedupe)
    except ValueError as exc:
        logger.error("%s", exc)
        return 1

    print(json.dumps(split_info, indent=2))
    print(f"\nWrote:\n  {TRAIN_FILE}\n  {VALIDATION_FILE}\n  {TEST_FILE}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
