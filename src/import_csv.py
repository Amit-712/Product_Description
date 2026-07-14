"""Import New_CSV_dataset.csv into character-level NER annotations."""

from __future__ import annotations

import argparse
import json
import logging
import re
import sys
from pathlib import Path

import pandas as pd

from src.config import ANNOTATED_DIR, ANNOTATED_PRODUCTS_FILE, DRAFT_ANNOTATIONS_FILE, REPORTS_DIR
from src.labels import ATTRIBUTES
from src.validate_dataset import validate_dataset

logger = logging.getLogger(__name__)

# CSV column → NER label mapping.
COLUMN_TO_LABEL: dict[str, str] = {
    "Category": "CATEGORY",
    "Silhouette": "SILHOUETTE",
    "Fabric": "FABRIC",
    "Neckline": "NECKLINE",
    "Sleeve": "SLEEVE",
    "Length": "LENGTH",
    "Embellishment": "EMBELLISHMENT",
    "Color": "COLOR",
}

SKIP_VALUES: frozenset[str] = frozenset({"", "none", "nan", "n/a"})


def _normalize_for_match(value: str) -> str:
    return re.sub(r"\s+", " ", value.strip().lower())


def _match_variants(value: str) -> list[str]:
    """Build search variants for a label value."""
    value = value.strip()
    variants = [value]
    lower = value.lower()
    variants.append(lower)
    variants.append(lower.replace("-", " "))
    variants.append(lower.replace(" ", "-"))
    # Title case variant
    variants.append(value.title())
    return list(dict.fromkeys(v for v in variants if v))


def _find_span(text: str, value: str) -> tuple[int, int] | None:
    """Find character span of value inside text (case-insensitive)."""
    if not value or _normalize_for_match(value) in SKIP_VALUES:
        return None

    for variant in _match_variants(value):
        pattern = re.compile(re.escape(variant), re.IGNORECASE)
        match = pattern.search(text)
        if match:
            return match.start(), match.end()

    return None


def _spans_overlap(start_a: int, end_a: int, start_b: int, end_b: int) -> bool:
    return start_a < end_b and start_b < end_a


def annotate_row(description: str, row: pd.Series) -> tuple[list[dict], list[str]]:
    """Create entity spans for one CSV row; return entities and warnings."""
    candidates: list[tuple[int, int, str, str]] = []
    warnings: list[str] = []

    for column, label in COLUMN_TO_LABEL.items():
        raw_value = row.get(column)
        if pd.isna(raw_value):
            continue
        value = str(raw_value).strip()
        if _normalize_for_match(value) in SKIP_VALUES:
            continue

        span = _find_span(description, value)
        if span is None:
            warnings.append(f"{label} value {value!r} not found in text")
            continue
        start, end = span
        candidates.append((start, end, label, value))

    # Prefer longer spans first to reduce overlap conflicts.
    candidates.sort(key=lambda item: (item[1] - item[0]), reverse=True)
    entities: list[dict] = []

    for start, end, label, value in candidates:
        if any(
            _spans_overlap(start, end, e["start"], e["end"])
            for e in entities
        ):
            warnings.append(f"Skipped overlapping span {value!r} ({label})")
            continue
        span_text = description[start:end]
        entities.append(
            {
                "start": start,
                "end": end,
                "label": label,
                "text": span_text,
            }
        )

    entities.sort(key=lambda e: e["start"])
    return entities, warnings


def import_csv_dataset(csv_path: Path) -> tuple[list[dict], dict]:
    """Convert CSV to annotated JSON records."""
    df = pd.read_csv(csv_path)
    required = {"description", *COLUMN_TO_LABEL.keys()}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"CSV missing columns: {sorted(missing)}")

    records: list[dict] = []
    all_warnings: list[str] = []
    label_found_counts = {label: 0 for label in ATTRIBUTES}
    label_missing_counts = {label: 0 for label in ATTRIBUTES}

    for _, row in df.iterrows():
        description = str(row["description"]).strip()
        entities, warnings = annotate_row(description, row)
        all_warnings.extend(warnings)

        for column, label in COLUMN_TO_LABEL.items():
            raw = row.get(column)
            if pd.isna(raw) or _normalize_for_match(str(raw)) in SKIP_VALUES:
                continue
            if any(e["label"] == label for e in entities):
                label_found_counts[label] += 1
            else:
                label_missing_counts[label] += 1

        records.append({"text": description, "entities": entities})

    stats = {
        "total_rows": len(records),
        "unique_descriptions": len({r["text"] for r in records}),
        "label_found_counts": label_found_counts,
        "label_missing_counts": label_missing_counts,
        "total_warnings": len(all_warnings),
        "sample_warnings": all_warnings[:20],
        "avg_entities_per_row": sum(len(r["entities"]) for r in records) / len(records),
    }
    return records, stats


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Import CSV dataset to NER annotations.")
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("New_CSV_dataset.csv"),
        help="Path to CSV file.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ANNOTATED_PRODUCTS_FILE,
        help="Output annotated JSON path.",
    )
    parser.add_argument(
        "--draft",
        type=Path,
        default=DRAFT_ANNOTATIONS_FILE,
        help="Draft output for review.",
    )
    parser.add_argument(
        "--promote",
        action="store_true",
        help="Write directly to products.json after validation.",
    )
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    if not args.input.exists():
        logger.error("CSV not found: %s", args.input)
        return 1

    records, stats = import_csv_dataset(args.input)

    args.draft.parent.mkdir(parents=True, exist_ok=True)
    args.draft.write_text(json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8")

    report_path = REPORTS_DIR / "csv_import_stats.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(stats, indent=2), encoding="utf-8")

    print(json.dumps(stats, indent=2))
    print(f"\nDraft written to {args.draft}")

    if args.promote:
        report = validate_dataset(records)
        if not report.is_valid:
            print(report.summary())
            print("Validation failed. Fix annotations before promoting.")
            return 1
        args.output.write_text(
            json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        print(f"Promoted to {args.output}")

    print("\nNext steps:")
    print("  python -m src.validate_dataset")
    print("  python -m src.prepare_data")
    print("  python -m src.train")
    print("  python -m src.evaluate")
    return 0


if __name__ == "__main__":
    sys.exit(main())
