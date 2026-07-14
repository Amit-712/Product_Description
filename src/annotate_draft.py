"""Draft annotation assistant for template-structured product descriptions.

Produces editable draft spans for human review. Draft output is NOT ground truth
until promoted to data/annotated/products.json after review.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from src.config import DRAFT_ANNOTATIONS_FILE, RAW_DESCRIPTIONS_FILE
from src.import_raw import normalize_whitespace, parse_structured_description

GROUP_TO_LABEL = {
    "length": "LENGTH",
    "fabric": "FABRIC",
    "category": "CATEGORY",
    "silhouette": "SILHOUETTE",
    "neckline": "NECKLINE",
    "sleeve": "SLEEVE",
    "embellishment": "EMBELLISHMENT",
    "color": "COLOR",
}


def annotate_from_template(text: str) -> dict | None:
    """Create character spans by matching the known sentence template."""
    parsed = parse_structured_description(text)
    if not parsed:
        return None

    entities: list[dict] = []
    search_from = 0
    for group_name, label in GROUP_TO_LABEL.items():
        span_text = parsed[group_name]
        start = text.find(span_text, search_from)
        if start == -1:
            return None
        end = start + len(span_text)
        assert text[start:end] == span_text
        entities.append(
            {
                "start": start,
                "end": end,
                "label": label,
                "text": span_text,
            }
        )
        search_from = end

    return {"text": text, "entities": entities}


def load_raw_descriptions(path: Path) -> list[str]:
    """Load descriptions from raw text file, skipping comments."""
    lines = path.read_text(encoding="utf-8").splitlines()
    return [
        normalize_whitespace(line)
        for line in lines
        if line.strip() and not line.strip().startswith("#")
    ]


def create_draft_annotations(descriptions: list[str]) -> tuple[list[dict], list[str]]:
    """Annotate all parseable descriptions; collect failures."""
    records: list[dict] = []
    failures: list[str] = []

    for desc in descriptions:
        record = annotate_from_template(desc)
        if record is None:
            failures.append(desc)
        else:
            records.append(record)

    return records, failures


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate draft NER annotations for review.")
    parser.add_argument(
        "--input",
        type=Path,
        default=RAW_DESCRIPTIONS_FILE,
        help="Raw descriptions file.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DRAFT_ANNOTATIONS_FILE,
        help="Draft annotations JSON for human review.",
    )
    parser.add_argument(
        "--promote",
        action="store_true",
        help="Copy draft to products.json (use only after human review).",
    )
    args = parser.parse_args(argv)

    if args.promote:
        from src.config import ANNOTATED_PRODUCTS_FILE

        if not args.output.exists():
            print(f"Draft file not found: {args.output}", file=sys.stderr)
            return 1
        ANNOTATED_PRODUCTS_FILE.write_text(
            args.output.read_text(encoding="utf-8"), encoding="utf-8"
        )
        print(f"Promoted {args.output} -> {ANNOTATED_PRODUCTS_FILE}")
        print("Run: python -m src.validate_dataset")
        return 0

    descriptions = load_raw_descriptions(args.input)
    records, failures = create_draft_annotations(descriptions)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"Draft annotations: {len(records)} records -> {args.output}")
    if failures:
        print(f"WARNING: {len(failures)} descriptions did not match template.", file=sys.stderr)
        for fail in failures[:5]:
            print(f"  - {fail[:100]}...", file=sys.stderr)
    print("\nNEXT STEPS:")
    print("  1. Review data/annotated/products_draft.json")
    print("  2. Fix any incorrect spans")
    print("  3. python -m src.annotate_draft --promote")
    print("  4. python -m src.validate_dataset")
    return 0 if not failures else 1


if __name__ == "__main__":
    sys.exit(main())
