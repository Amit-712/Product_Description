"""Import and analyze raw product descriptions."""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

from src.config import RAW_DESCRIPTIONS_FILE, REPORTS_DIR

# Controlled vocabulary from the PDF dataset.
LENGTHS: tuple[str, ...] = (
    "Floor length",
    "Tea length",
    "Knee length",
    "Mini",
    "Midi",
    "Maxi",
)
FABRICS: tuple[str, ...] = (
    "chiffon",
    "satin",
    "lace",
    "tulle",
    "velvet",
    "crepe",
    "jersey",
    "organza",
    "silk",
    "georgette",
)
CATEGORIES: tuple[str, ...] = (
    "evening dress",
    "bridesmaid dress",
    "wedding dress",
    "cocktail dress",
    "prom gown",
    "formal gown",
    "party dress",
    "maxi dress",
    "midi dress",
    "gown",
)

NUMBER_PREFIX = re.compile(r"^\d+\.\s*")
PAGE_MARKER = re.compile(r"^--\s*\d+\s+of\s+\d+\s*--$")


def normalize_whitespace(text: str) -> str:
    """Collapse internal whitespace to single spaces."""
    return re.sub(r"\s+", " ", text).strip()


def _match_prefix(text: str, options: tuple[str, ...]) -> tuple[str, str] | None:
    """Match longest prefix from options; return (matched, remainder)."""
    for option in sorted(options, key=len, reverse=True):
        prefix = option + " "
        if text.startswith(prefix):
            return option, text[len(prefix) :]
        if text == option:
            return option, ""
    return None


def parse_structured_description(text: str) -> dict[str, str] | None:
    """Parse the fixed template into attribute text values."""
    text = normalize_whitespace(text)
    if not text.endswith("."):
        return None

    color_split = text.rsplit(", available in ", 1)
    if len(color_split) != 2:
        return None
    body, color = color_split
    color = color.rstrip(".")

    if " with " not in body:
        return None
    prefix, attrs_part = body.split(" with ", 1)
    attr_parts = [p.strip() for p in attrs_part.split(", ")]
    if len(attr_parts) != 4:
        return None

    length_match = _match_prefix(prefix, LENGTHS)
    if not length_match:
        return None
    length, rest = length_match

    fabric_match = _match_prefix(rest, FABRICS)
    if not fabric_match:
        return None
    fabric, rest = fabric_match

    category_match = _match_prefix(rest, CATEGORIES)
    if not category_match:
        return None
    category, rest = category_match
    if rest.strip():
        return None

    return {
        "length": length,
        "fabric": fabric,
        "category": category,
        "silhouette": attr_parts[0],
        "neckline": attr_parts[1],
        "sleeve": attr_parts[2],
        "embellishment": attr_parts[3],
        "color": color,
    }


def template_key(text: str) -> str | None:
    """Replace color with placeholder to detect template duplicates."""
    parsed = parse_structured_description(text)
    if not parsed:
        return None
    return "|".join(
        parsed[k]
        for k in (
            "length",
            "fabric",
            "category",
            "silhouette",
            "neckline",
            "sleeve",
            "embellishment",
        )
    )


def parse_numbered_lines(raw_text: str) -> list[str]:
    """Parse PDF-extracted text into individual descriptions."""
    lines = raw_text.splitlines()
    descriptions: list[str] = []
    current: list[str] = []

    for line in lines:
        line = line.strip()
        if not line:
            continue
        if line.startswith("Product Description Dataset"):
            continue
        if PAGE_MARKER.match(line):
            continue

        if NUMBER_PREFIX.match(line):
            if current:
                descriptions.append(normalize_whitespace(" ".join(current)))
            current = [NUMBER_PREFIX.sub("", line)]
        elif current:
            current.append(line)

    if current:
        descriptions.append(normalize_whitespace(" ".join(current)))

    return descriptions


def analyze_descriptions(descriptions: list[str]) -> dict:
    """Compute dataset quality statistics."""
    exact_counts = Counter(descriptions)
    exact_duplicates = {text: count for text, count in exact_counts.items() if count > 1}

    templates: list[str | None] = [template_key(d) for d in descriptions]
    template_counts = Counter(t for t in templates if t is not None)
    unparsed = sum(1 for t in templates if t is None)

    unique_exact = len(exact_counts)
    unique_templates = len(template_counts)

    return {
        "total": len(descriptions),
        "unique_exact": unique_exact,
        "exact_duplicate_groups": len(exact_duplicates),
        "exact_duplicate_rows": sum(c - 1 for c in exact_duplicates.values()),
        "unique_templates": unique_templates,
        "template_duplicate_rows": len(descriptions) - unique_templates,
        "unparsed_sentences": unparsed,
        "top_exact_duplicates": [
            {"text": text[:80] + "...", "count": count}
            for text, count in exact_counts.most_common(5)
            if count > 1
        ],
        "template_repetition": dict(template_counts.most_common(5)),
    }


def deduplicate_exact(descriptions: list[str]) -> list[str]:
    """Remove exact duplicates while preserving first occurrence order."""
    seen: set[str] = set()
    result: list[str] = []
    for desc in descriptions:
        if desc not in seen:
            seen.add(desc)
            result.append(desc)
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Import product descriptions from PDF text.")
    parser.add_argument(
        "--pdf-text",
        type=Path,
        help="Plain-text extract of the PDF (optional; uses existing raw file if omitted).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=RAW_DESCRIPTIONS_FILE,
        help="Output path for one-description-per-line file.",
    )
    parser.add_argument(
        "--dedupe",
        action="store_true",
        help="Write deduplicated descriptions (exact match only).",
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=REPORTS_DIR / "dataset_quality.json",
        help="Write quality analysis JSON report.",
    )
    args = parser.parse_args(argv)

    if args.pdf_text:
        raw = args.pdf_text.read_text(encoding="utf-8")
        descriptions = parse_numbered_lines(raw)
    elif args.output.exists():
        descriptions = [
            normalize_whitespace(line)
            for line in args.output.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.strip().startswith("#")
        ]
    else:
        print("No input source found.", file=sys.stderr)
        return 1

    stats = analyze_descriptions(descriptions)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(stats, indent=2), encoding="utf-8")

    output_descriptions = deduplicate_exact(descriptions) if args.dedupe else descriptions

    args.output.parent.mkdir(parents=True, exist_ok=True)
    header = (
        "# Product descriptions imported from Product_Description_Dataset_150_Samples.pdf\n"
        f"# Total parsed: {len(descriptions)} | Unique exact: {stats['unique_exact']} | "
        f"Unique templates: {stats['unique_templates']}\n"
    )
    body = "\n".join(output_descriptions) + "\n"
    args.output.write_text(header + body, encoding="utf-8")

    print(json.dumps(stats, indent=2))
    print(f"\nWrote {len(output_descriptions)} descriptions to {args.output}")
    print(f"Quality report: {args.report}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
