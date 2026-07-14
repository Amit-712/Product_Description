"""Validate character-level NER annotations for product descriptions."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from src.config import ANNOTATED_PRODUCTS_FILE
from src.labels import ATTRIBUTES

logger = logging.getLogger(__name__)


@dataclass
class ValidationIssue:
    """A single validation problem."""

    record_index: int
    issue_type: str
    message: str
    entity_index: int | None = None


@dataclass
class ValidationReport:
    """Aggregated validation results."""

    total_records: int = 0
    valid_records: int = 0
    issues: list[ValidationIssue] = field(default_factory=list)

    @property
    def is_valid(self) -> bool:
        return len(self.issues) == 0

    def summary(self) -> str:
        lines = [
            f"Records: {self.total_records}",
            f"Valid records (no issues): {self.valid_records}",
            f"Issues: {len(self.issues)}",
        ]
        if self.issues:
            by_type: dict[str, int] = {}
            for issue in self.issues:
                by_type[issue.issue_type] = by_type.get(issue.issue_type, 0) + 1
            lines.append("Issue breakdown:")
            for issue_type, count in sorted(by_type.items()):
                lines.append(f"  - {issue_type}: {count}")
        return "\n".join(lines)


def _spans_overlap(start_a: int, end_a: int, start_b: int, end_b: int) -> bool:
    """Return True if half-open intervals [start, end) overlap."""
    return start_a < end_b and start_b < end_a


def validate_record(record: dict[str, Any], record_index: int) -> list[ValidationIssue]:
    """Validate a single annotated record."""
    issues: list[ValidationIssue] = []

    text = record.get("text")
    if not isinstance(text, str) or not text.strip():
        issues.append(
            ValidationIssue(
                record_index=record_index,
                issue_type="missing_text",
                message="Record must contain non-empty 'text' string.",
            )
        )
        return issues

    entities = record.get("entities")
    if entities is None:
        issues.append(
            ValidationIssue(
                record_index=record_index,
                issue_type="missing_entities",
                message="Record must contain 'entities' list (may be empty).",
            )
        )
        return issues

    if not isinstance(entities, list):
        issues.append(
            ValidationIssue(
                record_index=record_index,
                issue_type="invalid_entities_type",
                message="'entities' must be a list.",
            )
        )
        return issues

    text_len = len(text)
    seen_keys: set[tuple[int, int, str]] = set()

    for entity_index, entity in enumerate(entities):
        if not isinstance(entity, dict):
            issues.append(
                ValidationIssue(
                    record_index=record_index,
                    entity_index=entity_index,
                    issue_type="invalid_entity_type",
                    message="Each entity must be a dict.",
                )
            )
            continue

        start = entity.get("start")
        end = entity.get("end")
        label = entity.get("label")

        if not isinstance(start, int):
            issues.append(
                ValidationIssue(
                    record_index=record_index,
                    entity_index=entity_index,
                    issue_type="invalid_start_offset",
                    message=f"Entity start must be int, got {start!r}.",
                )
            )
            continue

        if not isinstance(end, int):
            issues.append(
                ValidationIssue(
                    record_index=record_index,
                    entity_index=entity_index,
                    issue_type="invalid_end_offset",
                    message=f"Entity end must be int, got {end!r}.",
                )
            )
            continue

        if start < 0 or start > text_len:
            issues.append(
                ValidationIssue(
                    record_index=record_index,
                    entity_index=entity_index,
                    issue_type="invalid_start_offset",
                    message=f"start={start} out of range [0, {text_len}].",
                )
            )

        if end < 0 or end > text_len:
            issues.append(
                ValidationIssue(
                    record_index=record_index,
                    entity_index=entity_index,
                    issue_type="invalid_end_offset",
                    message=f"end={end} out of range [0, {text_len}].",
                )
            )

        if start >= end:
            issues.append(
                ValidationIssue(
                    record_index=record_index,
                    entity_index=entity_index,
                    issue_type="empty_entity_span",
                    message=f"Empty or inverted span: start={start}, end={end}.",
                )
            )
            continue

        if label not in ATTRIBUTES:
            issues.append(
                ValidationIssue(
                    record_index=record_index,
                    entity_index=entity_index,
                    issue_type="unknown_label",
                    message=f"Unknown label {label!r}. Allowed: {ATTRIBUTES}.",
                )
            )

        span_text = text[start:end]
        expected_text = entity.get("text")
        if expected_text is not None and span_text != expected_text:
            issues.append(
                ValidationIssue(
                    record_index=record_index,
                    entity_index=entity_index,
                    issue_type="entity_text_mismatch",
                    message=(
                        f"text[start:end]={span_text!r} != stored text={expected_text!r}."
                    ),
                )
            )

        dedup_key = (start, end, str(label))
        if dedup_key in seen_keys:
            issues.append(
                ValidationIssue(
                    record_index=record_index,
                    entity_index=entity_index,
                    issue_type="duplicate_annotation",
                    message=f"Duplicate entity: start={start}, end={end}, label={label}.",
                )
            )
        seen_keys.add(dedup_key)

    # Overlap detection (only among entities with valid integer spans).
    valid_spans: list[tuple[int, int, int]] = []
    for entity_index, entity in enumerate(entities):
        if not isinstance(entity, dict):
            continue
        start, end = entity.get("start"), entity.get("end")
        if isinstance(start, int) and isinstance(end, int) and start < end:
            valid_spans.append((entity_index, start, end))

    for i in range(len(valid_spans)):
        idx_a, start_a, end_a = valid_spans[i]
        for j in range(i + 1, len(valid_spans)):
            idx_b, start_b, end_b = valid_spans[j]
            if _spans_overlap(start_a, end_a, start_b, end_b):
                issues.append(
                    ValidationIssue(
                        record_index=record_index,
                        entity_index=idx_a,
                        issue_type="overlapping_entities",
                        message=(
                            f"Entity {idx_a} [{start_a}:{end_a}) overlaps "
                            f"entity {idx_b} [{start_b}:{end_b})."
                        ),
                    )
                )

    return issues


def validate_dataset(records: list[dict[str, Any]]) -> ValidationReport:
    """Validate a list of annotated records."""
    report = ValidationReport(total_records=len(records))
    records_with_issues: set[int] = set()

    for record_index, record in enumerate(records):
        record_issues = validate_record(record, record_index)
        if record_issues:
            records_with_issues.add(record_index)
            report.issues.extend(record_issues)

    report.valid_records = len(records) - len(records_with_issues)
    return report


def load_annotated_file(path: Path) -> list[dict[str, Any]]:
    """Load annotated JSON file (array of records)."""
    with path.open(encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError(f"Expected JSON array in {path}, got {type(data).__name__}.")
    return data


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description="Validate NER annotation dataset.")
    parser.add_argument(
        "--input",
        type=Path,
        default=ANNOTATED_PRODUCTS_FILE,
        help="Path to annotated products JSON.",
    )
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    if not args.input.exists():
        logger.error("File not found: %s", args.input)
        return 1

    records = load_annotated_file(args.input)
    report = validate_dataset(records)

    print(report.summary())
    if report.issues:
        print("\nFirst 20 issues:")
        for issue in report.issues[:20]:
            loc = f"record={issue.record_index}"
            if issue.entity_index is not None:
                loc += f", entity={issue.entity_index}"
            print(f"  [{issue.issue_type}] {loc}: {issue.message}")
        return 1

    logger.info("Validation passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
