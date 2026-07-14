"""Evaluate trained NER model on the held-out test set."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any

import numpy as np
from transformers import AutoModelForTokenClassification, DataCollatorForTokenClassification, Trainer

from src.config import (
    BEST_MODEL_DIR,
    ERROR_ANALYSIS_FILE,
    MAX_SEQ_LENGTH,
    METRICS_FILE,
    PER_ATTRIBUTE_METRICS_FILE,
    TEST_FILE,
)
from src.inference import attributes_from_bio, ground_truth_attributes
from src.labels import ID2LABEL, IGNORE_LABEL_ID
from src.metrics import (
    compute_attribute_level_accuracy,
    compute_entity_metrics,
    compute_per_attribute_entity_metrics,
)
from src.tokenization import load_tokenizer, tokenize_and_align
from src.train import build_dataset, load_split

logger = logging.getLogger(__name__)


def _predictions_to_attributes(
    test_records: list[dict[str, Any]],
    predictions: np.ndarray,
    labels: np.ndarray,
    tokenizer,
) -> tuple[list[dict[str, list[str]]], list[dict[str, list[str]]]]:
    """Convert token predictions to attribute dicts for each test example."""
    gt_attributes: list[dict[str, list[str]]] = []
    pred_attributes: list[dict[str, list[str]]] = []

    for idx, record in enumerate(test_records):
        tokenized = tokenize_and_align(record["text"], record["entities"], tokenizer)
        pred_bio = [
            ID2LABEL[int(pred_id)]
            for pred_id, label_id in zip(predictions[idx], labels[idx])
            if label_id != IGNORE_LABEL_ID
        ]
        offsets = [
            offset
            for offset, label_id in zip(tokenized.offset_mapping, tokenized.labels)
            if label_id != IGNORE_LABEL_ID
        ]

        pred_attributes.append(
            attributes_from_bio(record["text"], pred_bio, offsets, normalize=True)
        )
        gt_attributes.append(ground_truth_attributes(record, normalize=True))

    return gt_attributes, pred_attributes


def _collect_prediction_errors(
    test_records: list[dict[str, Any]],
    gt_attributes: list[dict[str, list[str]]],
    pred_attributes: list[dict[str, list[str]]],
) -> list[dict[str, Any]]:
    """Collect per-example attribute mismatches for error analysis."""
    errors: list[dict[str, Any]] = []

    for record, gt, pred in zip(test_records, gt_attributes, pred_attributes):
        mismatches: dict[str, dict[str, list[str]]] = {}
        for attr in gt:
            if set(gt[attr]) != set(pred.get(attr, [])):
                mismatches[attr] = {"ground_truth": gt[attr], "predicted": pred.get(attr, [])}

        if mismatches:
            errors.append({"text": record["text"], "mismatches": mismatches})

    return errors


def generate_error_analysis_report(
    test_records: list[dict[str, Any]],
    gt_attributes: list[dict[str, list[str]]],
    pred_attributes: list[dict[str, list[str]]],
    entity_metrics: dict[str, float],
    attr_accuracy: dict[str, Any],
) -> str:
    """Build markdown error analysis from actual test predictions."""
    errors = _collect_prediction_errors(test_records, gt_attributes, pred_attributes)

    lines = [
        "# Error Analysis Report",
        "",
        "Generated from **held-out test set** predictions.",
        "",
        "## Overall Entity-Level Metrics (seqeval)",
        "",
        f"- Precision: **{entity_metrics['precision']:.4f}**",
        f"- Recall: **{entity_metrics['recall']:.4f}**",
        f"- F1: **{entity_metrics['f1']:.4f}**",
        "",
        "## Attribute-Level Accuracy (exact set match)",
        "",
        f"- Macro average: **{attr_accuracy['macro_average']:.4f}**",
        "",
        "| Attribute | Accuracy |",
        "|-----------|----------|",
    ]

    for attr, acc in attr_accuracy["per_attribute"].items():
        lines.append(f"| {attr} | {acc:.4f} |")

    lines.extend(
        [
            "",
            "## Failure Cases on Test Set",
            "",
        ]
    )

    if not errors:
        lines.extend(
            [
                "No attribute-level mismatches on the test set.",
                "",
                "### Why metrics may still look perfect",
                "",
                "- The dataset uses only **30 rigid templates**; test templates may still",
                "  match training patterns closely.",
                "- Color is the main varying slot; the model may memorize template structure.",
                "- Exact duplicate templates with different colors were kept in the same split group,",
                "  but test templates are structurally identical to training templates.",
                "",
                "### Expected failure modes on real-world data",
                "",
                "- Informal descriptions not matching the training template.",
                "- Compound or rare attribute phrases (e.g. \" illusion neckline with lace overlay\").",
                "- Multiple values for one attribute in non-standard phrasing.",
                "- Subword boundary errors on unseen compound words.",
                "- Confusion between related attributes (embellishment vs neckline).",
            ]
        )
    else:
        for i, error in enumerate(errors[:15], start=1):
            lines.append(f"### Example {i}")
            lines.append(f"**Text:** {error['text']}")
            lines.append("")
            for attr, vals in error["mismatches"].items():
                lines.append(f"- **{attr}**")
                lines.append(f"  - Ground truth: `{vals['ground_truth']}`")
                lines.append(f"  - Predicted: `{vals['predicted']}`")
            lines.append("")

    lines.extend(
        [
            "## Limitations",
            "",
            "- Only 150 descriptions from a single rigid template.",
            "- 30 unique structural patterns; 120 verbatim duplicates in raw data.",
            "- Metrics reflect template memorization more than open-domain generalization.",
            "",
            "## Future Improvements",
            "",
            "- Collect diverse, manually written product descriptions.",
            "- Increase annotation variety and domain coverage.",
            "- Use data augmentation with paraphrasing (not template rotation).",
            "- Evaluate on a manually curated out-of-domain test set.",
        ]
    )

    return "\n".join(lines) + "\n"


def evaluate_model(model_dir: Path = BEST_MODEL_DIR) -> dict[str, Any]:
    """Run full evaluation on the test set and save reports."""
    if not model_dir.exists():
        raise FileNotFoundError(f"Model not found: {model_dir}. Train first.")

    test_records = load_split(TEST_FILE)
    tokenizer = load_tokenizer(str(model_dir))
    test_dataset = build_dataset(test_records, tokenizer)

    model = AutoModelForTokenClassification.from_pretrained(str(model_dir))
    collator = DataCollatorForTokenClassification(tokenizer)
    trainer = Trainer(model=model, processing_class=tokenizer, data_collator=collator)

    logger.info("Running prediction on %d test examples...", len(test_records))
    output = trainer.predict(test_dataset)
    predictions = np.argmax(output.predictions, axis=-1)
    labels = output.label_ids

    entity_metrics = compute_entity_metrics(predictions, labels)
    per_attr_df = compute_per_attribute_entity_metrics(predictions, labels)

    gt_attributes, pred_attributes = _predictions_to_attributes(
        test_records, predictions, labels, tokenizer
    )
    attr_accuracy = compute_attribute_level_accuracy(gt_attributes, pred_attributes)

    metrics_payload = {
        "split": "test",
        "test_samples": len(test_records),
        "entity_level": entity_metrics,
        "attribute_level_accuracy": attr_accuracy,
        "micro_f1": float(
            per_attr_df.loc[per_attr_df["attribute"] == "micro_avg", "f1"].iloc[0]
        )
        if "micro_avg" in per_attr_df["attribute"].values
        else entity_metrics["f1"],
        "macro_f1": float(
            per_attr_df.loc[per_attr_df["attribute"] == "macro_avg", "f1"].iloc[0]
        )
        if "macro_avg" in per_attr_df["attribute"].values
        else entity_metrics["f1"],
    }

    METRICS_FILE.parent.mkdir(parents=True, exist_ok=True)
    METRICS_FILE.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")
    per_attr_df.to_csv(PER_ATTRIBUTE_METRICS_FILE, index=False)

    error_report = generate_error_analysis_report(
        test_records,
        gt_attributes,
        pred_attributes,
        entity_metrics,
        attr_accuracy,
    )
    ERROR_ANALYSIS_FILE.write_text(error_report, encoding="utf-8")

    logger.info("Saved metrics to %s", METRICS_FILE)
    logger.info("Saved per-attribute metrics to %s", PER_ATTRIBUTE_METRICS_FILE)
    logger.info("Saved error analysis to %s", ERROR_ANALYSIS_FILE)

    return metrics_payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate NER model on test set.")
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=BEST_MODEL_DIR,
        help="Path to trained model directory.",
    )
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    try:
        metrics = evaluate_model(args.model_dir)
        print(json.dumps(metrics, indent=2))
        return 0
    except Exception as exc:
        logger.exception("Evaluation failed: %s", exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())
