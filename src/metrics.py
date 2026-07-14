"""Evaluation metrics for token-classification NER."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from seqeval.metrics import (
    classification_report,
    f1_score,
    precision_score,
    recall_score,
)

from src.labels import ATTRIBUTES, ATTRIBUTE_KEYS, ID2LABEL, IGNORE_LABEL_ID


def _sequences_from_predictions(
    predictions: np.ndarray,
    labels: np.ndarray,
) -> tuple[list[list[str]], list[list[str]]]:
    """Convert model outputs to label-string sequences for seqeval."""
    pred_label_seqs: list[list[str]] = []
    true_label_seqs: list[list[str]] = []

    for pred_row, label_row in zip(predictions, labels):
        pred_seq: list[str] = []
        true_seq: list[str] = []
        for pred_id, label_id in zip(pred_row, label_row):
            if label_id == IGNORE_LABEL_ID:
                continue
            true_seq.append(ID2LABEL[int(label_id)])
            pred_seq.append(ID2LABEL[int(pred_id)])
        true_label_seqs.append(true_seq)
        pred_label_seqs.append(pred_seq)

    return true_label_seqs, pred_label_seqs


def compute_entity_metrics(
    predictions: np.ndarray,
    labels: np.ndarray,
) -> dict[str, float]:
    """Compute overall entity-level precision, recall, and F1."""
    true_seqs, pred_seqs = _sequences_from_predictions(predictions, labels)
    return {
        "precision": float(precision_score(true_seqs, pred_seqs)),
        "recall": float(recall_score(true_seqs, pred_seqs)),
        "f1": float(f1_score(true_seqs, pred_seqs)),
    }


def compute_per_attribute_entity_metrics(
    predictions: np.ndarray,
    labels: np.ndarray,
) -> pd.DataFrame:
    """Compute per-entity-type precision, recall, F1, and support via seqeval."""
    true_seqs, pred_seqs = _sequences_from_predictions(predictions, labels)
    report = classification_report(true_seqs, pred_seqs, output_dict=True, zero_division=0)

    rows: list[dict[str, Any]] = []
    for attr in ATTRIBUTES:
        if attr in report:
            rows.append(
                {
                    "attribute": attr,
                    "precision": float(report[attr]["precision"]),
                    "recall": float(report[attr]["recall"]),
                    "f1": float(report[attr]["f1-score"]),
                    "support": int(report[attr]["support"]),
                }
            )
        else:
            rows.append(
                {
                    "attribute": attr,
                    "precision": 0.0,
                    "recall": 0.0,
                    "f1": 0.0,
                    "support": 0,
                }
            )

    if "micro avg" in report:
        rows.append(
            {
                "attribute": "micro_avg",
                "precision": float(report["micro avg"]["precision"]),
                "recall": float(report["micro avg"]["recall"]),
                "f1": float(report["micro avg"]["f1-score"]),
                "support": int(report["micro avg"]["support"]),
            }
        )
    if "macro avg" in report:
        rows.append(
            {
                "attribute": "macro_avg",
                "precision": float(report["macro avg"]["precision"]),
                "recall": float(report["macro avg"]["recall"]),
                "f1": float(report["macro avg"]["f1-score"]),
                "support": int(report["macro avg"]["support"]),
            }
        )

    return pd.DataFrame(rows)


def compute_attribute_level_accuracy(
    ground_truth: list[dict[str, list[str]]],
    predictions: list[dict[str, list[str]]],
) -> dict[str, Any]:
    """Exact set match per attribute per description.

    attribute_accuracy =
        count(descriptions where predicted set == ground-truth set) / total descriptions
    """
    if len(ground_truth) != len(predictions):
        raise ValueError("Ground truth and prediction counts must match.")

    total = len(ground_truth)
    per_attribute: dict[str, float] = {}

    for attr in ATTRIBUTE_KEYS:
        correct = sum(
            1
            for gt, pred in zip(ground_truth, predictions)
            if set(gt.get(attr, [])) == set(pred.get(attr, []))
        )
        per_attribute[attr] = correct / total if total else 0.0

    macro_avg = sum(per_attribute.values()) / len(ATTRIBUTE_KEYS) if ATTRIBUTE_KEYS else 0.0

    return {
        "per_attribute": per_attribute,
        "macro_average": macro_avg,
        "total_descriptions": total,
    }


def build_trainer_compute_metrics():
    """Return a compute_metrics callable for Hugging Face Trainer."""

    def compute_metrics(eval_pred: tuple[np.ndarray, np.ndarray]) -> dict[str, float]:
        logits, labels = eval_pred
        predictions = np.argmax(logits, axis=-1)
        return compute_entity_metrics(predictions, labels)

    return compute_metrics
