"""DistilBERT token-classification training pipeline."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from datasets import Dataset
from transformers import (
    AutoModelForTokenClassification,
    DataCollatorForTokenClassification,
    EarlyStoppingCallback,
    Trainer,
    TrainingArguments,
    set_seed,
)

from src.config import (
    ANNOTATED_PRODUCTS_FILE,
    BEST_MODEL_DIR,
    EARLY_STOPPING_PATIENCE,
    LEARNING_RATE,
    MAX_SEQ_LENGTH,
    MODEL_NAME,
    NUM_TRAIN_EPOCHS,
    PER_DEVICE_EVAL_BATCH_SIZE,
    PER_DEVICE_TRAIN_BATCH_SIZE,
    RANDOM_SEED,
    TEST_FILE,
    TRAIN_FILE,
    VALIDATION_FILE,
    WARMUP_RATIO,
    WEIGHT_DECAY,
)
from src.labels import ID2LABEL, LABEL2ID
from src.metrics import build_trainer_compute_metrics
from src.tokenization import load_tokenizer, tokenize_and_align
from src.validate_dataset import load_annotated_file, validate_dataset

logger = logging.getLogger(__name__)

CHECKPOINT_DIR = BEST_MODEL_DIR / "checkpoints"


def load_split(path: Path) -> list[dict[str, Any]]:
    """Load a processed JSON split file."""
    if not path.exists():
        raise FileNotFoundError(f"Split file not found: {path}")
    records = json.loads(path.read_text(encoding="utf-8"))
    if not records:
        raise ValueError(f"Split file is empty: {path}")
    return records


def build_dataset(
    records: list[dict[str, Any]],
    tokenizer,
    max_length: int = MAX_SEQ_LENGTH,
) -> Dataset:
    """Convert annotated records to a tokenized Hugging Face Dataset."""

    def preprocess(example: dict[str, Any]) -> dict[str, Any]:
        tokenized = tokenize_and_align(
            example["text"],
            example["entities"],
            tokenizer,
            max_length=max_length,
        )
        return {
            "input_ids": tokenized.input_ids,
            "attention_mask": tokenized.attention_mask,
            "labels": tokenized.labels,
        }

    return Dataset.from_list(records).map(
        preprocess,
        remove_columns=["text", "entities"],
        desc="Tokenizing",
    )


def run_smoke_checks(tokenizer, train_dataset: Dataset) -> None:
    """Verify model loads and one training batch produces finite loss."""
    logger.info("Running smoke checks...")

    model = AutoModelForTokenClassification.from_pretrained(
        MODEL_NAME,
        num_labels=len(LABEL2ID),
        id2label=ID2LABEL,
        label2id=LABEL2ID,
    )
    model.eval()

    collator = DataCollatorForTokenClassification(tokenizer)
    batch = collator([train_dataset[0], train_dataset[1]])

    with torch.no_grad():
        outputs = model(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            labels=batch["labels"],
        )

    loss_value = float(outputs.loss.item())
    if not np.isfinite(loss_value):
        raise RuntimeError(f"Non-finite loss in smoke check: {loss_value}")

    logger.info("Smoke checks passed (loss=%.4f).", loss_value)


def verify_training_prerequisites() -> None:
    """Ensure dataset files, validation, and splits are ready."""
    for path in (TRAIN_FILE, VALIDATION_FILE, TEST_FILE):
        load_split(path)

    records = load_annotated_file(ANNOTATED_PRODUCTS_FILE)
    report = validate_dataset(records)
    if not report.is_valid:
        raise ValueError(f"Annotation validation failed: {len(report.issues)} issues.")

    if set(LABEL2ID.keys()) != set(ID2LABEL.values()):
        raise ValueError("label2id and id2label mappings are inconsistent.")

    logger.info("Training prerequisites verified.")


def train_model(output_dir: Path = BEST_MODEL_DIR) -> dict[str, Any]:
    """Fine-tune DistilBERT for product attribute NER."""
    verify_training_prerequisites()

    set_seed(RANDOM_SEED)

    tokenizer = load_tokenizer()
    train_records = load_split(TRAIN_FILE)
    val_records = load_split(VALIDATION_FILE)

    train_dataset = build_dataset(train_records, tokenizer)
    val_dataset = build_dataset(val_records, tokenizer)

    run_smoke_checks(tokenizer, train_dataset)

    model = AutoModelForTokenClassification.from_pretrained(
        MODEL_NAME,
        num_labels=len(LABEL2ID),
        id2label=ID2LABEL,
        label2id=LABEL2ID,
    )

    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    training_args = TrainingArguments(
        output_dir=str(CHECKPOINT_DIR),
        learning_rate=LEARNING_RATE,
        num_train_epochs=NUM_TRAIN_EPOCHS,
        per_device_train_batch_size=PER_DEVICE_TRAIN_BATCH_SIZE,
        per_device_eval_batch_size=PER_DEVICE_EVAL_BATCH_SIZE,
        weight_decay=WEIGHT_DECAY,
        warmup_ratio=WARMUP_RATIO,
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        greater_is_better=True,
        seed=RANDOM_SEED,
        save_total_limit=2,
        report_to="none",
        logging_dir=str(output_dir / "logs"),
    )

    data_collator = DataCollatorForTokenClassification(tokenizer)

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        processing_class=tokenizer,
        data_collator=data_collator,
        compute_metrics=build_trainer_compute_metrics(),
        callbacks=[EarlyStoppingCallback(early_stopping_patience=EARLY_STOPPING_PATIENCE)],
    )

    logger.info("Starting training...")
    train_result = trainer.train()
    metrics = trainer.evaluate()

    trainer.save_model(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))

    summary = {
        "model_name": MODEL_NAME,
        "output_dir": str(output_dir),
        "train_samples": len(train_dataset),
        "validation_samples": len(val_dataset),
        "train_runtime_seconds": train_result.metrics.get("train_runtime"),
        "train_loss": train_result.metrics.get("train_loss"),
        "validation_metrics": {k: float(v) for k, v in metrics.items() if isinstance(v, (int, float))},
    }

    logger.info("Training complete. Validation metrics: %s", summary["validation_metrics"])
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train DistilBERT NER model.")
    parser.add_argument(
        "--smoke-only",
        action="store_true",
        help="Run prerequisite and smoke checks without training.",
    )
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    try:
        if args.smoke_only:
            verify_training_prerequisites()
            tokenizer = load_tokenizer()
            train_records = load_split(TRAIN_FILE)
            train_dataset = build_dataset(train_records, tokenizer)
            run_smoke_checks(tokenizer, train_dataset)
            print("Smoke checks passed.")
            return 0

        summary = train_model()
        print(json.dumps(summary, indent=2))
        return 0
    except Exception as exc:
        logger.exception("Training failed: %s", exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())
