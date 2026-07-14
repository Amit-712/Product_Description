"""Central configuration for the product attribute extraction project."""

from __future__ import annotations

from pathlib import Path

# Project root (parent of src/).
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent

# Data paths.
DATA_DIR: Path = PROJECT_ROOT / "data"
RAW_DIR: Path = DATA_DIR / "raw"
ANNOTATED_DIR: Path = DATA_DIR / "annotated"
PROCESSED_DIR: Path = DATA_DIR / "processed"

RAW_DESCRIPTIONS_FILE: Path = RAW_DIR / "product_descriptions.txt"
ANNOTATED_PRODUCTS_FILE: Path = ANNOTATED_DIR / "products.json"
DRAFT_ANNOTATIONS_FILE: Path = ANNOTATED_DIR / "products_draft.json"

TRAIN_FILE: Path = PROCESSED_DIR / "train.json"
VALIDATION_FILE: Path = PROCESSED_DIR / "validation.json"
TEST_FILE: Path = PROCESSED_DIR / "test.json"

# Model paths.
MODEL_DIR: Path = PROJECT_ROOT / "model"
BEST_MODEL_DIR: Path = MODEL_DIR / "best_model"

# Reports.
REPORTS_DIR: Path = PROJECT_ROOT / "reports"
METRICS_FILE: Path = REPORTS_DIR / "metrics.json"
PER_ATTRIBUTE_METRICS_FILE: Path = REPORTS_DIR / "per_attribute_metrics.csv"
ERROR_ANALYSIS_FILE: Path = REPORTS_DIR / "error_analysis.md"

# Reproducibility.
RANDOM_SEED: int = 42

# Train/validation/test split ratios.
TRAIN_RATIO: float = 0.70
VALIDATION_RATIO: float = 0.15
TEST_RATIO: float = 0.15

# Hugging Face model.
MODEL_NAME: str = "distilbert-base-uncased"
MAX_SEQ_LENGTH: int = 128

# Training hyperparameters.
LEARNING_RATE: float = 5e-5
NUM_TRAIN_EPOCHS: int = 15
PER_DEVICE_TRAIN_BATCH_SIZE: int = 8
PER_DEVICE_EVAL_BATCH_SIZE: int = 8
WEIGHT_DECAY: float = 0.01
WARMUP_RATIO: float = 0.1
EARLY_STOPPING_PATIENCE: int = 3

# API limits.
MAX_INPUT_TEXT_LENGTH: int = 512
