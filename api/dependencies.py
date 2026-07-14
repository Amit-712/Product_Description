"""FastAPI dependencies and application singletons."""

from __future__ import annotations

from src.config import BEST_MODEL_DIR
from src.inference import ProductAttributeExtractor

_extractor: ProductAttributeExtractor | None = None


def get_extractor() -> ProductAttributeExtractor:
    """Return the singleton ProductAttributeExtractor instance."""
    global _extractor
    if _extractor is None:
        _extractor = ProductAttributeExtractor(model_path=BEST_MODEL_DIR)
    return _extractor


def reset_extractor() -> None:
    """Reset singleton (used in tests)."""
    global _extractor
    _extractor = None


def set_extractor(extractor: ProductAttributeExtractor) -> None:
    """Inject extractor instance (used in tests)."""
    global _extractor
    _extractor = extractor
