"""BIO label schema and mappings for product attribute NER."""

from __future__ import annotations

# Canonical attribute names (exactly eight attributes per project spec).
ATTRIBUTES: tuple[str, ...] = (
    "CATEGORY",
    "SILHOUETTE",
    "FABRIC",
    "NECKLINE",
    "SLEEVE",
    "LENGTH",
    "EMBELLISHMENT",
    "COLOR",
)

# Outside tag.
O_LABEL: str = "O"

# Build BIO labels: O, B-ATTR, I-ATTR for each attribute.
BIO_LABELS: list[str] = [O_LABEL]
for attr in ATTRIBUTES:
    BIO_LABELS.append(f"B-{attr}")
    BIO_LABELS.append(f"I-{attr}")

LABEL2ID: dict[str, int] = {label: idx for idx, label in enumerate(BIO_LABELS)}
ID2LABEL: dict[int, str] = {idx: label for label, idx in LABEL2ID.items()}

# Labels ignored by CrossEntropyLoss during training.
IGNORE_LABEL_ID: int = -100

# API / inference output keys (lowercase snake_case).
ATTRIBUTE_KEYS: tuple[str, ...] = tuple(attr.lower() for attr in ATTRIBUTES)


def is_valid_entity_label(label: str) -> bool:
    """Return True if label is a valid entity type (not O or BIO prefix alone)."""
    if label in ATTRIBUTES:
        return True
    if label.startswith("B-") or label.startswith("I-"):
        return label[2:] in ATTRIBUTES
    return False


def entity_type_from_bio(bio_label: str) -> str | None:
    """Extract entity type from a BIO label, e.g. 'B-COLOR' -> 'COLOR'."""
    if bio_label == O_LABEL:
        return None
    if bio_label.startswith("B-") or bio_label.startswith("I-"):
        entity_type = bio_label[2:]
        if entity_type in ATTRIBUTES:
            return entity_type
    return None
