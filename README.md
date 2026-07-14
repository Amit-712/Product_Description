# Product Attribute Extraction using Transformer-Based Named Entity Recognition

Convert unstructured fashion product descriptions into structured attributes using a **fine-tuned DistilBERT NER model**.

## Problem Statement

Given text such as:

> Floor length chiffon bridesmaid dress with pleated bodice and V neckline available in sage

Extract:

```json
{
  "category": ["bridesmaid dress"],
  "silhouette": [],
  "fabric": ["chiffon"],
  "neckline": ["v-neck"],
  "sleeve": [],
  "length": ["floor length"],
  "embellishment": ["pleated bodice"],
  "color": ["sage"]
}
```

## Solution Overview

| Component | Implementation |
|-----------|----------------|
| Problem formulation | Token-classification NER with BIO tagging |
| Model | `distilbert-base-uncased` + `AutoModelForTokenClassification` |
| Training | Hugging Face Trainer with early stopping |
| Evaluation | seqeval entity metrics + attribute-level exact-set accuracy |
| Serving | FastAPI with singleton model loading |
| Deployment | Docker + Uvicorn |

## Why NER Was Chosen

Product attributes appear as **variable-length spans** in text (e.g. "dusty blue", "fit and flare silhouette"). NER with BIO tagging:

- Handles multi-token entities naturally
- Extracts multiple values per attribute
- Avoids a combinatorial multi-label classification space
- Is the standard industrial approach for slot filling / attribute extraction

## Dataset

- **Source:** `Product_Description_Dataset_150_Samples.pdf` (150 sentences)
- **Annotations:** Character-level spans in `data/annotated/products.json`
- **Important:** Dataset uses **30 rigid templates** × 5 color variants — see `docs/dataset_quality_warning.md`

### Split (template-group, seed=42)

| Split | Records | Templates |
|-------|---------|-----------|
| Train | 105 | 21 |
| Validation | 20 | 4 |
| Test | 25 | 5 |

## Installation

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # Linux/macOS

pip install -r requirements.txt
pip install -e ".[dev]"
```

## Commands

```bash
# Import & validate dataset
python scripts/prepare_dataset.py --import-pdf data/raw/pdf_extract.txt
python -m src.annotate_draft --promote
python -m src.validate_dataset

# Create splits
python -m src.prepare_data

# Train
python -m src.train

# Evaluate (test set only)
python -m src.evaluate

# Start API
uvicorn api.main:app --reload --host 0.0.0.0 --port 8000

# Tests
pytest tests/ -v
pytest tests/ -v -m integration   # real model tests

# Upload PDF/TXT (all descriptions in file)
curl -X POST http://localhost:8000/extract/file -F "file=@Product_Description_Dataset_150_Samples.pdf"

# Docker
docker build -t product-attribute-extractor .
docker run -p 8000:8000 product-attribute-extractor
```

## Evaluation Results (Test Set — Actual)

From `reports/metrics.json`:

| Metric | Value |
|--------|-------|
| Entity Precision | 1.0000 |
| Entity Recall | 1.0000 |
| Entity F1 | 1.0000 |
| Attribute-level macro accuracy | 1.0000 |
| Test samples | 25 |

Per-attribute entity F1: **1.0** for all eight attributes (see `reports/per_attribute_metrics.csv`).

> Perfect scores reflect **template memorization** on a highly repetitive dataset, not open-domain generalization. See `reports/error_analysis.md`.

## API Usage

### Health

```bash
curl http://localhost:8000/health
```

### Extract (JSON — single sentence)

```bash
curl -X POST http://localhost:8000/extract \
  -H "Content-Type: application/json" \
  -d "{\"text\": \"Floor length chiffon bridesmaid dress with V neckline in sage\"}"
```

### Extract from file (PDF or TXT — all descriptions in file)

**Swagger UI:** http://localhost:8000/docs → **POST /extract/file** → upload your file

**curl:**

```bash
curl -X POST http://localhost:8000/extract/file \
  -F "file=@Product_Description_Dataset_150_Samples.pdf"
```

```bash
curl -X POST http://localhost:8000/extract/file \
  -F "file=@data/raw/product_descriptions.txt"
```

Response returns all extracted descriptions:

```json
{
  "filename": "Product_Description_Dataset_150_Samples.pdf",
  "count": 150,
  "results": [
    {
      "text": "Floor length chiffon evening dress with ...",
      "category": ["evening dress"],
      "fabric": ["chiffon"],
      "color": ["navy blue"]
    }
  ]
}
```

### Python

```python
import requests

response = requests.post(
    "http://localhost:8000/extract",
    json={"text": "Red satin A line gown with sweetheart neckline"},
)
print(response.json())
```

### Inference (Python)

```python
from src.inference import ProductAttributeExtractor

extractor = ProductAttributeExtractor(model_path="model/best_model")
result = extractor.extract("Red satin A line gown with sweetheart neckline")
print(result)
```

## Project Structure

```
product-attribute-extraction/
├── data/raw/              # Raw descriptions
├── data/annotated/        # Ground-truth JSON
├── data/processed/        # Train/val/test splits
├── src/                   # ML pipeline modules
├── api/                   # FastAPI application
├── tests/                 # Unit + integration tests
├── scripts/               # CLI wrappers
├── model/best_model/      # Trained DistilBERT weights
├── reports/               # Metrics and error analysis
└── docs/                  # Annotation guide, interview prep, demo script
```

## Key Design Decisions

### BIO Label Alignment Policy

- First subword token overlapping entity start → `B-{ATTR}`
- Subsequent tokens in same entity → `I-{ATTR}`
- Outside → `O`
- Special/padding tokens → `-100` (ignored by CrossEntropyLoss)

### BIO Repair (inference)

- `I-X` after `O` → `B-X`
- `I-X` after different entity type → `B-X`

### Normalization (post-processing only)

Examples: `"A line"` → `"a-line"`, `"V neckline"` → `"v-neck"`

## Limitations

1. Only 150 template-generated descriptions (30 unique structures)
2. Metrics overstate generalization capability
3. DistilBERT trained on narrow fashion template vocabulary
4. No CRF layer for global label consistency (repair is heuristic)

## Future Improvements

- Collect diverse manually written descriptions
- Paraphrase augmentation (not template rotation)
- Out-of-domain evaluation set
- CRF or Viterbi decoding over BIO tags
- Model distillation or larger encoder (BERT/RoBERTa)

## Documentation

- [Annotation Guidelines](docs/annotation_guidelines.md)
- [Dataset Quality Warning](docs/dataset_quality_warning.md)
- [Interview Guide](docs/interview_guide.md)
- [Demo Script](docs/demo_script.md)

## Interview Explanation (60 seconds)

> I built an NER system that extracts eight fashion attributes from product descriptions. I annotated 150 sentences with character-level spans, aligned them to DistilBERT subword tokens using BIO tagging, and fine-tuned distilbert-base-uncased with Hugging Face Trainer. I evaluated with seqeval entity F1 and attribute-level exact-set accuracy on a held-out test set, served the model through FastAPI with singleton loading, and containerized with Docker. The main limitation is template-heavy training data — I document that honestly and use template-group splits to prevent leakage.
