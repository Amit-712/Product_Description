# Demo Recording Script (3–5 minutes)

## 1. Introduction (30 seconds)

> "Hi, I'm presenting my project: **Product Attribute Extraction using Transformer-Based Named Entity Recognition**.
>
> The goal is to convert unstructured fashion product descriptions into structured attributes like category, fabric, color, and neckline — using a fine-tuned DistilBERT model, not an LLM API or rule-based system."

---

## 2. Problem & Dataset (30 seconds)

> "Each input is a sentence like: *Floor length chiffon bridesmaid dress with pleated bodice and V neckline available in sage*.
>
> The output is eight attribute fields. I built a labeled dataset of **150 descriptions** from a PDF, with character-level spans for all eight attribute types.
>
> Important caveat: the dataset uses **30 rigid templates** repeated with different colors — I document this limitation honestly in the README."

---

## 3. Attribute Schema & BIO Tagging (30 seconds)

> "I use exactly eight attributes: category, silhouette, fabric, neckline, sleeve, length, embellishment, and color.
>
> The problem is formulated as **NER with BIO tagging** — Begin and Inside labels for each attribute, plus O for outside tokens. Special tokens get label -100 so the loss ignores them."

---

## 4. Model & Training (45 seconds)

> "I fine-tuned **distilbert-base-uncased** with Hugging Face `AutoModelForTokenClassification` and the Trainer API.
>
> Character spans are aligned to WordPiece tokens using offset mapping — first overlapping token gets B-label, continuations get I-label.
>
> I used template-group splitting to prevent data leakage: all color variants of the same template stay in one split. That gives 105 train, 20 validation, and 25 test examples."

**Show terminal:**
```bash
python -m src.train
```

---

## 5. Evaluation Results (45 seconds)

> "On the held-out **test set**, here are the actual metrics:"

| Metric | Score |
|--------|-------|
| Entity F1 | 1.0000 |
| Attribute-level macro accuracy | 1.0000 |

> "Perfect scores reflect template memorization, not production-ready generalization. The error analysis report explains expected real-world failure cases."

**Show:**
```bash
python -m src.evaluate
cat reports/metrics.json
```

---

## 6. FastAPI Demo (60 seconds)

**Start server:**
```bash
uvicorn api.main:app --reload --port 8000
```

> "The model loads once at startup via a lifespan handler — not on every request."

**Open Swagger UI:** http://localhost:8000/docs

**POST /extract** (single sentence JSON):

```json
{
  "text": "Floor length chiffon bridesmaid dress with pleated bodice and V neckline available in sage"
}
```

**POST /extract/file** (upload PDF or TXT — extracts all descriptions in the file):

```bash
curl -X POST http://localhost:8000/extract/file \
  -F "file=@Product_Description_Dataset_150_Samples.pdf"
```

**Show three unseen descriptions:**

1. `"Tea length organza maxi dress with bodycon silhouette, one shoulder neckline, spaghetti straps, open back, available in burgundy."`
2. `"Red satin A line gown with sweetheart neckline"`
3. `"Midi velvet prom gown with fit and flare silhouette, square neckline, short sleeves, sequined bodice, available in black."`

---

## 7. Failure Cases & Limitations (30 seconds)

> "On this test set there were zero mismatches because templates are nearly identical to training.
>
> In production I'd expect failures on: informal phrasing, unseen compound words, boundary errors, and confusion between related attributes like embellishment vs neckline."

---

## 8. Future Improvements (20 seconds)

> "I'd collect diverse manually written descriptions, add paraphrase augmentation, evaluate on out-of-domain data, and consider a larger encoder or CRF decoding layer."

---

## 9. Closing (10 seconds)

> "The full repo includes training, evaluation, inference, API tests, Docker support, and an interview guide. Thank you."
