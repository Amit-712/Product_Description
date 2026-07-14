# Interview Guide — Product Attribute Extraction (NER)

## 30-Second Explanation

> I fine-tuned DistilBERT for NER to extract eight fashion attributes from product descriptions. I labeled 150 sentences with character spans, converted them to BIO tags, trained with Hugging Face Trainer, evaluated on a held-out test set, and served the model via FastAPI.

## 60-Second Explanation

> The problem is extracting structured attributes — category, fabric, color, etc. — from unstructured fashion text. I formulated it as Named Entity Recognition with BIO tagging and fine-tuned distilbert-base-uncased for token classification. I built a labeled dataset with character-offset annotations, aligned spans to WordPiece tokens, and used template-group splits to avoid data leakage. Evaluation uses seqeval for entity F1 and exact-set matching for attribute-level accuracy. The model is served through FastAPI with singleton loading and Docker packaging.

## 2–3 Minute Explanation

> **Problem:** E-commerce product descriptions are unstructured text. We need structured attributes for search, filtering, and catalog management.
>
> **Approach:** Named Entity Recognition — each attribute value is an entity span in the text. I use BIO tagging: Begin-ATTRIBUTE, Inside-ATTRIBUTE, and O for outside.
>
> **Model:** DistilBERT — a lighter BERT variant, good for demo/interview projects. 6 transformer layers, ~66M parameters. Fine-tuned the token classification head with 17 labels (O + 8 attributes × B/I).
>
> **Data:** 150 fashion descriptions with character-level annotations. Eight attribute types. Validation script checks offsets, overlaps, and label correctness. Split 70/15/15 by template group to prevent leakage.
>
> **Training:** Hugging Face Trainer, learning rate 5e-5, early stopping on validation F1, CrossEntropyLoss with -100 for special tokens.
>
> **Inference:** Tokenize → model logits → BIO labels → repair invalid sequences → merge subwords using character offsets → group by attribute → normalize.
>
> **Evaluation:** Test set entity F1 = 1.0, attribute accuracy = 1.0. I explain that this reflects template memorization, not production readiness.
>
> **Serving:** FastAPI loads the model once at startup. POST /extract returns all eight attribute keys.

---

## Q&A

### What problem did you solve?
Extracting eight fashion product attributes from free-text descriptions into structured JSON.

### Why did you formulate it as NER?
Attributes are spans of variable length and count within text. NER handles multi-token, multi-value extraction naturally. Classification would require fixed output schema and struggle with multiple values.

### Why DistilBERT?
Fast to train, small footprint, strong baseline for NER, suitable for CPU inference in demos. Good trade-off vs full BERT for a 150-sample dataset.

### Why not use a classification model?
Multi-label classification can't easily extract span text or handle multiple values per attribute with arbitrary wording. You'd need separate classifiers per attribute and lose boundary information.

### Why not use an LLM?
Assignment requires training and evaluating an NLP model on labeled data. LLMs add latency, cost, and non-determinism. DistilBERT is self-hosted, reproducible, and interview-explainable end-to-end.

### How did you create the dataset?
Imported 150 sentences from PDF, used a template parser to generate draft annotations, verified spans programmatically, human-review workflow documented, saved to `products.json`.

### How did you annotate the data?
Character-level spans with start/end offsets. Each span has one of eight labels. Validated for overlaps, duplicates, and text mismatch.

### What is BIO tagging?
B = beginning of entity, I = inside continuation, O = outside. Enables multi-token entity recognition.

### How did you align labels with subword tokens?
Used tokenizer `offset_mapping`. For each token, check if its start character falls inside an entity. First token of entity gets B; continuations get I.

### Why use -100 labels?
PyTorch CrossEntropyLoss `ignore_index=-100` skips special tokens ([CLS], [SEP]) and padding so they don't contribute to loss.

### What loss function is used?
CrossEntropyLoss over token classification logits (standard Hugging Face token NER).

### How does DistilBERT perform token classification?
Final hidden state per token → linear layer → logits over 17 BIO labels.

### What are attention masks?
Binary mask indicating real tokens vs padding. Ensures the model ignores padded positions.

### What is entity-level F1?
seqeval metric: exact span + type match for predicted entities vs ground truth. Micro-averaged precision/recall/F1.

### What is attribute-level accuracy?
Per description, per attribute: predicted value set must exactly equal ground-truth set. Macro-averaged across attributes.

### Why can token accuracy be misleading?
A sentence can have mostly O tokens; high token accuracy doesn't mean entities are found correctly. Entity F1 is the proper NER metric.

### How did you avoid data leakage?
Template-group split: all color variants of the same sentence template stay in the same split. Deduplication analysis documented.

### How did you split the dataset?
21 templates → train (105 rows), 4 → val (20), 5 → test (25). Deterministic seed=42.

### What are the main failure cases?
Informal phrasing, unseen vocabulary, subword boundary errors, related-attribute confusion, multiple values in non-standard order.

### How do you handle invalid BIO predictions?
Deterministic repair: orphan I-X → B-X; I-X after different type → B-X.

### How do you reconstruct entities?
Merge consecutive B/I tokens of same type using character offsets from offset_mapping; extract text via `text[start:end]`.

### How does normalization work?
Lightweight post-processing regex rules (e.g. v-neck variants). Does not replace model predictions.

### How is the model served through FastAPI?
Lifespan handler loads the model once. `POST /extract` accepts JSON text; `POST /extract/file` accepts PDF or TXT uploads and extracts all descriptions in the file.

### Why load the model only once?
Avoids multi-second reload per request. Model + tokenizer stay in memory as singleton.

### How would you scale the API?
Multiple Uvicorn workers with one model per worker, GPU inference, TorchServe/Triton, batching, caching for repeated inputs, horizontal pod autoscaling.

### How would you improve the model with more time?
More diverse data, data augmentation, hyperparameter search, CRF decoding layer, larger encoder, active learning for annotation.

### What if new attributes were introduced?
Add labels to schema, re-annotate dataset, expand classification head (`num_labels`), fine-tune further.

### How would you handle a different product domain?
New annotated data required. Partial transfer possible from encoder weights; attribute labels and spans would change.

### Main limitation of training on 150 descriptions?
Insufficient diversity. Model memorizes templates. Poor generalization to free-form text. DistilBERT needs thousands of diverse examples for production NER.

---

## Test Set Metrics (cite in interviews)

| Metric | Value |
|--------|-------|
| Entity F1 | 1.0000 |
| Attribute macro accuracy | 1.0000 |
| Test samples | 25 |

Always mention the **template dataset caveat** when citing these numbers.
