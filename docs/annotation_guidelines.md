# Annotation Guidelines — Product Attribute NER

## Purpose

This document defines how to annotate fashion product descriptions with **character-level entity spans** for training a DistilBERT token-classification NER model.

Annotations in `data/annotated/products.json` are **ground truth**. Draft files produced by annotation assistance (`products_draft.json`) must be **human-reviewed** before promotion to `products.json`.

---

## Attribute Schema (exactly eight types)

| Label | Description | Examples |
|-------|-------------|----------|
| **CATEGORY** | Product type / garment name | `bridesmaid dress`, `gown`, `jumpsuit`, `cocktail dress` |
| **SILHOUETTE** | Overall shape / fit | `A line`, `mermaid`, `fit and flare`, `sheath` |
| **FABRIC** | Material / textile | `chiffon`, `satin`, `lace`, `crepe`, `tulle` |
| **NECKLINE** | Neck opening style | `V neckline`, `sweetheart neckline`, `off shoulder` |
| **SLEEVE** | Sleeve style or length | `long sleeves`, `cap sleeves`, `sleeveless` |
| **LENGTH** | Hem / garment length | `floor length`, `midi`, `mini`, `tea length` |
| **EMBELLISHMENT** | Decorative details | `pleated bodice`, `beaded waist`, `ruffled hem` |
| **COLOR** | Color names (including compound) | `sage`, `dusty blue`, `ivory`, `blush pink` |

---

## Span Rules

1. **Character offsets** use Python slicing: `text[start:end]` must equal the annotated span exactly.
2. **Minimal meaningful spans**: annotate the shortest phrase that fully expresses the attribute value.
3. **No overlapping spans**: two entities must not share any character index.
4. **Multiple values**: use separate entity objects for each value of the same attribute (e.g. two colors → two COLOR entities).
5. **Do not annotate** generic words like `with`, `and`, `in`, `available` unless they are part of a fixed multi-word attribute (e.g. `fit and flare`).

---

## Attribute-Specific Guidance

### CATEGORY
- Include the full product noun phrase: `cocktail dress`, not just `dress` if the modifier is part of the category name.
- `wedding dress` → CATEGORY; `bridal gown` → CATEGORY.

### SILHOUETTE
- Shape descriptors only: `A line`, `mermaid`, `ball gown silhouette` if written as such.
- Do not tag `fitted` unless it is clearly a silhouette term in context.

### FABRIC
- Material names only. `lace overlay` → annotate `lace` as FABRIC and `overlay` only if it is a distinct embellishment.

### NECKLINE
- Include `neckline` in the span when present: `V neckline`, not bare `V`.
- `sweetheart`, `halter`, `off shoulder` are valid neckline spans.

### SLEEVE
- `long sleeves`, `three quarter sleeves`, `sleeveless` are typical spans.

### LENGTH
- `floor length`, `knee length`, `midi`, `maxi` — include `length` when it appears in the phrase.

### EMBELLISHMENT
- Decorative construction details: `pleated bodice`, `sequin bodice`, `open back`, `scalloped hem`.
- Avoid tagging functional features (e.g. `side zip`) unless treated as selling embellishments.

### COLOR
- Color modifiers belong in the span: `dusty blue`, `deep emerald`.
- Availability phrases: in `"available in sage and dusty blue"`, annotate `sage` and `dusty blue` only.

---

## BIO Tagging (derived automatically)

During training, spans are converted to BIO tags:

- First token of an entity → `B-{LABEL}`
- Continuation tokens → `I-{LABEL}`
- Outside → `O`

Example text: `"Red satin gown"`

| Token | Label |
|-------|-------|
| Red | B-COLOR |
| satin | B-FABRIC |
| gown | B-CATEGORY |

---

## JSON Format

```json
{
  "text": "Floor length chiffon bridesmaid dress with pleated bodice and V neckline available in sage and dusty blue",
  "entities": [
    {"start": 0, "end": 12, "label": "LENGTH"},
    {"start": 13, "end": 20, "label": "FABRIC"},
    {"start": 21, "end": 38, "label": "CATEGORY"},
    {"start": 44, "end": 58, "label": "EMBELLISHMENT"},
    {"start": 63, "end": 74, "label": "NECKLINE"},
    {"start": 88, "end": 92, "label": "COLOR"},
    {"start": 97, "end": 107, "label": "COLOR"}
  ]
}
```

Optional field for review workflow:

```json
{"start": 88, "end": 92, "label": "COLOR", "text": "sage"}
```

If `text` is stored, validation will verify `text[start:end] == entity.text`.

---

## Quality Checklist (human review)

- [ ] Every span matches the source text exactly
- [ ] No overlapping entities
- [ ] Only the eight allowed labels used
- [ ] No duplicate identical `(start, end, label)` triples
- [ ] Descriptions are deduplicated before splitting
- [ ] Train/test pairs are not near-duplicates (same template, different color only)

---

## Workflow

```
data/raw/product_descriptions.txt
        ↓
  (optional) draft annotation assistant → data/annotated/products_draft.json
        ↓
  Human review & edit
        ↓
  data/annotated/products.json  (ground truth)
        ↓
  python -m src.validate_dataset
        ↓
  python scripts/prepare_dataset.py
```
