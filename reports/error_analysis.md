# Error Analysis Report

Generated from **held-out test set** predictions.

## Overall Entity-Level Metrics (seqeval)

- Precision: **0.9672**
- Recall: **0.9752**
- F1: **0.9712**

## Attribute-Level Accuracy (exact set match)

- Macro average: **0.9783**

| Attribute | Accuracy |
|-----------|----------|
| category | 1.0000 |
| silhouette | 1.0000 |
| fabric | 0.9565 |
| neckline | 1.0000 |
| sleeve | 1.0000 |
| length | 1.0000 |
| embellishment | 1.0000 |
| color | 0.8696 |

## Failure Cases on Test Set

### Example 1
**Text:** Strapless Neckline Lace gown in Mauve featuring sleeveless and knee length

- **color**
  - Ground truth: `['Mauve']`
  - Predicted: `['Ma', 'uve']`

### Example 2
**Text:** Cold Shoulder Sleeve Mauve evening gown with trumpet silhouette and pleated

- **fabric**
  - Ground truth: `[]`
  - Predicted: `['uve']`
- **color**
  - Ground truth: `['Mauve']`
  - Predicted: `['Ma']`

### Example 3
**Text:** Ankle Length Georgette prom gown with sequined bodice and halter neckline in Red

- **color**
  - Ground truth: `['Red']`
  - Predicted: `[]`

## Limitations

- Only 150 descriptions from a single rigid template.
- 30 unique structural patterns; 120 verbatim duplicates in raw data.
- Metrics reflect template memorization more than open-domain generalization.

## Future Improvements

- Collect diverse, manually written product descriptions.
- Increase annotation variety and domain coverage.
- Use data augmentation with paraphrasing (not template rotation).
- Evaluate on a manually curated out-of-domain test set.
