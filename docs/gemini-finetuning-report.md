# Gemini Multimodal Fine-Tuning Report

## Task

Given an indoor image with a red box marking a target household object, produce one short sentence that locates the target relative to a visible reference object.

## Data

- Source: Visual Genome images and relationship annotations, curated for common household objects.
- Target categories include bottles, cups, phones, books, bags, remote controls, headphones, utensils, and towels.
- Relations are normalized to a controlled vocabulary: `above`, `below`, `left of`, `right of`, `next to`, `on`, and `in front of`.
- Automatic quality control removes invalid boxes, boxes outside the image, extremely small or large boxes, and directional relationships contradicted by box centers.
- Training: 100 examples.
- Validation: 22 examples.
- Held-out test: 31 examples.
- Image-level overlap between training/validation and test: 0.

The final report must include the Visual Genome attribution and terms-of-use discussion. Automatic checks do not replace final human review.

## Model configuration

- Base model: Gemini 3.5 Flash.
- Method: multimodal supervised fine-tuning on Gemini Enterprise Agent Platform.
- Tuning region: `us` multi-region.
- Adapter size: 2 (service-selected default).
- Epochs: 40 (service-selected default).
- Thinking level during evaluation: `MINIMAL`.
- Decoding temperature during evaluation: 0.

## Metrics

- **Exact-match accuracy:** normalized prediction exactly equals the reference sentence.
- **Spatial-relation accuracy:** prediction contains the expected relation or a documented semantic equivalent such as `under` for `below`.
- **Reference-object accuracy:** prediction mentions the expected reference object.
- **Complete-guidance accuracy:** both relation and reference object are correct.

Complete-guidance accuracy is the primary metric because a useful instruction requires both the correct relationship and the correct landmark. Exact match is intentionally strict and is reported as a secondary format-compliance metric.

## Preliminary baseline results

| Model | Test examples | Successful requests | Exact match | Relation accuracy | Reference accuracy | Complete guidance |
|---|---:|---:|---:|---:|---:|---:|
| Gemini 3.5 Flash (base) | 31 | 31 | 0.0% | 29.0% | 58.1% | 19.4% |
| Fine-tuned Gemini 3.5 Flash | 31 | TBD | TBD | TBD | TBD | TBD |

The base model often identifies relevant objects but uses unconstrained wording. For example, it may say that an object is "to the left of" a landmark when the label vocabulary expects `next to`. Fine-tuning is intended to improve both spatial-label consistency and concise output formatting.

## Required final steps

1. Human-review all 31 held-out test labels.
2. Run the identical evaluation against the completed tuned model.
3. Replace the `TBD` values above and calculate percentage-point improvement.
4. Include representative successes, failures, and limitations.
5. Add screenshots of the tuning job configuration, completed status, and training/validation curves.

