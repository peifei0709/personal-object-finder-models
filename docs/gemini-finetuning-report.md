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

## Evaluation results

| Model | Test examples | Successful requests | Exact match | Relation accuracy | Reference accuracy | Complete guidance |
|---|---:|---:|---:|---:|---:|---:|
| Gemini 3.5 Flash (base) | 31 | 31 | 0.0% | 29.0% | 58.1% | 19.4% |
| Fine-tuned Gemini 3.5 Flash | 31 | 31 | 35.5% | 38.7% | 74.2% | 35.5% |

Fine-tuning improved the primary complete-guidance metric from 19.4% to 35.5%, a 16.1 percentage-point increase. It also improved exact-match accuracy by 35.5 points, spatial-relation accuracy by 9.7 points, and reference-object accuracy by 16.1 points. The base model often identifies relevant objects but uses unconstrained wording. The tuned model follows the requested concise answer format more consistently, although spatial-relation accuracy remains the principal limitation.

## Required final steps

1. Human-review all 31 held-out test labels.
2. Include representative successes, failures, and limitations.
3. Add screenshots of the tuning job configuration, completed status, and training/validation curves.
4. Evaluate the custom phone-photo set as a separate real-world generalization test.

