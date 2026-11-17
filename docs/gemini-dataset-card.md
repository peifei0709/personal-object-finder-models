# Household Spatial-Guidance Dataset Card

## Purpose

This derived dataset supports multimodal supervised fine-tuning for the Personal Object Finder. The input is an indoor image with a red `TARGET` box. The expected output is one concise English sentence locating the target relative to a visible landmark.

## Source and attribution

- Source dataset: [Visual Genome](https://visualgenome.org/).
- Dataset paper: Ranjay Krishna et al., *Visual Genome: Connecting Language and Vision Using Crowdsourced Dense Image Annotations*, IJCV 2017.
- Official downloads: [Visual Genome API and data downloads](https://visualgenome.org/api/v0).
- Visual Genome images originate from public image sources. Before redistribution or publication, the group must check the applicable source-image terms and retain source URLs in the manifest.
- This repository does not commit the downloaded images. Derived images and JSONL files are stored in the course Google Cloud project.

## Derivation

The preparation pipeline streams the official relationship annotations and:

1. Keeps a controlled set of common household target categories and indoor reference objects.
2. Normalizes relationship aliases to a small spatial vocabulary.
3. Rejects target boxes below the minimum area threshold.
4. Uses unique Visual Genome image IDs across splits.
5. Draws a red rectangle and `TARGET` label around the target object.
6. Generates one-sentence reference answers.
7. Runs automatic checks for invalid, out-of-bounds, extremely small, or extremely large boxes and contradictory directional labels.
8. Excludes every automatically flagged example from the uploaded tuning data.

## Current splits

| Split | Examples | Use |
|---|---:|---|
| Train | 100 | Supervised fine-tuning |
| Validation | 22 | Tuning validation metrics |
| Held-out test | 31 | Base-versus-tuned evaluation only |
| Reserve | 63 | Future replacement or second iteration; not used in tuning v1 |

Image-level overlap between the 31-example test set and the 122 tuning/validation examples is zero. The 63 reserve examples also have zero overlap with both sets.

## Labels

Each example records:

- source image ID and URL;
- target name and bounding box;
- reference-object name and bounding box;
- normalized spatial relation;
- split;
- local marked-image path and Cloud Storage URI;
- automatic quality-control status and reasons.

The principal relations are `above`, `below`, `in front of`, `left of`, `right of`, `next to`, and `on`.

## Known limitations

- Crowdsourced Visual Genome relationships can be incorrect or ambiguous even when geometric checks pass.
- Automatic quality control does not establish semantic correctness. Final training and especially test labels require human review.
- The current distribution overrepresents plates as reference objects and has relatively few `right of` examples.
- After all existing splits were excluded, the strict household whitelist produced no additional directional examples that passed automatic QC. The current 31-example public test split therefore covers `above`, `below`, `next to`, and `on`; left/right and depth relations require group-collected phone test scenes before the final report.
- A red target box simplifies target selection compared with an unmarked camera frame.
- Public web images do not fully reproduce the group application's phone camera, lighting, blur, occlusion, or home environments.
- The dataset is English-only and the reference answers use a deliberately constrained style.

## Group-collected extension

The final project should add group-collected phone scenes using `configs/gemini_phone_annotations_template.csv`. Capture sessions must remain disjoint across train, validation, and test. Photos must exclude faces, addresses, financial information, passwords, private documents, and other unnecessary personal data.

## Intended evaluation

The held-out test split is evaluated with:

- exact-match accuracy;
- semantic spatial-relation accuracy;
- reference-object accuracy;
- complete-guidance accuracy, requiring both the relation and reference object.

Complete-guidance accuracy is the primary metric. Results are preliminary until all held-out labels receive human review.

