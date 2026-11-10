# Gemini spatial-guidance data protocol

## Public-data source

Visual Genome v1.4 relationships provide real scene images, object boxes, and
subject-predicate-object annotations. The preparation script retains only these
relations: left of, right of, above, below, next to, on, and in front of. It
draws a red `TARGET` box around the relationship subject and converts the
annotation into one short guidance sentence.

Visual Genome annotations are noisy. Every generated row starts with
`review_status=pending` in `manifest.csv`. A group member must inspect the image,
target box, reference object, relationship, and answer before changing that
field to `approved`. Rejected examples must not be uploaded for tuning.

## Split rules

- One Visual Genome image ID may appear in only one split.
- Public examples are used for training and validation, not the final mobile
  application test.
- Final test scenes must be collected with group phones after the prompt,
  relation vocabulary, and tuning setup are fixed.
- No object/background recording from the final test may be reused for tuning.

## Initial target counts

| Source | Train | Validation | Test |
| --- | ---: | ---: | ---: |
| Visual Genome | 80 | 20 | 0 |
| Group phone scenes | 30 | 10 | 40 |

The final 40 phone scenes should cover the supported relations, clutter,
occlusion, low light, and incorrect/insufficient guidance cases. Both base and
fine-tuned Gemini must be evaluated on the same frozen test set.

## Evaluation

Report spatial-relation accuracy, correct reference-object accuracy, and exact
one-sentence format accuracy. Retain both successful and failed outputs and
explain whether each failure came from target selection, spatial reasoning, or
language formatting.
