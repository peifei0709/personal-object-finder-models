# Data protocol

## Sources

### Public bootstrap data

The Washington RGB-D Object Dataset provides instance identity, category, capture sequence, multi-view RGB images, and controlled turntable backgrounds. Record the official archive URL, download date, selected instances, and the dataset publication in the final report.

CORe50 provides repeated multi-view recordings of 50 physical domestic objects
across 11 sessions. This project uses 25 objects from five categories and samples
30 frames per object per session. Use the official
[CORe50 project page](https://vlomonaco.github.io/core50/) and record the archive
version and download date in the final report.

CORe50 is split by session, never by individual frame. Sessions 3, 7, and 10 are
held out for testing; sessions 8 and 11 are validation; sessions 1, 2, 4, 5, 6,
and 9 are training. Public CORe50 results establish the Model A pipeline but do
not replace final phone-camera tests using the app's one-photo registration flow.

### Group-collected application data

Each team member should collect phone-camera data in normal indoor rooms. Do not use public data as a substitute for application-specific data or final real-camera evaluation.

## Target collection

- 8-12 physical objects.
- 30-40 development photos per object.
- Multiple similar instances within each category, such as several bottles or shampoos.
- Separate recording sessions for train, validation, and test.
- At least one identity completely excluded from training for unseen-object evaluation.
- Exactly one deliberately imperfect registration image per final test object.

## Required conditions

- front, back, side, and top aspects;
- partial view and substantial hand occlusion;
- close and distant views;
- centered and poorly framed views;
- bright and low light;
- simple and cluttered backgrounds;
- multiple similar objects in the scene;
- previously unseen room configuration.

## Pair labels

Positive pairs contain the same physical object. Difficult positives must cross aspect, framing, distance, illumination, or occlusion conditions. Negative pairs contain different physical objects. Hard negatives should be from the same category with similar color, shape, or branding.

## No-overlap rule

Do not randomly split adjacent frames. Split by recording session. Final test scenes and search trials must not be used for threshold selection, fine-tuning, prompt development, or model selection.

## Evaluation records

For every trial retain object ID, registration-image condition, search condition, Grounding DINO candidate availability, Model A score and decision, latency, final outcome, first failing stage, and a human-readable failure explanation.

## Privacy and repository policy

Do not commit personal images or raw datasets to GitHub. Store only scripts, manifests without private local paths, aggregate metrics, consent-safe qualitative examples, and acquisition documentation. Remove location metadata when exporting demonstration images.

