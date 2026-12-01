# Data protocol

| Source | Purpose | Split |
| --- | --- | --- |
| InsDet | Same-item and different-item matching pairs | 12,000 train, 1,000 validation, 4,000 test |
| Visual Genome | Marked-target location guidance | 100 train, 22 validation, 31 test |
| Group phone photos | Saved references and scene evaluation | 39 references, 36 scenes in the downloaded snapshot |

InsDet preparation uses annotated object crops and profile views. Cut-and-paste augmentation is training-only. Thresholds are selected on validation. Image paths are disjoint across the head splits; object identities are shared. Near-duplicate content has not been fully audited.

Visual Genome image IDs are separated across tuning and held-out evaluation. Relationship labels may be ambiguous despite automatic checks. See [Gemini data](gemini-dataset-card.md).

Phone references show the same physical item from different angles. Registration accepts 1–5 views. Phone scenes did not train the matching head. The fixed ten-scene Drive subset was previously inspected during development, so it is diagnostic evidence.

New camera trials should include clutter, similar items, viewpoint changes, distance, partial occlusion, low light, motion, and a new arrangement. Record the target, model variant, result, first-result time, first failing stage, and recovery. Preserve failed trials.

Keep raw datasets and private phone collections outside Git. Publish selected evidence only after reviewing personal content and source-image terms. Remove location metadata from exported examples.

