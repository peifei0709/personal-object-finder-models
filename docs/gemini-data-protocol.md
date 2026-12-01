# Gemini data preparation

Use Visual Genome images and relationship annotations for detailed-guidance v2. The final counts are 100 training, 22 validation, and 31 held-out test examples.

1. Run `prepare_visual_genome_gemini.py` with the household filter and authorized Cloud Storage prefix.
2. Inspect each manifest row, target box, relationship, and answer. Automatic checks do not prove semantic correctness.
3. Run `review_gemini_manifest.py` and `filter_gemini_approved.py` before upload.
4. Use `prepare_gemini_guidance_v2.py` to create richer location labels without changing image membership.
5. Run `validate_gemini_jsonl.py`, upload approved files, and use the v2 tuning configuration.

Separate image IDs across splits. Keep test images out of tuning and prompt selection. Compare base and tuned models with identical images and scoring. Group phone scenes are registration and diagnostic data, not the matching head's training data.

See [dataset card](gemini-dataset-card.md) and [recorded results](gemini-finetuning-report.md).
