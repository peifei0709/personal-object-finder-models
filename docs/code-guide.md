# Model code guide

| Files | Purpose |
| --- | --- |
| scripts/prepare_insdet.py | Profile-view splits, annotated test crops, and auxiliary marked-scene export |
| scripts/cache_insdet_training_images.py | Cache resized training images |
| scripts/augment_insdet_cutpaste.py | Training-only object/background augmentation |
| scripts/generate_pairs.py | Balanced same-item pairs and different-item negatives |
| scripts/train_dinov2_matcher.py | Frozen DINOv2 features, head training, validation selection, test metrics |
| src/object_finder_models/dinov2_head.py | Matching-head architecture and checkpoint validation |
| scripts/check_trained_head.py | Reproduce saved test scores from the checkpoint |
| scripts/export_dinov2_training_evidence.py | Saved history, curves, pair examples, and reconstructed TensorBoard events |
| scripts/sam_dinov2_service.py | SAM masks and explicit base/trained DINOv2 inference |
| scripts/evaluate_sam_dinov2.py | Pretrained SAM/DINOv2 image-stage evaluation |
| scripts/evaluate_drive_sam_batch.py | Batch diagnostic inputs from a restored private photo manifest |
| scripts/compare_drive_trained.py | Fixed ten-scene trained/pretrained and base/tuned comparison |
| scripts/review_drive_trained.py | Box-geometry checks and saved-result contact sheet |
| scripts/build_drive_comparison.py | Stage gallery for restored full Drive diagnostics |
| scripts/prepare_visual_genome_gemini.py | Visual Genome filtering, marked images, manifests, and JSONL |
| scripts/review_gemini_manifest.py / filter_gemini_approved.py | Review and approval filtering |
| scripts/prepare_gemini_guidance_v2.py | Expanded location labels using unchanged image splits |
| scripts/validate_gemini_jsonl.py | Validate multimodal tuning records |
| scripts/prepare_phone_gemini.py | Optional phone annotation conversion; not the current head training set |
| scripts/evaluate_gemini_spatial.py | Identical-input Gemini evaluation |
| scripts/rescore_gemini_spatial.py / rescore_gemini_guidance_v2.py | Rescore saved responses |
| scripts/analyze_gemini_errors.py / compare_gemini_metrics.py | Summaries and error comparison |
| scripts/merge_pair_manifests.py | Optional pair-manifest combination |
| scripts/export_gemini_job_metadata.py | Completed tuning job and checkpoint record |
| configs/gemini_guidance_v2_tuning_request.json | Current detailed-guidance tuning request |
| configs/gemini_phone_annotations_template.csv | Optional group-photo annotation schema |
| scripts/tracking_service.py / test_tracking_service.py | Computer-side tracker experiment; main app tracks natively |
| tests/test_insdet.py | Annotation parsing and region labels |
| tests/test_visual_genome_gemini.py | Relationship normalization and tuning records |
| tests/test_prepare_gemini_guidance_v2.py | V2 label rules |
| tests/test_evaluate_gemini_spatial.py | Spatial scoring and endpoint handling |
| tests/test_sam_model_variant.py | Pretrained mode starts without loading a trained checkpoint |

The service uses 768-pixel scene resizing, SAM masks, white-background square crops, and maximum matching score across reference views. Raw images, trained weights, and feature caches are restored separately.

The GPU Docker files are deployment preparation. The attempted Cloud Run GPU deployment was blocked by quota and is not a live service.
