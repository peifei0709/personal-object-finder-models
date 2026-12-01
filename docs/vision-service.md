# SAM and DINOv2 inference

| Route | Port | DINO_MODEL_VARIANT | Matcher |
| --- | --- | --- | --- |
| Trained | 8099 | tuned | Frozen DINOv2-small + trained matching head |
| Yellow baseline | 8098 | base | Pretrained DINOv2-small cosine similarity |

Run `python -m uvicorn scripts.sam_dinov2_service:app --host 127.0.0.1 --port PORT` after setting the variant. Trained mode requires the separately restored head checkpoint. Both modes require CUDA and the public SAM/DINOv2 weights.

| Step | Processing |
| --- | --- |
| Decode | EXIF orientation correction and RGB |
| Scene resize | Preserve aspect ratio; longest side at most 768 pixels |
| SAM | ViT-B masks with an 8-by-8 point grid |
| Crop | Filter tiny/oversized regions; whiten background; pad square |
| DINOv2 | Model processor, normalized features, maximum score across reference views |
| Return | Best candidate, score, original-image box, model identity |

`GET /health` reports model readiness and variant. `POST /infer` accepts an object with `referenceImageUris` and an `imageUri`; all are image data URIs.

The experimental head's validation threshold is 0.5851. Baseline service mode defaults to a 0.50 proposal threshold, configurable with DINO_BASE_THRESHOLD; this is not the pair benchmark's validation-selected 0.7145 threshold. The app can send uncertain scores of at least 0.30 to Gemini for review. Neither proposal gate is a final correctness label. The proxy loads private references through the signed-in user's account.

SAM does not identify the registered item. It proposes masks; DINOv2 performs reference matching. Local template tracking is separate from these neural models.
