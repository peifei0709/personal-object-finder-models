# Results

| Experiment | Evidence | Meaning |
| --- | --- | --- |
| DINOv2 matching-head training | [Training folder](dinov2_insdet_head_v1/README.md) | 15 epochs; baseline and head on the same pair test |
| Gemini detailed-guidance v2 | [Comparison](gemini_guidance_v2_comparison.md) | Base/tuned on 31 marked images |
| Completed Gemini tuning | [Job metadata](gemini_guidance_v2_job_metadata.json) | Succeeded; 40 epochs, adapter size 2 |
| Fixed ten-scene diagnostic | [Gallery](drive-trained-comparison/index.html) | References, SAM, matching and Gemini outputs; manual scoring pending |

Pair F1 improved from 0.3343 to 0.6096. Detailed guidance improved from 22.6% to 32.3%, while relation accuracy fell from 41.9% to 38.7%. These are separate tasks and do not measure mobile-camera success.

Do not combine earlier broad-region Gemini scores with detailed-guidance v2. Final app testing must identify the model variant and preserve failures.

