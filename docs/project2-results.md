# Model evaluation evidence

| Teacher requirement | Evidence |
| --- | --- |
| Model A training and validation | [History, configuration, curves](../results/dinov2_insdet_head_v1/README.md) |
| Model A pretrained comparison | metrics.json: same 4,000 test pairs; validation-selected thresholds |
| Model B training | [Completed job metadata](../results/gemini_guidance_v2_job_metadata.json) |
| Base vs tuned Gemini | [31-image comparison](../results/gemini_guidance_v2_comparison.md) |
| Scene successes and failures | [Ten-scene gallery](../results/drive-trained-comparison/index.html) |
| Full mobile system | [Repository 1](https://github.com/peifei0709/personal-object-finder) |

The DINOv2 backbone is frozen. SAM is pretrained. Yellow-app tests use pretrained DINOv2 and Base Gemini; trained comparisons use the head and Gemini v2. A model's match response or valid box geometry is not ground truth.

Still needed: TensorBoard interface screenshot, Gemini console/curve evidence, manually scored new camera trials, response times, stage-specific failure counts, and narrated live camera demonstration.
