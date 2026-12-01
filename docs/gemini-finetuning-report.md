# Gemini detailed-guidance v2

| Setting | Recorded value |
| --- | --- |
| Base model | Gemini 3.5 Flash |
| Data | Visual Genome household images and location labels |
| Train / validation / test | 100 / 22 / 31 |
| Tuning | Supervised multimodal, 40 epochs, adapter size 2 |
| Job | 5197700427264557056, succeeded |
| Final checkpoint | Epoch 40, step 84 |
| Endpoint | projects/847271842583/locations/us/endpoints/5520040952644763648 |

The tuning task uses an image with a marked target and a short answer naming its region and a nearby landmark. Runtime verification also receives the unmarked scene and registered reference views. The marked-image benchmark does not establish performance on that harder task.

| Metric | Base | Fine-tuned v2 |
| --- | --- | --- |
| Target name | 100.0% | 100.0% |
| Image region | 61.3% | 96.8% |
| Spatial relation | 41.9% | 38.7% |
| Reference object | 64.5% | 77.4% |
| Detailed guidance | 22.6% | 32.3% |

Both models used the same 31 held-out marked images. Detailed guidance requires correct target, region, relation, landmark, and sentence format. Relation accuracy decreased. Public labels are noisy, and the sample is small.

[Job metadata](../results/gemini_guidance_v2_job_metadata.json) · [Comparison](../results/gemini_guidance_v2_comparison.md). Gemini loss curves and console screenshots still need to be attached. No unrecorded loss values are reported.

