# Gemini detailed spatial-guidance comparison

Evaluation date: 2026-11-17

All models were evaluated on the same frozen 31-image Visual Genome held-out
split. The images, marked targets, system instruction, user prompt, decoding
temperature, and scoring rules were identical across runs.

| Model | Target name | Scene region | Relation | Reference | One sentence | Detailed guidance |
|---|---:|---:|---:|---:|---:|---:|
| Gemini 3.5 Flash (base) | 100.0% | 61.3% | 41.9% | 64.5% | 100.0% | 22.6% |
| Fine-tuned v1 | 6.5% | 0.0% | 45.2% | 74.2% | 100.0% | 0.0% |
| Fine-tuned v2 | 100.0% | 96.8% | 38.7% | 77.4% | 100.0% | 32.3% |

Detailed guidance requires the target name, broad scene region, spatial
relation, reference object, and one-sentence format to all be correct. V2
improved detailed guidance by 9.7 percentage points over the base model and
learned the new scene-region requirement. Its relation accuracy was 3.2 points
below the base model and 6.5 points below v1, so relation reasoning remains the
main limitation and must not be hidden in the final report.

V1 was trained for the older `The target is RELATION the REFERENCE` response,
which explains its low target-name and scene-region scores on the expanded v2
task. This comparison measures suitability for the updated application output,
not whether v1 retained its original narrower behavior.
