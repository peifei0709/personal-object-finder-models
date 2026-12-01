# Personal Object Finder — Model Development

CS 663 repository 2. The [Android app and backend](https://github.com/peifei0709/personal-object-finder) are in repository 1.

## Models and development experiments

| Model | Responsibility | Training |
| --- | --- | --- |
| A: DINOv2-small + residual matching head | Compare candidate crops with 1–5 saved views | Head trained on InsDet; backbone frozen |
| B: Gemini detailed-guidance v2 | Check the selected target and describe its location | Visual Genome multimodal supervised tuning |
| C: SAM ViT-B | Propose object masks | Public pretrained weights; no group training |

SAM masks become white-background square crops. DINOv2 compares them with every reference and keeps the strongest view score. Gemini receives the scene, references, and candidate. The tablet displays the verified box, speaks the guidance, and tracks locally.

The current yellow-icon app uses pretrained DINOv2 and Base Gemini. The trained app build is no longer used. Matching-head and tuned-Gemini results are kept as development experiments, not current app integration evidence.

## Data actually used in this submission

| Source | Use | Recorded split |
| --- | --- | --- |
| [InsDet](https://github.com/shenqq377/instance_detection_challenge) | Matching-head training and evaluation | 12,000 / 1,000 / 4,000 pairs |
| [Visual Genome](https://visualgenome.org/api/v0) | Detailed Gemini tuning and held-out comparison | 100 / 22 / 31 examples |
| Group phone photos | Registration and diagnostic scene tests | Local snapshot: 39 references and 36 scenes; fixed ten-scene comparison |

Counts are train / validation / test where applicable. Phone photos were excluded from head training. The ten Drive scenes were inspected during development and are not unseen final camera tests. See [data protocol](docs/data-protocol.md).

## Install and run

Use Python 3.11 or 3.12 and a CUDA-capable GPU. Install a compatible CUDA build of PyTorch first, then:

```powershell
pip install -r requirements.txt -r requirements-vision.txt
# Trained head; restore results/dinov2_insdet_head_v1/best.pt first:
$env:DINO_MODEL_VARIANT="tuned"
python -m uvicorn scripts.sam_dinov2_service:app --host 127.0.0.1 --port 8099
```

For the yellow baseline, use a separate terminal:

```powershell
$env:DINO_MODEL_VARIANT="base"
python -m uvicorn scripts.sam_dinov2_service:app --host 127.0.0.1 --port 8098
```

The first start downloads SAM and DINOv2 public weights. The trained head is ignored by Git. Reproduce it with the training commands below or obtain the matching checkpoint privately. Its expected SHA-256 is `2dde4b2060b27450a3ec1786f8127bef76ebc5907b54c4be40b1215b56311e37`. Never rename pretrained weights as trained weights.

## Model A preparation and training

Extract the authorized InsDet Objects, Scenes, and Background folders under `data/raw/insdet`.

```powershell
python scripts/prepare_insdet.py
python scripts/cache_insdet_training_images.py
python scripts/augment_insdet_cutpaste.py
python scripts/generate_pairs.py --manifest data/processed/insdet_splits_cutpaste.csv --split train --pairs-per-class 6000 --output data/processed/pairs_insdet_cutpaste_train.csv
python scripts/generate_pairs.py --manifest data/processed/insdet_splits_cutpaste.csv --split validation --pairs-per-class 500 --output data/processed/pairs_insdet_cutpaste_validation.csv
python scripts/generate_pairs.py --manifest data/processed/insdet_splits_cutpaste.csv --split test --pairs-per-class 2000 --output data/processed/pairs_insdet_cutpaste_test.csv
python scripts/train_dinov2_matcher.py
python scripts/export_dinov2_training_evidence.py
python scripts/check_trained_head.py
```

Training uses 15 epochs, AdamW, learning rate 0.0003, batch 256, and seed 663. Augmentation is training-only. Validation chooses the checkpoint and threshold; test does not. See [training evidence](results/dinov2_insdet_head_v1/README.md).

## Gemini preparation and tuning

The Visual Genome preparation, review, filtering, and v2 label scripts are in `scripts/`. Start with `prepare_visual_genome_gemini.py --help`, review the manifest, filter approved rows, and run `prepare_gemini_guidance_v2.py`. Validate JSONL before upload. [Tuning configuration](configs/gemini_guidance_v2_tuning_request.json) and [completed job metadata](results/gemini_guidance_v2_job_metadata.json) record the current run.

Gemini v2 completed 40 epochs with adapter size 2. Its 31-image base/tuned comparison uses the same marked images and scoring rules. See [Gemini experiment](docs/gemini-finetuning-report.md).

## Evaluation

| Task | Baseline | Trained/tuned | Limit |
| --- | --- | --- | --- |
| DINOv2 pair F1 | 0.3343 | 0.6096 | 4,000 image pairs, not camera task success |
| Gemini detailed guidance | 22.6% | 32.3% | 31 marked images |
| Gemini spatial relation | 41.9% | 38.7% | This metric decreased |
| Ten Drive scenes | Saved outputs | Saved outputs | Manual correctness scoring pending |

[Results index](results/README.md) · [Ten-scene comparison](results/drive-trained-comparison/index.html) · [Evaluation notes](docs/project2-results.md).

```powershell
python -m pytest tests -q
```

## Repository policy

Raw datasets, private reference collections, feature caches, checkpoints, credentials, and device recordings stay outside Git. Only selected project evidence is published. File-path splits are disjoint, but object identities are shared and near-duplicate content has not been fully audited. SAM crop backgrounds differ from the head's training images. Final camera testing must retain failures.

