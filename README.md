# Personalized Object Finder - Model Development

This is CS 663 Repository 2. It contains reproducible data preparation, baseline evaluation, Model A fine-tuning, Gemini tuning, and model evaluation code. The Android application and integrated backend live in [`personal-object-finder`](https://github.com/peifei0709/personal-object-finder).

## Repository 2 contents for the final submission

- **Model A training/fine-tuning:** `scripts/train_siamese.py`, `src/object_finder_models/`, and the Washington/CORe50 preparation scripts.
- **Gemini fine-tuning:** `scripts/prepare_*gemini*.py`, tuning request files in `configs/`, and the Gemini tuning notes in `docs/`.
- **Model evaluation:** `scripts/evaluate_*.py`, comparison scripts, tests, and the saved results and curves in `results/`.
- **Data preparation:** dataset downloaders, split and pair generation scripts, annotation templates, validation tools, and dataset documentation.

The repository is intended to be submitted as **GitHub repository 2**. Dataset archives, credentials, and trained model weights are not committed; the scripts and configuration files document how to reproduce the preparation and experiments.

## Current milestone

- Download a small, instance-labelled subset of the Washington RGB-D Object Dataset.
- Prepare a sampled CORe50 subset with 25 everyday object instances.
- Split by capture session rather than randomly splitting adjacent frames.
- Generate difficult positive pairs and same-category hard-negative pairs.
- Evaluate pretrained MobileNetV3 embeddings with cosine similarity as the required baseline.

No dataset files or trained weights are committed to Git.

## Dataset strategy

Public data is used to establish the training pipeline and pretrained baseline. It does not replace application-specific data. Final Model A tuning and system evaluation will include group-collected phone images, one imperfect registration image per test object, held-out capture sessions, and previously unseen object identities.

Default Washington RGB-D instances:

- `shampoo_1` through `shampoo_6`
- `water_bottle_1` through `water_bottle_5`
- `toothpaste_1` through `toothpaste_3`
- `soda_can_1` through `soda_can_3`

The complete Washington dataset is about 84 GB. This project downloads only explicitly configured object archives from the [official individual-object download page](https://rgbd-dataset.cs.washington.edu/dataset/rgbd-dataset_full/).

CORe50 adds more views and backgrounds for Model A. The configured subset uses
25 physical objects from five everyday categories: phones, cans, glasses, cups,
and remote controls. It samples 30 frames from each object in each of 11 capture
sessions, producing 8,250 images. The official 128x128 archive is about 5.9 GB,
so downloading it is an explicit step:

```powershell
python scripts/prepare_core50_subset.py --download
```

The script keeps sessions separate: sessions 3, 7, and 10 are test data;
sessions 8 and 11 are validation data; the remaining sessions are training data.

## Local setup

Python 3.11 or 3.12 is recommended.

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Reproducible pipeline

```powershell
python scripts/download_washington_subset.py
python scripts/build_split_manifest.py
python scripts/generate_pairs.py --split validation --pairs-per-class 1500
python scripts/generate_pairs.py --split test --pairs-per-class 1500
python scripts/evaluate_mobilenet_baseline.py
python scripts/generate_pairs.py --split train --pairs-per-class 3000
python scripts/train_siamese.py --epochs 8 --batch-size 32
```

To train with both Washington RGB-D and CORe50, prepare CORe50 and merge the
compatible manifests before generating pairs:

```powershell
python scripts/prepare_core50_subset.py --download
python scripts/merge_manifests.py data/processed/splits.csv data/processed/core50_splits.csv
python scripts/generate_pairs.py --manifest data/processed/combined_splits.csv --split train --pairs-per-class 6000 --output data/processed/pairs_combined_train.csv
python scripts/generate_pairs.py --manifest data/processed/combined_splits.csv --split validation --pairs-per-class 2000 --output data/processed/pairs_combined_validation.csv
python scripts/generate_pairs.py --manifest data/processed/combined_splits.csv --split test --pairs-per-class 2000 --output data/processed/pairs_combined_test.csv
```

For the first pilot experiment, use the six-instance configuration:

```powershell
python scripts/download_washington_subset.py --config configs/washington_pilot.json
python scripts/build_split_manifest.py --config configs/washington_pilot.json
```

Generated files:

```text
data/raw/washington/              downloaded and extracted objects
data/processed/splits.csv         image-level manifest with session split
data/processed/pairs_validation.csv
data/processed/pairs_test.csv
artifacts/mobilenetv3_baseline.json
```

## Split rule

Washington RGB-D provides three turntable video sequences for each physical object. This repository maps them as follows:

| Capture sequence | Split |
| --- | --- |
| 1 | train |
| 2 | validation |
| 4 | test |

The selected object archives label their three camera-height rotations as sequences 1, 2, and 4. This prevents adjacent frames from the same recording sequence from appearing in multiple splits. Group-collected phone data must use separate recording sessions and environments in the same way.

## Baseline and fine-tuned comparison

The pretrained baseline uses ImageNet-pretrained MobileNetV3-Large features and cosine similarity. The validation pairs select a decision threshold; the unchanged threshold is then evaluated on test pairs. The future Siamese model must use the same held-out test manifest so the comparison is fair.

The first completed pilot metrics are documented in [results/README.md](results/README.md).

The final rubric-ready training curve and ten held-out phone-image results are in [docs/project2-results.md](docs/project2-results.md).

For a CPU smoke test, train only the projection head on a smaller balanced subset:

```powershell
python scripts/train_siamese.py --freeze-backbone --epochs 2 --limit-train-pairs 1000 --limit-eval-pairs 1000 --name siamese_cpu_smoke
```

The final report should use a GPU run without `--freeze-backbone` so the MobileNetV3 backbone is genuinely fine-tuned.

## Data documentation

See [docs/data-protocol.md](docs/data-protocol.md) for required collection, annotation, split, bias, and failure-condition documentation.

## Gemini multimodal tuning data

The primary Gemini generator streams the official Visual Genome relationship
annotations, selects real scenes with the supported spatial relations, draws a
red target box, and writes multimodal tuning JSONL. It keeps image IDs unique
across train and validation. Every generated annotation is marked `pending` and
must be manually reviewed before upload because public relationship labels are
noisy.

```powershell
python scripts/prepare_visual_genome_gemini.py `
  --gcs-prefix gs://YOUR_BUCKET/gemini-sft `
  --household-only `
  --download-annotations
python scripts/validate_gemini_jsonl.py `
  data/gemini_visual_genome/train.jsonl `
  data/gemini_visual_genome/validation.jsonl
python scripts/review_gemini_manifest.py
python scripts/filter_gemini_approved.py `
  --dataset data/gemini_visual_genome `
  --output data/gemini_visual_genome_approved `
  --gcs-prefix gs://YOUR_BUCKET/gemini-sft
```

`prepare_gemini_tuning.py` remains available as a controlled synthetic-data
proof of concept based on Washington RGB-D masks. Public and synthetic examples
do not replace the required group-collected phone scenes. See
[docs/gemini-data-protocol.md](docs/gemini-data-protocol.md) for split, review,
and evaluation rules. The review command creates `qc_manifest.csv` and a local
`review.html` gallery. Automatic checks only flag likely problems; they do not
replace human approval.

Create a held-out test split with `--exclude-manifest` for every training or
validation manifest. Evaluate the base and tuned models with the same test
records:

```powershell
python scripts/evaluate_gemini_spatial.py `
  --project YOUR_PROJECT `
  --location us `
  --model gemini-3.5-flash `
  --dataset data/gemini_household_test `
  --output results/gemini_35_flash_base.csv
```

The evaluator reports exact match, spatial-relation accuracy, reference-object
accuracy, and complete-guidance accuracy. See
[docs/gemini-finetuning-report.md](docs/gemini-finetuning-report.md) for the
experiment record and preliminary baseline. Dataset provenance, filtering,
known limitations, and attribution are documented in
[docs/gemini-dataset-card.md](docs/gemini-dataset-card.md).

Group phone photos use the annotation columns in
`configs/gemini_phone_annotations_template.csv`. After entering the target box
in image pixels, convert them with:

```powershell
python scripts/prepare_phone_gemini.py `
  --annotations configs/YOUR_PHONE_ANNOTATIONS.csv `
  --images data/phone_originals `
  --gcs-prefix gs://YOUR_BUCKET/gemini-phone
```

Keep entire capture sessions in only one split. In particular, do not create a
test example by reusing a scene, angle, or image that appears in tuning data.

