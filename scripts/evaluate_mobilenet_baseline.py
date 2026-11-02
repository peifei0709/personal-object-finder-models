from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from torch.nn.functional import normalize
from torchvision.models import MobileNet_V3_Large_Weights, mobilenet_v3_large
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[1]


def load_pairs(path: Path):
    with path.open(encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def build_encoder(device: torch.device):
    weights = MobileNet_V3_Large_Weights.DEFAULT
    model = mobilenet_v3_large(weights=weights)
    encoder = torch.nn.Sequential(model.features, model.avgpool, torch.nn.Flatten()).to(device).eval()
    return encoder, weights.transforms()


@torch.inference_mode()
def embeddings(paths: list[str], encoder, transform, device: torch.device):
    cache = {}
    for path in tqdm(paths, desc="MobileNetV3 embeddings"):
        with Image.open(path) as image:
            tensor = transform(image.convert("RGB")).unsqueeze(0).to(device)
        cache[path] = normalize(encoder(tensor), dim=1).cpu().numpy()[0]
    return cache


def scores_for(pairs, cache):
    labels = np.asarray([int(pair["label"]) for pair in pairs])
    scores = np.asarray([float(np.dot(cache[pair["left"]], cache[pair["right"]])) for pair in pairs])
    return labels, scores


def metrics(labels, scores, threshold):
    predictions = (scores >= threshold).astype(int)
    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(labels, predictions)),
        "precision": float(precision_score(labels, predictions, zero_division=0)),
        "recall": float(recall_score(labels, predictions, zero_division=0)),
        "f1": float(f1_score(labels, predictions, zero_division=0)),
        "examples": int(len(labels)),
    }


def choose_threshold(labels, scores):
    candidates = np.linspace(float(scores.min()), float(scores.max()), 401)
    return max(candidates, key=lambda threshold: f1_score(labels, scores >= threshold, zero_division=0))


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate pretrained MobileNetV3 cosine-similarity baseline.")
    parser.add_argument("--validation", type=Path, default=REPO_ROOT / "data/processed/pairs_validation.csv")
    parser.add_argument("--test", type=Path, default=REPO_ROOT / "data/processed/pairs_test.csv")
    parser.add_argument("--output", type=Path, default=REPO_ROOT / "artifacts/mobilenetv3_baseline.json")
    args = parser.parse_args()

    validation = load_pairs(args.validation)
    test = load_pairs(args.test)
    all_paths = sorted({pair[key] for pair in validation + test for key in ("left", "right")})
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    encoder, transform = build_encoder(device)
    cache = embeddings(all_paths, encoder, transform, device)

    validation_labels, validation_scores = scores_for(validation, cache)
    threshold = choose_threshold(validation_labels, validation_scores)
    test_labels, test_scores = scores_for(test, cache)
    result = {
        "model": "torchvision_mobilenet_v3_large_imagenet_default",
        "similarity": "cosine",
        "device": str(device),
        "threshold_selected_on": "validation",
        "validation": metrics(validation_labels, validation_scores, threshold),
        "test": metrics(test_labels, test_scores, threshold),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

