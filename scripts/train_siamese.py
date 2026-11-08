from __future__ import annotations

import argparse
import csv
import json
import math
import random
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from torch import nn
from torch.nn.functional import normalize
from torch.utils.data import DataLoader, Dataset
from torchvision.models import MobileNet_V3_Large_Weights, mobilenet_v3_large
from torchvision.transforms import v2
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[1]


class PairDataset(Dataset):
    def __init__(self, csv_path: Path, transform, limit: int | None = None, seed: int = 663):
        with csv_path.open(encoding="utf-8") as stream:
            self.rows = list(csv.DictReader(stream))
        if limit is not None and limit < len(self.rows):
            rng = random.Random(seed)
            positives = [row for row in self.rows if int(row["label"]) == 1]
            negatives = [row for row in self.rows if int(row["label"]) == 0]
            per_class = limit // 2
            self.rows = rng.sample(positives, min(per_class, len(positives))) + rng.sample(
                negatives, min(limit - per_class, len(negatives))
            )
            rng.shuffle(self.rows)
        self.transform = transform

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        with Image.open(row["left"]) as image:
            left = self.transform(image.convert("RGB"))
        with Image.open(row["right"]) as image:
            right = self.transform(image.convert("RGB"))
        return left, right, torch.tensor(float(row["label"]), dtype=torch.float32)


class SiameseMobileNet(nn.Module):
    def __init__(self, freeze_backbone: bool):
        super().__init__()
        base = mobilenet_v3_large(weights=MobileNet_V3_Large_Weights.DEFAULT)
        self.backbone = nn.Sequential(base.features, base.avgpool, nn.Flatten())
        self.projection = nn.Sequential(
            nn.Linear(960, 256),
            nn.ReLU(),
            nn.Dropout(0.15),
            nn.Linear(256, 128),
        )
        self.logit_scale = nn.Parameter(torch.tensor(math.log(10.0)))
        self.logit_bias = nn.Parameter(torch.tensor(-9.5))
        self.freeze_backbone = freeze_backbone
        if freeze_backbone:
            self.backbone.requires_grad_(False)

    def set_trainable_backbone_blocks(self, count: int | None):
        """Train all backbone blocks, or only the final ``count`` feature blocks."""
        feature_blocks = list(self.backbone[0].children())
        if count is not None and (count < 0 or count > len(feature_blocks)):
            raise ValueError(f"unfreeze block count must be between 0 and {len(feature_blocks)}")
        self.backbone.requires_grad_(count is None)
        if count is not None:
            for block in feature_blocks[-count:] if count else []:
                block.requires_grad_(True)
        self.freeze_backbone = count == 0

    def train(self, mode: bool = True):
        super().train(mode)
        if self.freeze_backbone:
            self.backbone.eval()
        elif mode:
            # Frozen BatchNorm layers must not update running statistics.
            for block in self.backbone[0]:
                if not any(parameter.requires_grad for parameter in block.parameters()):
                    block.eval()
        return self

    def encode(self, image):
        if self.freeze_backbone:
            with torch.no_grad():
                features = self.backbone(image)
        else:
            features = self.backbone(image)
        return normalize(self.projection(features), dim=1)

    def forward(self, left, right):
        similarity = (self.encode(left) * self.encode(right)).sum(dim=1)
        scale = self.logit_scale.exp().clamp(max=100)
        return similarity, scale * similarity + self.logit_bias


def train_transform():
    return v2.Compose([
        v2.Resize(256),
        v2.RandomResizedCrop(224, scale=(0.65, 1.0)),
        v2.RandomHorizontalFlip(),
        v2.RandomApply([v2.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.15)], p=0.7),
        v2.ToImage(),
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ])


def evaluation_transform():
    return MobileNet_V3_Large_Weights.DEFAULT.transforms()


def choose_threshold(labels, scores):
    candidates = np.linspace(float(scores.min()), float(scores.max()), 401)
    return float(max(candidates, key=lambda value: f1_score(labels, scores >= value, zero_division=0)))


def metric_values(labels, scores, threshold):
    predictions = scores >= threshold
    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(labels, predictions)),
        "precision": float(precision_score(labels, predictions, zero_division=0)),
        "recall": float(recall_score(labels, predictions, zero_division=0)),
        "f1": float(f1_score(labels, predictions, zero_division=0)),
        "examples": int(len(labels)),
    }


@torch.inference_mode()
def evaluate(model, loader, device):
    model.eval()
    losses, labels, scores = [], [], []
    loss_function = nn.BCEWithLogitsLoss()
    for left, right, label in loader:
        left, right, label = left.to(device), right.to(device), label.to(device)
        similarity, logits = model(left, right)
        losses.append(float(loss_function(logits, label).item()) * len(label))
        labels.extend(label.cpu().numpy())
        scores.extend(similarity.cpu().numpy())
    return sum(losses) / len(loader.dataset), np.asarray(labels), np.asarray(scores)


def plot_history(history, path: Path):
    epochs = [row["epoch"] for row in history]
    figure, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(epochs, [row["train_loss"] for row in history], label="train")
    axes[0].plot(epochs, [row["validation_loss"] for row in history], label="validation")
    axes[0].set_title("Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()
    axes[1].plot(epochs, [row["validation_f1"] for row in history], label="validation F1")
    axes[1].plot(epochs, [row["validation_recall"] for row in history], label="validation recall")
    axes[1].set_title("Validation metrics")
    axes[1].set_xlabel("Epoch")
    axes[1].legend()
    figure.tight_layout()
    figure.savefig(path, dpi=160)
    plt.close(figure)


def build_optimizer(model, learning_rate):
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    return torch.optim.AdamW(parameters, lr=learning_rate, weight_decay=1e-4)


def main():
    parser = argparse.ArgumentParser(description="Fine-tune a Siamese MobileNetV3 object matcher.")
    parser.add_argument("--train", type=Path, default=REPO_ROOT / "data/processed/pairs_train.csv")
    parser.add_argument("--validation", type=Path, default=REPO_ROOT / "data/processed/pairs_validation.csv")
    parser.add_argument("--test", type=Path, default=REPO_ROOT / "data/processed/pairs_test.csv")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--freeze-backbone", action="store_true")
    parser.add_argument(
        "--head-epochs",
        type=int,
        default=0,
        help="Train only the projection head for this many initial epochs.",
    )
    parser.add_argument(
        "--unfreeze-last-blocks",
        type=int,
        help="After head training, update only the final N MobileNet feature blocks.",
    )
    parser.add_argument("--limit-train-pairs", type=int)
    parser.add_argument("--limit-eval-pairs", type=int)
    parser.add_argument("--seed", type=int, default=663)
    parser.add_argument("--name", default="siamese_mobilenetv3")
    args = parser.parse_args()

    if args.head_epochs < 0 or args.head_epochs >= args.epochs:
        parser.error("--head-epochs must be non-negative and smaller than --epochs")
    if args.freeze_backbone and (args.head_epochs or args.unfreeze_last_blocks is not None):
        parser.error("--freeze-backbone cannot be combined with staged fine-tuning options")
    if args.unfreeze_last_blocks is not None and args.unfreeze_last_blocks <= 0:
        parser.error("--unfreeze-last-blocks must be positive")
    if args.unfreeze_last_blocks is not None and args.head_epochs == 0:
        parser.error("--unfreeze-last-blocks requires at least one --head-epochs epoch")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_data = PairDataset(args.train, train_transform(), args.limit_train_pairs, args.seed)
    validation_data = PairDataset(args.validation, evaluation_transform(), args.limit_eval_pairs, args.seed)
    test_data = PairDataset(args.test, evaluation_transform(), args.limit_eval_pairs, args.seed)
    train_loader = DataLoader(train_data, batch_size=args.batch_size, shuffle=True, num_workers=0)
    validation_loader = DataLoader(validation_data, batch_size=args.batch_size, num_workers=0)
    test_loader = DataLoader(test_data, batch_size=args.batch_size, num_workers=0)

    staged_training = args.head_epochs > 0
    model = SiameseMobileNet(args.freeze_backbone or staged_training).to(device)
    optimizer = build_optimizer(model, args.learning_rate)
    loss_function = nn.BCEWithLogitsLoss()
    checkpoint_dir = REPO_ROOT / "checkpoints"
    checkpoint_dir.mkdir(exist_ok=True)
    checkpoint_path = checkpoint_dir / f"{args.name}.pt"
    history, best_f1, best_threshold = [], -1.0, 0.5

    for epoch in range(1, args.epochs + 1):
        if staged_training and epoch == args.head_epochs + 1:
            model.set_trainable_backbone_blocks(args.unfreeze_last_blocks)
            optimizer = build_optimizer(model, args.learning_rate)
            print(json.dumps({
                "event": "backbone_unfrozen",
                "epoch": epoch,
                "last_blocks": args.unfreeze_last_blocks,
            }))
        model.train()
        total_loss = 0.0
        progress = tqdm(train_loader, desc=f"epoch {epoch}/{args.epochs}")
        for left, right, label in progress:
            left, right, label = left.to(device), right.to(device), label.to(device)
            optimizer.zero_grad(set_to_none=True)
            _, logits = model(left, right)
            loss = loss_function(logits, label)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item()) * len(label)
            progress.set_postfix(loss=f"{loss.item():.4f}")

        train_loss = total_loss / len(train_data)
        validation_loss, validation_labels, validation_scores = evaluate(model, validation_loader, device)
        threshold = choose_threshold(validation_labels, validation_scores)
        validation_metrics = metric_values(validation_labels, validation_scores, threshold)
        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "validation_loss": validation_loss,
            "validation_f1": validation_metrics["f1"],
            "validation_recall": validation_metrics["recall"],
            "threshold": threshold,
        }
        history.append(row)
        print(json.dumps(row))
        if validation_metrics["f1"] > best_f1:
            best_f1, best_threshold = validation_metrics["f1"], threshold
            torch.save({"model": model.state_dict(), "args": vars(args), "epoch": epoch}, checkpoint_path)

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model"])
    validation_loss, validation_labels, validation_scores = evaluate(model, validation_loader, device)
    test_loss, test_labels, test_scores = evaluate(model, test_loader, device)
    result = {
        "model": "siamese_mobilenet_v3_large",
        "device": str(device),
        "freeze_backbone": args.freeze_backbone,
        "training_schedule": {
            "head_epochs": args.head_epochs,
            "unfreeze_last_blocks": args.unfreeze_last_blocks,
        },
        "best_epoch": checkpoint["epoch"],
        "training_pairs": len(train_data),
        "history": history,
        "validation": {"loss": validation_loss, **metric_values(validation_labels, validation_scores, best_threshold)},
        "test": {"loss": test_loss, **metric_values(test_labels, test_scores, best_threshold)},
    }
    result_dir = REPO_ROOT / "artifacts"
    result_dir.mkdir(exist_ok=True)
    result_path = result_dir / f"{args.name}.json"
    result_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    plot_history(history, result_dir / f"{args.name}_curves.png")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

