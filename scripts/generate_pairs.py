from __future__ import annotations

import argparse
import csv
import random
from collections import defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def load_rows(manifest: Path, split: str):
    with manifest.open(encoding="utf-8") as stream:
        return [row for row in csv.DictReader(stream) if row["split"] == split]


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate balanced same-instance and hard-negative pairs.")
    parser.add_argument("--manifest", type=Path, default=REPO_ROOT / "data/processed/splits.csv")
    parser.add_argument("--split", choices=["train", "validation", "test"], required=True)
    parser.add_argument("--pairs-per-class", type=int, default=1500, help="Positive count and negative count.")
    parser.add_argument("--seed", type=int, default=663)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    rows = load_rows(args.manifest, args.split)
    by_object = defaultdict(list)
    by_category = defaultdict(list)
    for row in rows:
        by_object[row["object_id"]].append(row)
        by_category[row["category"]].append(row)

    valid_objects = [key for key, values in by_object.items() if len(values) >= 2]
    hard_categories = [
        category for category, values in by_category.items()
        if len({value["object_id"] for value in values}) >= 2
    ]
    if not valid_objects or not hard_categories:
        raise RuntimeError("The manifest needs multiple images per object and multiple instances per category.")

    pairs = []
    seen = set()
    while len(pairs) < args.pairs_per_class:
        object_id = rng.choice(valid_objects)
        left, right = rng.sample(by_object[object_id], 2)
        key = tuple(sorted((left["path"], right["path"])))
        if key in seen:
            continue
        seen.add(key)
        pairs.append({"left": left["path"], "right": right["path"], "label": 1, "pair_type": "positive"})

    negatives = 0
    while negatives < args.pairs_per_class:
        category = rng.choice(hard_categories)
        left, right = rng.sample(by_category[category], 2)
        if left["object_id"] == right["object_id"]:
            continue
        key = tuple(sorted((left["path"], right["path"])))
        if key in seen:
            continue
        seen.add(key)
        pairs.append({"left": left["path"], "right": right["path"], "label": 0, "pair_type": "hard_negative"})
        negatives += 1

    rng.shuffle(pairs)
    output = args.output or REPO_ROOT / f"data/processed/pairs_{args.split}.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["left", "right", "label", "pair_type"])
        writer.writeheader()
        writer.writerows(pairs)
    print(f"wrote {len(pairs)} balanced pairs to {output}")


if __name__ == "__main__":
    main()

