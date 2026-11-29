"""Resize InsDet manifest images once so training does not repeatedly decode large files."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

from PIL import Image, ImageOps
from tqdm import tqdm


REPO_ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=REPO_ROOT / "data/processed/insdet_splits.csv")
    parser.add_argument("--output", type=Path, default=REPO_ROOT / "data/processed/insdet_splits_cached.csv")
    parser.add_argument("--cache", type=Path, default=REPO_ROOT / "data/processed/insdet_training_cache")
    parser.add_argument("--size", type=int, default=320)
    args = parser.parse_args()

    with args.manifest.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    for index, row in enumerate(tqdm(rows, desc="InsDet cache")):
        source = Path(row["path"])
        destination = args.cache / row["split"] / row["object_id"] / f"{index:05d}.jpg"
        if not destination.exists():
            with Image.open(source) as opened:
                image = ImageOps.pad(
                    opened.convert("RGB"),
                    (args.size, args.size),
                    method=Image.Resampling.LANCZOS,
                    color=(127, 127, 127),
                )
            destination.parent.mkdir(parents=True, exist_ok=True)
            image.save(destination, quality=90, optimize=True)
        row["path"] = destination.resolve().as_posix()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {len(rows)} cached image rows to {args.output}")


if __name__ == "__main__":
    main()
