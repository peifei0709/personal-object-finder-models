"""Add mask-based InsDet cut-paste candidates to the cached training manifest."""

from __future__ import annotations

import argparse
import csv
import random
from pathlib import Path

from PIL import Image, ImageEnhance, ImageOps
from tqdm import tqdm


REPO_ROOT = Path(__file__).resolve().parents[1]


def random_square(image: Image.Image, rng: random.Random, size: int) -> Image.Image:
    side = min(image.size)
    left = rng.randint(0, max(0, image.width - side))
    top = rng.randint(0, max(0, image.height - side))
    return image.crop((left, top, left + side, top + side)).resize((size, size), Image.Resampling.LANCZOS)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=REPO_ROOT / "data/raw/insdet")
    parser.add_argument(
        "--manifest", type=Path, default=REPO_ROOT / "data/processed/insdet_splits_cached.csv"
    )
    parser.add_argument(
        "--output-manifest",
        type=Path,
        default=REPO_ROOT / "data/processed/insdet_splits_cutpaste.csv",
    )
    parser.add_argument(
        "--output-images",
        type=Path,
        default=REPO_ROOT / "data/processed/insdet_cutpaste",
    )
    parser.add_argument("--per-object", type=int, default=8)
    parser.add_argument("--size", type=int, default=320)
    parser.add_argument("--seed", type=int, default=663)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    with args.manifest.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    backgrounds = sorted((args.root / "Background").glob("*.jpg"))
    objects = sorted((args.root / "Objects").iterdir())
    if not backgrounds or len(objects) != 100:
        raise RuntimeError("InsDet backgrounds or object folders are incomplete")

    background_canvases = []
    for path in tqdm(backgrounds, desc="Background cache"):
        with Image.open(path) as opened:
            background_canvases.append(random_square(opened.convert("RGB"), rng, args.size))

    added = []
    for object_dir in tqdm(objects, desc="Cut-paste objects"):
        image_paths = sorted((object_dir / "images").glob("*.jpg"))
        mask_dir = object_dir / "masks"
        if not mask_dir.exists():
            mask_dir = object_dir / "mask"
        mask_paths = sorted(mask_dir.glob("*.png"))
        if len(image_paths) != 24 or len(mask_paths) != 24:
            raise RuntimeError(f"Incomplete object views for {object_dir.name}")

        for number in range(args.per_object):
            view = rng.randrange(16)
            with Image.open(image_paths[view]) as opened:
                foreground = opened.convert("RGB")
            with Image.open(mask_paths[view]) as opened:
                mask = opened.convert("L")
            foreground.putalpha(mask)
            bbox = foreground.getbbox()
            if bbox is None:
                raise RuntimeError(f"Empty mask: {mask_paths[view]}")
            foreground = foreground.crop(bbox)

            angle = rng.uniform(-20, 20)
            foreground = foreground.rotate(angle, expand=True, resample=Image.Resampling.BICUBIC)
            target_extent = rng.randint(round(args.size * 0.28), round(args.size * 0.68))
            scale = target_extent / max(foreground.size)
            foreground = foreground.resize(
                (max(1, round(foreground.width * scale)), max(1, round(foreground.height * scale))),
                Image.Resampling.LANCZOS,
            )
            foreground = ImageEnhance.Brightness(foreground).enhance(rng.uniform(0.72, 1.22))
            foreground = ImageEnhance.Contrast(foreground).enhance(rng.uniform(0.82, 1.18))

            canvas = rng.choice(background_canvases).copy()
            x = rng.randint(0, max(0, args.size - foreground.width))
            y = rng.randint(0, max(0, args.size - foreground.height))
            canvas.paste(foreground, (x, y), foreground)
            if rng.random() < 0.35:
                cover_width = rng.randint(max(4, foreground.width // 10), max(5, foreground.width // 3))
                cover_height = rng.randint(max(4, foreground.height // 10), max(5, foreground.height // 3))
                cover = random_square(canvas, rng, max(cover_width, cover_height)).crop(
                    (0, 0, cover_width, cover_height)
                )
                cover_x = min(args.size - cover_width, x + rng.randrange(max(1, foreground.width)))
                cover_y = min(args.size - cover_height, y + rng.randrange(max(1, foreground.height)))
                canvas.paste(cover, (cover_x, cover_y))

            destination = args.output_images / object_dir.name / f"synthetic_{number:02d}.jpg"
            destination.parent.mkdir(parents=True, exist_ok=True)
            ImageOps.autocontrast(canvas).save(destination, quality=90, optimize=True)
            added.append({
                "path": destination.resolve().as_posix(),
                "object_id": f"insdet_{object_dir.name}",
                "category": "household_object",
                "session": f"cutpaste_{number:02d}",
                "split": "train",
                "source": "insdet_cutpaste",
            })

    combined = rows + added
    args.output_manifest.parent.mkdir(parents=True, exist_ok=True)
    with args.output_manifest.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(combined[0]))
        writer.writeheader()
        writer.writerows(combined)
    print(f"added {len(added)} cut-paste images; manifest now has {len(combined)} rows")


if __name__ == "__main__":
    main()
