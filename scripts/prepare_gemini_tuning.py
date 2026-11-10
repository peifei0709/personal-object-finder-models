"""Build a reproducible multimodal Gemini SFT dataset from Washington RGB-D masks.

The script creates synthetic search scenes with a named target and one distractor.
Because placement is controlled, every spatial-guidance label is exact. Source
capture sessions remain split: session 1 is training and session 2 is validation.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path

from PIL import Image, ImageDraw, ImageEnhance, ImageFilter


POSITIONS = {
    "left": (0.18, 0.50),
    "right": (0.82, 0.50),
    "above": (0.50, 0.18),
    "below": (0.50, 0.82),
    "center": (0.50, 0.50),
}

RESPONSES = {
    "left": "Target is left. Move left.",
    "right": "Target is right. Move right.",
    "above": "Target is above. Move up.",
    "below": "Target is below. Move down.",
    "center": "Target is centered. Move forward.",
}

SYSTEM = (
    "You guide a blind or low-vision user toward a named personal object. "
    "Use only the visible target location. Reply with exactly two short sentences: "
    "'Target is POSITION. Move DIRECTION.'"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=Path("data/processed/splits.csv"))
    parser.add_argument("--output", type=Path, default=Path("data/gemini"))
    parser.add_argument("--gcs-prefix", required=True, help="For example gs://bucket/gemini-sft")
    parser.add_argument("--train-count", type=int, default=150)
    parser.add_argument("--validation-count", type=int, default=30)
    parser.add_argument("--seed", type=int, default=663)
    return parser.parse_args()


def load_rows(manifest: Path, split: str) -> list[dict[str, str]]:
    with manifest.open(newline="", encoding="utf-8") as handle:
        rows = [row for row in csv.DictReader(handle) if row["split"] == split]
    rows = [row for row in rows if Path(row["path"]).with_name(Path(row["path"]).stem + "_mask.png").exists()]
    if len(rows) < 2:
        raise RuntimeError(f"Not enough masked images for split {split!r}")
    return rows


def cutout(row: dict[str, str], rng: random.Random) -> Image.Image:
    source = Path(row["path"])
    mask_path = source.with_name(source.stem + "_mask.png")
    image = Image.open(source).convert("RGB")
    mask = Image.open(mask_path).convert("L").point(lambda value: 255 if value > 20 else 0)
    bbox = mask.getbbox()
    if not bbox:
        raise RuntimeError(f"Empty mask: {mask_path}")
    image = image.crop(bbox)
    mask = mask.crop(bbox)
    scale = rng.uniform(0.75, 1.05) * 170 / max(image.size)
    size = tuple(max(1, round(dimension * scale)) for dimension in image.size)
    image = ImageEnhance.Brightness(image.resize(size, Image.Resampling.LANCZOS)).enhance(rng.uniform(0.85, 1.15))
    mask = mask.resize(size, Image.Resampling.LANCZOS)
    image.putalpha(mask)
    return image


def paste_center(canvas: Image.Image, item: Image.Image, center: tuple[float, float]) -> None:
    x = round(center[0] * canvas.width - item.width / 2)
    y = round(center[1] * canvas.height - item.height / 2)
    canvas.alpha_composite(item, (x, y))


def create_scene(target: dict[str, str], distractor: dict[str, str], position: str, rng: random.Random) -> Image.Image:
    base_color = tuple(rng.randint(175, 235) for _ in range(3))
    canvas = Image.new("RGBA", (512, 512), base_color + (255,))
    draw = ImageDraw.Draw(canvas)
    for _ in range(20):
        color = tuple(max(0, channel + rng.randint(-20, 20)) for channel in base_color) + (80,)
        x0, y0 = rng.randint(0, 480), rng.randint(0, 480)
        draw.rectangle((x0, y0, x0 + rng.randint(20, 90), y0 + rng.randint(20, 90)), fill=color)
    canvas = canvas.filter(ImageFilter.GaussianBlur(radius=4))
    target_center = POSITIONS[position]
    opposite = (1.0 - target_center[0], 1.0 - target_center[1])
    if position == "center":
        opposite = rng.choice([(0.18, 0.18), (0.82, 0.18), (0.18, 0.82), (0.82, 0.82)])
    paste_center(canvas, cutout(distractor, rng), opposite)
    paste_center(canvas, cutout(target, rng), target_center)
    return canvas.convert("RGB")


def example(uri: str, category: str, position: str) -> dict:
    target_name = category.replace("_", " ")
    return {
        "systemInstruction": {"role": "system", "parts": [{"text": SYSTEM}]},
        "contents": [
            {
                "role": "user",
                "parts": [
                    {"fileData": {"mimeType": "image/jpeg", "fileUri": uri}},
                    {"text": f"Find my {target_name} and guide me toward it."},
                ],
            },
            {"role": "model", "parts": [{"text": RESPONSES[position]}]},
        ],
    }


def build_split(name: str, source_split: str, count: int, args: argparse.Namespace, rng: random.Random) -> None:
    rows = load_rows(args.manifest, source_split)
    image_dir = args.output / "images" / name
    image_dir.mkdir(parents=True, exist_ok=True)
    records = []
    for index in range(count):
        target = rng.choice(rows)
        candidates = [row for row in rows if row["object_id"] != target["object_id"]]
        distractor = rng.choice(candidates)
        position = list(POSITIONS)[index % len(POSITIONS)]
        filename = f"{name}_{index:04d}.jpg"
        create_scene(target, distractor, position, rng).save(image_dir / filename, quality=90)
        uri = f"{args.gcs_prefix.rstrip('/')}/images/{name}/{filename}"
        records.append(example(uri, target["category"], position))
    with (args.output / f"{name}.jsonl").open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def main() -> None:
    args = parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)
    build_split("train", "train", args.train_count, args, rng)
    build_split("validation", "validation", args.validation_count, args, rng)
    print(f"Created {args.train_count} training and {args.validation_count} validation examples in {args.output}")


if __name__ == "__main__":
    main()
