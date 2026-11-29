"""Prepare InsDet manifests for Model A and Gemini spatial guidance."""

from __future__ import annotations

import argparse
import csv
import json
import random
import xml.etree.ElementTree as ET
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


REPO_ROOT = Path(__file__).resolve().parents[1]
TRAIN_ROOMS = {"leisure_zone_001", "meeting_room_001", "office_002"}
VALIDATION_ROOMS = {"pantry_room_002", "sink"}
SYSTEM = (
    "You help a blind or low-vision user locate a marked personal object. "
    "Reply with exactly one short sentence naming the target and its broad area in the image. "
    "Do not output JSON, coordinates, or bounding-box values."
)


def clean_name(value: str) -> str:
    parts = value.split("_", 1)
    return (parts[1] if len(parts) == 2 else value).replace("_", " ")


def parse_annotation(path: Path) -> tuple[str, list[tuple[str, tuple[int, int, int, int]]]]:
    root = ET.parse(path).getroot()
    filename = root.findtext("filename")
    if not filename:
        raise ValueError(f"Missing filename in {path}")
    objects = []
    for node in root.findall("object"):
        name = node.findtext("name")
        box = node.find("bndbox")
        if not name or box is None:
            continue
        coordinates = tuple(int(box.findtext(key, "0")) for key in ("xmin", "ymin", "xmax", "ymax"))
        if coordinates[2] > coordinates[0] and coordinates[3] > coordinates[1]:
            objects.append((name, coordinates))
    return filename, objects


def area(box: tuple[int, int, int, int], size: tuple[int, int]) -> str:
    x = ((box[0] + box[2]) / 2) / size[0]
    y = ((box[1] + box[3]) / 2) / size[1]
    horizontal = "left" if x < 1 / 3 else "right" if x > 2 / 3 else "center"
    vertical = "upper" if y < 1 / 3 else "lower" if y > 2 / 3 else "middle"
    if horizontal == "center" and vertical == "middle":
        return "center"
    if vertical == "middle":
        return horizontal
    if horizontal == "center":
        return f"{vertical} center"
    return f"{vertical} {horizontal}"


def mark_and_resize(
    source: Path,
    destination: Path,
    box: tuple[int, int, int, int],
    max_size: int,
) -> tuple[int, int]:
    with Image.open(source) as opened:
        image = opened.convert("RGB")
    original = image.size
    scale = min(1.0, max_size / max(original))
    if scale < 1:
        image = image.resize((round(original[0] * scale), round(original[1] * scale)))
    scaled = tuple(round(value * scale) for value in box)
    draw = ImageDraw.Draw(image)
    width = max(4, round(min(image.size) / 150))
    draw.rectangle(scaled, outline=(255, 0, 0), width=width)
    label_height = max(22, width * 4)
    label_right = min(image.width, scaled[0] + max(76, width * 12))
    label_top = max(0, scaled[1] - label_height)
    draw.rectangle((scaled[0], label_top, label_right, scaled[1]), fill=(255, 0, 0))
    draw.text((scaled[0] + 5, label_top + 4), "TARGET", fill="white", font=ImageFont.load_default())
    destination.parent.mkdir(parents=True, exist_ok=True)
    image.save(destination, quality=88, optimize=True)
    return original


def gemini_record(uri: str, target: str, region: str) -> dict:
    return {
        "systemInstruction": {"role": "system", "parts": [{"text": SYSTEM}]},
        "contents": [
            {
                "role": "user",
                "parts": [
                    {"fileData": {"mimeType": "image/jpeg", "fileUri": uri}},
                    {"text": f"Where is the marked {target}?"},
                ],
            },
            {"role": "model", "parts": [{"text": f"The {target} is in the {region} area of the image."}]},
        ],
    }


def build_model_manifest(root: Path, output: Path, crop_dir: Path) -> None:
    rows: list[dict[str, str | int]] = []
    for object_dir in sorted((root / "Objects").iterdir()):
        if not object_dir.is_dir():
            continue
        images = sorted((object_dir / "images").glob("*.jpg"))
        if len(images) != 24:
            raise RuntimeError(f"Expected 24 views for {object_dir.name}, found {len(images)}")
        for index, image in enumerate(images, start=1):
            split = "train" if index <= 16 else "validation" if index <= 20 else "test"
            rows.append({
                "path": image.resolve().as_posix(),
                "object_id": f"insdet_{object_dir.name}",
                "category": "household_object",
                "session": f"profile_{index:02d}",
                "split": split,
                "source": "insdet_profile",
            })

    for xml_path in sorted((root / "Scenes").rglob("*.xml")):
        filename, objects = parse_annotation(xml_path)
        source = xml_path.with_name(filename)
        with Image.open(source) as opened:
            image = opened.convert("RGB")
            for number, (name, box) in enumerate(objects):
                padding = round(max(box[2] - box[0], box[3] - box[1]) * 0.12)
                padded = (
                    max(0, box[0] - padding), max(0, box[1] - padding),
                    min(image.width, box[2] + padding), min(image.height, box[3] + padding),
                )
                destination = crop_dir / xml_path.parent.name / f"{xml_path.stem}_{number:02d}_{name}.jpg"
                destination.parent.mkdir(parents=True, exist_ok=True)
                image.crop(padded).save(destination, quality=92)
                rows.append({
                    "path": destination.resolve().as_posix(),
                    "object_id": f"insdet_{name}",
                    "category": "household_object",
                    "session": f"scene_{xml_path.parent.name}_{xml_path.stem}",
                    "split": "test",
                    "source": "insdet_scene_crop",
                })

    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {len(rows)} Model A images to {output}")


def build_gemini(root: Path, output: Path, gcs_prefix: str, seed: int, targets_per_scene: int) -> None:
    rng = random.Random(seed)
    records: dict[str, list[dict]] = {"train": [], "validation": [], "test": []}
    manifest = []
    for xml_path in sorted((root / "Scenes").rglob("*.xml")):
        room = xml_path.parent.name
        split = "train" if room in TRAIN_ROOMS else "validation" if room in VALIDATION_ROOMS else "test"
        filename, objects = parse_annotation(xml_path)
        source = xml_path.with_name(filename)
        selected = rng.sample(objects, min(targets_per_scene, len(objects)))
        for index, (raw_name, box) in enumerate(selected):
            target = clean_name(raw_name)
            marked_name = f"{room}_{xml_path.stem}_{index:02d}_{raw_name}.jpg"
            destination = output / "images" / split / marked_name
            original_size = mark_and_resize(source, destination, box, max_size=1280)
            region = area(box, original_size)
            uri = f"{gcs_prefix.rstrip('/')}/images/{split}/{marked_name}"
            records[split].append(gemini_record(uri, target, region))
            manifest.append({
                "split": split, "room": room, "source_image": source.resolve().as_posix(),
                "marked_path": destination.resolve().as_posix(), "target": target,
                "target_box": str(box), "expected_region": region, "gcs_uri": uri,
            })

    output.mkdir(parents=True, exist_ok=True)
    for split, values in records.items():
        with (output / f"{split}.jsonl").open("w", encoding="utf-8") as handle:
            for record in values:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    with (output / "manifest.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(manifest[0]))
        writer.writeheader()
        writer.writerows(manifest)
    print("Gemini records: " + ", ".join(f"{key}={len(value)}" for key, value in records.items()))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=REPO_ROOT / "data/raw/insdet")
    parser.add_argument("--model-manifest", type=Path, default=REPO_ROOT / "data/processed/insdet_splits.csv")
    parser.add_argument("--crop-dir", type=Path, default=REPO_ROOT / "data/processed/insdet_scene_crops")
    parser.add_argument("--gemini-output", type=Path, default=REPO_ROOT / "data/gemini_insdet")
    parser.add_argument("--gcs-prefix", default="gs://nimble-alpha-511121-q9-gemini-sft/gemini-insdet")
    parser.add_argument("--targets-per-scene", type=int, default=3)
    parser.add_argument("--seed", type=int, default=663)
    args = parser.parse_args()
    build_model_manifest(args.root, args.model_manifest, args.crop_dir)
    build_gemini(args.root, args.gemini_output, args.gcs_prefix, args.seed, args.targets_per_scene)


if __name__ == "__main__":
    main()
