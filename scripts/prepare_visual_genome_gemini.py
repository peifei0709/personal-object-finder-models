"""Create marked-target Gemini SFT examples from Visual Genome relationships."""

from __future__ import annotations

import argparse
import csv
import json
import random
import shutil
import ssl
import urllib.request
import zipfile
from collections import defaultdict
from pathlib import Path

import ijson
import certifi
from PIL import Image, ImageDraw, ImageFont, ImageOps


RELATIONSHIPS_URL = (
    "https://homes.cs.washington.edu/~ranjay/visualgenome/data/dataset/relationships.json.zip"
)
IMAGE_DATA_URL = (
    "https://homes.cs.washington.edu/~ranjay/visualgenome/data/dataset/image_data.json.zip"
)
RELATION_ALIASES = {
    "left of": "left of",
    "to the left of": "left of",
    "right of": "right of",
    "to the right of": "right of",
    "above": "above",
    "over": "above",
    "below": "below",
    "under": "below",
    "beneath": "below",
    "next to": "next to",
    "beside": "next to",
    "on": "on",
    "on top of": "on",
    "in front of": "in front of",
}
HOUSEHOLD_TARGET_ALIASES = {
    "backpack": "backpack",
    "bag": "bag",
    "book": "book",
    "bottle": "bottle",
    "cell phone": "phone",
    "cellphone": "phone",
    "charger": "charger",
    "coffee cup": "cup",
    "cup": "cup",
    "eyeglasses": "glasses",
    "fork": "fork",
    "glasses": "glasses",
    "headphone": "headphones",
    "headphones": "headphones",
    "key": "keys",
    "keys": "keys",
    "knife": "knife",
    "laptop": "laptop",
    "mobile phone": "phone",
    "mug": "mug",
    "notebook": "notebook",
    "phone": "phone",
    "plate": "plate",
    "remote": "remote control",
    "remote control": "remote control",
    "shoe": "shoes",
    "shoes": "shoes",
    "soap": "soap",
    "spoon": "spoon",
    "towel": "towel",
    "toothbrush": "toothbrush",
    "wallet": "wallet",
    "water bottle": "bottle",
}
HOUSEHOLD_REFERENCE_ALIASES = {
    "backpack": "backpack",
    "bag": "bag",
    "bed": "bed",
    "book": "book",
    "books": "books",
    "cabinet": "cabinet",
    "chair": "chair",
    "coffee table": "coffee table",
    "computer": "computer",
    "counter": "counter",
    "countertop": "counter",
    "couch": "sofa",
    "desk": "desk",
    "drawer": "drawer",
    "dresser": "dresser",
    "floor": "floor",
    "laptop": "laptop",
    "nightstand": "nightstand",
    "plate": "plate",
    "shelf": "shelf",
    "sink": "sink",
    "sofa": "sofa",
    "table": "table",
}
SYSTEM = (
    "You guide a blind or low-vision user to a marked target object. "
    "Reply with exactly one short sentence describing the target relative to a visible reference object."
)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--relationships", type=Path, default=Path("data/visual_genome/relationships.json.zip"))
    parser.add_argument("--image-data", type=Path, default=Path("data/visual_genome/image_data.json.zip"))
    parser.add_argument("--output", type=Path, default=Path("data/gemini_visual_genome"))
    parser.add_argument("--gcs-prefix", required=True, help="For example gs://bucket/gemini-sft")
    parser.add_argument("--train-count", type=int, default=80)
    parser.add_argument("--validation-count", type=int, default=20)
    parser.add_argument("--seed", type=int, default=663)
    parser.add_argument(
        "--relations",
        help="Optional comma-separated normalized relations to include.",
    )
    parser.add_argument("--download-annotations", action="store_true")
    parser.add_argument(
        "--household-only",
        action="store_true",
        help="Keep only common household targets and indoor reference objects.",
    )
    parser.add_argument(
        "--exclude-manifest",
        type=Path,
        action="append",
        help="Optional manifest whose image IDs must not appear in the new split.",
    )
    return parser.parse_args()


def download(url: str, path: Path):
    if path.exists():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(path.suffix + ".part")
    request = urllib.request.Request(url, headers={"User-Agent": "CS663-object-finder/1.0"})
    context = ssl.create_default_context(cafile=certifi.where())
    with urllib.request.urlopen(request, context=context, timeout=120) as response, partial.open("wb") as stream:
        shutil.copyfileobj(response, stream)
    partial.replace(path)


def zipped_items(path: Path):
    with zipfile.ZipFile(path) as archive:
        json_names = [name for name in archive.namelist() if name.endswith(".json")]
        if len(json_names) != 1:
            raise RuntimeError(f"Expected one JSON file in {path}, found {json_names}")
        with archive.open(json_names[0]) as stream:
            yield from ijson.items(stream, "item")


def object_name(value: dict) -> str:
    names = value.get("names") or [value.get("name", "object")]
    return clean_name(str(names[0]))


def clean_name(value: str) -> str:
    return " ".join(value.lower().replace("_", " ").split())


def normalize_relation(value: str) -> str | None:
    return RELATION_ALIASES.get(clean_name(value))


def box(value: dict) -> tuple[int, int, int, int]:
    x, y = int(value["x"]), int(value["y"])
    return x, y, x + int(value["w"]), y + int(value["h"])


def collect_candidates(path: Path, per_relation: int, seed: int, household_only: bool) -> list[dict]:
    rng = random.Random(seed)
    reservoirs: dict[str, list[dict]] = defaultdict(list)
    seen: dict[str, int] = defaultdict(int)
    for image in zipped_items(path):
        image_id = int(image["image_id"])
        for relationship in image.get("relationships", []):
            relation = normalize_relation(str(relationship.get("predicate", "")))
            if relation is None:
                continue
            subject, reference = relationship["subject"], relationship["object"]
            subject_name = object_name(subject)
            reference_name = object_name(reference)
            if household_only:
                subject_name = HOUSEHOLD_TARGET_ALIASES.get(subject_name, "")
                reference_name = HOUSEHOLD_REFERENCE_ALIASES.get(reference_name, "")
                if not subject_name or not reference_name:
                    continue
            if int(subject.get("w", 0)) * int(subject.get("h", 0)) < 400:
                continue
            candidate = {
                "image_id": image_id,
                "subject": subject_name,
                "reference": reference_name,
                "relation": relation,
                "target_box": box(subject),
                "reference_box": box(reference),
            }
            seen[relation] += 1
            reservoir = reservoirs[relation]
            if len(reservoir) < per_relation:
                reservoir.append(candidate)
            else:
                replacement = rng.randrange(seen[relation])
                if replacement < per_relation:
                    reservoir[replacement] = candidate
    return [candidate for relation in sorted(reservoirs) for candidate in reservoirs[relation]]


def load_image_urls(path: Path, required_ids: set[int]) -> dict[int, str]:
    urls = {}
    for image in zipped_items(path):
        image_id = int(image["image_id"])
        if image_id in required_ids:
            urls[image_id] = str(image["url"]).replace("http://", "https://")
    return urls


def select_unique_images(
    candidates: list[dict], count: int, seed: int, max_per_subject: int | None = None
) -> list[dict]:
    rng = random.Random(seed)
    rng.shuffle(candidates)
    selected, used_images = [], set()
    subject_counts: dict[str, int] = defaultdict(int)
    relations = sorted(set(candidate["relation"] for candidate in candidates))
    by_relation = {relation: [c for c in candidates if c["relation"] == relation] for relation in relations}
    while len(selected) < count:
        progress = False
        for relation in relations:
            while by_relation[relation]:
                candidate = by_relation[relation].pop()
                subject_has_room = (
                    max_per_subject is None
                    or subject_counts[candidate["subject"]] < max_per_subject
                )
                if candidate["image_id"] not in used_images and subject_has_room:
                    selected.append(candidate)
                    used_images.add(candidate["image_id"])
                    subject_counts[candidate["subject"]] += 1
                    progress = True
                    break
            if len(selected) == count:
                break
        if not progress:
            raise RuntimeError(f"Only found {len(selected)} unique usable images; requested {count}")
    return selected


def mark_target(source: Path, destination: Path, target_box: tuple[int, int, int, int]):
    with Image.open(source) as opened:
        # Phone photos commonly store camera orientation in EXIF metadata.
        # Normalize it before drawing so the saved image remains upright.
        image = ImageOps.exif_transpose(opened).convert("RGB")
    draw = ImageDraw.Draw(image)
    width = max(4, round(min(image.size) / 100))
    draw.rectangle(target_box, outline=(255, 0, 0), width=width)
    left, top, _, _ = target_box
    label_top = max(0, top - 24)
    draw.rectangle((left, label_top, left + 72, label_top + 24), fill=(255, 0, 0))
    draw.text((left + 5, label_top + 4), "TARGET", fill="white", font=ImageFont.load_default())
    destination.parent.mkdir(parents=True, exist_ok=True)
    image.save(destination, quality=92)


def tuning_record(uri: str, candidate: dict) -> dict:
    answer = f"The target is {candidate['relation']} the {candidate['reference']}."
    return {
        "systemInstruction": {"role": "system", "parts": [{"text": SYSTEM}]},
        "contents": [
            {
                "role": "user",
                "parts": [
                    {"fileData": {"mimeType": "image/jpeg", "fileUri": uri}},
                    {"text": f"Where is the marked {candidate['subject']}?"},
                ],
            },
            {"role": "model", "parts": [{"text": answer}]},
        ],
    }


def build(args):
    total = args.train_count + args.validation_count
    candidates = collect_candidates(
        args.relationships,
        per_relation=max(50, total),
        seed=args.seed,
        household_only=args.household_only,
    )
    if args.relations:
        requested_relations = {
            clean_name(relation) for relation in args.relations.split(",") if relation.strip()
        }
        unknown = requested_relations.difference(RELATION_ALIASES.values())
        if unknown:
            raise ValueError(f"Unsupported normalized relations: {sorted(unknown)}")
        candidates = [
            candidate for candidate in candidates if candidate["relation"] in requested_relations
        ]
    if args.exclude_manifest:
        excluded_ids = set()
        for manifest_path in args.exclude_manifest:
            with manifest_path.open(newline="", encoding="utf-8") as handle:
                excluded_ids.update(int(row["image_id"]) for row in csv.DictReader(handle))
        candidates = [candidate for candidate in candidates if candidate["image_id"] not in excluded_ids]
    selected = select_unique_images(
        candidates,
        total,
        args.seed,
        max_per_subject=12 if args.household_only else None,
    )
    urls = load_image_urls(args.image_data, {candidate["image_id"] for candidate in selected})
    raw_dir, marked_dir = args.output / "raw", args.output / "images"
    manifest_rows = []
    split_at = args.train_count
    for index, candidate in enumerate(selected):
        split = "train" if index < split_at else "validation"
        image_id = candidate["image_id"]
        if image_id not in urls:
            raise RuntimeError(f"No image URL for Visual Genome image {image_id}")
        raw_path = raw_dir / f"{image_id}.jpg"
        download(urls[image_id], raw_path)
        filename = f"vg_{image_id}_{candidate['relation'].replace(' ', '_')}.jpg"
        marked_path = marked_dir / split / filename
        mark_target(raw_path, marked_path, candidate["target_box"])
        uri = f"{args.gcs_prefix.rstrip('/')}/images/{split}/{filename}"
        candidate = {
            **candidate,
            "split": split,
            "source_url": urls[image_id],
            "local_path": str(marked_path),
            "review_status": "pending",
        }
        manifest_rows.append(candidate)
        jsonl_path = args.output / f"{split}.jsonl"
        with jsonl_path.open("a" if jsonl_path.exists() else "w", encoding="utf-8") as handle:
            handle.write(json.dumps(tuning_record(uri, candidate), ensure_ascii=False) + "\n")

    with (args.output / "manifest.csv").open("w", newline="", encoding="utf-8") as handle:
        fieldnames = list(manifest_rows[0])
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(manifest_rows)
    print(f"Created {args.train_count} training and {args.validation_count} validation examples in {args.output}")


def main():
    args = parse_args()
    if args.download_annotations:
        download(RELATIONSHIPS_URL, args.relationships)
        download(IMAGE_DATA_URL, args.image_data)
    if not args.relationships.exists() or not args.image_data.exists():
        raise SystemExit("Annotation ZIP files are missing. Re-run with --download-annotations.")
    args.output.mkdir(parents=True, exist_ok=True)
    for jsonl in (args.output / "train.jsonl", args.output / "validation.jsonl"):
        jsonl.unlink(missing_ok=True)
        jsonl.touch()
    build(args)


if __name__ == "__main__":
    main()
