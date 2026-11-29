"""Convert group-collected phone images and annotations to Gemini JSONL."""

from __future__ import annotations

import argparse
import csv
import json
import shutil
from pathlib import Path

from PIL import Image, ImageOps

from prepare_visual_genome_gemini import mark_target, tuning_record


ALLOWED_SPLITS = {"train", "validation", "test"}
ALLOWED_RELATIONS = {
    "above",
    "below",
    "inside",
    "in front of",
    "left of",
    "near",
    "next to",
    "on",
    "right of",
}


def integer(row: dict[str, str], field: str) -> int:
    try:
        return int(row[field])
    except (KeyError, ValueError) as error:
        raise ValueError(f"Invalid {field} for {row.get('filename', 'unknown')}") from error


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("data/gemini_phone"))
    parser.add_argument("--gcs-prefix", required=True)
    args = parser.parse_args()

    with args.annotations.open(newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise SystemExit("Annotation CSV is empty")

    seen_files: set[str] = set()
    records: dict[str, list[dict]] = {split: [] for split in ALLOWED_SPLITS}
    output_rows = []
    for row in rows:
        filename = row["filename"].strip()
        split = row["split"].strip().lower()
        relation = row["relation"].strip().lower()
        if filename in seen_files:
            raise ValueError(f"Duplicate source image across splits: {filename}")
        seen_files.add(filename)
        if split not in ALLOWED_SPLITS:
            raise ValueError(f"Unsupported split for {filename}: {split}")
        if relation not in ALLOWED_RELATIONS:
            raise ValueError(f"Unsupported relation for {filename}: {relation}")

        source = args.images / filename
        if not source.exists():
            raise FileNotFoundError(source)
        x = integer(row, "target_x")
        y = integer(row, "target_y")
        width = integer(row, "target_width")
        height = integer(row, "target_height")
        if min(x, y) < 0 or width <= 0 or height <= 0:
            raise ValueError(f"Invalid target box for {filename}")
        with Image.open(source) as opened:
            image_width, image_height = ImageOps.exif_transpose(opened).size
        if x + width > image_width or y + height > image_height:
            raise ValueError(f"Target box exceeds image bounds for {filename}")

        marked_name = f"phone_{Path(filename).stem}.jpg"
        destination = args.output / "images" / split / marked_name
        mark_target(source, destination, (x, y, x + width, y + height))
        candidate = {
            "subject": row["target"].strip().lower(),
            "relation": relation,
            "reference": row["reference"].strip().lower(),
        }
        uri = f"{args.gcs_prefix.rstrip('/')}/images/{split}/{marked_name}"
        records[split].append(tuning_record(uri, candidate))
        output_rows.append({**row, "split": split, "marked_path": str(destination), "gcs_uri": uri})

    args.output.mkdir(parents=True, exist_ok=True)
    for split, split_records in records.items():
        with (args.output / f"{split}.jsonl").open("w", encoding="utf-8") as handle:
            for record in split_records:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    with (args.output / "manifest.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(output_rows[0]))
        writer.writeheader()
        writer.writerows(output_rows)
    shutil.copy2(args.annotations, args.output / "source_annotations.csv")
    print(
        "Created phone dataset: "
        + ", ".join(f"{split}={len(records[split])}" for split in sorted(records))
    )


if __name__ == "__main__":
    main()
