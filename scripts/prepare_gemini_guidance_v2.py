"""Create richer Gemini guidance labels from the approved v1 tuning split.

The v2 split reuses the exact v1 images and train/validation membership. Only the
instruction and expected answer change, so v1 and v2 can be compared without
introducing image leakage or a different data distribution.
"""

from __future__ import annotations

import argparse
import ast
import csv
import json
from pathlib import Path

from PIL import Image


SYSTEM = (
    "You guide a blind or low-vision user to a marked target object. "
    "Reply with exactly one short plain-language sentence containing the target name, "
    "its broad area in the scene, and its spatial relationship to a visible nearby landmark. "
    "Do not output JSON, coordinates, or bounding-box values."
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source",
        type=Path,
        default=Path("data/gemini_household_tuning"),
        help="Approved v1 directory containing manifest.csv and JSONL files.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/gemini_household_guidance_v2"),
    )
    return parser.parse_args()


def scene_region(target_box: tuple[int, int, int, int], image_size: tuple[int, int]) -> str:
    left, top, right, bottom = target_box
    width, height = image_size
    x = ((left + right) / 2) / width
    y = ((top + bottom) / 2) / height
    horizontal = "left" if x < 1 / 3 else "right" if x > 2 / 3 else "center"
    vertical = "upper" if y < 1 / 3 else "lower" if y > 2 / 3 else "middle"
    if horizontal == "center" and vertical == "middle":
        return "center"
    if vertical == "middle":
        return horizontal
    if horizontal == "center":
        return f"{vertical} center"
    return f"{vertical} {horizontal}"


def expected_answer(row: dict[str, str], region: str) -> str:
    return (
        f"The {row['subject']} is in the {region} area, "
        f"{row['relation']} the {row['reference']}."
    )


def rewrite_record(record: dict, answer: str) -> dict:
    rewritten = json.loads(json.dumps(record))
    rewritten["systemInstruction"] = {
        "role": "system",
        "parts": [{"text": SYSTEM}],
    }
    rewritten["contents"][-1]["parts"] = [{"text": answer}]
    return rewritten


def build(source: Path, output: Path) -> None:
    with (source / "manifest.csv").open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    by_split: dict[str, list[dict[str, str]]] = {"train": [], "validation": []}
    for row in rows:
        if row["split"] in by_split:
            by_split[row["split"]].append(row)

    output.mkdir(parents=True, exist_ok=True)
    enriched_rows: list[dict[str, str]] = []
    for split, split_rows in by_split.items():
        with (source / f"{split}.jsonl").open(encoding="utf-8") as handle:
            records = [json.loads(line) for line in handle if line.strip()]
        if len(records) != len(split_rows):
            raise RuntimeError(
                f"{split} manifest/JSONL count mismatch: {len(split_rows)} vs {len(records)}"
            )

        with (output / f"{split}.jsonl").open("w", encoding="utf-8") as handle:
            for row, record in zip(split_rows, records, strict=True):
                image_path = Path(row["local_path"])
                with Image.open(image_path) as image:
                    region = scene_region(ast.literal_eval(row["target_box"]), image.size)
                answer = expected_answer(row, region)
                handle.write(json.dumps(rewrite_record(record, answer), ensure_ascii=False) + "\n")
                enriched_rows.append({**row, "expected_region": region, "expected_answer": answer})

    with (output / "manifest.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(enriched_rows[0]))
        writer.writeheader()
        writer.writerows(enriched_rows)
    print(
        f"Created guidance v2 with {len(by_split['train'])} training and "
        f"{len(by_split['validation'])} validation examples in {output}"
    )


def main() -> None:
    args = parse_args()
    build(args.source, args.output)


if __name__ == "__main__":
    main()
