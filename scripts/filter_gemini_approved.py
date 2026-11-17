"""Create an upload-ready Gemini dataset containing only automatic-QC passes."""

from __future__ import annotations

import argparse
import csv
import json
import shutil
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("data/gemini_household"))
    parser.add_argument("--output", type=Path, default=Path("data/gemini_household_approved"))
    parser.add_argument("--gcs-prefix", help="Upload prefix used to rewrite image file URIs")
    parser.add_argument("--minimum-train", type=int, default=0)
    args = parser.parse_args()

    qc_manifest = args.dataset / "qc_manifest.csv"
    with qc_manifest.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))

    approved = [row for row in rows if row["automatic_qc"] == "pass"]
    args.output.mkdir(parents=True, exist_ok=True)

    records_by_split: dict[str, list[dict]] = {}
    for split in ("train", "validation"):
        with (args.dataset / f"{split}.jsonl").open(encoding="utf-8") as handle:
            records_by_split[split] = [json.loads(line) for line in handle if line.strip()]

    source_indexes = {"train": 0, "validation": 0}
    approved_records: dict[str, list[dict]] = {"train": [], "validation": []}
    approved_train_count = sum(
        row["automatic_qc"] == "pass" and row["split"] == "train" for row in rows
    )
    validations_to_promote = max(0, args.minimum_train - approved_train_count)
    for row in rows:
        split = row["split"]
        record = records_by_split[split][source_indexes[split]]
        source_indexes[split] += 1
        if row["automatic_qc"] != "pass":
            continue
        output_split = split
        if split == "validation" and validations_to_promote:
            output_split = "train"
            validations_to_promote -= 1
        row["split"] = output_split
        if args.gcs_prefix:
            filename = Path(row["local_path"]).name
            record["contents"][0]["parts"][0]["fileData"]["fileUri"] = (
                f"{args.gcs_prefix.rstrip('/')}/images/{output_split}/{filename}"
            )
        approved_records[output_split].append(record)
        source_image = Path(row["local_path"])
        destination = args.output / "images" / output_split / source_image.name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source_image, destination)
        row["local_path"] = str(destination)

    for split, records in approved_records.items():
        with (args.output / f"{split}.jsonl").open("w", encoding="utf-8") as handle:
            for record in records:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    with (args.output / "manifest.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(approved[0]))
        writer.writeheader()
        writer.writerows(approved)

    print(
        f"Approved {len(approved)} examples: "
        f"{len(approved_records['train'])} train, "
        f"{len(approved_records['validation'])} validation"
    )


if __name__ == "__main__":
    main()
