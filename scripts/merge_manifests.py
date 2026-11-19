from __future__ import annotations

import argparse
import csv
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge compatible image manifests.")
    parser.add_argument("inputs", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, default=REPO_ROOT / "data/processed/combined_splits.csv")
    args = parser.parse_args()

    rows: list[dict[str, str]] = []
    fieldnames: list[str] | None = None
    for path in args.inputs:
        with path.open(encoding="utf-8") as stream:
            reader = csv.DictReader(stream)
            current_fields = reader.fieldnames or []
            if fieldnames is None:
                fieldnames = current_fields
            elif current_fields != fieldnames:
                raise ValueError(f"Manifest columns do not match: {path}")
            rows.extend(reader)
    if not rows or fieldnames is None:
        raise RuntimeError("No manifest rows found")
    if len({row["path"] for row in rows}) != len(rows):
        raise ValueError("Merged manifests contain duplicate image paths")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {len(rows)} rows to {args.output}")


if __name__ == "__main__":
    main()
