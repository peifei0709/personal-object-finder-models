"""Summarize Gemini spatial evaluation errors by relation and target category."""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path


def grouped(rows: list[dict[str, str]], field: str) -> list[tuple[str, int, float, float, float]]:
    groups: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        groups[row[field]].append(row)
    result = []
    for name, group in sorted(groups.items()):
        count = len(group)
        relation = sum(int(row["relation_correct"]) for row in group) / count
        reference = sum(int(row["reference_correct"]) for row in group) / count
        complete = sum(int(row["complete_correct"]) for row in group) / count
        result.append((name, count, relation, reference, complete))
    return result


def table(title: str, rows: list[tuple[str, int, float, float, float]]) -> list[str]:
    lines = [
        f"## {title}",
        "",
        "| Category | N | Relation | Reference | Complete |",
        "|---|---:|---:|---:|---:|",
    ]
    lines.extend(
        f"| {name} | {count} | {relation:.1%} | {reference:.1%} | {complete:.1%} |"
        for name, count, relation, reference, complete in rows
    )
    return lines


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with args.results.open(newline="", encoding="utf-8") as handle:
        rows = [row for row in csv.DictReader(handle) if not row["error"]]
    lines = ["# Gemini Spatial Error Analysis", ""]
    lines += table("By expected relation", grouped(rows, "relation"))
    lines += [""]
    lines += table("By target object", grouped(rows, "subject"))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(args.output.resolve())


if __name__ == "__main__":
    main()
