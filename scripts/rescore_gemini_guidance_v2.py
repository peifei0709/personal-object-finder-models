"""Add target-name, scene-region, and detailed-guidance metrics to v2 results."""

from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path

from evaluate_gemini_spatial import normalize, object_matches


def region_matches(text: str, expected: str) -> bool:
    value = normalize(text)
    if expected == "center":
        patterns = (r"\bcenter(?:ed)?\b", r"\bmiddle of the (?:image|scene|frame)\b")
    else:
        words = expected.split()
        joined = r"\s+".join(map(re.escape, words))
        patterns = (
            rf"\b{joined}(?:\s+(?:area|side|part|portion|corner|of the (?:image|scene|frame)))\b",
            rf"\b(?:area|side|part|portion|corner)\s+(?:in|at|on)\s+the\s+{joined}\b",
        )
    return any(re.search(pattern, value) for pattern in patterns)


def format_matches(text: str) -> bool:
    stripped = text.strip()
    sentences = [part for part in re.split(r"[.!?]+", stripped) if part.strip()]
    forbidden = ("```", "box_2d", "{", "}", "[")
    return len(sentences) == 1 and not any(token in stripped for token in forbidden)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    args = parser.parse_args()
    with args.input.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))

    valid = [row for row in rows if not row.get("error")]
    for row in valid:
        prediction = row["prediction"]
        row["target_correct"] = int(object_matches(prediction, row["subject"]))
        row["region_correct"] = int(region_matches(prediction, row["expected_region"]))
        row["format_correct"] = int(format_matches(prediction))
        row["detailed_guidance_correct"] = int(
            int(row["target_correct"])
            and int(row["region_correct"])
            and int(row["relation_correct"])
            and int(row["reference_correct"])
            and int(row["format_correct"])
        )

    with args.input.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    denominator = len(valid) or 1
    summary_path = args.input.with_suffix(".guidance-v2.summary.json")
    summary = {
        "model": json.loads(args.input.with_suffix(".summary.json").read_text(encoding="utf-8"))["model"],
        "examples": len(rows),
        "successful_requests": len(valid),
        "target_name_accuracy": sum(int(row["target_correct"]) for row in valid) / denominator,
        "scene_region_accuracy": sum(int(row["region_correct"]) for row in valid) / denominator,
        "relation_accuracy": sum(int(row["relation_correct"]) for row in valid) / denominator,
        "reference_accuracy": sum(int(row["reference_correct"]) for row in valid) / denominator,
        "one_sentence_format_accuracy": sum(int(row["format_correct"]) for row in valid) / denominator,
        "detailed_guidance_accuracy": sum(int(row["detailed_guidance_correct"]) for row in valid) / denominator,
    }
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
