"""Recompute Gemini spatial metrics from saved predictions without new API calls."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from evaluate_gemini_spatial import normalize, object_matches, relation_matches


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    args = parser.parse_args()

    with args.results.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        prediction = row["prediction"]
        row["exact_match"] = int(normalize(prediction) == normalize(row["expected_answer"]))
        row["relation_correct"] = int(relation_matches(prediction, row["relation"]))
        row["reference_correct"] = int(object_matches(prediction, row["reference"]))
        row["complete_correct"] = int(
            int(row["relation_correct"]) and int(row["reference_correct"])
        )

    with args.results.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    valid = [row for row in rows if not row["error"]]
    denominator = len(valid) or 1
    summary_path = args.results.with_suffix(".summary.json")
    previous = json.loads(summary_path.read_text(encoding="utf-8"))
    summary = {
        **previous,
        "successful_requests": len(valid),
        "exact_match_accuracy": sum(int(row["exact_match"]) for row in valid) / denominator,
        "relation_accuracy": sum(int(row["relation_correct"]) for row in valid) / denominator,
        "reference_accuracy": sum(int(row["reference_correct"]) for row in valid) / denominator,
        "complete_guidance_accuracy": sum(int(row["complete_correct"]) for row in valid)
        / denominator,
    }
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
