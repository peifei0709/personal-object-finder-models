"""Create a report-ready comparison of base and tuned Gemini metrics."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


METRICS = (
    ("Exact match", "exact_match_accuracy"),
    ("Spatial relation", "relation_accuracy"),
    ("Reference object", "reference_accuracy"),
    ("Complete guidance", "complete_guidance_accuracy"),
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--tuned", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    base = json.loads(args.base.read_text(encoding="utf-8"))
    tuned = json.loads(args.tuned.read_text(encoding="utf-8"))
    if base["examples"] != tuned["examples"]:
        raise SystemExit("Base and tuned evaluations used different example counts")

    rows = []
    for label, key in METRICS:
        base_value = float(base[key])
        tuned_value = float(tuned[key])
        rows.append(
            {
                "metric": label,
                "base": base_value,
                "tuned": tuned_value,
                "percentage_point_change": (tuned_value - base_value) * 100,
            }
        )

    markdown = [
        "# Gemini Base vs Fine-Tuned Performance",
        "",
        f"Held-out examples: {base['examples']}",
        "",
        "| Metric | Base | Fine-tuned | Change |",
        "|---|---:|---:|---:|",
    ]
    for row in rows:
        markdown.append(
            f"| {row['metric']} | {row['base']:.1%} | {row['tuned']:.1%} | "
            f"{row['percentage_point_change']:+.1f} pp |"
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(markdown) + "\n", encoding="utf-8")
    args.output.with_suffix(".json").write_text(
        json.dumps({"examples": base["examples"], "metrics": rows}, indent=2),
        encoding="utf-8",
    )
    print(args.output.resolve())


if __name__ == "__main__":
    main()
