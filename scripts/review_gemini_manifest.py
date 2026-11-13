"""Flag obvious annotation problems and create a local Gemini review gallery."""

from __future__ import annotations

import argparse
import ast
import csv
import html
from pathlib import Path

from PIL import Image


def parse_box(value: str) -> tuple[int, int, int, int]:
    parsed = ast.literal_eval(value)
    if not isinstance(parsed, tuple) or len(parsed) != 4:
        raise ValueError(f"Invalid box: {value}")
    return tuple(int(number) for number in parsed)


def box_center(box: tuple[int, int, int, int]) -> tuple[float, float]:
    left, top, right, bottom = box
    return (left + right) / 2, (top + bottom) / 2


def automatic_checks(row: dict[str, str], image_size: tuple[int, int]) -> list[str]:
    width, height = image_size
    target = parse_box(row["target_box"])
    reference = parse_box(row["reference_box"])
    reasons = []
    for name, current in (("target", target), ("reference", reference)):
        left, top, right, bottom = current
        if right <= left or bottom <= top:
            reasons.append(f"{name}_box_invalid")
            continue
        if left < 0 or top < 0 or right > width or bottom > height:
            reasons.append(f"{name}_box_outside_image")
        area_ratio = (right - left) * (bottom - top) / (width * height)
        if area_ratio < 0.003:
            reasons.append(f"{name}_too_small")
        if area_ratio > 0.85:
            reasons.append(f"{name}_too_large")

    target_x, target_y = box_center(target)
    reference_x, reference_y = box_center(reference)
    relation = row["relation"]
    direction_is_consistent = {
        "left of": target_x < reference_x,
        "right of": target_x > reference_x,
        "above": target_y < reference_y,
        "below": target_y > reference_y,
    }
    if relation in direction_is_consistent and not direction_is_consistent[relation]:
        reasons.append("box_centers_contradict_relation")
    return reasons


def create_gallery(rows: list[dict[str, str]], output: Path):
    cards = []
    for row in rows:
        image_path = Path(row["local_path"]).resolve()
        relative_image = image_path.relative_to(output.parent.resolve()).as_posix()
        status = "flagged" if row["automatic_qc"] == "flag" else "pass"
        expected = f"The target is {row['relation']} the {row['reference']}."
        cards.append(f"""
        <article class="card {status}">
          <img src="{html.escape(relative_image)}" alt="Marked target for Visual Genome {row['image_id']}">
          <div class="details">
            <h2>{html.escape(row['subject'])} {html.escape(row['relation'])} {html.escape(row['reference'])}</h2>
            <p><strong>Expected:</strong> {html.escape(expected)}</p>
            <p><strong>Split:</strong> {html.escape(row['split'])}</p>
            <p><strong>Automatic QC:</strong> {html.escape(row['automatic_qc'])}</p>
            <p><strong>Reasons:</strong> {html.escape(row['qc_reasons'] or 'none')}</p>
            <p><strong>Human review:</strong> {html.escape(row['review_status'])}</p>
          </div>
        </article>""")
    output.write_text(f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>Gemini data review</title><style>
body {{ font-family: system-ui, sans-serif; margin: 24px; background: #f5f7fb; color: #17233b; }}
.summary {{ position: sticky; top: 0; background: white; padding: 12px; border-radius: 10px; z-index: 1; }}
.grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(330px, 1fr)); gap: 18px; margin-top: 18px; }}
.card {{ background: white; border: 4px solid #2e7d32; border-radius: 12px; overflow: hidden; }}
.card.flagged {{ border-color: #c62828; }}
.card img {{ width: 100%; height: 260px; object-fit: contain; background: #111; }}
.details {{ padding: 12px; }} h2 {{ font-size: 18px; }} p {{ margin: 6px 0; }}
</style></head><body>
<div class="summary"><h1>Gemini spatial-guidance review</h1>
<p>Green means automatic checks passed; red requires attention. Every example still requires human review.</p></div>
<main class="grid">{''.join(cards)}</main></body></html>""", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("data/gemini_visual_genome/manifest.csv"))
    parser.add_argument("--output", type=Path, default=Path("data/gemini_visual_genome/review.html"))
    parser.add_argument("--qc-manifest", type=Path, default=Path("data/gemini_visual_genome/qc_manifest.csv"))
    args = parser.parse_args()

    with args.manifest.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        with Image.open(row["local_path"]) as image:
            reasons = automatic_checks(row, image.size)
        row["automatic_qc"] = "flag" if reasons else "pass"
        row["qc_reasons"] = ";".join(reasons)

    args.qc_manifest.parent.mkdir(parents=True, exist_ok=True)
    with args.qc_manifest.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    create_gallery(rows, args.output)
    flagged = sum(row["automatic_qc"] == "flag" for row in rows)
    print(f"Reviewed {len(rows)} examples: {flagged} flagged, {len(rows) - flagged} automatic checks passed")
    print(f"Open {args.output.resolve()} for human review")


if __name__ == "__main__":
    main()
