"""Run Grounding DINO and a Siamese checkpoint on held-out phone scenes."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from PIL import Image, ImageDraw, ImageOps

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from object_finder_models.vision_pipeline import crop_candidate  # noqa: E402
from vision_service import GroundingDinoDetector, SiameseMatcher  # noqa: E402


def open_oriented(path: Path) -> Image.Image:
    with Image.open(path) as image:
        return ImageOps.exif_transpose(image).convert("RGB")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--scenes", nargs="+", type=Path, required=True)
    parser.add_argument("--dove-references", nargs="+", type=Path, required=True)
    parser.add_argument("--nivea-references", nargs="+", type=Path, required=True)
    parser.add_argument("--threshold", type=float, default=0.804931292757392)
    parser.add_argument("--output", type=Path, default=REPO_ROOT / "artifacts/phone_multisource_eval")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    detector = GroundingDinoDetector("IDEA-Research/grounding-dino-tiny", device)
    matcher = SiameseMatcher(args.checkpoint, device)
    targets = {
        "dove": ([open_oriented(path) for path in args.dove_references], "dove body wash. body wash. bottle. container"),
        "nivea": ([open_oriented(path) for path in args.nivea_references], "nivea body lotion. lotion bottle. bottle. container"),
    }
    args.output.mkdir(parents=True, exist_ok=True)
    records = []
    for scene_path in args.scenes:
        frame = open_oriented(scene_path)
        for target_name, (references, prompt) in targets.items():
            candidates = list(detector.detect(frame, prompt))
            valid = [(candidate, crop_candidate(frame, candidate.box)) for candidate in candidates]
            valid = [(candidate, crop) for candidate, crop in valid if crop is not None]
            per_reference = [matcher.score(reference, [crop for _, crop in valid]) for reference in references] if valid else []
            scored = []
            for index, (candidate, _) in enumerate(valid):
                score = max(float(scores[index]) for scores in per_reference)
                scored.append({
                    "box": [round(value, 1) for value in candidate.box],
                    "detector_confidence": round(candidate.confidence, 4),
                    "detector_label": candidate.label,
                    "similarity": round(score, 4),
                })
            scored.sort(key=lambda row: row["similarity"], reverse=True)
            best = scored[0] if scored else None
            record = {
                "scene": scene_path.name,
                "target": target_name,
                "candidate_count": len(scored),
                "threshold": args.threshold,
                "decision": "matched" if best and best["similarity"] >= args.threshold else "not_matched",
                "best": best,
                "top_candidates": scored[:5],
            }
            records.append(record)

            marked = frame.copy()
            if best:
                ImageDraw.Draw(marked).rectangle(best["box"], outline="red", width=max(5, frame.width // 250))
            marked.thumbnail((1200, 1200))
            marked.save(args.output / f"{scene_path.stem}_{target_name}.jpg", quality=90)
            print(json.dumps(record))

    (args.output / "results.json").write_text(json.dumps(records, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
