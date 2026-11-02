from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from object_finder_data.washington import (  # noqa: E402
    SESSION_TO_SPLIT,
    category_from_instance,
    iter_rgb_images,
    session_from_path,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Create a session-separated image manifest.")
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "configs/washington_subset.json")
    parser.add_argument("--input", type=Path, default=REPO_ROOT / "data/raw/washington")
    parser.add_argument("--output", type=Path, default=REPO_ROOT / "data/processed/splits.csv")
    args = parser.parse_args()

    config = json.loads(args.config.read_text(encoding="utf-8"))
    rows: list[dict[str, str | int]] = []
    unresolved: list[Path] = []
    for instance in config["instances"]:
        instance_root = args.input / instance
        if not instance_root.exists():
            print(f"warning: missing {instance_root}")
            continue
        for image in iter_rgb_images(instance_root):
            session = session_from_path(image, instance)
            if session is None:
                unresolved.append(image)
                continue
            rows.append({
                "path": image.resolve().as_posix(),
                "object_id": instance,
                "category": category_from_instance(instance),
                "session": session,
                "split": SESSION_TO_SPLIT[session],
                "source": "washington_rgbd",
            })

    if unresolved:
        examples = "\n".join(str(path) for path in unresolved[:10])
        raise RuntimeError(f"Could not infer sessions for {len(unresolved)} images. Examples:\n{examples}")
    if not rows:
        raise RuntimeError("No images found. Run download_washington_subset.py first.")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {len(rows)} images to {args.output}")


if __name__ == "__main__":
    main()

