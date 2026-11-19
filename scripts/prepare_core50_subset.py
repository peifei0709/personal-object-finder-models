from __future__ import annotations

import argparse
import csv
import json
import sys
import urllib.request
import zipfile
from collections import defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from object_finder_data.core50 import evenly_sample, parse_core50_path  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Extract a session-separated CORe50 subset and write a Siamese manifest."
    )
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "configs/core50_subset.json")
    parser.add_argument("--archive", type=Path, default=REPO_ROOT / "data/raw/core50/core50_128x128.zip")
    parser.add_argument("--output", type=Path, default=REPO_ROOT / "data/raw/core50/subset")
    parser.add_argument("--manifest", type=Path, default=REPO_ROOT / "data/processed/core50_splits.csv")
    parser.add_argument(
        "--download",
        action="store_true",
        help="Download the official archive when --archive is missing (about 5.9 GB).",
    )
    args = parser.parse_args()

    config = json.loads(args.config.read_text(encoding="utf-8"))
    if not args.archive.exists():
        if not args.download:
            raise FileNotFoundError(
                f"CORe50 archive not found at {args.archive}. Re-run with --download to fetch about 5.9 GB."
            )
        from tqdm import tqdm

        class DownloadProgress(tqdm):
            def update_to(self, blocks=1, block_size=1, total_size=None):
                if total_size is not None:
                    self.total = total_size
                self.update(blocks * block_size - self.n)

        args.archive.parent.mkdir(parents=True, exist_ok=True)
        with DownloadProgress(unit="B", unit_scale=True, miniters=1, desc="CORe50") as progress:
            urllib.request.urlretrieve(
                config["archive_url"], args.archive, reporthook=progress.update_to
            )

    object_to_category = {
        int(object_id): category
        for category, object_ids in config["categories"].items()
        for object_id in object_ids
    }
    session_to_split = {
        int(session): split
        for split, sessions in config["splits"].items()
        for session in sessions
    }
    if len(session_to_split) != sum(len(value) for value in config["splits"].values()):
        raise ValueError("A CORe50 session appears in more than one split")

    groups: dict[tuple[int, int], list[str]] = defaultdict(list)
    with zipfile.ZipFile(args.archive) as archive:
        for name in archive.namelist():
            parsed = parse_core50_path(name)
            if parsed is None or not name.lower().endswith((".png", ".jpg", ".jpeg")):
                continue
            session, object_id = parsed
            if session in session_to_split and object_id in object_to_category:
                groups[(session, object_id)].append(name)

        expected = len(session_to_split) * len(object_to_category)
        if len(groups) != expected:
            missing = [
                f"s{session}/o{object_id}"
                for session in session_to_split
                for object_id in object_to_category
                if (session, object_id) not in groups
            ]
            raise RuntimeError(f"Archive is missing {len(missing)} selected groups: {missing[:10]}")

        rows: list[dict[str, str | int]] = []
        args.output.mkdir(parents=True, exist_ok=True)
        sample_count = int(config["frames_per_object_session"])
        for (session, object_id), names in sorted(groups.items()):
            selected = evenly_sample(sorted(names), sample_count)
            destination = args.output / f"s{session}" / f"o{object_id}"
            destination.mkdir(parents=True, exist_ok=True)
            for index, name in enumerate(selected, start=1):
                suffix = Path(name).suffix.lower()
                output_path = destination / f"frame_{index:03d}{suffix}"
                if not output_path.exists():
                    with archive.open(name) as source, output_path.open("wb") as target:
                        target.write(source.read())
                rows.append({
                    "path": output_path.resolve().as_posix(),
                    "object_id": f"core50_o{object_id:02d}",
                    "category": object_to_category[object_id],
                    "session": session,
                    "split": session_to_split[session],
                    "source": "core50",
                })

    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    with args.manifest.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {len(rows)} sampled images to {args.manifest}")


if __name__ == "__main__":
    main()
