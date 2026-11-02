from __future__ import annotations

import argparse
import json
import shutil
import tarfile
import urllib.request
from pathlib import Path

from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[1]


class DownloadProgress(tqdm):
    def update_to(self, blocks=1, block_size=1, total_size=None):
        if total_size is not None:
            self.total = total_size
        self.update(blocks * block_size - self.n)


def safe_extract(archive: tarfile.TarFile, destination: Path) -> None:
    destination = destination.resolve()
    for member in archive.getmembers():
        target = (destination / member.name).resolve()
        if destination not in target.parents and target != destination:
            raise ValueError(f"Unsafe archive member: {member.name}")
    archive.extractall(destination, filter="data")


def main() -> None:
    parser = argparse.ArgumentParser(description="Download selected Washington RGB-D object instances.")
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "configs/washington_subset.json")
    parser.add_argument("--output", type=Path, default=REPO_ROOT / "data/raw/washington")
    parser.add_argument("--keep-archives", action="store_true")
    args = parser.parse_args()

    config = json.loads(args.config.read_text(encoding="utf-8"))
    args.output.mkdir(parents=True, exist_ok=True)
    archive_dir = args.output / "_archives"
    archive_dir.mkdir(exist_ok=True)

    for instance in config["instances"]:
        destination = args.output / instance
        marker = destination / ".complete"
        if marker.exists():
            print(f"skip {instance}: already extracted")
            continue

        url = f"{config['base_url'].rstrip('/')}/{instance}.tar"
        archive_path = archive_dir / f"{instance}.tar"
        if not archive_path.exists():
            print(f"download {url}")
            with DownloadProgress(unit="B", unit_scale=True, miniters=1, desc=instance) as progress:
                urllib.request.urlretrieve(url, archive_path, reporthook=progress.update_to)

        destination.mkdir(parents=True, exist_ok=True)
        with tarfile.open(archive_path) as archive:
            safe_extract(archive, destination)
        marker.write_text(url + "\n", encoding="utf-8")
        if not args.keep_archives:
            archive_path.unlink()

    if not args.keep_archives and archive_dir.exists() and not any(archive_dir.iterdir()):
        shutil.rmtree(archive_dir)


if __name__ == "__main__":
    main()

