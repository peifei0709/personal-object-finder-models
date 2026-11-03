from __future__ import annotations

import re
from pathlib import Path

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}
# The selected Washington archives use sequence identifiers 1, 2, and 4 for
# their three camera-height rotations. Preserve those recordings as separate
# splits instead of randomly mixing neighboring frames.
SESSION_TO_SPLIT = {1: "train", 2: "validation", 4: "test"}


def category_from_instance(instance: str) -> str:
    """Remove the final numeric instance suffix, e.g. water_bottle_2 -> water_bottle."""
    return re.sub(r"_\d+$", "", instance)


def session_from_path(path: Path, instance: str) -> int | None:
    """Infer Washington capture sequence from a filename or enclosing folder.

    Common Washington names begin with an instance followed by sequence and frame
    numbers, for example ``water_bottle_1_2_45_crop.png``. The implementation also
    checks parent directory names so it remains robust to archive layout changes.
    """
    candidates = [path.stem, *(parent.name for parent in path.parents)]
    prefix = re.compile(rf"^{re.escape(instance)}[_-](\d+)(?:[_-]|$)", re.IGNORECASE)
    for candidate in candidates:
        match = prefix.search(candidate)
        if match:
            session = int(match.group(1))
            if session in SESSION_TO_SPLIT:
                return session

    token_pattern = re.compile(r"(?:^|[_-])(?:session|sequence|seq|s)[_-]?(\d+)(?:[_-]|$)", re.IGNORECASE)
    for candidate in candidates:
        match = token_pattern.search(candidate)
        if match and int(match.group(1)) in SESSION_TO_SPLIT:
            return int(match.group(1))
    return None


def iter_rgb_images(root: Path):
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
            lower_name = path.name.lower()
            if "depth" not in lower_name and "mask" not in lower_name:
                yield path

