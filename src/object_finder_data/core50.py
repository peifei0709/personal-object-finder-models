from __future__ import annotations

import re
from pathlib import PurePosixPath
from typing import Sequence, TypeVar

T = TypeVar("T")

CORE50_PATH = re.compile(r"(?:^|/)s(?P<session>\d+)/o(?P<object>\d+)/(?:[^/]+)$", re.IGNORECASE)


def parse_core50_path(path: str) -> tuple[int, int] | None:
    normalized = PurePosixPath(path.replace("\\", "/")).as_posix()
    match = CORE50_PATH.search(normalized)
    if not match:
        return None
    return int(match.group("session")), int(match.group("object"))


def evenly_sample(items: Sequence[T], count: int) -> list[T]:
    if count <= 0:
        raise ValueError("sample count must be positive")
    if len(items) <= count:
        return list(items)
    if count == 1:
        return [items[len(items) // 2]]
    return [items[round(index * (len(items) - 1) / (count - 1))] for index in range(count)]
