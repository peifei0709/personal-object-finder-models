"""Validate local Gemini GenerateContent JSONL files before cloud submission."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("files", nargs="+", type=Path)
    args = parser.parse_args()
    for path in args.files:
        count = 0
        with path.open(encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, 1):
                record = json.loads(line)
                contents = record.get("contents", [])
                assert len(contents) == 2, f"{path}:{line_number}: expected user and model turns"
                assert contents[0]["role"] == "user" and contents[1]["role"] == "model"
                file_data = contents[0]["parts"][0]["fileData"]
                assert file_data["fileUri"].startswith("gs://")
                assert file_data["mimeType"] == "image/jpeg"
                answer = contents[1]["parts"][0]["text"].strip()
                assert answer and answer.endswith("."), f"{path}:{line_number}: invalid model answer"
                count += 1
        print(f"{path}: {count} valid examples")


if __name__ == "__main__":
    main()
