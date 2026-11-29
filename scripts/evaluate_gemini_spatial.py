"""Evaluate a base or tuned Gemini model on held-out spatial-guidance images."""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import shutil
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path


def access_token() -> str:
    executable = shutil.which("gcloud") or shutil.which("gcloud.cmd")
    if executable is None and os.name == "nt":
        candidate = (
            Path(os.environ["LOCALAPPDATA"])
            / "Google/Cloud SDK/google-cloud-sdk/bin/gcloud.cmd"
        )
        if candidate.exists():
            executable = str(candidate)
    if executable is None:
        raise RuntimeError("Google Cloud CLI was not found")
    return subprocess.check_output(
        [executable, "auth", "print-access-token"], text=True
    ).strip()


def endpoint(project: str, location: str, model: str) -> str:
    root = f"https://aiplatform.{location}.rep.googleapis.com/v1"
    if model.startswith("projects/"):
        return f"{root}/{model}:generateContent"
    return (
        f"{root}/projects/{project}/locations/{location}/publishers/google/"
        f"models/{model}:generateContent"
    )


def generate(uri: str, token: str, record: dict, retries: int = 4) -> str:
    payload = {
        "systemInstruction": record.get("systemInstruction"),
        "contents": [record["contents"][0]],
        "generationConfig": {
            "temperature": 0,
            "maxOutputTokens": 128,
            "thinkingConfig": {"thinkingLevel": "MINIMAL"},
        },
    }
    request = urllib.request.Request(
        uri,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
        method="POST",
    )
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(request, timeout=120) as response:
                result = json.load(response)
            candidate = result["candidates"][0]
            if "content" not in candidate:
                raise RuntimeError(f"No model content: {json.dumps(result)}")
            return "".join(
                part.get("text", "") for part in candidate["content"]["parts"]
            ).strip()
        except urllib.error.HTTPError as error:
            detail = error.read().decode("utf-8", errors="replace")
            if error.code not in {429, 500, 502, 503, 504} or attempt == retries - 1:
                raise RuntimeError(f"HTTP {error.code}: {detail}") from error
            time.sleep(2 ** attempt)
    raise AssertionError("unreachable")


def normalize(text: str) -> str:
    return re.sub(r"[^a-z0-9 ]+", "", " ".join(text.lower().split()))


def contains_phrase(text: str, phrase: str) -> bool:
    normalized_text = normalize(text)
    normalized_phrase = normalize(phrase)
    return re.search(rf"\b{re.escape(normalized_phrase)}\b", normalized_text) is not None


RELATION_EQUIVALENTS = {
    "above": ("above", "over"),
    "below": ("below", "under", "beneath"),
    "left of": ("left of", "to the left of"),
    "right of": ("right of", "to the right of"),
    "next to": ("next to", "beside", "adjacent to"),
    "on": ("on", "on top of"),
    "in front of": ("in front of",),
}


def relation_matches(text: str, expected: str) -> bool:
    return any(
        contains_phrase(text, equivalent)
        for equivalent in RELATION_EQUIVALENTS.get(expected, (expected,))
    )


def object_matches(text: str, expected: str) -> bool:
    if contains_phrase(text, expected):
        return True
    normalized = normalize(expected)
    if normalized.endswith("s"):
        return False
    return contains_phrase(text, f"{normalized}s") or contains_phrase(text, f"{normalized}es")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", required=True)
    parser.add_argument("--location", default="us")
    parser.add_argument("--model", required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()

    with (args.dataset / "validation.jsonl").open(encoding="utf-8") as handle:
        records = [json.loads(line) for line in handle if line.strip()]
    with (args.dataset / "manifest.csv").open(newline="", encoding="utf-8") as handle:
        manifest = list(csv.DictReader(handle))
    if len(records) != len(manifest):
        raise SystemExit(f"Record/manifest mismatch: {len(records)} != {len(manifest)}")
    if args.limit:
        records, manifest = records[: args.limit], manifest[: args.limit]

    token = access_token()
    uri = endpoint(args.project, args.location, args.model)
    results = []
    for index, (record, row) in enumerate(zip(records, manifest), start=1):
        expected = record["contents"][1]["parts"][0]["text"]
        result = dict(row)
        result["expected_answer"] = expected
        try:
            prediction = generate(uri, token, record)
            result["error"] = ""
        except Exception as error:  # Keep the complete evaluation auditable.
            prediction = ""
            result["error"] = str(error)
        result["prediction"] = prediction
        result["exact_match"] = int(normalize(prediction) == normalize(expected))
        result["relation_correct"] = int(relation_matches(prediction, row["relation"]))
        result["reference_correct"] = int(object_matches(prediction, row["reference"]))
        result["complete_correct"] = int(
            result["relation_correct"] and result["reference_correct"]
        )
        results.append(result)
        image_label = row.get("image_id") or row.get("filename") or str(index)
        print(
            f"[{index}/{len(records)}] image={image_label} "
            f"complete={result['complete_correct']}"
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)

    valid = [row for row in results if not row["error"]]
    denominator = len(valid) or 1
    summary = {
        "model": args.model,
        "examples": len(results),
        "successful_requests": len(valid),
        "exact_match_accuracy": sum(row["exact_match"] for row in valid) / denominator,
        "relation_accuracy": sum(row["relation_correct"] for row in valid) / denominator,
        "reference_accuracy": sum(row["reference_correct"] for row in valid) / denominator,
        "complete_guidance_accuracy": sum(row["complete_correct"] for row in valid) / denominator,
    }
    summary_path = args.output.with_suffix(".summary.json")
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
