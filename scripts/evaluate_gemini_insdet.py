"""Compare base and tuned Gemini on the held-out InsDet marked-image test set."""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate_gemini_spatial import access_token, endpoint, generate, normalize, object_matches


REGIONS = (
    "upper left", "upper center", "upper right",
    "center left", "center", "center right",
    "lower left", "lower center", "lower right",
)


def region_matches(text: str, expected: str) -> bool:
    value = normalize(text)
    expected_value = normalize(expected)
    alternatives = {
        "upper left": ("upper left", "top left"),
        "upper center": ("upper center", "top center", "upper middle", "top middle"),
        "upper right": ("upper right", "top right"),
        "lower left": ("lower left", "bottom left"),
        "lower center": ("lower center", "bottom center", "lower middle", "bottom middle"),
        "lower right": ("lower right", "bottom right"),
    }
    if expected_value in alternatives:
        return any(phrase in value for phrase in alternatives[expected_value])
    if expected_value == "center":
        # A directional center phrase is not the central cell.
        return bool(re.search(r"\b(?:the )?(?:image )?center\b", value)) and not any(
            phrase in value for phrase in ("upper center", "lower center", "center left", "center right")
        )
    return expected_value in value


def load_records(dataset: Path) -> list[dict]:
    records = [json.loads(line) for line in (dataset / "test.jsonl").read_text(encoding="utf-8").splitlines() if line]
    with (dataset / "manifest.csv").open(newline="", encoding="utf-8") as handle:
        rows = [row for row in csv.DictReader(handle) if row["split"] == "test"]
    if len(records) != len(rows):
        raise SystemExit(f"Record/manifest mismatch: {len(records)} != {len(rows)}")
    return [{"index": index, "record": record, "meta": row} for index, (record, row) in enumerate(zip(records, rows), 1)]


def score(item: dict, prediction: str, error: str, model_label: str) -> dict:
    meta = item["meta"]
    region_ok = region_matches(prediction, meta["expected_region"]) if not error else False
    target_ok = object_matches(prediction, meta["target"]) if not error else False
    expected = item["record"]["contents"][1]["parts"][0]["text"]
    return {
        "index": item["index"], "model": model_label, "room": meta["room"],
        "target": meta["target"], "expected_region": meta["expected_region"],
        "expected_answer": expected, "prediction": prediction, "error": error,
        "format_valid": int(bool(re.fullmatch(r"[^\n.!?]+[.!?]", prediction.strip())) and not error),
        "target_correct": int(target_ok), "region_correct": int(region_ok),
        "complete_correct": int(target_ok and region_ok),
    }


def evaluate(model: str, label: str, items: list[dict], project: str, location: str, workers: int) -> list[dict]:
    token = access_token()
    uri = endpoint(project, location, model)

    def one(item: dict) -> dict:
        try:
            prediction = generate(uri, token, item["record"])
            return score(item, prediction, "", label)
        except Exception as exc:
            return score(item, "", str(exc), label)

    results = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(one, item): item for item in items}
        for completed, future in enumerate(as_completed(futures), 1):
            result = future.result()
            results.append(result)
            print(f"{label}: {completed}/{len(items)} (item {result['index']}, complete={result['complete_correct']})", flush=True)
    return sorted(results, key=lambda row: int(row["index"]))


def summarize(rows: list[dict]) -> dict:
    valid = [row for row in rows if not row["error"]]
    count = len(valid)
    return {
        "model": rows[0]["model"], "examples": len(rows), "successful_requests": count,
        "format_validity": sum(int(row["format_valid"]) for row in valid) / count if count else 0,
        "target_name_accuracy": sum(int(row["target_correct"]) for row in valid) / count if count else 0,
        "region_accuracy": sum(int(row["region_correct"]) for row in valid) / count if count else 0,
        "complete_accuracy": sum(int(row["complete_correct"]) for row in valid) / count if count else 0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", required=True)
    parser.add_argument("--location", default="us")
    parser.add_argument("--dataset", type=Path, default=Path("data/gemini_insdet"))
    parser.add_argument("--base-model", default="gemini-3.5-flash")
    parser.add_argument("--tuned-model", required=True)
    parser.add_argument("--output", type=Path, default=Path("artifacts/gemini_insdet_evaluation.csv"))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()

    items = load_records(args.dataset)
    if args.limit:
        items = items[:args.limit]
    rows = evaluate(args.base_model, "base", items, args.project, args.location, args.workers)
    rows += evaluate(args.tuned_model, "fine_tuned", items, args.project, args.location, args.workers)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summaries = [summarize([row for row in rows if row["model"] == label]) for label in ("base", "fine_tuned")]
    args.output.with_suffix(".summary.json").write_text(json.dumps(summaries, indent=2), encoding="utf-8")
    print(json.dumps(summaries, indent=2))


if __name__ == "__main__":
    main()
