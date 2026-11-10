from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, Sequence

from PIL import Image


@dataclass(frozen=True)
class Candidate:
    box: tuple[float, float, float, float]
    confidence: float
    label: str


class Detector(Protocol):
    def detect(self, image: Image.Image, prompt: str) -> Sequence[Candidate]: ...


class Matcher(Protocol):
    def score(self, reference: Image.Image, candidates: Sequence[Image.Image]) -> Sequence[float]: ...


class VisionPipeline:
    def __init__(
        self,
        detector: Detector,
        matcher: Matcher,
        match_threshold: float,
        uncertainty_margin: float = 0.05,
    ):
        self.detector = detector
        self.matcher = matcher
        self.match_threshold = match_threshold
        self.uncertainty_margin = uncertainty_margin

    def infer(self, reference: Image.Image, frame: Image.Image, prompt: str) -> dict:
        candidates = list(self.detector.detect(frame, prompt))
        if not candidates:
            return {
                "status": "no_candidate",
                "message": "No candidate object detected. Continue scanning or move closer.",
            }

        crops, retained = [], []
        for candidate in candidates:
            crop = crop_candidate(frame, candidate.box)
            if crop is not None:
                crops.append(crop)
                retained.append(candidate)
        if not crops:
            return {
                "status": "no_candidate",
                "message": "Detector boxes were invalid. Continue scanning.",
            }

        scores = list(self.matcher.score(reference, crops))
        if len(scores) != len(crops):
            raise ValueError("matcher returned a different number of scores than candidate crops")
        best_index = max(range(len(scores)), key=scores.__getitem__)
        best_score = float(scores[best_index])
        best = retained[best_index]
        result = {
            "confidence": best_score,
            "box": list(best.box),
            "detectorConfidence": best.confidence,
            "detectorLabel": best.label,
        }
        if best_score >= self.match_threshold:
            return {
                **result,
                "status": "matched",
                "message": "A candidate matches the registered object. Waiting for temporal confirmation.",
            }
        if best_score >= self.match_threshold - self.uncertainty_margin:
            return {
                **result,
                "status": "uncertain",
                "message": "Possible match. Keep the camera steady or move closer.",
            }
        return {
            **result,
            "status": "no_candidate",
            "message": "Objects were detected, but none matched the registered item.",
        }


def crop_candidate(image: Image.Image, box: tuple[float, float, float, float]) -> Image.Image | None:
    left, top, right, bottom = box
    left = max(0, min(image.width, round(left)))
    right = max(0, min(image.width, round(right)))
    top = max(0, min(image.height, round(top)))
    bottom = max(0, min(image.height, round(bottom)))
    if right <= left or bottom <= top:
        return None
    return image.crop((left, top, right, bottom))
