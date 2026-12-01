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

    def infer(
        self,
        references: Image.Image | Sequence[Image.Image],
        frame: Image.Image,
        prompt: str,
        debug: bool = False,
    ) -> dict:
        reference_images = [references] if isinstance(references, Image.Image) else list(references)
        if not reference_images:
            return {
                "status": "uncertain",
                "message": "This object has no registration images. Register it again with photos.",
            }
        candidates = list(self.detector.detect(frame, prompt))
        debug_candidates = [
            {"box": list(candidate.box), "confidence": candidate.confidence, "label": candidate.label}
            for candidate in candidates
        ]
        if not candidates:
            return {
                "status": "no_candidate",
                "message": "No candidate object detected. Continue scanning or move closer.",
            }

        crops, retained = [], []
        for candidate in candidates:
            if candidate_area_ratio(frame, candidate.box) > 0.85:
                continue
            crop = crop_candidate(frame, candidate.box)
            if crop is not None:
                crops.append(crop)
                retained.append(candidate)
        if not crops:
            return {
                "status": "no_candidate",
                "message": "Detector boxes were invalid. Continue scanning.",
            }

        per_reference_scores = [list(self.matcher.score(reference, crops)) for reference in reference_images]
        if any(len(scores) != len(crops) for scores in per_reference_scores):
            raise ValueError("matcher returned a different number of scores than candidate crops")
        scores = [max(scores[index] for scores in per_reference_scores) for index in range(len(crops))]
        best_index = max(range(len(scores)), key=scores.__getitem__)
        best_score = float(scores[best_index])
        best_reference_index = max(
            range(len(reference_images)),
            key=lambda index: per_reference_scores[index][best_index],
        )
        best = retained[best_index]
        result = {
            "confidence": best_score,
            "referenceIndex": best_reference_index,
            "referenceCount": len(reference_images),
            "box": list(best.box),
            "detectorConfidence": best.confidence,
            "detectorLabel": best.label,
        }
        if debug:
            result["debugCandidates"] = debug_candidates
            result["debugScores"] = [float(score) for score in scores]
            result["debugSelectedIndex"] = best_index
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


def candidate_area_ratio(image: Image.Image, box: tuple[float, float, float, float]) -> float:
    """Return the visible fraction of the frame covered by a detector box."""
    left, top, right, bottom = box
    left = max(0.0, min(float(image.width), left))
    right = max(0.0, min(float(image.width), right))
    top = max(0.0, min(float(image.height), top))
    bottom = max(0.0, min(float(image.height), bottom))
    if right <= left or bottom <= top or image.width <= 0 or image.height <= 0:
        return 0.0
    return ((right - left) * (bottom - top)) / (image.width * image.height)
