import sys
import unittest
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from object_finder_models.vision_pipeline import Candidate, VisionPipeline, candidate_area_ratio, crop_candidate


class FakeDetector:
    def __init__(self, candidates):
        self.candidates = candidates

    def detect(self, _image, _prompt):
        return self.candidates


class FakeMatcher:
    def __init__(self, scores):
        self.scores = scores

    def score(self, _reference, _candidates):
        if self.scores and isinstance(self.scores[0], list):
            return self.scores.pop(0)
        return self.scores


class VisionPipelineTests(unittest.TestCase):
    def setUp(self):
        self.image = Image.new("RGB", (100, 80), "white")

    def test_no_detection_requests_more_scanning(self):
        result = VisionPipeline(FakeDetector([]), FakeMatcher([]), 0.85).infer(
            self.image, self.image, "bottle"
        )
        self.assertEqual(result["status"], "no_candidate")

    def test_best_personalized_match_is_returned(self):
        candidates = [
            Candidate((0, 0, 20, 20), 0.7, "bottle"),
            Candidate((30, 10, 70, 60), 0.6, "bottle"),
        ]
        result = VisionPipeline(FakeDetector(candidates), FakeMatcher([0.4, 0.91]), 0.85).infer(
            self.image, self.image, "bottle"
        )
        self.assertEqual(result["status"], "matched")
        self.assertEqual(result["box"], [30, 10, 70, 60])
        self.assertEqual(result["confidence"], 0.91)

    def test_borderline_score_is_uncertain(self):
        candidate = Candidate((0, 0, 20, 20), 0.7, "bottle")
        result = VisionPipeline(FakeDetector([candidate]), FakeMatcher([0.82]), 0.85).infer(
            self.image, self.image, "bottle"
        )
        self.assertEqual(result["status"], "uncertain")

    def test_multiple_reference_views_use_the_strongest_match(self):
        candidates = [
            Candidate((0, 0, 20, 20), 0.7, "bottle"),
            Candidate((30, 10, 70, 60), 0.6, "bottle"),
        ]
        references = [self.image.copy(), self.image.copy(), self.image.copy()]
        matcher = FakeMatcher([
            [0.40, 0.55],
            [0.91, 0.60],
            [0.45, 0.62],
        ])
        result = VisionPipeline(FakeDetector(candidates), matcher, 0.85).infer(
            references, self.image, "bottle"
        )
        self.assertEqual(result["status"], "matched")
        self.assertEqual(result["box"], [0, 0, 20, 20])
        self.assertEqual(result["referenceIndex"], 1)
        self.assertEqual(result["referenceCount"], 3)

    def test_invalid_box_is_rejected(self):
        self.assertIsNone(crop_candidate(self.image, (30, 30, 10, 10)))

    def test_full_frame_candidate_is_not_accepted_as_an_object_location(self):
        candidates = [
            Candidate((0, 0, 100, 80), 0.95, "container"),
            Candidate((30, 10, 70, 60), 0.60, "bottle"),
        ]
        result = VisionPipeline(FakeDetector(candidates), FakeMatcher([0.91]), 0.85).infer(
            self.image, self.image, "body wash"
        )
        self.assertEqual(result["status"], "matched")
        self.assertEqual(result["box"], [30, 10, 70, 60])
        self.assertGreater(candidate_area_ratio(self.image, candidates[0].box), 0.85)


if __name__ == "__main__":
    unittest.main()
