import sys
import unittest
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from object_finder_models.vision_pipeline import Candidate, VisionPipeline, crop_candidate


class FakeDetector:
    def __init__(self, candidates):
        self.candidates = candidates

    def detect(self, _image, _prompt):
        return self.candidates


class FakeMatcher:
    def __init__(self, scores):
        self.scores = scores

    def score(self, _reference, _candidates):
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

    def test_invalid_box_is_rejected(self):
        self.assertIsNone(crop_candidate(self.image, (30, 30, 10, 10)))


if __name__ == "__main__":
    unittest.main()
