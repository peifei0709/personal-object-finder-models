import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from evaluate_gemini_spatial import (
    contains_phrase,
    endpoint,
    normalize,
    object_matches,
    relation_matches,
)


class GeminiSpatialEvaluationTests(unittest.TestCase):
    def test_normalizes_case_and_punctuation(self):
        self.assertEqual(normalize("The Target is ON the table."), "the target is on the table")

    def test_matches_controlled_relation_phrase(self):
        self.assertTrue(contains_phrase("The cup is next to the plate.", "next to"))
        self.assertFalse(contains_phrase("The cup is on the plate.", "next to"))

    def test_accepts_semantically_equivalent_relation(self):
        self.assertTrue(relation_matches("The keys are under the book.", "below"))
        self.assertTrue(relation_matches("The cup is beside the plate.", "next to"))
        self.assertFalse(relation_matches("The cup is on the plate.", "next to"))

    def test_phrase_matching_uses_word_boundaries(self):
        self.assertFalse(contains_phrase("A vegetable is visible.", "table"))

    def test_object_matching_accepts_simple_plural(self):
        self.assertTrue(object_matches("It is between two plates.", "plate"))
        self.assertFalse(object_matches("A vegetable is visible.", "table"))

    def test_builds_base_model_endpoint(self):
        self.assertIn(
            "/publishers/google/models/gemini-3.5-flash:generateContent",
            endpoint("project", "us", "gemini-3.5-flash"),
        )

    def test_builds_tuned_model_endpoint(self):
        model = "projects/123/locations/us/models/456@1"
        self.assertTrue(endpoint("project", "us", model).endswith(f"/{model}:generateContent"))


if __name__ == "__main__":
    unittest.main()
