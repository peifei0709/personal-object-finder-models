import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from prepare_visual_genome_gemini import clean_name, normalize_relation, tuning_record
from review_gemini_manifest import automatic_checks


class VisualGenomeGeminiTests(unittest.TestCase):
    def test_normalizes_supported_relation_aliases(self):
        self.assertEqual(normalize_relation("TO THE LEFT OF"), "left of")
        self.assertEqual(normalize_relation("on top of"), "on")
        self.assertIsNone(normalize_relation("wearing"))

    def test_record_contains_marked_target_prompt_and_answer(self):
        candidate = {"subject": "water bottle", "relation": "next to", "reference": "laptop"}
        record = tuning_record("gs://bucket/image.jpg", candidate)
        self.assertEqual(record["contents"][0]["parts"][1]["text"], "Where is the marked water bottle?")
        self.assertEqual(
            record["contents"][1]["parts"][0]["text"],
            "The target is next to the laptop.",
        )

    def test_cleans_object_names(self):
        self.assertEqual(clean_name("  Water_Bottle  "), "water bottle")

    def test_flags_direction_that_contradicts_box_centers(self):
        row = {
            "target_box": "(70, 10, 90, 30)",
            "reference_box": "(10, 10, 30, 30)",
            "relation": "left of",
        }
        self.assertIn("box_centers_contradict_relation", automatic_checks(row, (100, 100)))

    def test_passes_consistent_visible_boxes(self):
        row = {
            "target_box": "(10, 10, 30, 30)",
            "reference_box": "(70, 10, 90, 30)",
            "relation": "left of",
        }
        self.assertEqual(automatic_checks(row, (100, 100)), [])


if __name__ == "__main__":
    unittest.main()
