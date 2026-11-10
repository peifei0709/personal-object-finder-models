import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from prepare_visual_genome_gemini import clean_name, normalize_relation, tuning_record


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


if __name__ == "__main__":
    unittest.main()
