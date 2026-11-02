from pathlib import Path
import sys
import unittest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from object_finder_data.washington import category_from_instance, session_from_path


class WashingtonParsingTests(unittest.TestCase):
    def test_category_removes_only_instance_suffix(self):
        self.assertEqual(category_from_instance("water_bottle_3"), "water_bottle")

    def test_session_is_read_after_instance_prefix(self):
        path = Path("water_bottle_3_2_145_crop.png")
        self.assertEqual(session_from_path(path, "water_bottle_3"), 2)

    def test_named_session_directory_is_supported(self):
        path = Path("session_3") / "frame_001.png"
        self.assertEqual(session_from_path(path, "shampoo_1"), 3)


if __name__ == "__main__":
    unittest.main()

