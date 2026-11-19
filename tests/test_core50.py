import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from object_finder_data.core50 import evenly_sample, parse_core50_path


class Core50Tests(unittest.TestCase):
    def test_parses_nested_archive_path(self):
        self.assertEqual(parse_core50_path("core50_128x128/s3/o41/C_03_41_001.png"), (3, 41))

    def test_accepts_windows_separators(self):
        self.assertEqual(parse_core50_path(r"s11\o50\C_11_50_299.png"), (11, 50))

    def test_rejects_unrelated_files(self):
        self.assertIsNone(parse_core50_path("README.txt"))

    def test_even_sampling_includes_first_and_last(self):
        self.assertEqual(evenly_sample(list(range(10)), 4), [0, 3, 6, 9])


if __name__ == "__main__":
    unittest.main()
