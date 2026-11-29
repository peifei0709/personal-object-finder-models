import tempfile
import unittest
from pathlib import Path

from scripts.prepare_insdet import area, clean_name, parse_annotation


class InsDetTests(unittest.TestCase):
    def test_clean_name(self):
        self.assertEqual(clean_name("039_vinda_tissue"), "vinda tissue")

    def test_area(self):
        self.assertEqual(area((0, 0, 20, 20), (100, 100)), "upper left")
        self.assertEqual(area((40, 40, 60, 60), (100, 100)), "center")

    def test_annotation(self):
        xml = """<annotation><filename>x.jpg</filename><object><name>001_cup</name>
        <bndbox><xmin>1</xmin><ymin>2</ymin><xmax>8</xmax><ymax>9</ymax></bndbox>
        </object></annotation>"""
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "x.xml"
            path.write_text(xml, encoding="utf-8")
            filename, objects = parse_annotation(path)
        self.assertEqual(filename, "x.jpg")
        self.assertEqual(objects, [("001_cup", (1, 2, 8, 9))])


if __name__ == "__main__":
    unittest.main()
