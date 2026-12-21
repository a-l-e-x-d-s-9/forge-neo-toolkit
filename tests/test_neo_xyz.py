import runpy
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from PIL import Image, ImageChops, ImageColor, ImageFont


def label(text):
    return [SimpleNamespace(text=text)]


class PlotTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = Path(__file__).resolve().parents[1] / "scripts" / "neo_xyz.py"
        images = SimpleNamespace(get_font=lambda size: ImageFont.truetype("DejaVuSans.ttf", size))
        modules = SimpleNamespace(images=images, scripts=SimpleNamespace(Script=object))
        with patch.dict("sys.modules", {"modules": modules}):
            cls.neo = runpy.run_path(str(path))

    def test_adjacent_tags_and_long_token(self):
        font = ImageFont.truetype("DejaVuSans.ttf", 16)
        tags = ["<lora:a:0.5>", "<lora:b:0.5>"]
        self.assertEqual(self.neo["wrap"]("".join(tags), font, 500), tags)
        lines = self.neo["wrap"]("long_name" * 9, font, 125)
        self.assertEqual("".join(lines), "long_name" * 9)
        self.assertTrue(all(font.getlength(line) <= 125 for line in lines))

    def test_numbers_only_in_paired_gaps(self):
        source = Image.new("RGB", (400, 1200), "red")
        for theme, colors in self.neo["THEMES"].items():
            for align in ("Top", "Middle", "Bottom"):
                legend = self.neo["Legend"](theme, False, True, align, 16, "", None)
                out = legend.annotate(source, 100, 120, [label("")] * 4, [label("")] * 10, 10)
                self.assertEqual(out.size, (430, 1290))
                y = out.height - 120
                bg = ImageColor.getrgb(colors.even)
                for center in (105, 325):
                    # A two-digit badge covers both edges, only around its selected height.
                    for x in (center - 6, center + 5):
                        ink = [i for i in range(120) if out.getpixel((x, y + i)) != (255, 0, 0)]
                        expected = {"Top": 16, "Middle": 60, "Bottom": 104}[align]
                        self.assertAlmostEqual((min(ink) + max(ink)) / 2, expected, delta=1)
                        self.assertLess(len(ink), 24)
                self.assertEqual(out.crop((210, y, 220, y + 120)).getcolors(), [(1200, bg)])

    def test_badges_never_resize_the_grid(self):
        source = Image.new("RGB", (300, 120), "red")
        for margin in (0, 1, 10, 80):
            for size in (8, 22, 96):
                args = (source, 100, 120, [label("")] * 3, [label("")], margin)
                plain, numbered = [
                    self.neo["Legend"]("Midnight", False, enabled, "Middle", size, "", None).annotate(*args)
                    for enabled in (False, True)
                ]
                self.assertEqual(plain.size, (300 + 2 * margin, 120))
                self.assertEqual(numbered.size, plain.size)
                left, top, right, bottom = ImageChops.difference(plain, numbered).getbbox()
                self.assertAlmostEqual((left + right) / 2, 100 + margin / 2, delta=1)
                self.assertAlmostEqual((top + bottom) / 2, 60, delta=1)
                self.assertLess(right, 200 + margin)

    def test_split_and_z_title(self):
        legend = self.neo["Legend"]("Midnight", True, False, "Middle", 22, "", 2)
        grid = Image.new("RGB", (500, 100), "red")
        out = legend.annotate(grid, 100, 100, [label("")] * 5, [label("")], 0)
        self.assertEqual(out.height, 200)
        self.assertGreater(out.width, 300)
        self.assertEqual(out.getpixel((out.width - 1, 0)), (255, 0, 0))
        self.assertNotEqual(out.getpixel((out.width - 1, 100)), (255, 0, 0))
        titled = legend.annotate(out, *out.size, [label("Z title")], [label("")])
        self.assertEqual(titled.width, out.width)
        self.assertEqual(titled.crop((0, titled.height - out.height, out.width, titled.height)), out)
