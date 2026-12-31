import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import cv2 as cv
import numpy as np

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))
from track import check_quad

CORNERS = [20, 30, 80, 30, 80, 140, 20, 140]


class TestCustom(unittest.TestCase):
    def test_bright_portrait(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            for n in range(4):
                img = np.zeros((180, 100), dtype=np.uint8)
                img[30:141, 20+n:81+n] = 255
                cv.imwrite(str(path / f"img{n:02d}.png"), img)
            out = path / "track.json"
            cmd = [sys.executable, SRC / "track.py", "--video", path / "img%02d.png",
                   "--corners", *map(str, CORNERS), "--out", out, "--initial", "8",
                   "--follow", "6", "--refine", "3", "--polarity", "bright"]
            subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
            data = json.loads(out.read_text())
            self.assertEqual(data["sourcePixels"], [100, 180])
            self.assertEqual(len(data["quad"]), 4)
            for i, q in enumerate(data["quad"]):
                np.testing.assert_allclose(q, check_quad(CORNERS) + [i, 0], atol=0.8)
            self.assertNotEqual(subprocess.run(cmd, capture_output=True).returncode, 0)

    def test_orientation(self):
        with self.assertRaises(ValueError):
            check_quad(check_quad(CORNERS)[::-1])

    @unittest.skipUnless(os.environ.get("GL_BACKEND") or os.environ.get("TEST_GL"),
                         "Set TEST_GL=1 or GL_BACKEND to exercise the compositor")
    def test_screen(self):
        from screen import composite
        plate = np.full((180, 100, 3), 36, np.uint8)
        ink = np.zeros((16, 16, 3), np.uint8)
        ink[:8, :, 2] = 200
        image = composite(plate, ink, CORNERS)
        self.assertGreater(image[46, 33, 2], 200)
        np.testing.assert_array_equal(image[120, 33], plate[120, 33])
        np.testing.assert_array_equal(image[:, :18], plate[:, :18])
