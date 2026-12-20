"""Regression checks that run without an OpenGL context or a local font."""

import json
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2 as cv
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import lock
from art import positions
from inclination import CORNERS, MID, Shot, direction_error, holdout
from track import solve


class TestPanel(unittest.TestCase):
    def test_manifest(self):
        lock.check()
        changed = lock.contents()
        changed["tr.json"] = "changed"
        with (
            patch.object(lock, "contents", return_value=changed),
            self.assertRaisesRegex(RuntimeError, "tr.json"),
        ):
            lock.check()

    def test_market_variants_share_hardware(self):
        en = json.loads((ROOT / "panel.json").read_text(encoding="utf-8"))
        tr = {**en, **json.loads((ROOT / "tr.json").read_text(encoding="utf-8"))}
        for key in (
            "dial",
            "power",
            "start",
            "keys",
            "keySize",
            "display",
            "values",
            "active",
        ):
            self.assertEqual(en[key], tr[key])
        slots = list(positions(en))
        self.assertEqual(len(slots), 8)
        self.assertEqual(sum(a == en["active"] for a, *_ in slots), 1)
        for a, b in zip(slots, positions(tr), strict=True):
            self.assertNotEqual(a[1], b[1])
            np.testing.assert_allclose(a[2:], b[2:])
            np.testing.assert_allclose(
                a[2] - np.array(en["dial"][:2]), a[4] * (en["dial"][2] + 21)
            )

    def test_tracker_recovers_synthetic_glass(self):
        corners = np.float64([[73, 91], [811, 47], [817, 201], [76, 263]])
        image = np.full((350, 900), 229, dtype=np.float32)
        cv.fillConvexPoly(image, corners.astype(np.int32), 48)
        image = cv.GaussianBlur(image, (7, 7), 1.0)
        start = corners + [[1, -3], [3, -1], [2, 2], [-2, -3]]
        measured, _ = solve(image, start, 10)
        np.testing.assert_allclose(measured, corners, atol=1.35)

    def test_rake_rotates_panel_independently_of_cabinet(self):
        model = Shot(11, np.zeros((120, 3, 4)))
        model.center[:] = [639.5, 359.5]
        model.image_width[:] = 1
        params = np.zeros(model.count)
        params[0] = 1
        flat, eye0, _, _, _, body0, _ = model.project(params, 0.0)
        tilt = np.deg2rad(10.0)
        tilted, eye, _, _, _, body, _ = model.project(params, tilt)
        np.testing.assert_allclose(body0, body)
        np.testing.assert_allclose(flat[0] - [639.5, 359.5], CORNERS)
        np.testing.assert_allclose(eye0[0], [*MID, 2000])
        self.assertGreater(eye[0, 1], MID[1])
        self.assertLess(np.ptp(tilted[0, :, 1]), np.ptp(flat[0, :, 1]))
        self.assertAlmostEqual((eye[0, 1] - MID[1]) / eye[0, 2], np.tan(tilt))
        # The center of the raised knob moves up when the face leans back.
        self.assertLess((MID[1] - eye[0, 1]) * 30 / (eye[0, 2] - 30), 0)

    def test_saved_fit_predicts_held_out_lid_edges(self):
        data = json.loads((ROOT / "media/pose.json").read_text())
        for idx in [11, 12]:
            with self.subTest(shot=idx):
                meta = data["shots"][str(idx)]
                obs = np.array(json.loads((ROOT / f"media/{idx}-lid.json").read_text()))
                shot = Shot(idx, obs)
                params = np.r_[
                    meta["focalPx"] / 2000,
                    np.deg2rad(np.array(meta["poseDegrees"])[shot.knots]).ravel(),
                ]
                quad, eye, _, _, f, rotation, _ = shot.project(
                    params, np.deg2rad(data["rakeDegrees"])
                )
                np.testing.assert_allclose(eye, meta["eye"], atol=0.001)
                np.testing.assert_allclose(quad, meta["projected"], atol=0.001)
                pred = direction_error(obs[:, 0], rotation[:, :, 2], f)
                valid = holdout(len(pred)) & (obs[:, 0, 0] != 0)
                err = np.abs(np.degrees(np.arcsin(pred[valid])))
                self.assertGreaterEqual(len(err), 12)
                self.assertLess(float(np.percentile(err, 95)), 3.0)


if __name__ == "__main__":
    unittest.main()
