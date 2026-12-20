"""Fit a single fascia rake over two camera moves with separate virtual lenses."""

import json
from pathlib import Path

import cv2 as cv
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
CFG = json.loads((ROOT / "panel.json").read_text())
W, H = CFG["size"]
CTR = np.array([639.5, 359.5])
MID = np.array([W / 2, H / 2])
CORNERS = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]], float) * MID
SHOTS = [11, 12]
STRIDE = 9


def holdout(n):
    return np.arange(n) % 5 == 2


def lines(idx, q, im):
    # Line-segment proposals restricted to the lid's side seam and cabinet
    # uprights below the fascia. Each seam starts near the exposed corner.
    gray = cv.cvtColor(im, cv.COLOR_BGR2GRAY)
    points = cv.createLineSegmentDetector(0).detect(gray)[0].reshape(-1, 2, 2)
    candidates = []
    up = [[], []]
    right = idx == 12
    corner = q[int(right)]
    scale = np.linalg.norm(q[int(right)] - q[3 - int(right)]) / H
    sign = 1 if right else -1
    for seg in points:
        a, b = seg
        length = np.linalg.norm(a - b)
        if length < 44:
            continue
        if np.linalg.norm(a - corner) > np.linalg.norm(b - corner):
            a, b = b, a
        dx, dy = (a - corner) * [sign, 1] / scale
        if (
            20 < dx < 80
            and -2 < dy < 50
            and sign * (b[0] - a[0]) > 21
            and (idx == 11 or b[1] < a[1])
            and max(a[1], b[1]) < corner[1] + 155
        ):
            candidates.append((length, np.r_[a, b]))
        # Find the segment that continues below the lower left or right
        # glass corner and runs to the bottom of the picture.
        a, b = seg if seg[0, 1] < seg[1, 1] else seg[::-1]
        if b[1] < 700 or length < 95 or abs(b[0] - a[0]) > 0.055 * length:
            continue
        for j in (0, 1):
            base = q[3 - j]
            s = np.linalg.norm(base - q[j]) / H
            d = (a - base) * [2 * j - 1, 1] / s
            if 5 < d[0] < 44 and 5 < d[1] < 70:
                up[j].append((length, np.r_[a, b]))

    def pick(c):
        return max(c, key=lambda p: p[0])[1] if c else np.zeros(4)

    return np.array([pick(candidates), pick(up[0]), pick(up[1])])


def detect(idx):
    q = np.array(json.loads((ROOT / f"media/{idx}.json").read_text())["quad"])
    vid = cv.VideoCapture(str(ROOT / f"media/{idx}.mp4"))
    observations = []
    for p in q:
        ok, img = vid.read()
        if not ok:
            raise ValueError(idx)
        observations.append(lines(idx, p, img))
    vid.release()
    return np.array(observations).round(4)


def corners(idx):
    return np.array(json.loads((ROOT / f"media/{idx}.json").read_text())["quad"])


def direction_error(segments, direction, focal):
    # Perpendicular deviation of the vanishing direction from the image line.
    a, b = segments[:, :2], segments[:, 2:]
    d = b - a
    proj = direction[:, :2] * focal - (a - CTR) * direction[:, 2:3]
    norm = np.linalg.norm(d, axis=1) * np.linalg.norm(proj, axis=1)
    return np.divide(
        proj[:, 1] * d[:, 0] - proj[:, 0] * d[:, 1],
        norm,
        out=np.zeros(len(d)),
        where=norm > 0,
    )


class Shot:
    def __init__(self, idx, obs):
        self.idx = idx
        self.q = corners(idx)
        self.obs = obs
        self.size = len(self.q)
        self.knots = np.unique(
            np.r_[np.arange(0, self.size - 4, STRIDE), self.size - 1]
        )
        self.basis = CubicSpline(
            self.knots, np.eye(len(self.knots)), axis=0, bc_type="natural"
        )(np.arange(self.size))
        # Principal ray through the diagonal crossing of the four observed corners.
        mats = np.array(
            [
                cv.getPerspectiveTransform(CORNERS.astype("f"), p.astype("f"))
                for p in self.q
            ]
        )
        self.center = mats[:, :2, 2]
        self.image_width = np.linalg.norm(
            mats[:, :2, 0] - self.center * mats[:, 2:3, 0], axis=1
        )
        self.seedf = 1800 if idx == 11 else 2200
        self.seed = np.c_[
            np.arctan(-mats[:, 2, 0] * self.seedf / self.image_width),
            np.zeros((self.size, 2)),
        ][self.knots]
        self.count = self.seed.size + 1

    def project(self, params, rake):
        f = params[0] * 2000
        angles = self.basis @ params[1:].reshape(-1, 3)
        # Optimizer order is yaw, pitch, roll. Apply as intrinsic Z, X, Y.
        case = Rotation.from_euler("ZXY", angles[:, ::-1]).as_matrix()
        surface = case @ Rotation.from_euler("X", -rake).as_matrix()
        ray = np.column_stack(((self.center - CTR) / f, np.ones(self.size)))
        x = surface[:, :, 0]
        magnification = np.linalg.norm(x[:, :2] - ray[:, :2] * x[:, 2:], axis=1)
        depth = f * magnification / self.image_width
        center = ray * depth[:, None]
        model = center[:, None, :] + np.einsum(
            "nij,kj->nki", surface[:, :, :2], CORNERS
        )
        repro = CTR + f * model[:, :, :2] / model[:, :, 2:]
        eye = -np.einsum("nji,nj->ni", surface, center)
        eye[:, 2] *= -1
        eye[:, :2] += MID
        # The top follows cabinet depth. The separate control face shares
        # the cabinet's X axis but has its own tilted normal.
        lines = np.column_stack(
            [
                direction_error(self.obs[:, j], case[:, :, axis], f)
                for j, axis in enumerate([2, 1, 1])
            ]
        )
        return repro, eye, lines, angles, f, case, center

    def errors(self, params, rake):
        repro, _, lines, angles, f, _, _ = self.project(params, rake)
        # AI perspective drifts slightly. Fit orientations across all frames
        # instead of forcing any single short edge to solve camera pose.
        valid = ~holdout(self.size)
        return np.r_[
            ((repro - self.q)[valid] / 2.25).ravel(),
            (lines[valid] / np.deg2rad([2.0, 0.42, 0.42])).ravel(),
            angles[:, 2] / np.deg2rad(0.48),
            (np.diff(angles, 2, axis=0) / np.deg2rad(0.018)).ravel(),
            (f - self.seedf) / 125.0,
        ]


def fit(shots, known_rake=None):
    def parts(x):
        k = 1
        for shot in shots:
            yield shot, x[k : k + shot.count]
            k += shot.count

    def residual(x):
        return np.concatenate([s.errors(p, x[0]) for s, p in parts(x)])

    initial = np.concatenate(
        [[np.deg2rad(9.0)]] + [np.r_[s.seedf / 2000, s.seed.ravel()] for s in shots]
    )

    def solve(fun, seed):
        result = least_squares(
            fun, seed, loss="soft_l1", f_scale=1.5, ftol=1e-8, max_nfev=65
        )
        if not result.success:
            raise RuntimeError(result.message)
        return result

    if known_rake is None:
        opt = solve(residual, initial)
    else:
        radians = np.deg2rad(known_rake)
        opt = solve(lambda values: residual(np.r_[radians, values]), initial[1:])
        opt.x = np.r_[radians, opt.x]
    print("fit", opt.success, opt.nfev, "rake", np.degrees(opt.x[0]))
    data = {"rakeDegrees": float(np.degrees(opt.x[0])), "shots": {}}
    for s, p in parts(opt.x):
        repro, eye, lines, angles, f, _, center = s.project(p, opt.x[0])
        dr = np.linalg.norm(repro - s.q, axis=2)
        print(
            s.idx,
            "focal",
            round(f, 1),
            "distances",
            np.percentile(dr, [50, 95, 100]).round(1),
            "line samples",
            np.sum(s.obs[:, :, 0] != 0, axis=0),
        )
        for i in list(range(0, s.size, 15)) + [s.size - 1]:
            print(
                i,
                np.round(np.degrees(angles[i]), 1),
                np.round(
                    np.rad2deg(np.arctan2((eye[i, :2] - MID) * [1, -1], eye[i, 2])), 1
                ),
                dr[i].round(1),
                np.rad2deg(np.arcsin(lines[i])).round(1),
            )
        test = holdout(len(dr))
        seam = test & (s.obs[:, 0, 0] > 0)
        errors = np.abs(np.degrees(np.arcsin(lines[seam, 0])))
        metrics = {
            "heldOutFrames": int(test.sum()),
            "heldOutSeams": len(errors),
            "medianSeamAngleErrorDeg": float(np.median(errors)),
            "p95SeamAngleErrorDeg": float(np.percentile(errors, 95)),
            "medianCornerErrorPx": float(np.median(dr[test])),
            "p95CornerErrorPx": float(np.percentile(dr[test], 95)),
        }
        print(metrics)
        data["shots"][str(s.idx)] = {
            "checks": metrics,
            "focalPx": f,
            "eye": eye.round(6).tolist(),
            "poseDegrees": np.degrees(angles).round(6).tolist(),
            "projected": repro.round(5).tolist(),
            "center": center.round(6).tolist(),
        }
    return data


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--rake",
        type=float,
        help="Fix the face tilt from vertical in degrees, positive for a backward lean.",
    )
    parser.add_argument(
        "--detect", action="store_true", help="Re-detect the lid and cabinet edges."
    )
    args = parser.parse_args()

    runs = []
    for idx in SHOTS:
        path = ROOT / f"media/{idx}-lid.json"
        if args.detect or not path.exists():
            path.write_text(json.dumps(detect(idx).tolist()))
        runs.append(Shot(idx, np.array(json.loads(path.read_text()))))
    (ROOT / "media/pose.json").write_text(json.dumps(fit(runs, args.rake)))
