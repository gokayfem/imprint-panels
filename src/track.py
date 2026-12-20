"""Track the inner glass perimeter. Coordinates refer to pixel centers, starting at (0,0)."""

import json
from pathlib import Path

import cv2 as cv
import numpy as np
from scipy.ndimage import gaussian_filter1d as smooth

ROOT = Path(__file__).resolve().parents[1]
GUESS = {
    11: [[217, 238], [1118, 204], [1130, 368], [223, 433]],
    12: [[129, 228], [1070, 326], [1052, 551], [116, 411]],
}


def fit(img, a, b, search):
    v = b - a
    length = np.linalg.norm(v)
    v /= length
    normal = np.array([-v[1], v[0]])  # toward panel center
    s = np.linspace(-0.425, 0.425, 201) * length
    k = np.arange(-search - 3, search + 3.25, 0.5)
    points = (a + b) / 2 + s[:, None, None] * v + k[None, :, None] * normal
    u = cv.remap(
        img, points.astype("f"), None, cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE
    )
    # Positive contrast going from enamel to glass, centered on the steep outer edge.
    edge = (u[:, :-6] - u[:, 6:]) * 0.62 + (u[:, 2:-4] - u[:, 4:-2]) * 0.72
    score = edge * np.exp(-0.5 * (k[3:-3] / search) ** 2)
    peak = score.argmax(1)
    peak = np.clip(peak, 1, edge.shape[1] - 2)
    l, m, r = edge[np.arange(len(s))[:, None], peak[:, None] + [-1, 0, 1]].T
    offset = 0.25 * (r - l) / np.maximum(2 * m - l - r, 0.01)
    y = k[peak + 3] + np.clip(offset, -0.5, 0.5)
    # Hold out every fourth sample from the line fit.
    test = np.arange(len(s)) % 4 == 1
    base = np.clip((m - 8) / 48, 0, 1) * (~test)
    mat = np.stack([s, np.ones_like(s)], 1)
    w = base
    for scale in [3, 1.5, 0.8, 0.65]:
        slope, intercept = np.linalg.lstsq(mat * w[:, None], y * w, rcond=None)[0]
        err = abs(y - (s * slope + intercept))
        w = base / (1 + (err / scale) ** 2)
    if (w > 0.1).sum() < 20:
        raise RuntimeError("Insufficient contrast for a reliable line")
    n = normal - v * slope
    return (
        np.r_[n, -(n @ ((a + b) / 2) + intercept)],
        np.c_[s, y, m, err][test],
        ((a + b) / 2 + s[:, None] * v + y[:, None] * normal)[test],
    )


def solve(gray, quad, radius):
    fits = [fit(gray, quad[i], quad[(i + 1) % 4], radius) for i in range(4)]
    lines = np.array([f[0] for f in fits])
    pts = np.cross(np.roll(lines, 1, axis=0), lines)
    return pts[:, :2] / pts[:, 2:], fits


def line_errors(quad, items):
    out = []
    for a, b, (_, info, xy) in zip(quad, np.roll(quad, -1, axis=0), items):
        v = b - a
        n = np.array([-v[1], v[0]]) / np.linalg.norm(v)
        out.extend(abs((xy - a) @ n))
    return np.array(out)


def run(idx):
    cap = cv.VideoCapture(str(ROOT / f"media/{idx}.mp4"))
    coords = []
    samples = []
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        img = cv.cvtColor(bgr, cv.COLOR_BGR2GRAY).astype("f")
        pred = coords[-1].copy() if coords else np.float64(GUESS[idx])
        if len(coords) > 1:
            pred += np.clip(coords[-1] - coords[-2], -14, 14) * 0.91
        pred, _ = solve(img, pred, 20 if len(coords) < 2 else 11)
        q, obs = solve(img, pred, 5)
        coords.append(q)
        samples.append(obs)
    cap.release()
    raw = np.array(coords)
    # A short zero-phase filter removes subpixel noise while respecting camera acceleration.
    quad = smooth(raw, 0.79, axis=0, mode="nearest")
    quad[[0, -1]] = (quad[[0, -1]] + raw[[0, -1]] * 2) / 3
    errs = np.array([line_errors(q, fits) for q, fits in zip(quad, samples)])
    stats = np.percentile(errs, [50, 95, 99])
    print(
        idx,
        "abs. held-out edge distance px, median / p95 / p99",
        stats.round(3),
        "worst p95 frame",
        np.argmax(np.percentile(errs, 95, axis=1)),
    )
    print(quad[::20].round(1), quad[-1].round(1))
    print(
        "delta max",
        np.max(abs(np.diff(quad, axis=0))),
        "accel max",
        np.max(abs(np.diff(quad, n=2, axis=0))),
    )
    result = {
        "sourcePixels": [1280, 720],
        "quad": quad.round(5).tolist(),
        "edgeErrorPx": dict(zip(["median", "p95", "p99"], stats.tolist())),
        "samplesPerFrame": errs.shape[1],
    }
    (ROOT / f"media/{idx}.json").write_text(json.dumps(result, indent=None))


if __name__ == "__main__":
    import sys

    for idx in list(map(int, sys.argv[1:])) or list(GUESS):
        run(idx)
