"""Track the inner glass perimeter. Coordinates refer to pixel centers, starting at (0,0)."""

import argparse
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


def check_quad(corners):
    quad = np.asarray(corners, dtype=np.float64).reshape(4, 2)
    edges = np.roll(quad, -1, axis=0) - quad
    turns = edges[:, 0] * np.roll(edges[:, 1], -1) - edges[:, 1] * np.roll(edges[:, 0], -1)
    if not np.isfinite(quad).all() or not (turns > 0).all():
        raise ValueError("Use a convex clockwise quad: top left, top right, bottom right, bottom left")
    return quad


def track_video(video, corners, *, polarity="dark", initial=20, follow=11, refine=5):
    start = check_quad(corners)
    if polarity not in ("dark", "bright"):
        raise ValueError("Choose dark or bright glass")
    if not all(1 <= r <= 256 for r in (initial, follow, refine)):
        raise ValueError("Search radii must be between 1 and 256 pixels")
    cap = cv.VideoCapture(str(video))
    coords = []
    samples = []
    try:
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            size = bgr.shape[1::-1]
            if not coords:
                pixels = size
                if (start < 0).any() or (start > np.array(size) - 1).any():
                    raise ValueError("Starting corners must be inside the first frame")
            elif size != pixels:
                raise ValueError("Frame size changed during tracking")
            img = cv.cvtColor(bgr, cv.COLOR_BGR2GRAY).astype("f")
            if polarity == "bright":
                img = 255 - img
            pred = coords[-1].copy() if coords else start
            if len(coords) > 1:
                pred += np.clip(coords[-1] - coords[-2], -14, 14) * 0.91
            try:
                pred, _ = solve(img, check_quad(pred), initial if len(coords) < 2 else follow)
                q, obs = solve(img, check_quad(pred), refine)
                coords.append(check_quad(q))
            except (RuntimeError, ValueError) as exc:
                raise ValueError(f"Frame {len(coords)}: {exc}") from exc
            samples.append(obs)
    finally:
        cap.release()
    if not coords:
        raise ValueError(f"Cannot decode any frames from {video}")
    raw = np.array(coords)
    # A short zero-phase filter removes subpixel noise while respecting camera acceleration.
    quad = smooth(raw, 0.79, axis=0, mode="nearest")
    quad[[0, -1]] = (quad[[0, -1]] + raw[[0, -1]] * 2) / 3
    errs = np.array([line_errors(q, fits) for q, fits in zip(quad, samples)])
    stats = np.percentile(errs, [50, 95, 99])
    print(
        video,
        "abs. held-out edge distance px, median / p95 / p99",
        stats.round(3),
        "worst p95 frame",
        np.argmax(np.percentile(errs, 95, axis=1)),
    )
    print(quad[::20].round(1), quad[-1].round(1))
    print(
        "delta max",
        np.max(abs(np.diff(quad, axis=0)), initial=0),
        "accel max",
        np.max(abs(np.diff(quad, n=2, axis=0)), initial=0),
    )
    return {
        "sourcePixels": list(pixels),
        "quad": quad.round(5).tolist(),
        "edgeErrorPx": dict(zip(["median", "p95", "p99"], stats.tolist())),
        "samplesPerFrame": errs.shape[1],
    }


def run(idx):
    result = track_video(ROOT / f"media/{idx}.mp4", GUESS[idx])
    (ROOT / f"media/{idx}.json").write_text(json.dumps(result, allow_nan=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("shots", type=int, nargs="*", help="Bundled shot numbers (default: 11 12)")
    parser.add_argument("--video", type=Path)
    parser.add_argument("--corners", nargs=8, type=float, metavar="PX",
                        help="x y for top left, top right, bottom right, bottom left")
    parser.add_argument("--out", type=Path, help="New JSON file")
    parser.add_argument("--polarity", choices=["bright", "dark"], help="Glass relative to bezel (default: dark)")
    for name, default in [("initial", 20), ("follow", 11), ("refine", 5)]:
        parser.add_argument(f"--{name}", type=int, help=f"Search radius in pixels (default: {default})")
    args = vars(parser.parse_args())
    shots = args.pop("shots")
    options = {k: v for k, v in args.items() if v is not None}
    if not options:
        if any(idx not in GUESS for idx in shots):
            parser.error("Valid bundled shot numbers are 11 and 12")
        for idx in shots or GUESS:
            run(idx)
        return
    if shots or not {"video", "corners", "out"} <= options.keys():
        parser.error("Use --video, --corners and --out together without shot numbers")
    out = options.pop("out")
    if out.exists():
        parser.error(f"Output already exists: {out}")
    try:
        data = json.dumps(track_video(**options), allow_nan=False)
        with out.open("x") as stream:
            stream.write(data)
    except (ValueError, OSError, cv.error) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
