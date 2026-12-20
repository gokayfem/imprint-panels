"""Registration checks on the *decoded* product spots, with no per-frame offset search."""

import json

import cv2 as cv
import numpy as np

from render import PLANE, ROOT, WORK, C, H, Renderer, W, camera

cv.setNumThreads(4)


def areas():
    yield "Power label", (18, 138, 114, 166), 0
    yield "Start label", (868, 138, 990, 166), 0
    for i in range(4):
        y = round(95 + (i - 1.5) * 31)
        yield f"left {i + 1}", (138, y - 13, 241, y + 14), 0
        yield f"right {i + 1}", (422, y - 13, 518, y + 14), 0
    for i, (x, y) in enumerate(C["keys"]):
        yield f"key label {i + 1}", (x - 44, 148, x + 44, 177), 0
        yield f"key icon {i + 1}", (x - 12, y - 10, x + 12, y + 10), C["keySize"][2]
    yield "LED display", (557, 35, 847, 85), 0
    yield "Power symbol", (51, 72, 83, 104), C["power"][3]
    yield "Play and pause", (907, 73, 949, 103), C["start"][3]
    yield "Dial index", (288, 61, 302, 71), C["dial"][3]


def rectified(gray, aff, eye, bounds, z):
    x, y, u, v = bounds
    # Reproject each raised cap at its own height.
    corners = np.array([[x, y], [u, y], [u, v], [x, v]], float)
    virtual = corners + (corners - eye[:2]) * (z / (eye[2] - z))
    screen = cv.perspectiveTransform(virtual[None], aff)[0]
    w, h = (u - x) * 2, (v - y) * 2
    grid = np.float32([[0, 0], [w, 0], [w, h], [0, h]]) - 0.5
    mapping = cv.getPerspectiveTransform(screen.astype("f"), grid)
    return cv.warpPerspective(gray, mapping, (w, h), flags=cv.INTER_LINEAR)


def go(engine, lang):
    q = PLANE * 4 - 0.5
    plate = np.full((H * 4, W * 4, 3), [54, 56, 57], np.uint8)
    img = engine.frame(
        plate, q, np.array([W * 0.5, H * 0.5, 1e6]), (W * 4, H * 4), lang
    )
    cv.imwrite(str(WORK / f"qa/front{'' if lang == 'en' else '-tr'}.png"), img)
    img = cv.cvtColor(
        cv.resize(img, (2 * W, 2 * H), interpolation=cv.INTER_AREA), cv.COLOR_BGR2GRAY
    )
    ref = {
        name: cv.GaussianBlur(img[y * 2 : v * 2, x * 2 : u * 2], (5, 5), 0.74)
        for name, (x, y, u, v), z in areas()
    }
    cap = cv.VideoCapture(str(ROOT / f"output/Panel-v2-{lang.upper()}.mp4"))
    scores = {k: [] for k in ref}
    for idx in (12, 11):
        q, eyes = camera(idx)
        for points, eye in zip(q, eyes):
            ok, decoded = cap.read()
            if not ok or decoded.shape[:2] != (1440, 2560):
                raise ValueError(
                    f"Expected a 2560 × 1440 frame for {lang}. Run python src/film.py first."
                )
            gray = cv.cvtColor(decoded, cv.COLOR_BGR2GRAY)
            transform = cv.getPerspectiveTransform(
                PLANE, ((points + 0.5) * 2 - 0.5).astype("f")
            )
            for name, bounds, z in areas():
                patch = rectified(gray, transform, eye, bounds, z)
                scores[name].append(
                    float(cv.matchTemplate(patch, ref[name], cv.TM_CCOEFF_NORMED)[0, 0])
                )
    if cap.read()[0]:
        raise ValueError("Unexpected extra frames")
    cap.release()
    stats = {
        k: {
            "minimum": round(min(v), 4),
            "median": round(float(np.median(v)), 4),
            "worstFrame": int(np.argmin(v)),
        }
        for k, v in scores.items()
    }
    print(lang, len(scores), len(scores["LED display"]), json.dumps(stats, indent=1))
    return stats


if __name__ == "__main__":
    engine = Renderer()
    results = {lang: go(engine, lang) for lang in ["en", "tr"]}
    edge = {
        str(shot): json.loads((ROOT / f"media/{shot}.json").read_text())["edgeErrorPx"]
        for shot in [11, 12]
    }
    summary = {
        "sourceEdgeResidualPx": edge,
        "decodedFramesPerLocale": 240,
        "registeredPatchNCC": results,
    }
    (WORK / "verification.json").write_text(json.dumps(summary, indent=2))
    assert min(s["minimum"] for res in results.values() for s in res.values()) > 0.65, (
        "Inspect the lowest correlation area"
    )
