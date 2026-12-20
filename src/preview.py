"""Render one source frame with no encoder, font files or API keys."""

import argparse

import cv2 as cv
import numpy as np

from render import ROOT, Renderer, decode


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shot", choices=[11, 12], type=int, default=12)
    parser.add_argument(
        "--frame", type=int, default=30, help="Zero-based frame (0–119)"
    )
    parser.add_argument("--lang", choices=["en", "tr"], default="en")
    parser.add_argument(
        "--guide", action="store_true", help="Draw the control geometry"
    )
    opts = parser.parse_args()
    if not 0 <= opts.frame < 120:
        parser.error("frame must be between 0 and 119")
    renderer = Renderer()
    i, image, quad, eye, glass = next(decode(opts.shot, [opts.frame]))
    output = renderer.frame(
        image, quad, eye, (2560, 1440), lang=opts.lang, guide=opts.guide, glass=glass
    )
    # A shader that compiles but displays a blank panel should fail the smoke test.
    delta = cv.absdiff(
        cv.resize(output, (1280, 720), interpolation=cv.INTER_AREA), image
    )
    mask = np.zeros(image.shape[:2], dtype=np.uint8)
    cv.fillConvexPoly(mask, np.rint(glass).astype(np.int32), 1)
    if np.sum((delta.max(axis=2) > 75) & (mask > 0)) < 1000:
        raise RuntimeError("No recognizable control layer in the render")
    folder = ROOT / "output"
    folder.mkdir(exist_ok=True)
    suffix = "-guide" if opts.guide else ""
    dest = folder / f"preview-{opts.shot}-{i:03d}-{opts.lang}{suffix}.png"
    if not cv.imwrite(str(dest), output):
        raise OSError(dest)
    print(dest.relative_to(ROOT), renderer.ctx.info["GL_RENDERER"])


if __name__ == "__main__":
    main()
