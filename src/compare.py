"""Same lens crop from the original render and revised rake model."""

import json
import sys

import cv2 as cv
import numpy as np

from film import Movie, framebox, sound
from render import ROOT, WORK, Renderer, decode

SINGLE = (1440, 900)


def compare(test):
    current = Renderer()
    original = Renderer(baseline=True, context=current.ctx)
    original_eye = json.loads((ROOT / "baseline/eye.json").read_text())
    if not test:
        movie = Movie("Panel-v2-Inclination.mp4", (1440, 1800), sound(False))
    for idx in (12, 11):
        for i, im, q, e, glass in decode(idx, [0, 48, 75, 119] if test else None):
            x, y, w = framebox(q, 11, True)
            box = (x, y - w * 0.028, w)
            shape = tuple(x * 2 for x in SINGLE)
            old = original.frame(
                im, glass, np.array(original_eye[str(idx)][i]), shape, rect=box
            )
            new = current.frame(im, q, e, shape, rect=box, glass=glass)
            result = np.vstack(
                [
                    cv.resize(img, SINGLE, interpolation=cv.INTER_AREA)
                    for img in (old, new)
                ]
            )
            result[898:902] = [13, 14, 15]
            if test:
                cv.imwrite(
                    str(WORK / f"qa/tilt-{idx}-{i}.jpg"),
                    cv.resize(result, (760, 950), interpolation=cv.INTER_AREA),
                    [1, 96],
                )
            else:
                movie.add(result)
    if not test:
        movie.close()


if __name__ == "__main__":
    compare("--test" in sys.argv)
