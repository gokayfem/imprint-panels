"""Vector artwork of the fixed panel. RGB channels separate enamel, LED and secondary etching."""

import json
import os
from pathlib import Path

import cv2
import moderngl as gl
import numpy as np

from outline import Die, glyph

ROOT = Path(__file__).resolve().parents[1]


def positions(c):
    dx, dy, r, _ = c["dial"]
    for bank, programs in enumerate(c["programs"]):
        side = bank * 2 - 1
        for i, name in enumerate(programs):
            v = (i - 1.5) * 31
            u = side * np.sqrt((r + 21) ** 2 - v * v)
            yield (
                [bank, i],
                name,
                np.array([dx + u, dy + v]),
                np.array([dx + side * 95, dy + v]),
                np.array([u, v]) / (r + 21),
            )


def label(d, name, x, y, cap, align=0.5, ch=0):
    lines = [l for c in name for l in glyph("label", c)[0]]
    total = np.vstack(lines)
    size = cap / np.max(np.vstack(glyph("label", "H")[0])[:, 1])
    top = y + cap / 2 - total[:, 1].max() * size
    d.text(
        name,
        x,
        top,
        None,
        np.ptp(total[:, 1]) * size,
        font="label",
        space=0.009,
        ch=ch,
        align=align,
    )


def digits(d, string, cx, cy, h):
    """Chamfered segments share one registration with the printed legends."""
    table = [
        "abcdef",
        "bc",
        "abged",
        "abcdg",
        "bcfg",
        "afgcd",
        "afgecd",
        "abc",
        "abcdefg",
        "abcdfg",
    ]
    segs = {
        "a": (0, 0, 0),
        "b": (0.5, 0, 1),
        "c": (0.5, 0.5, 1),
        "d": (0, 1, 0),
        "e": (0, 0.5, 1),
        "f": (0, 0, 1),
        "g": (0, 0.5, 0),
    }
    widths = [0.27 if c == ":" else 0.68 for c in string]
    x = cx - sum(widths) * h * 0.5
    for char, width in zip(string, widths):
        if char == ":":
            for dv in [-0.175, 0.175]:
                d.circle(x + width * 0.5 * h, cy + dv * h, 0.053 * h, 1)
        else:
            for k, (a, b, v) in segs.items():
                verts = np.array(
                    [
                        [0.013, 0],
                        [0.065, -0.05],
                        [0.435, -0.05],
                        [0.487, 0],
                        [0.435, 0.05],
                        [0.065, 0.05],
                    ]
                )
                if v:
                    verts = verts[:, ::-1]
                # Dim unlit segments are rendered into blue.
                d.poly(
                    (verts + [a + 0.09, b - 0.5]) * h + [x, cy],
                    1 if k in table[int(char)] else 2,
                )
        x += width * h


def make(c):
    d = Die(*c["size"])
    d.box(c["divider"] - 0.42, 36, 0.84, 118, 2)
    for index, name, pt, loc, unit in positions(c):
        label(d, name, *loc, 13.25, 1 - index[0])
        a = 2.7 if index == c["active"] else 1.65
        d.circle(*pt, a, 1 if index == c["active"] else 2)
    for key, name in zip(["power", "start"], c["buttonLabels"]):
        label(d, name, c[key][0], 151, 11.3)
    for (x, y), name in zip(c["keys"], c["keyLabels"]):
        label(d, name, x, 161, 11.2)
    # LED controller
    _, b, _, h = c["display"]
    y = b + h / 2
    for i, ((x, _), s, u) in enumerate(zip(c["keys"], c["values"], c["units"])):
        center = x - [7, 12, 0][i]
        height = [25, 22.75, 32][i]
        digits(d, s, center, y, height)
        if u:
            label(d, u, x + [22, 34][i], y - [8, 7][i], 9.2, 0.5, 1)
        if i:
            d.box((c["keys"][i - 1][0] + x) * 0.5 - 0.4, y - 16, 0.8, 32, 2)
    return d


if __name__ == "__main__":
    cfg = json.loads((ROOT / "panel.json").read_text())
    ctx = gl.create_standalone_context(
        require=330,
        **({"backend": os.environ["GL_BACKEND"]} if "GL_BACKEND" in os.environ else {}),
    )
    for suffix in ["", "-tr"]:
        if suffix:
            cfg.update(json.loads((ROOT / "tr.json").read_text()))
        t = make(cfg).bake(ctx, 8)
        px = np.frombuffer(t.read(), np.uint8).reshape(t.height, t.width, 4)
        if not cv2.imwrite(
            str(ROOT / f"assets/print{suffix}.png"),
            cv2.cvtColor(px, cv2.COLOR_RGBA2BGR),
        ):
            raise OSError(f"Could not write print{suffix}.png")
        print(t.size, ctx.info["GL_RENDERER"])
        t.release()
