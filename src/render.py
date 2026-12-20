"""Render the fixed control assembly from the moving viewpoint."""

import json
import os
from pathlib import Path

import cv2 as cv
import moderngl as gl
import numpy as np

from art import positions
from lock import check

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
WORK = Path(os.getenv("PWORK", ROOT / "work"))
for sub in ["qa", "build"]:
    (WORK / sub).mkdir(exist_ok=True, parents=True)
C = json.loads((ROOT / "panel.json").read_text())
W, H = C["size"]
PLANE = np.float32([[0, 0], [W, 0], [W, H], [0, H]])


POSE = json.loads((ROOT / "media/pose.json").read_text())


def camera(idx):
    shot = POSE["shots"][str(idx)]
    return np.asarray(shot["projected"]), np.asarray(shot["eye"])


class Renderer:
    def __init__(self, baseline=False, context=None):
        check()
        ctx = context or gl.create_standalone_context(
            require=330,
            **(
                {"backend": os.environ["GL_BACKEND"]}
                if "GL_BACKEND" in os.environ
                else {}
            ),
        )
        self.ctx = ctx
        prog = self.prog = ctx.program(
            vertex_shader=(HERE / "screen.vert").read_text(),
            fragment_shader=(
                (ROOT / "baseline/v1.glsl") if baseline else (HERE / "panel.glsl")
            ).read_text(),
        )
        self.mesh = ctx.vertex_array(prog, [])
        self.size = None
        self.plate = None
        self.print = self.upload(cv.imread(str(ROOT / "assets/print.png")))
        self.inks = {
            "en": self.print,
            "tr": self.upload(cv.imread(str(ROOT / "assets/print-tr.png"))),
        }
        for tex in self.inks.values():
            tex.build_mipmaps()
            tex.filter = (gl.LINEAR_MIPMAP_LINEAR, gl.LINEAR)
            tex.anisotropy = min(8.0, ctx.max_anisotropy)
        if "rake" in prog:
            prog["rake"].value = float(np.deg2rad(POSE["rakeDegrees"]))
        prog["plate"].value = 0
        prog["separations"].value = 1
        for k in ["dial", "power", "start", "display", "size", "keySize"]:
            prog[k].value = C[k]
        prog["keys"].write(np.float32(C["keys"]).tobytes())
        prog["axis"].value = next(
            u.tolist() for a, n, i, l, u in positions(C) if a == C["active"]
        )

    def upload(self, im, tex=None):
        size = (im.shape[1], im.shape[0])
        if tex is None or tex.size != size:
            if tex is not None:
                tex.release()
            tex = self.ctx.texture(size, 3)
            tex.repeat_x = tex.repeat_y = False
            tex.filter = (gl.LINEAR, gl.LINEAR)
        tex.write(cv.cvtColor(im, cv.COLOR_BGR2RGB).tobytes())
        return tex

    def frame(self, im, q, eye, size, lang="en", guide=False, rect=None, glass=None):
        if self.size != size:
            if self.size:
                self.fb.release()
                self.out.release()
            self.out = self.ctx.texture(size, 4)
            self.fb = self.ctx.framebuffer([self.out])
            self.size = size
        self.fb.use()
        self.plate = self.upload(im, self.plate)
        self.plate.use(0)
        self.inks[lang].use(1)
        self.prog["guide"].value = guide
        mat = cv.getPerspectiveTransform(q.astype("f"), PLANE)
        self.prog["toPanel"].write(np.float32(mat.T).tobytes())
        # Only the glass tint is clipped at the observed perimeter. Use a
        # single rigid 3D projection for both print and relief.
        mask = (
            cv.getPerspectiveTransform(glass.astype("f"), PLANE)
            if glass is not None
            else mat
        )
        if "toGlass" in self.prog:
            self.prog["toGlass"].write(np.float32(mask.T).tobytes())
        self.prog["eye"].value = eye.tolist()
        if rect is None:
            self.prog["pixelScale"].value = (
                im.shape[1] / size[0],
                im.shape[0] / size[1],
            )
            self.prog["origin"].value = (0.0, 0.0)
        else:
            x, y, w = rect
            self.prog["pixelScale"].value = (w / size[0], w / size[0])
            self.prog["origin"].value = (
                x + 0.5 - w / 2,
                y + 0.5 - w * size[1] / size[0] / 2,
            )
        self.mesh.render(vertices=3)
        px = np.frombuffer(self.fb.read(components=4), np.uint8).reshape(
            size[1], size[0], 4
        )
        return cv.cvtColor(px, cv.COLOR_RGBA2BGR)


def decode(idx, sel=None):
    cap = cv.VideoCapture(str(ROOT / f"media/{idx}.mp4"))
    q, e = camera(idx)
    glass = np.array(json.loads((ROOT / f"media/{idx}.json").read_text())["quad"])
    for i in range(len(q)):
        if not cap.grab():
            raise RuntimeError(f"Missing frame {i} in media/{idx}.mp4")
        if sel is not None and i not in sel:
            continue
        ok, bgr = cap.retrieve()
        if not ok:
            raise ValueError(i)
        yield i, bgr, q[i], e[i], glass[i]
    cap.release()


def preview(render):
    q = PLANE * 4 + np.float32([-0.5, -0.5])
    plate = np.full((H * 4, W * 4, 3), [54, 56, 57], np.uint8)
    ref = render.frame(plate, q, np.array([W * 0.5, H * 0.5, 1e6]), (W * 4, H * 4))
    cv.imwrite(str(WORK / "qa/front-full.png"), ref)
    cv.imwrite(
        str(WORK / "qa/front.png"),
        cv.resize(ref, (1500, 285), interpolation=cv.INTER_AREA),
    )
    for idx in [12, 11]:
        for i, im, q, e, glass in decode(idx, [0, 47, 91, 119]):
            out = render.frame(im, q, e, (3840, 2160), glass=glass)
            print(idx, i, e.round(1))
            lo, hi = (q.min(0) * 3 - 54).astype(int), (q.max(0) * 3 + 54).astype(int)
            crop = out[lo[1] : hi[1], lo[0] : hi[0]]
            cv.imwrite(
                str(WORK / f"qa/{idx}-{i}.png"),
                cv.resize(crop, None, fx=0.48, fy=0.48, interpolation=cv.INTER_AREA),
            )
            cv.imwrite(
                str(WORK / f"qa/full-{idx}-{i}.jpg"),
                cv.resize(out, (1280, 720), interpolation=cv.INTER_AREA),
                [cv.IMWRITE_JPEG_QUALITY, 96],
            )


if __name__ == "__main__":
    preview(Renderer())
