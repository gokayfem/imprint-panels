"""Composite a display image onto one tracked frame and save a PNG."""

import argparse
import json
import os
from pathlib import Path

import cv2 as cv
import moderngl as gl
import numpy as np

from track import check_quad

VERTEX = """#version 330
void main() {
    vec2 p = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2);
    gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);
}
"""


def composite(frame, artwork, corners, gain=1.0):
    """Both images are uint8 BGR arrays in OpenCV row order."""
    if not np.isfinite(gain) or gain < 0:
        raise ValueError("Gain must be finite and nonnegative")
    transform = cv.getPerspectiveTransform(
        check_quad(corners).astype("f"), np.float32([[0, 0], [1, 0], [1, 1], [0, 1]])
    )
    backend = os.getenv("GL_BACKEND")
    ctx = gl.create_standalone_context(**({"backend": backend} if backend else {}))
    try:
        program = ctx.program(vertex_shader=VERTEX,
                              fragment_shader=Path(__file__).with_suffix(".glsl").read_text())
        program["pixelToScreen"].write(transform.T.astype("f").tobytes())
        program["gain"] = gain
        target = ctx.simple_framebuffer(frame.shape[1::-1])
        target.use()
        # BGR stays BGR because the shader processes channels independently.
        plate = ctx.texture(frame.shape[1::-1], 3, frame.tobytes())
        ink = ctx.texture(artwork.shape[1::-1], 3, artwork.tobytes())
        ink.repeat_x = ink.repeat_y = False
        ink.build_mipmaps()
        ink.filter = gl.LINEAR_MIPMAP_LINEAR, gl.LINEAR
        ink.anisotropy = min(8, ctx.max_anisotropy)
        plate.use(0)
        ink.use(1)
        program["plate"] = 0
        program["artwork"] = 1
        ctx.vertex_array(program, []).render(vertices=3)
        return np.frombuffer(target.read(components=3, alignment=1), np.uint8).reshape(frame.shape)
    finally:
        ctx.release()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("video")
    ap.add_argument("track", type=Path)
    ap.add_argument("artwork")
    ap.add_argument("out", type=Path)
    ap.add_argument("--frame", type=int, default=0)
    ap.add_argument("--gain", type=float, default=1.0)
    args = ap.parse_args()
    data = json.loads(args.track.read_text())
    if not 0 <= args.frame < len(data["quad"]):
        ap.error("Frame index outside track")
    if args.out.suffix.lower() != ".png" or args.out.exists():
        ap.error("Choose a new PNG output path")
    cap = cv.VideoCapture(args.video)
    try:
        if args.frame and not cap.set(cv.CAP_PROP_POS_FRAMES, args.frame):
            ap.error("Cannot seek to frame")
        ok, plate = cap.read()
    finally:
        cap.release()
    ink = cv.imread(args.artwork)
    if not ok or ink is None or list(plate.shape[1::-1]) != data["sourcePixels"]:
        ap.error("Check input files and track dimensions")
    image = composite(plate, ink, data["quad"][args.frame], args.gain)
    ok, png = cv.imencode(".png", image)
    if not ok:
        ap.error("PNG encoding failed")
    with args.out.open("xb") as stream:
        stream.write(png.tobytes())


if __name__ == "__main__":
    main()
