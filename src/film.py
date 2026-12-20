"""Render separate market versions and a synchronized top/bottom film."""

import argparse
import subprocess as sp
import wave

import cv2 as cv
import numpy as np

from render import PLANE, ROOT, WORK, Renderer, decode

HERO = (2560, 1440)
SPLIT = (1920, 1536)
VIDEO = ROOT / "output"
VIDEO.mkdir(exist_ok=True)
FPS = 24
cv.setNumThreads(4)


class Movie:
    def __init__(self, name, dim, audio):
        w, h = self.dim = dim
        self.writer = sp.Popen(
            [
                "ffmpeg",
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "bgr24",
                "-s",
                f"{w}x{h}",
                "-r",
                str(FPS),
                "-i",
                "pipe:0",
                "-i",
                str(audio),
                "-map",
                "0:v",
                "-map",
                "1:a",
                "-vf",
                "scale=in_range=full:out_range=tv:out_color_matrix=bt709,format=yuv420p",
                "-colorspace",
                "bt709",
                "-color_trc",
                "bt709",
                "-color_primaries",
                "bt709",
                "-c:v",
                "libx264",
                "-preset",
                "fast",
                "-threads",
                "5",
                "-crf",
                "13",
                "-g",
                "24",
                "-c:a",
                "aac",
                "-b:a",
                "192k",
                "-movflags",
                "+faststart",
                str(VIDEO / name),
            ],
            stdin=sp.PIPE,
        )

    def add(self, frame):
        assert frame.shape == (self.dim[1], self.dim[0], 3)
        self.writer.stdin.write(frame.tobytes())

    def close(self):
        self.writer.stdin.close()
        if self.writer.wait():
            raise RuntimeError("Encoder failed")


def sound(overlap):
    # Crossfade the actual drum ambience across the two camera angles.
    sr = 48000

    def clip(idx):
        out = sp.check_output(
            [
                "ffmpeg",
                "-v",
                "error",
                "-i",
                str(ROOT / f"media/{idx}.mp4"),
                "-vn",
                "-f",
                "f32le",
                "-ac",
                "2",
                "-ar",
                str(sr),
                "-",
            ]
        )
        return np.frombuffer(out, np.float32).reshape(-1, 2)[: 5 * sr]

    a = clip(12) * 2.9
    b = clip(11) * 1.12
    duration = 7 if overlap else 5
    t = np.arange(duration * sr)

    def extend(clip):
        if duration == 5:
            return clip
        u = t % (4 * sr)
        g = np.minimum(1.0, u / sr)
        # crossfade endpoints to hold a continuous low bed under the inserts
        tail = np.maximum(0.0, 1 - g) * (t >= 4 * sr)
        return (
            clip[u] * (1 - tail[:, None])
            + clip[np.minimum(5 * sr - 1, u + 4 * sr)] * tail[:, None]
        )

    a, b = extend(a), extend(b)
    audio = np.vstack([a, b])
    cross = sr // 4
    edge = len(a)
    t = np.linspace(0, np.pi / 2, 2 * cross)[:, None]
    audio[edge - cross : edge + cross] = np.vstack(
        [a[-cross:], a[-cross:][::-1]]
    ) * np.cos(t) + np.vstack([b[:cross][::-1], b[:cross]]) * np.sin(t)
    audio[:cross] *= np.linspace(0, 1, cross)[:, None]
    audio[-2 * cross :] *= np.linspace(1, 0, 2 * cross)[:, None]
    path = WORK / f"build/room{duration}.wav"
    with wave.open(str(path), "wb") as fp:
        fp.setparams((2, 2, sr, 0, "NONE", "not compressed"))
        fp.writeframes((np.clip(audio, -0.996, 0.996) * 32767).astype("<i2").tobytes())
    return path


def sample(im, rect):
    w, h = SPLIT[0], SPLIT[1] // 2
    x, y, span = rect
    s = im.shape[1] / 1280
    k = span * s / w
    m = np.float32(
        [
            [k, 0, (x + 0.5) * s - 0.5 - k * (w - 1) / 2],
            [0, k, (y + 0.5) * s - 0.5 - k * (h - 1) / 2],
        ]
    )
    return cv.warpAffine(
        im,
        m,
        (w, h),
        flags=cv.INTER_LINEAR | cv.WARP_INVERSE_MAP,
        borderMode=cv.BORDER_REPLICATE,
    )


def framebox(q, idx, macro):
    if not macro:
        mid = (q.max(0) + q.min(0)) / 2
        span = min(1278.0, max(np.ptp(q[:, 0]) * 1.14, 963.0))
        mid = np.clip(
            mid, [span / 2, span * 0.2], [1279.0 - span / 2, 719.0 - span * 0.2]
        )
        return *mid, span
    # Bound the detail using physical points on the panel, with a level image horizon.
    left, right = (526, 997) if idx == 12 else (126, 539)
    rect = np.float32([[left, 95], [right, 95], [left, 27], [right, 163]])
    mapping = cv.getPerspectiveTransform(PLANE, q.astype("f"))
    l, r, a, b = cv.perspectiveTransform(rect[None], mapping)[0]
    return (l[0] + r[0]) / 2, (a[1] + b[1]) * 0.5, float(r[0] - l[0])


def pair(renderer, im, q, e, idx, macro, glass):
    box = framebox(q, idx, macro)
    size = (SPLIT[0] * 2, SPLIT[1])

    def view(guide):
        layer = renderer.frame(im, q, e, size, guide=guide, rect=box, glass=glass)
        return cv.resize(layer, (SPLIT[0], SPLIT[1] // 2), interpolation=cv.INTER_AREA)

    top = view(True) if macro else sample(im, box)
    both = np.vstack([top, view(False)])
    both[SPLIT[1] // 2 - 2 : SPLIT[1] // 2 + 2] = [15, 16, 17]
    return both


def spotcheck(r):
    for idx, poses in [(12, [0, 48, 96, 119]), (11, [0, 36, 70, 119])]:
        for i, im, q, e, glass in decode(idx, poses):
            macro = (idx == 11 and i < 71) or (idx == 12 and i >= 48)
            both = pair(r, im, q, e, idx, macro, glass)
            cv.imwrite(
                str(WORK / f"qa/pair-{idx}-{i}.jpg"),
                cv.resize(both, (1000, 800), interpolation=cv.INTER_AREA),
                [cv.IMWRITE_JPEG_QUALITY, 95],
            )


def master(r, locale):
    clip = Movie(f"Panel-v2-{locale.upper()}.mp4", HERO, sound(False))
    for idx in [12, 11]:
        for i, im, q, e, glass in decode(idx):
            done = r.frame(im, q, e, (3840, 2160), lang=locale, glass=glass)
            frame = cv.resize(
                cv.GaussianBlur(done, (3, 3), 0.52), HERO, interpolation=cv.INTER_AREA
            )
            clip.add(frame)
            if i == 12 and idx == 11:
                cv.imwrite(str(VIDEO / f"Panel-v2-{locale.upper()}.png"), frame)
            if i % 40 == 0:
                print(locale, idx, i, flush=True)
    clip.close()


def comparison(r):
    clip = Movie("Panel-v2-Breakdown.mp4", SPLIT, sound(True))
    for idx, macro, s, stop in [
        (12, False, 0, 96),
        (12, True, 48, 120),
        (11, True, 0, 72),
        (11, False, 24, 120),
    ]:
        for i, im, q, e, glass in decode(idx, range(s, stop)):
            clip.add(pair(r, im, q, e, idx, macro, glass))
            if i % 40 == 0:
                print("split", idx, i, macro, flush=True)
    clip.close()


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("targets", nargs="*")
    opts = args.parse_args()
    r = Renderer()
    for target in opts.targets or ["en", "tr", "compare"]:
        if target == "compare":
            comparison(r)
        elif target == "check":
            spotcheck(r)
        elif target in ("en", "tr"):
            master(r, target)
        else:
            raise ValueError(target)
