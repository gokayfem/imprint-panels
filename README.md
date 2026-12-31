# Imprint Panels

Render the same buttons, dial, display and small print on a moving appliance across camera angles and languages. This example starts with two AI-generated shots of a blank washer and builds the controls in GLSL.

[![A washer with a machined dial, three option keys, LED display and printed program names](docs/washer.jpg)](https://github.com/gokayfem/imprint-panels/releases/tag/v0.1.0)

**[Watch the breakdown](https://v3b.fal.media/files/b/0ab725aa/zVw7uzyIfABHVRMnsyYdQ_Panel-v2-Breakdown.mp4)** · [English](https://v3b.fal.media/files/b/0ab725aa/xNF5DpRr_ZzzAaS3SUtJb_Panel-v2-EN.mp4) · [Türkçe](https://v3b.fal.media/files/b/0ab725aa/vtyXlhFYZu2DfGU8M43H9_Panel-v2-TR.mp4) · [Tilt comparison](https://v3b.fal.media/files/b/0ab725aa/9sUqHbxfHBhe5ifDTk2rJ_Panel-v2-Inclination.mp4) · [Download the four films](https://github.com/gokayfem/imprint-panels/releases/tag/v0.1.0)

## Quick start

Use Python 3.12 and an OpenGL 3.3 context with an 8192-pixel texture limit or higher. For the films, install FFmpeg with libx264 and AAC. The included clips, camera tracks and baked print let you render locally without generation calls, credentials or font files.

```sh
git clone https://github.com/gokayfem/imprint-panels.git
cd imprint-panels
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python src/preview.py
```

Open `output/preview-12-030-en.png`. On a headless Linux machine with EGL and Mesa, set `export GL_BACKEND=egl` before rendering. Use `export LIBGL_ALWAYS_SOFTWARE=1` for the Mesa software renderer.

| Command | Result |
| --- | --- |
| `python src/preview.py --shot 11 --frame 75 --lang tr` | One Turkish frame from the other angle |
| `python src/preview.py --guide` | A frame with the underlying geometry |
| `python src/film.py en` | 10-second English film at 2560 × 1440 |
| `python src/film.py tr` | The same edit with Turkish labels |
| `python src/film.py compare` | 14-second top/bottom breakdown |
| `python src/compare.py` | Original and corrected camera models in a synchronized close-up |

Each command replaces its own output. Run `python src/film.py` without arguments for the two market versions and the breakdown.

## Track a flat screen in your own footage

Pick four pixel centers on the **glass edge** in the first frame. Start at top left and go clockwise. The origin is the top left of the decoded image. Replace the example coordinates with your own.

```sh
python src/track.py --video camera.mp4 --corners 100 210 610 208 615 480 102 486 \
  --out camera.json --polarity dark --initial 8 --follow 8 --refine 3
python src/screen.py camera.mp4 camera.json display.png frame.png --frame 0 --gain 0.7
```

Use `bright` if the glass is lighter than the bezel. The initial search covers the first two frames. Later frames use the follow radius around the motion prediction. Refinement runs on every frame. Keep the search narrow enough to miss the outer housing. Increase it if the edge moves outside the window. Tracking requires four visible, straight, high-contrast edges. Inspect frames even when the held-out error is small, since a nearby edge can also fit well.

The JSON stores the decoded width and height, one clockwise quad per frame and held-out edge errors in pixels. The bundled `python src/track.py 11 12` command still regenerates the original tracks. Custom output paths must be new.

The [screen shader](src/screen.glsl) projects an opaque image onto blank glass, with mipmaps and additive light to preserve reflections. Black artwork leaves the surface visible. This approximation cannot erase an existing UI or follow curved surfaces. The command exports one PNG. The washer renderer and its calibrated geometry remain separate.

On Linux with Mesa and EGL, set `GL_BACKEND=egl LIBGL_ALWAYS_SOFTWARE=1` before the rendering command to use software OpenGL. Tracking alone needs no graphics context.

Based on [Bkitay's notes on tracking a camera display](https://github.com/gokayfem/imprint-panels/issues/1).

## Why the tilt matters

Tracking a rectangle is enough to place ink on glass. A raised button also needs a surface normal and a height. When the camera drops, the exposed edge of the dial changes. Watch seconds 8–10 of the [comparison](https://v3b.fal.media/files/b/0ab725aa/9sUqHbxfHBhe5ifDTk2rJ_Panel-v2-Inclination.mp4). The original render is above the corrected one.

[The pose solver](src/inclination.py) fits the glass corners, cabinet uprights and lid seam across both shots. It estimates a **10.19° backward lean** for this particular generated panel. To set a measured angle, run `python src/inclination.py --rake 10` with the desired degrees from vertical, then render again. This replaces the saved camera solution.

[The fragment shader](src/panel.glsl) projects the lettering onto the glass and traces the six controls as rounded solids. Icons follow their caps. The dial pointer and illuminated program share a selection in [panel.json](panel.json). [tr.json](tr.json) changes only the printed words.

[![Top view of dial geometry aligned with the finished metal dial and program labels below](docs/detail.jpg)](docs/pipeline.md)

## Adapt and verify

The [pipeline guide](docs/pipeline.md) covers artwork, font selection, physical dimensions, tracking, calibration and verification. Start with the manufacturer's approved artwork, measured positions, tilt and control heights. The example is a fictional washer with a fixed display state. New layouts, hands crossing the controls or curved surfaces need additional geometry or masking.

```sh
python -m unittest discover -s tests -v
python src/film.py
python src/check.py
```

The tests cover both languages, tracking, file revisions and tilt. The last command decodes both finished films, checks 20 regions in every frame against a front view, and writes `work/verification.json`. Compare with the [reference results](verification.json). The checks measure visual consistency. Product approval and translation review still require source artwork.

## Credits and license

The outline rasterizer builds on [Imprint GLSL](https://github.com/gokayfem/imprint-glsl). The example uses Nano Banana 3 anchor images and Muse Video 2 source clips. See [generation.json](generation.json) for the prompts and settings.

The code, shaders and documentation are available under the [MIT License](LICENSE). The AI-generated example media and rendered artwork are included for demonstration. No font files are bundled.

## Citation

If you use this repository in your work, please cite it using the BibTeX below or the [citation metadata](CITATION.cff). Please also cite any third-party work you use.

Repository maintained by [Gökay Aydoğan](https://www.researchgate.net/profile/Goekay-Aydogan-2) at [fal.ai](https://fal.ai) ([ORCID](https://orcid.org/0000-0002-2343-9433) · [gokay@fal.ai](mailto:gokay@fal.ai)).

<details>
<summary>📚 <i>BibTeX</i></summary>

```bibtex
@misc{aydogan2026imprintpanels,
  author       = {Gökay Aydoğan},
  title        = {{Imprint Panels}},
  year         = {2026},
  howpublished = {\url{https://github.com/gokayfem/imprint-panels}},
  note         = {GitHub repository, fal.ai},
  url          = {https://github.com/gokayfem/imprint-panels}
}
```

</details>
