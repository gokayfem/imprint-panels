# Working with the panel renderer

Run all commands from the repository root after [installing the dependencies](../README.md#quick-start).

## How the controls stay together

1. Nano Banana 3 created two views of a washer with bare glass. Muse Video 2 animated each anchor for five seconds. The files in media preserve those exact takes. See generation.json for the prompts and model IDs. New model calls will produce different takes.
2. In src/track.py, sample contrast across each glass edge and fit four lines robustly. Their intersections locate the glass and clip its tint. The glass stays fully visible, so this example needs no segmentation or generated depth map.
3. The panel uses one coordinate system from the top left of the glass. Width is 1000 units and height is 190. The print consists of glyph outlines, LEDs and secondary marks. The Imprint winding and coverage shaders bake these into the red, green and blue channels of an 8000 × 1520 texture. Mipmapping and anisotropic sampling keep the projected edges stable.
4. The shader in src/panel.glsl traces rays against six rounded solids. The button pictograms and dial index live on the caps. Printed legends and display segments stay on the glass. The active program determines both the indicator and the pointer angle. The shader adds contact shadows, fluting, metallic reflections and light from the display.
5. The pose fit in src/inclination.py uses the side seam of the lid, upright cabinet edges and glass corners. The top, cabinet and inclined glass have separate planes. The virtual camera for each frame uses a smooth yaw, pitch and roll curve. Both shots share one angle for the upper face. Printing and raised surfaces use that same projection. The estimated tilt also rotates the studio lighting into panel space. The hero views shade at 3840 × 2160 before filtering to 1440p. The original background has 720p detail. The breakdown renders its close-ups independently with two samples per axis.

## Set the angle of the control face

The example fit estimates a 10.19° backward lean from vertical. It assumes a planar face, a square cabinet, centered principal point and one effective focal length per shot. The AI footage changes shape slightly. The fitted dimensions and lenses are approximate. Camera solutions and errors are stored in media/pose.json. The older viewing angles and shader in baseline are only used by src/compare.py.

Run `python src/inclination.py --detect` to extract the cabinet and lid again and refit. The fitting script reads the existing glass track. The seam and cabinet detector uses the framing and corner order of these two shots. For a product with a measured angle, use `python src/inclination.py --rake 10`, replacing 10 with the specified angle in degrees. A vertical control face uses 0. This fixes the angle while solving both camera paths again. Then run the render commands. The original baseline is specific to these two clips. Use `python src/compare.py` with the original footage. Its output matches both crops in space and time.

## Adapt a model or market

Request the approved panel drawing or outlined vector artwork, copy deck, lit and unlit screen states, and measured positions and heights or CAD of every actuator. Include front and oblique reference photos for material and silhouette review. Use a scale of 1000 divided by the physical glass width for all dimensions, including height and button projection.

| File | What changes |
| --- | --- |
| panel.json | Shared assembly, English labels, values, active program and key order |
| tr.json | Turkish overrides for the printed labels |
| src/art.py | Vector label placement, LED segments and font size |
| src/outline.py | Font file mapping for reauthoring the artwork |
| src/panel.glsl | Profiles, icons, switch shapes, materials and lighting |
| src/track.py | Initial glass corners in input pixels, clockwise from upper left |
| src/inclination.py | Cabinet and lid observations, camera calibration and backward tilt |
| src/render.py | Rigid panel projection and glass mask |
| src/film.py | Shot order, crops, frame counts, audio and delivery format |
| src/check.py | Inspection windows for the current physical layout |

Circular components are specified as [center X, center Y, radius, height]. Keys use center coordinates plus shared width, height and protrusion. Display dimensions use [left, top, width, height]. For a substantially different product, update the shader primitives, artwork layout, crop bounds and inspection regions together. A curved remote or a handle that crosses the face needs its own surface and occlusion model.

To change the sample layout or labels, edit the JSON and rebuild the separations. This optional step uses the installed macOS Helvetica Neue Medium. Set `PANEL_FONT` to the path of a local TTF or OTF file to use another typeface. Set `PANEL_FONT_INDEX` for a collection. Confirm that the chosen font covers the full label set, including Turkish characters, the degree sign, the en dash and the prime mark. Check the glyph widths in both languages. You can also export the approved artwork directly into the three-channel PNGs at the documented dimensions and skip art.py. Check the art, state and control geometry together before recording a revision.

```sh
python src/art.py
python src/lock.py
python src/film.py
python src/check.py
```

The revision check stops rendering when tracked design files differ from assets/panel.lock.json. Recording a revision only records file hashes. Have the manufacturer compare the result to their source. The example has one fixed operating state, with no button press, hand occlusion or changing countdown.

For a new take, start with a 1280 × 720, 24 fps, five-second H.264 clip with a stereo audio track, use a clean rectangular surface and set the first frame corners. Run `python src/track.py` to replace the track files, then run `python src/inclination.py --detect` to update pose and lens estimates. Inspect every view and reject takes that deform the appliance or obscure the boundary. For existing controls or foreground hands, clean the underlying panel and supply a separately tracked foreground matte.

The example layout is fixed to two banks of four programs, a rotary dial, three option keys, power and start. The two named shots and their edits are hard-coded. Check `src/film.py` before changing input resolution, frame count or the number of camera moves. Update the inspection windows and regression tests when changing the physical design.

## Verification

The angle solver excludes every fifth frame from orientation residuals. For these frames, tracked center and scale are still used. Shot 12 shows 16 held-out seams with median angular error 1.23°. Shot 11 shows 18 with median error 0.39°. Median distances from projected rigid corners to tracked glass corners are 1.34 and 1.92 input pixels respectively. The visible seam becomes too short for reliable detection near a head-on view. In these frames, the fit uses the remaining observations and continuity of the camera path.

The tracking check holds out 50 normal samples on each edge from the line fit. Median absolute distances for shots 11 and 12 are 0.081 and 0.106 source pixels. The 95th percentiles are 0.409 and 0.816 pixels. These measure how well the fitted perimeter follows visible edges.

The decoded video check rectifies 20 regions at their own surface heights in all 240 frames of each market version. It compares them with a filtered front-view rendering at the expected location, with no search for a better match. See the [reference measurements](../verification.json) and the new run in `work/verification.json` for normalized correlation, including the lowest score and its zero-based frame index. The weaker matches occur around moving reflections. This is a consistency test of this render. It cannot certify physical dimensions, correct translations, or correspondence to a manufacturer drawing.
