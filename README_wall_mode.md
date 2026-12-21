# PV Fault Lab – Physical wall mode (revision 2, PVLAB_COMPATIBILITY)

`app.py` and `engine.py` are unchanged. Wall mode is an extra Streamlit page (`pages/2_Physical_Wall.py`) plus `wall_lab.py`.

## Display profile
- Full wall size (m), measured **visible raster viewport** on the wall (left, top, width, height in m),
  source resolution, and measured **px/cm for X and Y** (independent).
- Mapping: `px = round(cm × px/cm)` per axis; `wall_m = viewport_left/top + px / (100 × px/cm)`.
  The mapping is never taken from the wall's outer size.
- Status: `consistent`, `provisional` (viewport not measured / values marked provisional) or `conflict`
  (px/cm imply a raster that does not match the viewport or the wall). Only `consistent` is commissioned.
- Campus default (3.9 / 6.9833 px/cm) implies a 13.785 × 2.474 m raster, wider than the 13.30 m wall → **conflict**.
  Remeasure on campus with the calibration pattern, enter the values, save the profile.

## Tag
AprilTag 36h11 ID 0. Black square = round(cm × px/cm) per axis (60 cm → 234 × 419 px on the provisional profile);
white margin is its own physical input (cm), scaled per axis. Nearest-neighbour only, pure black/white.
Validation decodes it after resampling to equal physical pitch and checks the decoder's corners.
Corners are stored in decoder order (with app.py's bit pattern the decoder reads the tag as rotated 180°).

## Panels and layout
Panel size in cm, landscape or portrait, cell grid (default 79 × 40 cm, 6 × 12 cells → 308 × 279 px).
Real-farm module size is kept as separate metadata. Layouts that do not fit are refused with the maximum that fits;
clip mode `crop` keeps edge panels as partial (visible polygon, visibility fraction, full intended geometry).

## Export (two zips per scene)
- `<scene>_live.zip`: `screen.png` (clean raster), `thermal.png`, `live_geometry.json`, `manifest.json`.
  live_geometry holds only camera-visible config: px/cm, viewport, marker family/id/size/corners, nominal panel size,
  orientation, cell grid, palette, scene id, screen sha256. No modules, faults, counts or routes.
- `<scene>_full.zip`: the above plus `scenario.json`, `annotations.json` (with the `display` block),
  and `evaluation/` (annotated.png, modules.csv, faults.csv, YOLO labels for screen and thermal, classes.txt,
  validation.json). An empty label file is valid for a healthy scene.
- `manifest.json` lists sha256 of every file. `rgb.jpg` is not produced in wall mode.
- Export is refused if a geometry check fails; with a non-consistent calibration it needs
  "allow provisional" and every file is marked `commissioned: false`.

## Standard scenarios
`py make_wall_scenarios.py` → `wall_scenarios\`:
01 basic 12 panels (Diode ×2, Debris ×2), 02 continuous rows, 03 separated blocks, 04 unequal rows,
05 healthy control, 06 partial edge panels (crop mode).
