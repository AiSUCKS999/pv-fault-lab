"""
PV Fault Lab - physical wall mode, compatibility revision 2 (core, no UI).

Lays out a PV farm at a stated PHYSICAL size on a calibrated display, renders it with the existing PV Fault Lab
thermal engine (same textures, same nine fault classes), adds an exact AprilTag 36h11, and exports two archives:

  <scene>_live.zip   what a live inspection system may see:  screen.png, live_geometry.json, manifest.json
  <scene>_full.zip   the v2 shape plus evaluation data:      screen.png, thermal.png, scenario.json, annotations.json,
                     live_geometry.json, manifest.json, evaluation/{annotated.png, modules.csv, faults.csv,
                     labels_screen.txt, labels_thermal.txt, validation.json}

Physical mapping (independent axes):
  source_px = round(cm * px_per_cm)            per axis
  wall_x_m  = viewport_left_m + x_px / (100 * px_per_cm_x)
  wall_y_m  = viewport_top_m  + y_px / (100 * px_per_cm_y)

The display profile holds the full wall size, the MEASURED visible raster viewport on the wall, the output
resolution and the MEASURED px/cm per axis. If these disagree, the calibration is "conflict": the scene can still be
rendered for testing, but it is marked not commissioned and export needs allow_provisional=True.
app.py and engine.py are not changed; engine.py is only imported.
"""
import copy
import csv
import datetime as _dt
import hashlib
import io
import json
import os
import types
import zipfile

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ENGINE_PY = os.path.join(HERE, "engine.py")
PROFILES_JSON = os.path.join(HERE, "wall_profiles.json")
VERSION = "pvlab-wall 2.0"
EXPORT_FORMAT = "pvlab-export v3 (v2 shape + display, live_geometry, evaluation section)"

# AprilTag 36h11, ID 0 (same bits as app.py): 10 x 10 cells = 8 x 8 black square with its data + 1-cell white ring
TAG36H11_ID0 = np.array([
    [1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
    [1, 0, 0, 0, 0, 0, 0, 0, 0, 1],
    [1, 0, 1, 1, 0, 1, 0, 1, 0, 1],
    [1, 0, 0, 1, 1, 1, 0, 1, 0, 1],
    [1, 0, 0, 1, 1, 0, 0, 0, 0, 1],
    [1, 0, 1, 0, 1, 0, 0, 0, 0, 1],
    [1, 0, 0, 1, 0, 1, 1, 0, 0, 1],
    [1, 0, 0, 0, 0, 1, 0, 0, 0, 1],
    [1, 0, 0, 0, 0, 0, 0, 0, 0, 1],
    [1, 1, 1, 1, 1, 1, 1, 1, 1, 1]], np.uint8)
BLACK = TAG36H11_ID0[1:9, 1:9]                       # the 8 x 8 black square (border + data), 1 = white

# ---------------------------------------------------------------- display profiles
DEFAULT_PROFILES = {
    "Campus LED wall (provisional)": dict(
        res_px=[5376, 1728], wall_size_m=[13.30, 5.87], viewport_m=None,
        px_per_cm=[3.9, 6.9833],
        source="provisional empirical values from an earlier viewing setup; remeasure on campus",
        settings="source 5376 x 1728, display processor and player full screen as during the measurement",
        note="Measure the visible raster viewport (left, top, width, height) and px/cm with the calibration pattern "
             "under identical processor, source resolution and player settings."),
    "Home monitor 24in FHD": dict(
        res_px=[1920, 1080], wall_size_m=[0.531, 0.299], viewport_m=[0.0, 0.0, 0.531, 0.299],
        px_per_cm=[36.16, 36.12], source="from screen size", settings="1920 x 1080, 100 % scaling, full screen",
        note="Check with the calibration pattern and a ruler."),
    "Home monitor 27in QHD": dict(
        res_px=[2560, 1440], wall_size_m=[0.597, 0.336], viewport_m=[0.0, 0.0, 0.597, 0.336],
        px_per_cm=[42.88, 42.86], source="from screen size", settings="2560 x 1440, 100 % scaling, full screen",
        note="Check with the calibration pattern and a ruler."),
    "Laptop 15.6in FHD": dict(
        res_px=[1920, 1080], wall_size_m=[0.344, 0.194], viewport_m=[0.0, 0.0, 0.344, 0.194],
        px_per_cm=[55.81, 55.67], source="from screen size", settings="1920 x 1080, 100 % scaling, full screen",
        note="Check with the calibration pattern and a ruler."),
}


def _upgrade_profile(p):
    """Older profiles (footprint_cm, screen_cm) -> current fields."""
    p = dict(p)
    if "wall_size_m" not in p and p.get("screen_cm"):
        p["wall_size_m"] = [p["screen_cm"][0] / 100.0, p["screen_cm"][1] / 100.0]
    if "viewport_m" not in p:
        p["viewport_m"] = None
    p.pop("footprint_cm", None)
    p.pop("screen_cm", None)
    return p


def load_profiles(path=PROFILES_JSON):
    prof = copy.deepcopy(DEFAULT_PROFILES)
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            prof.update({k: _upgrade_profile(v) for k, v in json.load(f).items()})
    return prof


def save_profile(name, profile, path=PROFILES_JSON):
    saved = {}
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            saved = json.load(f)
    p = dict(profile)
    p["saved"] = _dt.datetime.now().isoformat(timespec="seconds")
    saved[name] = p
    with open(path, "w", encoding="utf-8") as f:
        json.dump(saved, f, indent=2)
    return p


def profile_fingerprint(p):
    key = json.dumps({k: p.get(k) for k in ("res_px", "wall_size_m", "viewport_m", "px_per_cm", "settings")},
                     sort_keys=True)
    return hashlib.sha1(key.encode()).hexdigest()[:12]


def implied_raster_m(p):
    """Physical size of the full source raster implied by the px/cm factors."""
    return [p["res_px"][0] / (100.0 * p["px_per_cm"][0]), p["res_px"][1] / (100.0 * p["px_per_cm"][1])]


def check_calibration(p, tol=0.01):
    """-> (status, errors, warnings). status: 'consistent' | 'provisional' | 'conflict'.
    The pixel mapping is never derived from the wall's outer size: only measured viewport + measured px/cm."""
    errors, warns = [], []
    rw, rh = implied_raster_m(p)
    W_, H_ = p.get("wall_size_m") or [None, None]
    vp = p.get("viewport_m")
    if W_ and rw > W_ * (1 + tol):
        errors.append(f"px/cm X implies a {rw:.3f} m wide raster, wider than the {W_:.2f} m wall.")
    if H_ and rh > H_ * (1 + tol):
        errors.append(f"px/cm Y implies a {rh:.3f} m tall raster, taller than the {H_:.2f} m wall.")
    if vp is None:
        warns.append("Visible raster viewport not measured: wall coordinates use left = top = 0 and the implied "
                     f"raster size {rw:.3f} x {rh:.3f} m. Measure it before commissioning.")
    else:
        vl, vt, vw, vh = vp
        if abs(vw - rw) / vw > tol:
            errors.append(f"Measured viewport width {vw:.3f} m but px/cm X implies {rw:.3f} m "
                          f"({(rw - vw) / vw * 100:+.1f} %). Remeasure.")
        if abs(vh - rh) / vh > tol:
            errors.append(f"Measured viewport height {vh:.3f} m but px/cm Y implies {rh:.3f} m "
                          f"({(rh - vh) / vh * 100:+.1f} %). Remeasure.")
        if W_ and H_ and (vl < -1e-6 or vt < -1e-6 or vl + vw > W_ * (1 + tol) or vt + vh > H_ * (1 + tol)):
            errors.append("Measured viewport lies partly outside the wall: check left/top/width/height.")
    if "provisional" in str(p.get("source", "")).lower():
        warns.append("px/cm marked provisional: remeasure under identical processor, resolution and player settings.")
    status = "conflict" if errors else ("provisional" if warns else "consistent")
    return status, errors, warns


def check_display(profile, current_res=None, current_settings=None):
    """Warnings when the display is no longer set up as when the profile was measured."""
    w = []
    if current_res is not None and list(current_res) != list(profile["res_px"]):
        w.append(f"Output resolution is {current_res[0]} x {current_res[1]}, the profile was measured at "
                 f"{profile['res_px'][0]} x {profile['res_px'][1]}: px/cm not valid, re-calibrate.")
    if current_settings is not None and current_settings.strip() != str(profile.get("settings", "")).strip():
        w.append("Display settings differ from the profile's: if processor, scaling, zoom or player changed, re-calibrate.")
    return w


def cm2px(cm, ppc):
    return int(round(float(cm) * float(ppc)))


def px_to_wall_m(p, pts):
    """Source px -> metres on the wall (origin = wall top-left)."""
    vl, vt = (p["viewport_m"][0], p["viewport_m"][1]) if p.get("viewport_m") else (0.0, 0.0)
    a = np.asarray(pts, np.float64).reshape(-1, 2)
    return np.stack([vl + a[:, 0] / (100.0 * p["px_per_cm"][0]), vt + a[:, 1] / (100.0 * p["px_per_cm"][1])], 1)


# ---------------------------------------------------------------- calibration pattern
def calibration_pattern(profile, rect_cm=(50.0, 50.0), bar_cm=(100.0, 20.0)):
    """Full-screen pattern at native resolution: reference rectangles of known physical size at the centre and
    near the corners, a 10 cm ruler on the top and left edges, and a 1-px white border marking the raster's edge
    so the visible viewport can be measured. Returns (BGR image, refs)."""
    RX, RY = profile["res_px"]
    kx, ky = profile["px_per_cm"]
    img = np.full((RY, RX, 3), 24, np.uint8)
    cv2.rectangle(img, (0, 0), (RX - 1, RY - 1), (255, 255, 255), 1)
    for x in range(0, RX, max(1, cm2px(10, kx))):
        L = 40 if round(x / kx) % 50 == 0 else 16
        cv2.line(img, (x, 0), (x, L), (255, 255, 255), 1)
    for y in range(0, RY, max(1, cm2px(10, ky))):
        L = 40 if round(y / ky) % 50 == 0 else 16
        cv2.line(img, (0, y), (L, y), (255, 255, 255), 1)
    cv2.line(img, (RX // 2, 0), (RX // 2, RY - 1), (90, 90, 90), 1)
    cv2.line(img, (0, RY // 2), (RX - 1, RY // 2), (90, 90, 90), 1)
    refs = []
    rw, rh = cm2px(rect_cm[0], kx), cm2px(rect_cm[1], ky)
    bw, bh = cm2px(bar_cm[0], kx), cm2px(bar_cm[1], ky)
    mx, my = int(0.06 * RX), int(0.10 * RY)
    places = {"centre": ((RX - rw) // 2, (RY - rh) // 2), "top-left": (mx, my), "top-right": (RX - mx - rw, my),
              "bottom-left": (mx, RY - my - rh), "bottom-right": (RX - mx - rw, RY - my - rh)}
    fs = max(0.5, min(RX, RY) / 1400)
    for name, (x, y) in places.items():
        if x < 0 or y < 0 or x + rw > RX or y + rh > RY:
            continue
        cv2.rectangle(img, (x, y), (x + rw - 1, y + rh - 1), (255, 255, 255), max(1, int(round(0.4 * kx))))
        cv2.line(img, (x, y + rh // 2), (x + rw - 1, y + rh // 2), (0, 200, 255), 1)
        cv2.line(img, (x + rw // 2, y), (x + rw // 2, y + rh - 1), (0, 200, 255), 1)
        label = f"{name}: {rect_cm[0]:g} x {rect_cm[1]:g} cm ({rw} x {rh} px)"
        tw = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, fs, 1)[0][0]
        cv2.putText(img, label, (min(x, RX - tw - 4), max(14, y - 8)), cv2.FONT_HERSHEY_SIMPLEX, fs,
                    (255, 255, 255), 1, cv2.LINE_AA)
        refs.append(dict(name=name, kind="rect", cm=list(rect_cm), px=[rw, rh], xy_px=[x, y]))
    x, y = (RX - bw) // 2, int(0.78 * RY) - bh // 2
    if 0 <= x and y + bh <= RY:
        cv2.rectangle(img, (x, y), (x + bw - 1, y + bh - 1), (0, 255, 0), max(1, int(round(0.4 * kx))))
        cv2.putText(img, f"bar: {bar_cm[0]:g} x {bar_cm[1]:g} cm ({bw} x {bh} px)", (x, y - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 255, 0), 1, cv2.LINE_AA)
        refs.append(dict(name="bar", kind="bar", cm=list(bar_cm), px=[bw, bh], xy_px=[x, y]))
    cv2.putText(img, f"Calibration | {RX} x {RY} px | {kx} x {ky} px/cm | measure rectangles (outer edges) and the "
                     f"visible raster edges (1 px white border) from the wall's top-left corner",
                (int(0.03 * RX), int(0.95 * RY)), cv2.FONT_HERSHEY_SIMPLEX, fs, (200, 200, 200), 1, cv2.LINE_AA)
    return img, refs


def solve_calibration(profile, refs, measured_cm):
    """measured_cm: {ref name: (width cm, height cm)} measured on the wall. True k = drawn px / measured cm."""
    kx_list, ky_list, per = [], [], []
    for r in refs:
        m = measured_cm.get(r["name"])
        if not m or not m[0] or not m[1]:
            continue
        kx, ky = r["px"][0] / float(m[0]), r["px"][1] / float(m[1])
        kx_list.append(kx)
        ky_list.append(ky)
        per.append(dict(name=r["name"], kx=round(kx, 4), ky=round(ky, 4)))
    if not kx_list:
        return None, per, ["Enter at least one measured rectangle."]
    kx, ky = float(np.mean(kx_list)), float(np.mean(ky_list))
    warn = []
    if len(kx_list) > 1:
        sx, sy = np.ptp(kx_list) / kx, np.ptp(ky_list) / ky
        if sx > 0.02 or sy > 0.02:
            warn.append(f"Rectangles disagree by {sx * 100:.1f} % (x) and {sy * 100:.1f} % (y): uneven scaling across "
                        f"the display or a measurement error. Re-measure before saving.")
    return (round(kx, 4), round(ky, 4)), per, warn


# ---------------------------------------------------------------- thermal engine (existing PV Fault Lab)
_ENGINES, _BANK = {}, {}


def engine_for(cells_short, cells_long):
    """engine.py loaded with a module of cells_short x cells_long cells (canonical portrait)."""
    key = (int(cells_short), int(cells_long))
    if key in _ENGINES:
        return _ENGINES[key]
    if cells_short < 6 or cells_long < cells_short:
        raise ValueError("Cells along the short side must be >= 6 and <= cells along the long side.")
    src = open(ENGINE_PY, encoding="utf-8").read()
    old = "CELL, CW, CH, FR = 20, 6, 12, 4"
    if old not in src:
        raise RuntimeError("engine.py grid line not found; engine changed?")
    src = src.replace(old, f"CELL, CW, CH, FR = 20, {key[0]}, {key[1]}, 4")
    mod = types.ModuleType(f"engine_{key[0]}x{key[1]}")
    mod.__file__ = ENGINE_PY
    exec(compile(src, ENGINE_PY, "exec"), mod.__dict__)
    CW = key[0]

    def substring(k):                      # 3 bypass-diode substrings, split evenly over the short side
        m = np.zeros((mod.MH, mod.MW), np.float32)
        a, b = (k * CW) // 3, ((k + 1) * CW) // 3
        m[1:mod.MH - 1, a * mod.CELL + 1:b * mod.CELL] = 1
        return m
    mod.substring = substring
    _ENGINES[key] = mod
    return mod


def bank_for(E):
    p = E.BANK
    if p not in _BANK:
        _BANK[p] = E.load_bank(os.path.getmtime(p)) if os.path.exists(p) else {}
    return _BANK[p]


# ---------------------------------------------------------------- scenario
def default_scenario(profile_name="Campus LED wall (provisional)", profiles=None):
    profiles = profiles or load_profiles()
    return dict(
        version=VERSION,
        scene_name="scene",
        profile_name=profile_name,
        profile=copy.deepcopy(profiles[profile_name]),
        model_scale=1.0,
        panel=dict(width_cm=79.0, height_cm=40.0, orientation="landscape", cells_long=12, cells_short=6,
                   real_module_m=[2.0, 1.0]),            # nominal real-farm module (metadata only)
        tag=dict(family="tag36h11", id=0, black_cm=60.0, margin_cm=15.0, gap_cm=25.0, enabled=True, align="top"),
        layout=dict(rows=[[4], [4], [4]], panel_gap_cm=3.0, row_gap_cm=25.0, aisle_cm=60.0,
                    margin_cm=[20.0, 0.0], horizontal="center", vertical="center", offset_cm=[0.0, 0.0],
                    clip_mode="refuse"),               # "refuse" | "crop" (keep partial panels, report them)
        faults=dict(mode="random", n_faulty=4, classes=None, severity="Mixed", simultaneous=0, explicit=[]),
        render=dict(seed=7, palette="Ironbow", agc="Inspection", camera_blur_cm=0.4, noise=True, ground_C=40.0),
    )


def _orient(P):
    o = str(P.get("orientation", "landscape")).lower()
    return "landscape" if o in ("landscape", "horizontal") else "portrait"


def _panel_px(scn):
    """Displayed panel size in cm and px. landscape = long side along x."""
    P, k, s = scn["panel"], scn["profile"]["px_per_cm"], float(scn.get("model_scale", 1.0))
    a, b = max(P["width_cm"], P["height_cm"]), min(P["width_cm"], P["height_cm"])
    w, h = (a, b) if _orient(P) == "landscape" else (b, a)
    return (w * s, h * s), (cm2px(w * s, k[0]), cm2px(h * s, k[1]))


def tag_geometry(black_px, margin_px):
    """Edges of the 8 black-square cells along one axis (whole px, nearest-neighbour), inside a white margin."""
    c = black_px / 8.0
    inner = [margin_px + int(round(j * c)) for j in range(9)]
    inner[8] = margin_px + black_px
    return np.array(inner, int), black_px + 2 * margin_px


def plan_layout(scn):
    """Physical layout -> source-pixel geometry. Refuses (ValueError) layouts that do not fit, unless
    clip_mode == 'crop', in which case panels crossing the raster edge are kept as partial and reported."""
    prof = scn["profile"]
    RX, RY = prof["res_px"]
    kx, ky = prof["px_per_cm"]
    s = float(scn.get("model_scale", 1.0))
    L, T = scn["layout"], scn["tag"]
    (pw_cm, ph_cm), (pw, ph) = _panel_px(scn)
    gap, rgap, aisle = L["panel_gap_cm"] * s, L["row_gap_cm"] * s, L["aisle_cm"] * s
    rows = [list(r) for r in L["rows"] if sum(r) > 0]
    if not rows:
        raise ValueError("The layout has no panels.")
    tag = None
    tag_w = tag_h = 0
    if T.get("enabled", True):
        bx, by = cm2px(T["black_cm"] * s, kx), cm2px(T["black_cm"] * s, ky)
        mxp, myp = cm2px(T["margin_cm"] * s, kx), cm2px(T["margin_cm"] * s, ky)
        if mxp < bx / 8.0 - 0.5 or myp < by / 8.0 - 0.5:
            raise ValueError(f"Tag white margin {T['margin_cm']} cm is thinner than one tag cell "
                             f"({T['black_cm'] / 8:.2f} cm): the decoder needs at least one white cell around the black square.")
        ex, tag_w = tag_geometry(bx, mxp)
        ey, tag_h = tag_geometry(by, myp)
        tag = dict(black_px=[bx, by], margin_px=[mxp, myp], ex=ex, ey=ey, size=[tag_w, tag_h])
    row_w_cm = [sum(r) * pw_cm + (sum(r) - len(r)) * gap + (len(r) - 1) * aisle for r in rows]
    farm_w_cm = max(row_w_cm)
    farm_h_cm = len(rows) * ph_cm + (len(rows) - 1) * rgap
    tag_gap_px = cm2px(T.get("gap_cm", 25.0) * s, kx) if tag else 0
    total_w_px = (tag_w + tag_gap_px if tag else 0) + cm2px(farm_w_cm, kx)
    total_h_px = max(cm2px(farm_h_cm, ky), tag_h)
    mx_px, my_px = cm2px(L["margin_cm"][0] * s, kx), cm2px(L["margin_cm"][1] * s, ky)
    crop = L.get("clip_mode", "refuse") == "crop"
    problems = []
    if total_w_px + 2 * mx_px > RX:
        free = RX - 2 * mx_px - (tag_w + tag_gap_px if tag else 0)
        nmax = int((free / kx + gap) // (pw_cm + gap)) if free > 0 else 0
        problems.append(f"Too wide: needs {total_w_px + 2 * mx_px} px, raster has {RX} px. At {pw_cm:g} cm per panel at "
                        f"most {max(nmax, 0)} panels fit in one continuous row (with the tag and margins).")
    if total_h_px + 2 * my_px > RY:
        nmax = int(((RY - 2 * my_px) / ky + rgap) // (ph_cm + rgap))
        problems.append(f"Too tall: needs {total_h_px + 2 * my_px} px, raster has {RY} px. At {ph_cm:g} cm per panel at "
                        f"most {max(nmax, 0)} rows fit.")
    if problems and not crop:
        raise ValueError(" ".join(problems) + " Panels are never shrunk: change the layout, the panel size or the "
                                             "model scale, or use clip mode 'crop' to keep partial edge panels.")
    X0 = (RX - total_w_px) // 2 if L.get("horizontal", "center") == "center" else mx_px
    Y0 = (RY - total_h_px) // 2 if L.get("vertical", "center") == "center" else my_px
    off = L.get("offset_cm", [0.0, 0.0])
    X0 += cm2px(off[0] * s, kx)
    Y0 += cm2px(off[1] * s, ky)
    if crop and problems:                                  # anchor at the margin so the tag stays on screen
        X0 = max(X0, mx_px) if total_w_px + 2 * mx_px > RX else X0
        Y0 = max(Y0, my_px) if total_h_px + 2 * my_px > RY else Y0
    farm_x0 = X0 + (tag_w + tag_gap_px if tag else 0)
    farm_y0 = Y0
    panels = []
    for r, row in enumerate(rows):
        y_cm = r * (ph_cm + rgap)
        x_cm, pidx = 0.0, 0
        for b, n in enumerate(row):
            for i in range(n):
                x0, y0 = farm_x0 + cm2px(x_cm, kx), farm_y0 + cm2px(y_cm, ky)
                pidx += 1
                full = [x0, y0, x0 + pw, y0 + ph]
                vis = [max(0, x0), max(0, y0), min(RX, x0 + pw), min(RY, y0 + ph)]
                va = max(0, vis[2] - vis[0]) * max(0, vis[3] - vis[1])
                panels.append(dict(id=f"R{r + 1}-P{pidx:02d}", row=r + 1, block=b + 1, index_in_row=pidx,
                                   x0=x0, y0=y0, x1=x0 + pw, y1=y0 + ph, full_px=full,
                                   visible_px=vis if va > 0 else None, visibility=round(va / float(pw * ph), 4)))
                x_cm += pw_cm + (gap if i < n - 1 else 0.0)
            x_cm += aisle
    hidden = [p["id"] for p in panels if p["visibility"] == 0]
    panels = [p for p in panels if p["visibility"] > 0]
    if tag:
        tag["x0"] = X0
        tag["y0"] = farm_y0 if T.get("align", "top") == "top" else Y0 + (total_h_px - tag_h) // 2
        if tag["x0"] < 0 or tag["y0"] < 0 or tag["x0"] + tag_w > RX or tag["y0"] + tag_h > RY:
            raise ValueError("The AprilTag (with its white margin) would be clipped by the raster edge: move the layout.")
    return dict(panels=panels, hidden_panels=hidden, panel_px=[pw, ph], panel_cm=[pw_cm, ph_cm], tag=tag,
                farm_bbox=[farm_x0, farm_y0, farm_x0 + cm2px(farm_w_cm, kx), farm_y0 + cm2px(farm_h_cm, ky)],
                res=[RX, RY], fit_problems=problems)


def plan_faults(scn, panels, rng):
    """[(panel index, class, severity)]. Random faults go only on fully visible panels."""
    F = scn["faults"]
    from_id = {p["id"]: i for i, p in enumerate(panels)}
    E = engine_for(scn["panel"]["cells_short"], scn["panel"]["cells_long"])
    classes = F.get("classes") or list(E.CLASSES)
    bad = [c for c in classes if c not in E.CLASSES]
    if bad:
        raise ValueError(f"Unknown fault classes: {bad}. Known: {E.CLASSES}")
    plan = []
    if F.get("mode") == "explicit":
        for e in F.get("explicit", []):
            if e["panel"] not in from_id:
                raise ValueError(f"Panel {e['panel']} is not in the (visible) layout.")
            if e["class"] not in E.CLASSES:
                raise ValueError(f"Unknown fault class {e['class']}.")
            plan.append((from_id[e["panel"]], e["class"], e.get("severity", "Medium")))
        return plan
    full = [i for i, p in enumerate(panels) if p["visibility"] >= 1.0]
    n = min(int(F.get("n_faulty", 0)), len(full))
    if n == 0:
        return plan
    targets = [int(t) for t in rng.choice(full, n, replace=False)]
    sev = F.get("severity", "Mixed")
    pick = lambda: sev if sev != "Mixed" else ["Low", "Medium", "High"][int(rng.integers(3))]  # noqa: E731
    for k, t in enumerate(targets):
        cls = classes[k % len(classes)] if k < len(classes) else classes[int(rng.integers(len(classes)))]
        plan.append((t, cls, pick()))
    for t in targets[:int(F.get("simultaneous", 0))]:
        first = [c for (i, c, _) in plan if i == t][0]
        other = [c for c in classes if c != first] or classes
        plan.append((t, other[int(rng.integers(len(other)))], pick()))
    return plan


def _canon_to_panel(E, landscape, pw, ph):
    """Affine: canonical portrait module px (x, y) -> panel-local px. Landscape = canonical turned 90 deg clockwise;
    thermal field, cells and fault shapes all go through this same map."""
    if landscape:
        return np.array([[0, -pw / E.MH, pw], [ph / E.MW, 0, 0]], np.float64)
    return np.array([[pw / E.MW, 0, 0], [0, ph / E.MH, 0]], np.float64)


def _apply(M, pts):
    return np.asarray(pts, np.float64).reshape(-1, 2) @ M[:, :2].T + M[:, 2]


def _clip_rect(b, R):
    c = [max(b[0], R[0]), max(b[1], R[1]), min(b[2], R[2]), min(b[3], R[3])]
    return c if c[0] < c[2] and c[1] < c[3] else None


def _rect_poly(b):
    return [[b[0], b[1]], [b[2], b[1]], [b[2], b[3]], [b[0], b[3]]]


def render(scn):
    """Render the scenario -> dict(screen, thermal, annotated, annotations, live, scenario, labels, validation)."""
    scn = copy.deepcopy(scn)
    prof = scn["profile"]
    cal_status, cal_err, cal_warn = check_calibration(prof)
    geo = plan_layout(scn)
    E = engine_for(scn["panel"]["cells_short"], scn["panel"]["cells_long"])
    bank = bank_for(E)
    R = scn["render"]
    seed = int(R["seed"])
    plan = plan_faults(scn, geo["panels"], np.random.default_rng(seed))
    RX, RY = geo["res"]
    kx, ky = prof["px_per_cm"]
    pw, ph = geo["panel_px"]
    landscape = _orient(scn["panel"]) == "landscape"
    M = _canon_to_panel(E, landscape, pw, ph)
    raster = [0, 0, RX, RY]

    frng = np.random.default_rng(seed * 101 + 3)
    fields, infos = {}, []
    for t, cls, sev in plan:                       # same draw order and amplitude rule as engine.simulate
        key = E.BANK_KEY.get(cls)
        if key in bank:
            pats, srcs = bank[key]
            j = int(frng.integers(len(pats)))
            pat, src = pats[j], str(srcs[j])
        else:
            pat, src = None, ""
        field, _, _ = E.make_fault(cls, pat, frng, sev)
        lo_, hi_ = E.AMP_SEVERE.get(cls, E.AMP[cls]) if sev == "High" else E.AMP[cls]
        band = {"Low": (0.0, 0.34), "Medium": (0.33, 0.67), "High": (0.66, 1.0)}[sev]
        amp = float(lo_ + (hi_ - lo_) * frng.uniform(*band))
        fields[t] = fields.get(t, 0) + amp * field
        infos.append(dict(panel=t, cls=cls, severity=sev, amp_K=round(amp, 2), field=field, bank_source=src))

    g = float(R.get("ground_C", 40.0))
    T = np.full((RY, RX), g, np.float32) + 0.6 * E.smooth_noise(np.random.default_rng(seed + 11), RY, RX, 25)
    eps = np.full((RY, RX), E.EPS_GROUND, np.float32)
    healthy = bank.get("Healthy")
    pv = np.zeros((RY, RX), bool)
    T0 = T.copy()
    for i, p in enumerate(geo["panels"]):
        ff = fields.get(i)
        tiles = []
        for with_fault in ((True, False) if ff is not None else (True,)):
            mrng = np.random.default_rng((seed * 1_000_003 + i * 7919) % (2 ** 32))
            Tm, em = E.module_physical(mrng, dict(col=0, ncols=999), healthy, ff if with_fault else None,
                                       1.0 if (with_fault and ff is not None) else 0.0)
            if landscape:
                Tm, em = cv2.rotate(Tm, cv2.ROTATE_90_CLOCKWISE), cv2.rotate(em, cv2.ROTATE_90_CLOCKWISE)
            interp = cv2.INTER_AREA if (pw < Tm.shape[1] or ph < Tm.shape[0]) else cv2.INTER_LINEAR
            tiles.append((cv2.resize(Tm, (pw, ph), interpolation=interp),
                          cv2.resize(em, (pw, ph), interpolation=cv2.INTER_NEAREST)))
        a, b, c, d = p["visible_px"]
        sx, sy = a - p["x0"], b - p["y0"]
        T[b:d, a:c] = tiles[0][0][sy:sy + d - b, sx:sx + c - a]
        T0[b:d, a:c] = tiles[-1][0][sy:sy + d - b, sx:sx + c - a]
        eps[b:d, a:c] = tiles[0][1][sy:sy + d - b, sx:sx + c - a]
        pv[b:d, a:c] = True
    Ta = E.apparent(T, eps)
    fault_dT = np.abs(Ta - E.apparent(T0, eps))
    sb = float(R.get("camera_blur_cm", 0.0))
    if sb > 0:
        Ta = cv2.GaussianBlur(Ta, (0, 0), sigmaX=max(0.3, sb * kx), sigmaY=max(0.3, sb * ky))
    if R.get("noise", True):
        Ta = Ta + np.random.default_rng(seed + 29).normal(0, 0.05, Ta.shape).astype(np.float32)
    lo, hi = E.agc(Ta, pv, R.get("agc", "Inspection"))
    lut = E.IRONBOW if R.get("palette", "Ironbow") == "Ironbow" else E.GREY
    thermal = cv2.cvtColor(E.colorize(Ta, lo, hi, lut), cv2.COLOR_RGB2BGR)
    screen = thermal.copy()

    # AprilTag: nearest-neighbour per axis, pure black/white, white margin of its own physical width
    tg, marker = geo["tag"], None
    if tg:
        tw, th_ = tg["size"]
        timg = np.full((th_, tw), 255, np.uint8)
        for r in range(8):
            for c in range(8):
                if BLACK[r, c] == 0:
                    timg[tg["ey"][r]:tg["ey"][r + 1], tg["ex"][c]:tg["ex"][c + 1]] = 0
        x0, y0 = tg["x0"], tg["y0"]
        screen[y0:y0 + th_, x0:x0 + tw] = timg[..., None]
        bx0, by0 = x0 + int(tg["ex"][0]), y0 + int(tg["ey"][0])
        bx1, by1 = x0 + int(tg["ex"][8]), y0 + int(tg["ey"][8])
        # Decoder order (OpenCV aruco / AprilTag corner 0 first). With app.py's ID-0 bit pattern as displayed, the
        # decoder's corner 0 is the black square's bottom-right: the tag reads as rotated 180 deg. Checked by decode.
        corners = [[bx1, by1], [bx0, by1], [bx0, by0], [bx1, by0]]
        marker = dict(family=scn["tag"]["family"], id=int(scn["tag"]["id"]),
                      black_square_cm=scn["tag"]["black_cm"] * scn.get("model_scale", 1.0),
                      white_margin_cm=scn["tag"]["margin_cm"] * scn.get("model_scale", 1.0),
                      black_square_px_size=[bx1 - bx0, by1 - by0], white_margin_px=tg["margin_px"],
                      corners_px_decoder_order=corners, corner_order="decoder order as detected (OpenCV aruco DICT_APRILTAG_36h11): on screen "
                      "bottom-right, bottom-left, top-left, top-right of the black square, i.e. the tag is displayed "
                      "rotated 180 deg (same bit pattern as app.py). Pixel edges, x right, y down",
                      corners_wall_m=np.round(px_to_wall_m(prof, corners), 5).tolist(),
                      center_px=[(bx0 + bx1) / 2, (by0 + by1) / 2],
                      outer_incl_margin_px=[x0, y0, x0 + tw, y0 + th_],
                      black_square_on_wall_cm=[round((bx1 - bx0) / kx, 3), round((by1 - by0) / ky, 3)])

    # evaluation geometry in final raster pixels and wall metres
    rows_c, cols_c = (E.CW, E.CH) if landscape else (E.CH, E.CW)
    mods, cell_of = [], {}
    for i, p in enumerate(geo["panels"]):
        xe = [p["x0"] + int(round(k * pw / cols_c)) for k in range(cols_c + 1)]
        ye = [p["y0"] + int(round(k * ph / rows_c)) for k in range(rows_c + 1)]
        full_poly = _rect_poly(p["full_px"])
        vis_poly = _rect_poly(p["visible_px"])
        mods.append(dict(id=p["id"], row=p["row"], block=p["block"], index_in_row=p["index_in_row"],
                         partial=p["visibility"] < 1.0, visibility=p["visibility"],
                         full_polygon_px=full_poly, visible_polygon_px=vis_poly,
                         full_polygon_wall_m=np.round(px_to_wall_m(prof, full_poly), 5).tolist(),
                         visible_polygon_wall_m=np.round(px_to_wall_m(prof, vis_poly), 5).tolist(),
                         size_px=[pw, ph], size_cm=[round(v, 3) for v in geo["panel_cm"]],
                         orientation="landscape" if landscape else "portrait",
                         cell_grid=dict(rows=rows_c, cols=cols_c, x_edges_px=xe, y_edges_px=ye,
                                        id_format="R{row}C{col}; row 1 = top, col 1 = left on the display"),
                         status="healthy", fault_ids=[]))
        cell_of[i] = (xe, ye)
    faults, labels = [], []
    for fi, inf in enumerate(infos):
        p, m = geo["panels"][inf["panel"]], mods[inf["panel"]]
        a = np.abs(inf["field"]) * inf["amp_K"]
        thr = max(0.5, 0.1 * a.max()) if a.max() > 0 else 1.0
        mask = (a > thr).astype(np.uint8)
        ys, xs = np.nonzero(mask)
        bb, poly = None, []
        if len(xs):
            q = _apply(M, [[xs.min(), ys.min()], [xs.max() + 1, ys.min()], [xs.max() + 1, ys.max() + 1],
                           [xs.min(), ys.max() + 1]]) + [p["x0"], p["y0"]]
            full_bb = [float(np.floor(q[:, 0].min())), float(np.floor(q[:, 1].min())),
                       float(np.ceil(q[:, 0].max())), float(np.ceil(q[:, 1].max()))]
            bb = _clip_rect(_clip_rect(full_bb, p["full_px"]) or full_bb, raster)
            cs, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            poly = [np.round(_apply(M, c.reshape(-1, 2) + 0.5) + [p["x0"], p["y0"]], 1).tolist()
                    for c in cs if cv2.contourArea(c) >= 4]
        cells = []
        for r, c in E.cells_of(inf["field"]):                        # canonical (row, col), 1-based
            dr, dc = (c, E.CH - r + 1) if landscape else (r, c)
            xe, ye = cell_of[inf["panel"]]
            cp = _rect_poly([xe[dc - 1], ye[dr - 1], xe[dc], ye[dr]])
            vis = _clip_rect([xe[dc - 1], ye[dr - 1], xe[dc], ye[dr]], raster) is not None
            cells.append(dict(id=f"R{dr}C{dc}", display_row=dr, display_col=dc, module_row=r, module_col=c,
                              polygon_px=cp, polygon_wall_m=np.round(px_to_wall_m(prof, cp), 5).tolist(), visible=vis))
        cells.sort(key=lambda d: (d["display_row"], d["display_col"]))
        f = dict(fault_id=f"F{fi + 1:03d}", module_id=p["id"], cls=inf["cls"], class_index=E.CLASSES.index(inf["cls"]),
                 severity=inf["severity"], amplitude_K=inf["amp_K"], bbox_px=bb,
                 bbox_wall_m=np.round(px_to_wall_m(prof, [bb[:2], bb[2:]]), 5).tolist() if bb else None,
                 polygons_px=poly, visible=bb is not None, affected_cells=cells,
                 box_rule="area where the fault changes the module temperature by >= max(0.5 K, 10 % of its peak)",
                 bank_source=inf["bank_source"])
        faults.append(f)
        m["status"] = "faulty"
        m["fault_ids"].append(f["fault_id"])
        if bb:
            labels.append(f"{f['class_index']} {(bb[0] + bb[2]) / 2 / RX:.6f} {(bb[1] + bb[3]) / 2 / RY:.6f} "
                          f"{(bb[2] - bb[0]) / RX:.6f} {(bb[3] - bb[1]) / RY:.6f}")
    vp = prof.get("viewport_m")
    display = dict(
        screen_res_px=prof["res_px"], screen_size_m=prof.get("wall_size_m"),
        measured_source_px_per_cm=prof["px_per_cm"],
        source_mm_per_px=[round(10.0 / prof["px_per_cm"][0], 4), round(10.0 / prof["px_per_cm"][1], 4)],
        measured_viewport_m=vp, implied_raster_m=[round(v, 6) for v in implied_raster_m(prof)],
        panel_orientation="landscape" if landscape else "portrait", clean_raster=True,
        screen_sha256=None, calibration_status=cal_status, calibration_errors=cal_err, calibration_warnings=cal_warn,
        commissioned=cal_status == "consistent", profile_name=scn["profile_name"],
        profile_fingerprint=profile_fingerprint(prof), settings=prof.get("settings"), source=prof.get("source"),
        model_scale=scn.get("model_scale", 1.0),
        mapping="source_px = round(cm * px_per_cm) per axis; wall_m = viewport_left/top + px / (100 * px_per_cm)")
    annotations = dict(
        format=EXPORT_FORMAT, tool=VERSION, created=_dt.datetime.now().isoformat(timespec="seconds"),
        scene_name=scn.get("scene_name", "scene"), scene_id=scene_id(scn),
        files=dict(screen="screen.png", thermal="thermal.png", annotated="evaluation/annotated.png"),
        coordinates=("px = pixels of screen.png (= thermal.png, same raster); boxes [x0, y0, x1, y1], x1/y1 exclusive; "
                     "wall_m = metres from the wall's top-left, x right, y down"),
        display=display, classes=list(E.CLASSES), marker=marker,
        panel_nominal=dict(display_size_cm=[round(v, 3) for v in geo["panel_cm"]], display_size_px=[pw, ph],
                           orientation=display["panel_orientation"], cell_rows=rows_c, cell_cols=cols_c,
                           real_farm_module_m=scn["panel"].get("real_module_m")),
        layout=dict(rows=scn["layout"]["rows"], clip_mode=scn["layout"].get("clip_mode", "refuse"),
                    fit_problems=geo["fit_problems"], hidden_modules=geo["hidden_panels"],
                    partial_modules=[m["id"] for m in mods if m["partial"]]),
        modules=mods, faults=faults,
        render=dict(palette=R.get("palette"), agc=R.get("agc"), span_C=[round(lo, 2), round(hi, 2)], seed=seed))
    live = live_geometry(scn, marker, rows_c, cols_c, geo["panel_cm"], landscape)
    out = dict(screen=screen, thermal=thermal, annotations=annotations, live=live, scenario=scn,
               labels="\n".join(labels) + ("\n" if labels else ""), _fault_dT=fault_dT)
    out["annotated"] = annotate(screen, annotations)
    out["validation"] = validate(out, lut)
    return out


def scene_id(scn):
    s = json.dumps({k: v for k, v in scn.items() if k != "version"}, sort_keys=True)
    return "pvwall-" + hashlib.sha256(s.encode()).hexdigest()[:16]


LIVE_KEYS = {"format", "tool", "scene_id", "display", "marker", "panel_nominal", "palette", "files"}


def live_geometry(scn, marker, rows_c, cols_c, panel_cm, landscape):
    """Only what a camera-based system may know before looking: no modules, faults, counts or route hints."""
    prof = scn["profile"]
    return dict(
        format="pvlab live_geometry v1", tool=VERSION, scene_id=scene_id(scn),
        display=dict(screen_res_px=prof["res_px"], screen_size_m=prof.get("wall_size_m"),
                     measured_source_px_per_cm=prof["px_per_cm"],
                     source_mm_per_px=[round(10.0 / prof["px_per_cm"][0], 4), round(10.0 / prof["px_per_cm"][1], 4)],
                     measured_viewport_m=prof.get("viewport_m"), calibration_status=check_calibration(prof)[0]),
        marker=None if marker is None else dict(
            family=marker["family"], id=marker["id"], black_square_cm=marker["black_square_cm"],
            white_margin_cm=marker["white_margin_cm"], corners_px_decoder_order=marker["corners_px_decoder_order"],
            corners_wall_m=marker["corners_wall_m"], corner_order=marker["corner_order"]),
        panel_nominal=dict(size_cm=[round(v, 3) for v in panel_cm], orientation="landscape" if landscape else "portrait",
                           cell_rows=rows_c, cell_cols=cols_c),
        palette=dict(name=scn["render"].get("palette", "Ironbow"), agc=scn["render"].get("agc", "Inspection")),
        files=dict(screen="screen.png", screen_sha256=None))


def annotate(img0, ann):
    img = img0.copy()
    RX = img.shape[1]
    fs = max(0.45, RX / 6000)
    th = max(1, int(round(RX / 2600)))
    for m in ann["modules"]:
        a, b = m["visible_polygon_px"][0]
        c, d = m["visible_polygon_px"][2]
        col = (80, 255, 140) if m["status"] == "healthy" else (0, 200, 255)
        cv2.rectangle(img, (a, b), (c - 1, d - 1), col, th)
        cv2.putText(img, m["id"] + (f" ({m['visibility'] * 100:.0f} %)" if m["partial"] else ""),
                    (a + 4, b + int(22 * fs / 0.45)), cv2.FONT_HERSHEY_SIMPLEX, fs, col, th, cv2.LINE_AA)
    for f in ann["faults"]:
        if f["bbox_px"]:
            a, b, c, d = [int(v) for v in f["bbox_px"]]
            cv2.rectangle(img, (a, b), (c - 1, d - 1), (60, 60, 255), th)
            cv2.putText(img, f"{f['cls']} ({f['severity'][0]})", (a, max(12, b - 4)), cv2.FONT_HERSHEY_SIMPLEX,
                        fs, (60, 60, 255), th, cv2.LINE_AA)
    mk = ann["marker"]
    if mk:
        c = np.int32(mk["corners_px_decoder_order"])
        cv2.polylines(img, [c], True, (255, 0, 255), th + 1)
        cv2.circle(img, tuple(int(v) for v in c[0]), 3 * th + 3, (255, 0, 255), -1)      # decoder corner 0
        cv2.putText(img, f"tag36h11 id {mk['id']}  {mk['black_square_px_size'][0]} x {mk['black_square_px_size'][1]} px",
                    (int(c[:, 0].min()), int(c[:, 1].max()) + int(30 * fs / 0.45)), cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 0, 255),
                    th, cv2.LINE_AA)
    st = ann["display"]["calibration_status"]
    if st != "consistent":
        cv2.putText(img, f"CALIBRATION {st.upper()} - NOT COMMISSIONED", (20, img.shape[0] - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, fs * 1.6, (0, 0, 255), th + 1, cv2.LINE_AA)
    return img


# ---------------------------------------------------------------- validation
def decode_tag(img, marker):
    """Decode after resampling to equal physical pitch (what a camera sees on the wall). Returns (id, corners_px)
    in source pixels, or ('na', None) if this OpenCV has no aruco module."""
    if not hasattr(cv2, "aruco"):
        return "na", None
    x0, y0, x1, y1 = marker["outer_incl_margin_px"]
    pad = 40
    ox, oy = max(0, x0 - pad), max(0, y0 - pad)
    crop = cv2.cvtColor(img[oy:y1 + pad, ox:x1 + pad], cv2.COLOR_BGR2GRAY)
    bx, by = marker["black_square_px_size"]
    sy = bx / float(by)                                  # equal physical pitch: scale y so the square is square
    crop = cv2.resize(crop, (crop.shape[1], max(1, int(round(crop.shape[0] * sy)))), interpolation=cv2.INTER_NEAREST)
    B = 60
    crop = cv2.copyMakeBorder(crop, B, B, B, B, cv2.BORDER_CONSTANT, value=255)
    d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
    det = cv2.aruco.ArucoDetector(d, cv2.aruco.DetectorParameters())
    corners, ids, _ = det.detectMarkers(crop)
    if ids is None:
        return None, None
    c = corners[0].reshape(4, 2).astype(np.float64)
    c[:, 0] = c[:, 0] - B + ox
    c[:, 1] = (c[:, 1] - B) / sy + oy
    return int(ids.ravel()[0]), c


def validate(out, lut=None):
    ann, scn, img = out["annotations"], out["scenario"], out["screen"]
    prof = scn["profile"]
    kx, ky = prof["px_per_cm"]
    RX, RY = prof["res_px"]
    s = float(scn.get("model_scale", 1.0))
    checks = []

    def ok(name, cond, detail=""):
        checks.append(dict(check=name, ok=bool(cond), detail=detail))

    st, errs, wrn = check_calibration(prof)
    checks.append(dict(check="display calibration consistent (wall, viewport, px/cm)", ok=st == "consistent",
                       detail=st + (": " + " ".join(errs + wrn) if errs or wrn else ""), blocking=False))
    ok("raster size = output resolution", img.shape[1] == RX and img.shape[0] == RY, f"{img.shape[1]} x {img.shape[0]}")
    (pwc, phc), (pw, ph) = _panel_px(scn)
    ok("panel px = round(cm x px/cm) per axis", [pw, ph] == [cm2px(pwc, kx), cm2px(phc, ky)], f"{pw} x {ph} px")
    ok("every module has exactly that full size",
       all(m["full_polygon_px"][2][0] - m["full_polygon_px"][0][0] == pw and
           m["full_polygon_px"][2][1] - m["full_polygon_px"][0][1] == ph for m in ann["modules"]))
    ok("visible polygons lie inside the raster",
       all(0 <= m["visible_polygon_px"][0][0] and m["visible_polygon_px"][2][0] <= RX and
           0 <= m["visible_polygon_px"][0][1] and m["visible_polygon_px"][2][1] <= RY for m in ann["modules"]))
    vis_ok = all(abs(m["visibility"] - ((m["visible_polygon_px"][2][0] - m["visible_polygon_px"][0][0]) *
                                        (m["visible_polygon_px"][2][1] - m["visible_polygon_px"][0][1])) / float(pw * ph)) < 1e-3
                 for m in ann["modules"])
    ok("partial modules: visibility fraction = visible area / full area", vis_ok,
       f"{len(ann['layout']['partial_modules'])} partial, {len(ann['layout']['hidden_modules'])} fully outside")
    bb = [m["full_polygon_px"][0] + m["full_polygon_px"][2] for m in ann["modules"]]
    over = any(bb[i][0] < bb[j][2] and bb[j][0] < bb[i][2] and bb[i][1] < bb[j][3] and bb[j][1] < bb[i][3]
               for i in range(len(bb)) for j in range(i + 1, len(bb)))
    ok("no modules overlap", not over)
    ok("cell grids span their modules exactly",
       all(m["cell_grid"]["x_edges_px"][0] == m["full_polygon_px"][0][0] and m["cell_grid"]["x_edges_px"][-1] == m["full_polygon_px"][2][0]
           and m["cell_grid"]["y_edges_px"][0] == m["full_polygon_px"][0][1] and m["cell_grid"]["y_edges_px"][-1] == m["full_polygon_px"][2][1]
           for m in ann["modules"]))
    mods = {m["id"]: m for m in ann["modules"]}
    fb = True
    for f in ann["faults"]:
        m = mods[f["module_id"]]
        b = f["bbox_px"]
        if b is not None and not (m["full_polygon_px"][0][0] <= b[0] < b[2] <= m["full_polygon_px"][2][0]
                                  and m["full_polygon_px"][0][1] <= b[1] < b[3] <= m["full_polygon_px"][2][1]):
            fb = False
        g = m["cell_grid"]
        if any(not (1 <= c["display_row"] <= g["rows"] and 1 <= c["display_col"] <= g["cols"]) for c in f["affected_cells"]):
            fb = False
    ok("fault boxes inside their module, affected cells inside its grid", fb)
    lab = [l for l in out["labels"].splitlines() if l.strip()]
    ok("YOLO lines = visible faults", len(lab) == sum(1 for f in ann["faults"] if f["bbox_px"]), f"{len(lab)} lines")
    mk = ann["marker"]
    if mk:
        want = [cm2px(scn["tag"]["black_cm"] * s, kx), cm2px(scn["tag"]["black_cm"] * s, ky)]
        ok("tag black square px = round(cm x px/cm) per axis", mk["black_square_px_size"] == want,
           f"{mk['black_square_px_size']} (want {want})")
        wm = [cm2px(scn["tag"]["margin_cm"] * s, kx), cm2px(scn["tag"]["margin_cm"] * s, ky)]
        ok("tag white margin px = round(cm x px/cm) per axis", mk["white_margin_px"] == wm, f"{mk['white_margin_px']}")
        x0, y0, x1, y1 = mk["outer_incl_margin_px"]
        crop = img[y0:y1, x0:x1]
        ok("tag pixels pure black/white (nearest-neighbour, no resampling)",
           bool(np.all((crop == 0) | (crop == 255)) and np.all(crop[..., 0] == crop[..., 1])))
        ys, xs = np.nonzero(crop[..., 0] == 0)
        meas = [int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1)] if len(xs) else [0, 0]
        ok("measured black square in the raster = expected", meas == want, f"measured {meas}")
        cc = np.array(mk["corners_px_decoder_order"])
        cx0, cy0 = cc.min(0)
        cx1, cy1 = cc.max(0)
        ring = np.concatenate([crop[:cy0 - y0].ravel(), crop[cy1 - y0:].ravel(),
                               crop[:, :cx0 - x0].ravel(), crop[:, cx1 - x0:].ravel()])
        ok("white margin all white", bool(np.all(ring == 255)))
        dec, dc = decode_tag(img, mk)
        if dec == "na":
            ok("decode at equal physical pitch (skipped: this OpenCV has no aruco)", True, "decoder unavailable")
        else:
            err = float(np.max(np.abs(dc - np.array(mk["corners_px_decoder_order"], np.float64)))) if dc is not None else None
            ok(f"decodes as tag36h11 id {mk['id']} at equal physical pitch", dec == mk["id"], f"decoded {dec}")
            ok("decoded corner order and positions match metadata (<= 2 px)", err is not None and err <= 2.0,
               f"max corner error {err:.2f} px" if err is not None else "no corners")
        tb = mk["outer_incl_margin_px"]
        ok("tag and its margin do not cover a module",
           not any(tb[0] < b[2] and b[0] < tb[2] and tb[1] < b[3] and b[1] < tb[3] for b in bb))
    if lut is not None:
        cols = set(map(tuple, lut[:, ::-1].tolist())) | {(0, 0, 0), (255, 255, 255)}
        u = np.unique(img.reshape(-1, 3), axis=0)
        extra = [c for c in map(tuple, u.tolist()) if c not in cols]
        ok("clean raster: only palette colours + tag black/white (nothing burned in)", not extra,
           f"{len(extra)} foreign colours")
    d = out.get("_fault_dT")
    if d is not None and ann["faults"]:
        mask = np.zeros(d.shape, bool)
        for f in ann["faults"]:
            if f["bbox_px"]:
                a, b, c, e = [int(v) for v in f["bbox_px"]]
                mask[b:e, a:c] = True
        tot = float(d[d > 0.2].sum())
        frac = float(d[(d > 0.2) & mask].sum()) / tot if tot > 0 else 1.0
        ok("fault boxes hold >= 80 % of the faults' temperature change", frac >= 0.8, f"{frac * 100:.1f} % inside")
    live = out["live"]
    bad_keys = set(live) - LIVE_KEYS
    banned = {"modules", "module", "module_id", "panels", "panel_id", "faults", "fault", "fault_ids", "bbox", "bbox_px",
              "severity", "affected_cells", "rows", "layout", "count", "n_faulty", "route", "status", "visibility"}
    found = []

    def walk(o):
        if isinstance(o, dict):
            for k, v in o.items():
                if k in banned:
                    found.append(k)
                walk(v)
        elif isinstance(o, list):
            for v in o:
                walk(v)
    walk(live)
    ok("live_geometry.json holds no answers (no modules, faults, counts, layout, routes)", not bad_keys and not found,
       f"unexpected keys {sorted(bad_keys)} {sorted(set(found))}" if bad_keys or found else "")
    blocking = [c for c in checks if not c["ok"] and c.get("blocking", True)]
    return dict(passed=not blocking, commissioned=st == "consistent", calibration_status=st, checks=checks)


# ---------------------------------------------------------------- export
def _png(img):
    ok, b = cv2.imencode(".png", img, [cv2.IMWRITE_PNG_COMPRESSION, 3])
    return b.tobytes()


def _sha(b):
    return hashlib.sha256(b).hexdigest()


def export(out, folder, allow_provisional=False):
    """Write <scene>_live.zip and <scene>_full.zip into folder. Refuses if a geometry check failed, and, unless
    allow_provisional, if the calibration is not consistent."""
    v = out["validation"]
    if not v["passed"]:
        raise RuntimeError("Validation failed, nothing exported: " +
                           "; ".join(c["check"] for c in v["checks"] if not c["ok"] and c.get("blocking", True)))
    if not v["commissioned"] and not allow_provisional:
        raise RuntimeError(f"Calibration is '{v['calibration_status']}': remeasure, or export with allow_provisional "
                           f"for testing only (marked not commissioned).")
    os.makedirs(folder, exist_ok=True)
    name = out["scenario"].get("scene_name", "scene")
    screen_b = _png(out["screen"])
    back = cv2.imdecode(np.frombuffer(screen_b, np.uint8), cv2.IMREAD_COLOR)
    if not np.array_equal(back, out["screen"]):
        raise RuntimeError("screen.png does not decode back identical")
    sha = _sha(screen_b)
    ann = copy.deepcopy(out["annotations"])
    ann["display"]["screen_sha256"] = sha
    live = copy.deepcopy(out["live"])
    live["files"]["screen_sha256"] = sha
    files = {
        "screen.png": screen_b,
        "thermal.png": _png(out["thermal"]),
        "live_geometry.json": json.dumps(live, indent=1).encode(),
    }
    full_extra = {
        "scenario.json": json.dumps(out["scenario"], indent=2).encode(),
        "annotations.json": json.dumps(ann, indent=1).encode(),
        "evaluation/annotated.png": _png(out["annotated"]),
        "evaluation/modules.csv": _modules_csv(ann),
        "evaluation/faults.csv": _faults_csv(ann),
        "evaluation/labels_screen.txt": out["labels"].encode(),
        "evaluation/labels_thermal.txt": out["labels"].encode(),     # same raster, same coordinates
        "evaluation/classes.txt": ("\n".join(ann["classes"]) + "\n").encode(),
        "evaluation/validation.json": json.dumps(out["validation"], indent=1).encode(),
    }

    def manifest(fs, kind):
        return json.dumps(dict(format=EXPORT_FORMAT, tool=VERSION, archive=kind, scene_name=name,
                               scene_id=ann["scene_id"], created=ann["created"],
                               calibration_status=ann["display"]["calibration_status"],
                               commissioned=ann["display"]["commissioned"],
                               sha256={k: _sha(b) for k, b in sorted(fs.items())},
                               note=("live archive: give only this to live perception/mapping" if kind == "live" else
                                     "full archive: annotations.json, scenario.json and evaluation/ are evaluation-only")),
                          indent=1).encode()
    paths = {}
    for kind, fs in (("live", dict(files)), ("full", dict(files, **full_extra))):
        fs["manifest.json"] = manifest(fs, kind)
        p = os.path.join(folder, f"{name}_{kind}.zip")
        with zipfile.ZipFile(p, "w", zipfile.ZIP_DEFLATED) as z:
            for k, b in fs.items():
                z.writestr(k, b)
        paths[kind] = p
    with open(os.path.join(folder, "screen.png"), "wb") as f:        # plain copy for the display player
        f.write(screen_b)
    return paths


def _modules_csv(ann):
    s = io.StringIO()
    w = csv.writer(s)
    w.writerow(["module_id", "row", "block", "index_in_row", "status", "partial", "visibility", "x0", "y0", "x1", "y1",
                "vis_x0", "vis_y0", "vis_x1", "vis_y1", "wall_x0_m", "wall_y0_m", "wall_x1_m", "wall_y1_m", "fault_ids"])
    for m in ann["modules"]:
        f, v, wm = m["full_polygon_px"], m["visible_polygon_px"], m["full_polygon_wall_m"]
        w.writerow([m["id"], m["row"], m["block"], m["index_in_row"], m["status"], m["partial"], m["visibility"],
                    f[0][0], f[0][1], f[2][0], f[2][1], v[0][0], v[0][1], v[2][0], v[2][1],
                    wm[0][0], wm[0][1], wm[2][0], wm[2][1], " ".join(m["fault_ids"])])
    return s.getvalue().encode()


def _faults_csv(ann):
    s = io.StringIO()
    w = csv.writer(s)
    w.writerow(["fault_id", "module_id", "class", "class_index", "severity", "amplitude_K", "x0", "y0", "x1", "y1",
                "affected_cells"])
    for f in ann["faults"]:
        b = f["bbox_px"] or [None] * 4
        w.writerow([f["fault_id"], f["module_id"], f["cls"], f["class_index"], f["severity"], f["amplitude_K"], *b,
                    " ".join(c["id"] for c in f["affected_cells"])])
    return s.getvalue().encode()


def reproduce(scenario_json_path):
    with open(scenario_json_path, encoding="utf-8") as f:
        return render(json.load(f))
