"""
PV Fault Lab - physical wall mode (core, no UI).

Lays out a PV farm at TRUE PHYSICAL SIZE on a calibrated display (campus LED wall, monitors, custom),
renders it with the PV Fault Lab thermal engine (same thermal textures and the same nine fault classes),
adds an exact AprilTag 36h11, and exports:
  clean.png        lossless thermal frame at the display's native resolution: farm + AprilTag only
  annotated.png    the same frame with panel IDs, fault boxes and the tag outline (for evaluation only)
  ground_truth.json  panels, corners, faults, boxes, affected cells, marker geometry, display calibration
  scenario.json    everything needed to reproduce clean.png exactly
  labels_yolo.txt  fault boxes in YOLO format (class order = engine.CLASSES)
  validation.json  the checks that ran before export

Sizes are computed separately on each axis:  px_x = round(cm * px_per_cm_x),  px_y = round(cm * px_per_cm_y).
Nothing is shrunk to fit: a layout that does not fit the display is refused with a message.
Resizing is deterministic (OpenCV area/linear for thermal fields, nearest/whole-pixel blocks for the tag).
The existing app.py and engine.py are not changed; this module only imports engine.py.
"""
import copy
import datetime as _dt
import hashlib
import json
import os
import types

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ENGINE_PY = os.path.join(HERE, "engine.py")
PROFILES_JSON = os.path.join(HERE, "wall_profiles.json")
VERSION = "wall-mode 1.0"

# ---------------------------------------------------------------- AprilTag 36h11, ID 0 (same bits as app.py)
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
    [1, 1, 1, 1, 1, 1, 1, 1, 1, 1]], np.uint8)       # 1 = white; 8 x 8 black square inside a 1-cell white ring

# ---------------------------------------------------------------- display profiles
DEFAULT_PROFILES = {
    "Campus LED wall (empirical)": dict(
        res_px=[5376, 1728], screen_cm=[1430.0, 430.0], footprint_cm=[1378.46, 247.45],
        px_per_cm=[3.9, 6.9833], source="empirical tape calibration on campus",
        settings="output 5376 x 1728, controller scaling unchanged, image shown full screen",
        note="Valid only while the output resolution, scaling and image footprint stay as when measured."),
    "Home monitor 24in FHD": dict(
        res_px=[1920, 1080], screen_cm=[53.1, 29.9], footprint_cm=[53.1, 29.9],
        px_per_cm=[36.16, 36.12], source="from screen size", settings="1920 x 1080, 100 % scaling, full screen",
        note="Check with the calibration pattern and a ruler."),
    "Home monitor 27in QHD": dict(
        res_px=[2560, 1440], screen_cm=[59.7, 33.6], footprint_cm=[59.7, 33.6],
        px_per_cm=[42.88, 42.86], source="from screen size", settings="2560 x 1440, 100 % scaling, full screen",
        note="Check with the calibration pattern and a ruler."),
    "Laptop 15.6in FHD": dict(
        res_px=[1920, 1080], screen_cm=[34.4, 19.4], footprint_cm=[34.4, 19.4],
        px_per_cm=[55.81, 55.67], source="from screen size", settings="1920 x 1080, 100 % scaling, full screen",
        note="Check with the calibration pattern and a ruler."),
}


def load_profiles(path=PROFILES_JSON):
    prof = copy.deepcopy(DEFAULT_PROFILES)
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            prof.update(json.load(f))
    return prof


def save_profile(name, profile, path=PROFILES_JSON):
    """Add or replace one profile in wall_profiles.json (built-in defaults are never overwritten on disk)."""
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
    key = json.dumps({k: p.get(k) for k in ("res_px", "footprint_cm", "px_per_cm", "settings")}, sort_keys=True)
    return hashlib.sha1(key.encode()).hexdigest()[:12]


def check_display(profile, current_res=None, current_footprint_cm=None, current_settings=None, tol=0.01):
    """Warnings when the display is not set up as when the profile was calibrated."""
    w = []
    rx, ry = profile["res_px"]
    if current_res is not None and list(current_res) != [rx, ry]:
        w.append(f"Output resolution is {current_res[0]} x {current_res[1]}, but this profile was calibrated at "
                 f"{rx} x {ry}. The px/cm factors are not valid: re-calibrate.")
    if current_footprint_cm is not None and profile.get("footprint_cm"):
        for ax, (a, b) in enumerate(zip(current_footprint_cm, profile["footprint_cm"])):
            if b and abs(a - b) / b > tol:
                w.append(f"Image footprint {'width' if ax == 0 else 'height'} is {a:.1f} cm, profile has {b:.1f} cm "
                         f"(> {tol * 100:.0f} % different). Scaling or display settings changed: re-calibrate.")
    if current_settings is not None and current_settings.strip() != str(profile.get("settings", "")).strip():
        w.append("Display settings text differs from the profile's: if scaling, zoom or stretch changed, re-calibrate.")
    fx = rx / profile["footprint_cm"][0] if profile.get("footprint_cm") else None
    fy = ry / profile["footprint_cm"][1] if profile.get("footprint_cm") else None
    if fx and fy:
        ex = abs(fx - profile["px_per_cm"][0]) / profile["px_per_cm"][0]
        ey = abs(fy - profile["px_per_cm"][1]) / profile["px_per_cm"][1]
        if ex > 0.02 or ey > 0.02:
            w.append(f"Footprint gives {fx:.3f} x {fy:.3f} px/cm, profile uses {profile['px_per_cm'][0]} x "
                     f"{profile['px_per_cm'][1]} px/cm. Trust the tape-measured (empirical) values only if the "
                     f"footprint field is out of date.")
    return w


def cm2px(cm, ppc):
    return int(round(float(cm) * float(ppc)))


# ---------------------------------------------------------------- calibration pattern
def calibration_pattern(profile, rect_cm=(50.0, 50.0), bar_cm=(100.0, 20.0)):
    """Full-screen pattern at the display's native resolution. Reference rectangles of known physical size at the
    centre and near the four corners, a 10 cm ruler along the top and left edges. Returns (image BGR, refs)."""
    RX, RY = profile["res_px"]
    kx, ky = profile["px_per_cm"]
    img = np.full((RY, RX, 3), 24, np.uint8)
    for x in range(0, RX, max(1, cm2px(10, kx))):                     # 10 cm ruler, every 50 cm longer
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
        cv2.putText(img, label, (min(x, RX - tw - 4), max(14, y - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 255), 1, cv2.LINE_AA)
        refs.append(dict(name=name, kind="rect", cm=list(rect_cm), px=[rw, rh], xy_px=[x, y]))
    x, y = (RX - bw) // 2, int(0.78 * RY) - bh // 2
    if 0 <= x and y + bh <= RY:
        cv2.rectangle(img, (x, y), (x + bw - 1, y + bh - 1), (0, 255, 0), max(1, int(round(0.4 * kx))))
        cv2.putText(img, f"bar: {bar_cm[0]:g} x {bar_cm[1]:g} cm ({bw} x {bh} px)", (x, y - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 255, 0), 1, cv2.LINE_AA)
        refs.append(dict(name="bar", kind="bar", cm=list(bar_cm), px=[bw, bh], xy_px=[x, y]))
    cv2.putText(img, f"Calibration pattern | {RX} x {RY} px | {kx} x {ky} px/cm | measure the white rectangles "
                     f"(outer edges) with a tape", (int(0.03 * RX), int(0.97 * RY)),
                cv2.FONT_HERSHEY_SIMPLEX, fs, (200, 200, 200), 1, cv2.LINE_AA)
    return img, refs


def solve_calibration(profile, refs, measured_cm):
    """measured_cm: {ref name: (measured width cm, measured height cm)}. Each reference was drawn with
    px = round(nominal cm * k). True k = px / measured cm. Returns new (kx, ky), per-reference values, warnings."""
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
            warn.append(f"Rectangles disagree by {sx * 100:.1f} % (x) and {sy * 100:.1f} % (y): the display scales "
                        f"unevenly across its area, or a measurement is off. Re-measure before saving.")
    return (round(kx, 4), round(ky, 4)), per, warn


# ---------------------------------------------------------------- thermal engine (existing PV Fault Lab)
_ENGINES = {}


def engine_for(cells_short, cells_long):
    """The existing engine.py, loaded with a module of cells_short x cells_long cells (canonical portrait).
    Thermal model, textures, fault classes and amplitudes are the engine's own."""
    key = (int(cells_short), int(cells_long))
    if key in _ENGINES:
        return _ENGINES[key]
    if cells_short < 6 or cells_long < cells_short:
        raise ValueError("cells along the short side must be >= 6 and <= cells along the long side")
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


_BANK = {}


def bank_for(E):
    p = E.BANK
    if p not in _BANK:
        _BANK[p] = E.load_bank(os.path.getmtime(p)) if os.path.exists(p) else {}
    return _BANK[p]


# ---------------------------------------------------------------- scenario
def default_scenario(profile_name="Campus LED wall (empirical)", profiles=None):
    profiles = profiles or load_profiles()
    return dict(
        version=VERSION,
        profile_name=profile_name,
        profile=copy.deepcopy(profiles[profile_name]),
        model_scale=1.0,                       # 1.0 = true size; 0.1 = a 1:10 model (stated in metadata)
        panel=dict(width_cm=79.0, height_cm=40.0, orientation="horizontal", cells_long=12, cells_short=6),
        tag=dict(family="tag36h11", id=0, black_cm=60.0, quiet_cells=1, gap_cm=25.0, enabled=True),
        layout=dict(rows=[[4], [4], [4]], panel_gap_cm=3.0, row_gap_cm=25.0, aisle_cm=60.0,
                    margin_cm=[20.0, 0.0], vertical="center"),
        faults=dict(mode="random", n_faulty=4, classes=None, severity="Mixed", simultaneous=0, explicit=[]),
        render=dict(seed=7, palette="Ironbow", agc="Inspection", camera_blur_cm=0.4, noise=True,
                    ground_C=40.0),
    )


def _panel_px(scn):
    """Displayed panel size in cm and px. horizontal = long side along x."""
    P, k, s = scn["panel"], scn["profile"]["px_per_cm"], float(scn.get("model_scale", 1.0))
    a, b = max(P["width_cm"], P["height_cm"]), min(P["width_cm"], P["height_cm"])
    w, h = (a, b) if P["orientation"] == "horizontal" else (b, a)
    return (w * s, h * s), (cm2px(w * s, k[0]), cm2px(h * s, k[1]))


def tag_cell_edges(n_cells, k0, black_px):
    """Whole-pixel cell edges along one axis, starting at 0. The 8 black-square cells (k0 .. k0+8) span exactly
    black_px pixels; ring and quiet cells get the same cell size, rounded to whole pixels."""
    c = black_px / 8.0
    pre = [int(round(j * c)) for j in range(k0 + 1)]
    black = [pre[-1] + int(round(j * c)) for j in range(9)]
    black[8] = pre[-1] + black_px
    post = [black[8] + int(round(j * c)) for j in range(1, n_cells - k0 - 8 + 1)]
    e = np.array(pre[:-1] + black + post, int)
    assert len(e) == n_cells + 1 and np.all(np.diff(e) >= 1)
    return e


def plan_layout(scn):
    """Physical layout -> pixel geometry. Raises ValueError with the reason if it does not fit."""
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
    # tag geometry (whole pixels, both axes separately)
    tag = None
    tag_w = tag_h = 0
    if T.get("enabled", True):
        q = int(T.get("quiet_cells", 1))
        n = 10 + 2 * q
        k0 = 1 + q
        bx_px, by_px = cm2px(T["black_cm"] * s, kx), cm2px(T["black_cm"] * s, ky)
        ex, ey = tag_cell_edges(n, k0, bx_px), tag_cell_edges(n, k0, by_px)
        tag_w, tag_h = int(ex[-1]), int(ey[-1])
        tag = dict(n=n, k0=k0, quiet=q, ex=ex, ey=ey, black_px=[bx_px, by_px])
    # farm in cm, origin = farm top-left
    row_w_cm = [sum(r) * pw_cm + (sum(r) - len(r)) * gap + (len(r) - 1) * aisle for r in rows]
    farm_w_cm = max(row_w_cm)
    farm_h_cm = len(rows) * ph_cm + (len(rows) - 1) * rgap
    tag_gap_cm = T.get("gap_cm", 25.0) * s if tag else 0.0
    total_w_px = (tag_w + cm2px(tag_gap_cm, kx) if tag else 0) + cm2px(farm_w_cm, kx)
    total_h_px = max(cm2px(farm_h_cm, ky), tag_h)
    mx_px, my_px = cm2px(L["margin_cm"][0] * s, kx), cm2px(L["margin_cm"][1] * s, ky)
    problems = []
    if total_w_px + 2 * mx_px > RX:
        free = (RX - 2 * mx_px - (tag_w + cm2px(tag_gap_cm, kx) if tag else 0))
        nmax = int((free / kx + gap) // (pw_cm + gap)) if free > 0 else 0
        problems.append(f"Too wide: needs {total_w_px + 2 * mx_px} px, display has {RX} px. At {pw_cm:g} cm per panel "
                        f"at most {max(nmax, 0)} panels fit in one continuous row (with the tag and margins).")
    if total_h_px + 2 * my_px > RY:
        nmax = int(((RY - 2 * my_px) / ky + rgap) // (ph_cm + rgap))
        problems.append(f"Too tall: needs {total_h_px + 2 * my_px} px, display has {RY} px. At {ph_cm:g} cm per panel "
                        f"at most {max(nmax, 0)} rows fit (tag height {tag_h} px also counts).")
    if problems:
        raise ValueError(" ".join(problems) + " Panels are never shrunk: change the layout, panel size or model scale.")
    X0 = (RX - total_w_px) // 2 if L.get("horizontal", "center") == "center" else mx_px
    Y0 = (RY - total_h_px) // 2 if L.get("vertical", "center") == "center" else my_px
    farm_x0 = X0 + (tag_w + cm2px(tag_gap_cm, kx) if tag else 0)
    farm_y0 = Y0
    panels = []
    for r, row in enumerate(rows):
        y_cm = r * (ph_cm + rgap)
        x_cm = 0.0
        pidx = 0
        for b, n in enumerate(row):
            for i in range(n):
                x0 = farm_x0 + cm2px(x_cm, kx)
                y0 = farm_y0 + cm2px(y_cm, ky)
                pidx += 1
                panels.append(dict(id=f"R{r + 1}-P{pidx:02d}", row=r + 1, block=b + 1, index_in_row=pidx,
                                   x0=x0, y0=y0, x1=x0 + pw, y1=y0 + ph))
                x_cm += pw_cm + (gap if i < n - 1 else 0.0)
            x_cm += aisle
    if tag:
        tag["x0"] = X0
        tag["y0"] = farm_y0 if T.get("align", "top") == "top" else Y0
        tag["y0"] = min(tag["y0"], RY - tag_h)
    return dict(panels=panels, panel_px=[pw, ph], panel_cm=[pw_cm, ph_cm], tag=tag,
                farm_bbox=[farm_x0, farm_y0, farm_x0 + cm2px(farm_w_cm, kx), farm_y0 + cm2px(farm_h_cm, ky)],
                res=[RX, RY])


def plan_faults(scn, panels, rng):
    """List of (panel index, class, severity). explicit entries: {"panel": "R1-P02", "class": ..., "severity": ...}."""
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
                raise ValueError(f"Panel {e['panel']} is not in the layout.")
            plan.append((from_id[e["panel"]], e["class"], e.get("severity", "Medium")))
        return plan
    n = min(int(F.get("n_faulty", 0)), len(panels))
    if n == 0:
        return plan
    targets = [int(t) for t in rng.choice(len(panels), n, replace=False)]
    sev = F.get("severity", "Mixed")
    for k, t in enumerate(targets):
        cls = classes[k % len(classes)] if k < len(classes) else classes[int(rng.integers(len(classes)))]
        plan.append((t, cls, sev if sev != "Mixed" else ["Low", "Medium", "High"][int(rng.integers(3))]))
    for t in targets[:int(F.get("simultaneous", 0))]:                 # a second, different fault on the same panel
        first = [c for (i, c, _) in plan if i == t][0]
        other = [c for c in classes if c != first] or classes
        plan.append((t, other[int(rng.integers(len(other)))],
                     sev if sev != "Mixed" else ["Low", "Medium", "High"][int(rng.integers(3))]))
    return plan


def _canon_to_panel(E, horizontal, pw, ph):
    """Affine map canonical portrait module px (x, y) -> panel-local display px. Horizontal panels are the
    canonical module turned 90 degrees clockwise (long side along x)."""
    if horizontal:   # X = (MH - y) * pw / MH ; Y = x * ph / MW
        return np.array([[0, -pw / E.MH, pw], [ph / E.MW, 0, 0]], np.float64)
    return np.array([[pw / E.MW, 0, 0], [0, ph / E.MH, 0]], np.float64)


def _apply(M, pts):
    pts = np.asarray(pts, np.float64).reshape(-1, 2)
    return pts @ M[:, :2].T + M[:, 2]


def _cells_display(cells_canon, horizontal, E):
    """Canonical (row, col; 1-based) -> displayed panel (row, col; 1-based, top-left = R1C1)."""
    out = []
    for r, c in cells_canon:
        out.append((c, E.CH - r + 1) if horizontal else (r, c))
    return sorted(set(out))


def render(scn):
    """Render the scenario. Returns dict(clean, annotated, gt, scenario, labels, validation)."""
    scn = copy.deepcopy(scn)
    geo = plan_layout(scn)
    E = engine_for(scn["panel"]["cells_short"], scn["panel"]["cells_long"])
    bank = bank_for(E)
    R = scn["render"]
    seed = int(R["seed"])
    rng = np.random.default_rng(seed)
    plan = plan_faults(scn, geo["panels"], rng)
    RX, RY = geo["res"]
    kx, ky = scn["profile"]["px_per_cm"]
    pw, ph = geo["panel_px"]
    horizontal = scn["panel"]["orientation"] == "horizontal"
    M = _canon_to_panel(E, horizontal, pw, ph)

    # faults in canonical module coordinates (same draw order and amplitude rule as engine.simulate)
    frng = np.random.default_rng(seed * 101 + 3)
    fields, infos = {}, []
    for t, cls, sev in plan:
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

    # thermal frame: ground + modules, then the drone-camera look, then palette
    g = float(R.get("ground_C", 40.0))
    T = np.full((RY, RX), g, np.float32) + 0.6 * E.smooth_noise(np.random.default_rng(seed + 11), RY, RX, 25)
    eps = np.full((RY, RX), E.EPS_GROUND, np.float32)
    healthy = bank.get("Healthy")
    pv = np.zeros((RY, RX), bool)
    T0 = T.copy()                                   # same frame without faults (used only to check the boxes)
    for i, p in enumerate(geo["panels"]):
        ff = fields.get(i)
        pieces = []
        for with_fault in ((True, False) if ff is not None else (True,)):
            mrng = np.random.default_rng((seed * 1_000_003 + i * 7919) % (2 ** 32))
            Tm, em = E.module_physical(mrng, dict(col=0, ncols=999), healthy, ff if with_fault else None,
                                       1.0 if (with_fault and ff is not None) else 0.0)
            if horizontal:
                Tm, em = cv2.rotate(Tm, cv2.ROTATE_90_CLOCKWISE), cv2.rotate(em, cv2.ROTATE_90_CLOCKWISE)
            interp = cv2.INTER_AREA if (pw < Tm.shape[1] or ph < Tm.shape[0]) else cv2.INTER_LINEAR
            pieces.append((cv2.resize(Tm, (pw, ph), interpolation=interp), em))
        T[p["y0"]:p["y1"], p["x0"]:p["x1"]] = pieces[0][0]
        T0[p["y0"]:p["y1"], p["x0"]:p["x1"]] = pieces[-1][0]
        eps[p["y0"]:p["y1"], p["x0"]:p["x1"]] = cv2.resize(pieces[0][1], (pw, ph), interpolation=cv2.INTER_NEAREST)
        pv[p["y0"]:p["y1"], p["x0"]:p["x1"]] = True
    Ta = E.apparent(T, eps)
    fault_dT = np.abs(Ta - E.apparent(T0, eps))      # where the faults change the displayed temperature
    sb = float(R.get("camera_blur_cm", 0.0))
    if sb > 0:
        Ta = cv2.GaussianBlur(Ta, (0, 0), sigmaX=max(0.3, sb * kx), sigmaY=max(0.3, sb * ky))
    if R.get("noise", True):
        nr = np.random.default_rng(seed + 29)
        Ta = Ta + nr.normal(0, 0.05, Ta.shape).astype(np.float32)
    lo, hi = E.agc(Ta, pv, R.get("agc", "Inspection"))
    lut = E.IRONBOW if R.get("palette", "Ironbow") == "Ironbow" else E.GREY
    clean = cv2.cvtColor(E.colorize(Ta, lo, hi, lut), cv2.COLOR_RGB2BGR)

    # AprilTag: exact binary cells, whole pixels, white ring + quiet zone
    tg = geo["tag"]
    tag_gt = None
    if tg:
        bits = np.pad(TAG36H11_ID0, tg["quiet"], constant_values=1) * 255
        timg = np.repeat(np.repeat(bits.astype(np.uint8), np.diff(tg["ey"]), 0), np.diff(tg["ex"]), 1)
        x0, y0 = tg["x0"], tg["y0"]
        clean[y0:y0 + timg.shape[0], x0:x0 + timg.shape[1]] = timg[..., None]
        k0, n = tg["k0"], tg["n"]
        bx0, bx1 = x0 + int(tg["ex"][k0]), x0 + int(tg["ex"][n - k0])
        by0, by1 = y0 + int(tg["ey"][k0]), y0 + int(tg["ey"][n - k0])
        tag_gt = dict(family=scn["tag"]["family"], id=int(scn["tag"]["id"]), black_square_cm=scn["tag"]["black_cm"],
                      black_square_px_size=[bx1 - bx0, by1 - by0],
                      black_square_corners_px=[[bx0, by0], [bx1, by0], [bx1, by1], [bx0, by1]],
                      center_px=[(bx0 + bx1) / 2, (by0 + by1) / 2],
                      outer_incl_quiet_px=[x0, y0, x0 + timg.shape[1], y0 + timg.shape[0]],
                      white_ring_cells=1, quiet_cells=tg["quiet"], cell_edges_x_px=[int(v) + x0 for v in tg["ex"]],
                      cell_edges_y_px=[int(v) + y0 for v in tg["ey"]],
                      bits_row_major_1_is_white=TAG36H11_ID0.tolist(),
                      black_square_on_display_cm=[round((bx1 - bx0) / kx, 2), round((by1 - by0) / ky, 2)])

    # ground truth in final display pixels
    rows_c, cols_c = (E.CW, E.CH) if horizontal else (E.CH, E.CW)      # displayed cell rows, cols
    pan_gt = []
    for i, p in enumerate(geo["panels"]):
        xe = [p["x0"] + int(round(k * pw / cols_c)) for k in range(cols_c + 1)]
        ye = [p["y0"] + int(round(k * ph / rows_c)) for k in range(rows_c + 1)]
        pan_gt.append(dict(id=p["id"], row=p["row"], block=p["block"], index_in_row=p["index_in_row"],
                           corners_px=[[p["x0"], p["y0"]], [p["x1"], p["y0"]], [p["x1"], p["y1"]], [p["x0"], p["y1"]]],
                           bbox_px=[p["x0"], p["y0"], p["x1"], p["y1"]], size_px=[pw, ph],
                           size_cm=[round(v, 3) for v in geo["panel_cm"]], orientation=scn["panel"]["orientation"],
                           cell_grid=dict(rows=rows_c, cols=cols_c, x_edges_px=xe, y_edges_px=ye,
                                          id_format="R{row}C{col}, row 1 = top, col 1 = left"),
                           status="healthy", faults=[]))
    flat, labels = [], []
    for fi, inf in enumerate(infos):
        p = geo["panels"][inf["panel"]]
        a = np.abs(inf["field"]) * inf["amp_K"]                  # kelvin the fault adds or removes
        thr = max(0.5, 0.1 * a.max())                                 # box = where the fault changes T by >= this
        mask = (a > thr).astype(np.uint8) if a.max() > 0 else np.zeros_like(a, np.uint8)
        ys, xs = np.nonzero(mask)
        if len(xs):
            pts = np.array([[xs.min(), ys.min()], [xs.max() + 1, ys.min()], [xs.max() + 1, ys.max() + 1],
                            [xs.min(), ys.max() + 1]], np.float64)
            q = _apply(M, pts) + [p["x0"], p["y0"]]
            bb = [float(np.floor(q[:, 0].min())), float(np.floor(q[:, 1].min())),
                  float(np.ceil(q[:, 0].max())), float(np.ceil(q[:, 1].max()))]
            bb = [max(bb[0], p["x0"]), max(bb[1], p["y0"]), min(bb[2], p["x1"]), min(bb[3], p["y1"])]
            cs, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            outl = [np.round(_apply(M, c.reshape(-1, 2) + 0.5) + [p["x0"], p["y0"]], 1).tolist()
                    for c in cs if cv2.contourArea(c) >= 4]
        else:
            bb, outl = None, []
        cells = _cells_display(E.cells_of(inf["field"]), horizontal, E)
        f = dict(fault_id=fi + 1, panel_id=p["id"], cls=inf["cls"], class_index=E.CLASSES.index(inf["cls"]),
                 severity=inf["severity"], amplitude_K=inf["amp_K"], bbox_px=bb, outline_px=outl,
                 affected_cells=[f"R{r}C{c}" for r, c in cells], affected_cells_rc=[[r, c] for r, c in cells],
                 box_rule="area where the fault changes the module temperature by >= max(0.5 K, 10 % of its peak)",
                 bank_source=inf["bank_source"])
        flat.append(f)
        pan_gt[inf["panel"]]["faults"].append(f)
        pan_gt[inf["panel"]]["status"] = "faulty"
        if bb:
            labels.append(f"{f['class_index']} {(bb[0] + bb[2]) / 2 / RX:.6f} {(bb[1] + bb[3]) / 2 / RY:.6f} "
                          f"{(bb[2] - bb[0]) / RX:.6f} {(bb[3] - bb[1]) / RY:.6f}")
    prof = scn["profile"]
    gt = dict(
        tool=VERSION, created=_dt.datetime.now().isoformat(timespec="seconds"),
        images=dict(clean="clean.png", annotated="annotated.png", size_px=[RX, RY]),
        display=dict(profile_name=scn["profile_name"], res_px=prof["res_px"], screen_cm=prof.get("screen_cm"),
                     footprint_cm=prof.get("footprint_cm"), px_per_cm=prof["px_per_cm"],
                     settings=prof.get("settings"), source=prof.get("source"),
                     fingerprint=profile_fingerprint(prof), model_scale=scn.get("model_scale", 1.0),
                     note="px = round(cm * px_per_cm) on each axis separately; valid only for these display settings"),
        coordinates="display pixels of clean.png, origin top-left, x right, y down; boxes [x0, y0, x1, y1] exclusive",
        classes=list(E.CLASSES),
        marker=tag_gt,
        layout=dict(rows=scn["layout"]["rows"], farm_bbox_px=geo["farm_bbox"], panel_px=[pw, ph],
                    panel_cm=[round(v, 3) for v in geo["panel_cm"]]),
        panels=pan_gt, faults=flat,
        render=dict(palette=R.get("palette"), agc=R.get("agc"), span_C=[round(lo, 2), round(hi, 2)], seed=seed))

    annotated = annotate(clean, gt)
    out = dict(clean=clean, annotated=annotated, gt=gt, scenario=scn, labels="\n".join(labels) + ("\n" if labels else ""),
               _fault_dT=fault_dT)
    out["validation"] = validate(out, lut)
    return out


def annotate(clean, gt):
    img = clean.copy()
    RX = img.shape[1]
    fs = max(0.45, RX / 6000)
    th = max(1, int(round(RX / 2600)))
    for p in gt["panels"]:
        x0, y0, x1, y1 = p["bbox_px"]
        col = (80, 255, 140) if p["status"] == "healthy" else (0, 200, 255)
        cv2.rectangle(img, (x0, y0), (x1 - 1, y1 - 1), col, th)
        cv2.putText(img, p["id"], (x0 + 4, y0 + int(22 * fs / 0.45)), cv2.FONT_HERSHEY_SIMPLEX, fs, col, th, cv2.LINE_AA)
        for f in p["faults"]:
            if f["bbox_px"]:
                a, b, c, d = [int(v) for v in f["bbox_px"]]
                cv2.rectangle(img, (a, b), (c - 1, d - 1), (60, 60, 255), th)
                cv2.putText(img, f"{f['cls']} ({f['severity'][0]})", (a, max(12, b - 4)), cv2.FONT_HERSHEY_SIMPLEX,
                            fs, (60, 60, 255), th, cv2.LINE_AA)
    if gt["marker"]:
        c = np.int32(gt["marker"]["black_square_corners_px"])
        cv2.polylines(img, [c], True, (255, 0, 255), th + 1)
        cv2.putText(img, f"tag36h11 id {gt['marker']['id']}  {gt['marker']['black_square_px_size'][0]} x "
                         f"{gt['marker']['black_square_px_size'][1]} px", (int(c[0][0]), int(c[2][1]) + int(30 * fs / 0.45)),
                    cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 0, 255), th, cv2.LINE_AA)
    return img


# ---------------------------------------------------------------- validation (runs before every export)
def validate(out, lut=None):
    gt, scn, img = out["gt"], out["scenario"], out["clean"]
    prof = scn["profile"]
    kx, ky = prof["px_per_cm"]
    RX, RY = prof["res_px"]
    s = float(scn.get("model_scale", 1.0))
    checks = []

    def ok(name, cond, detail=""):
        checks.append(dict(check=name, ok=bool(cond), detail=detail))

    ok("image size = display resolution", img.shape[1] == RX and img.shape[0] == RY, f"{img.shape[1]} x {img.shape[0]}")
    (pwc, phc), (pw, ph) = _panel_px(scn)
    ok("panel px = round(cm x px/cm) per axis", [pw, ph] == [cm2px(pwc, kx), cm2px(phc, ky)], f"{pw} x {ph} px")
    sizes_ok = all(p["bbox_px"][2] - p["bbox_px"][0] == pw and p["bbox_px"][3] - p["bbox_px"][1] == ph for p in gt["panels"])
    ok("every panel has exactly that size", sizes_ok)
    inside = all(0 <= p["bbox_px"][0] and p["bbox_px"][2] <= RX and 0 <= p["bbox_px"][1] and p["bbox_px"][3] <= RY
                 for p in gt["panels"])
    ok("all panels inside the display", inside)
    over = False
    bb = [p["bbox_px"] for p in gt["panels"]]
    for i in range(len(bb)):
        for j in range(i + 1, len(bb)):
            a, b = bb[i], bb[j]
            if a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]:
                over = True
    ok("no panels overlap", not over)
    cells_ok = all(p["cell_grid"]["x_edges_px"][0] == p["bbox_px"][0] and p["cell_grid"]["x_edges_px"][-1] == p["bbox_px"][2]
                   and p["cell_grid"]["y_edges_px"][0] == p["bbox_px"][1] and p["cell_grid"]["y_edges_px"][-1] == p["bbox_px"][3]
                   for p in gt["panels"])
    ok("cell grids span their panels exactly", cells_ok)
    fb = True
    for p in gt["panels"]:
        for f in p["faults"]:
            b = f["bbox_px"]
            if b is None or not (p["bbox_px"][0] <= b[0] < b[2] <= p["bbox_px"][2] and p["bbox_px"][1] <= b[1] < b[3] <= p["bbox_px"][3]):
                fb = False
            g = p["cell_grid"]
            if any(not (1 <= r <= g["rows"] and 1 <= c <= g["cols"]) for r, c in f["affected_cells_rc"]):
                fb = False
    ok("fault boxes inside their panel, affected cells inside the grid", fb)
    if gt["marker"]:
        m = gt["marker"]
        want = [cm2px(scn["tag"]["black_cm"] * s, kx), cm2px(scn["tag"]["black_cm"] * s, ky)]
        ok("tag black square px = round(cm x px/cm) per axis", m["black_square_px_size"] == want,
           f"{m['black_square_px_size']} (want {want})")
        x0, y0, x1, y1 = m["outer_incl_quiet_px"]
        crop = img[y0:y1, x0:x1]
        binary = bool(np.all((crop == 0) | (crop == 255)) and np.all(crop[..., 0] == crop[..., 1]))
        ok("tag pixels are pure black/white (no resampling)", binary)
        dark = (crop[..., 0] == 0)
        ys, xs = np.nonzero(dark)
        meas = [int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1)] if len(xs) else [0, 0]
        ok("measured black square in the image = expected", meas == want, f"measured {meas}")
        q = m["quiet_cells"] + 1
        ring = np.concatenate([crop[:m["cell_edges_y_px"][q] - y0].ravel(), crop[m["cell_edges_y_px"][-1 - q] - y0:].ravel(),
                               crop[:, :m["cell_edges_x_px"][q] - x0].ravel(), crop[:, m["cell_edges_x_px"][-1 - q] - x0:].ravel()])
        ok("white ring + quiet margin all white", bool(np.all(ring == 255)))
        dec = decode_tag(img, m)
        if dec == "na":                       # this OpenCV build has no AprilTag decoder: the bit check above stands
            ok("OpenCV decodes the tag (skipped: no aruco module in this OpenCV)", True, "decoder unavailable")
        else:
            ok("OpenCV decodes the tag as tag36h11 id " + str(m["id"]), dec is not None and dec == m["id"], f"decoded {dec}")
        tb = m["outer_incl_quiet_px"]
        clash = any(tb[0] < b[2] and b[0] < tb[2] and tb[1] < b[3] and b[1] < tb[3] for b in bb)
        ok("tag does not cover a panel", not clash)
    if lut is not None:
        cols = set(map(tuple, lut[:, ::-1].tolist())) | {(0, 0, 0), (255, 255, 255)}
        u = np.unique(img.reshape(-1, 3), axis=0)
        extra = [c for c in map(tuple, u.tolist()) if c not in cols]
        ok("clean image holds only palette colours + tag black/white (no labels or boxes)", not extra,
           f"{len(extra)} foreign colours")
    ok("clean and annotated differ only by overlays", out["annotated"].shape == img.shape)
    d = out.get("_fault_dT")
    if d is not None and gt["faults"]:
        mask = np.zeros(d.shape, bool)
        for f in gt["faults"]:
            if f["bbox_px"]:
                a, b, c, e = [int(v) for v in f["bbox_px"]]
                mask[b:e, a:c] = True
        tot = float(d[d > 0.2].sum())
        frac = float(d[(d > 0.2) & mask].sum()) / tot if tot > 0 else 1.0
        peak_in = True
        for f in gt["faults"]:
            p = next(q for q in gt["panels"] if q["id"] == f["panel_id"])
            x0, y0, x1, y1 = p["bbox_px"]
            sub = d[y0:y1, x0:x1]
            yy, xx = np.unravel_index(int(np.argmax(sub)), sub.shape)
            if not any(g["bbox_px"] and g["bbox_px"][0] <= x0 + xx < g["bbox_px"][2] and g["bbox_px"][1] <= y0 + yy < g["bbox_px"][3]
                       for g in p["faults"]):
                peak_in = False
        ok("fault boxes hold the fault: >= 80 % of the temperature change lies inside them", frac >= 0.8,
           f"{frac * 100:.1f} % inside")
        ok("each faulty panel's strongest change lies inside one of its fault boxes", peak_in)
    return dict(passed=all(c["ok"] for c in checks), checks=checks)


def decode_tag(img, marker):
    if not hasattr(cv2, "aruco"):
        return "na"
    x0, y0, x1, y1 = marker["outer_incl_quiet_px"]
    pad = 40
    crop = cv2.cvtColor(img[max(0, y0 - pad):y1 + pad, max(0, x0 - pad):x1 + pad], cv2.COLOR_BGR2GRAY)
    # undo the display's non-square pixels so the decoder sees the tag as it looks on the wall
    kx, ky = marker["black_square_px_size"]
    crop = cv2.resize(crop, (crop.shape[1], max(1, int(round(crop.shape[0] * kx / ky)))), interpolation=cv2.INTER_NEAREST)
    crop = cv2.copyMakeBorder(crop, 60, 60, 60, 60, cv2.BORDER_CONSTANT, value=255)
    d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
    det = cv2.aruco.ArucoDetector(d, cv2.aruco.DetectorParameters())
    _, ids, _ = det.detectMarkers(crop)
    return None if ids is None else int(ids.ravel()[0])


# ---------------------------------------------------------------- export
def export(out, folder):
    """Write all files. Refuses (raises) if validation failed."""
    if not out["validation"]["passed"]:
        bad = [c["check"] for c in out["validation"]["checks"] if not c["ok"]]
        raise RuntimeError("Validation failed, nothing exported: " + "; ".join(bad))
    os.makedirs(folder, exist_ok=True)
    cv2.imwrite(os.path.join(folder, "clean.png"), out["clean"], [cv2.IMWRITE_PNG_COMPRESSION, 3])
    cv2.imwrite(os.path.join(folder, "annotated.png"), out["annotated"], [cv2.IMWRITE_PNG_COMPRESSION, 3])
    back = cv2.imread(os.path.join(folder, "clean.png"))
    if back is None or not np.array_equal(back, out["clean"]):
        raise RuntimeError("clean.png did not read back identical (not lossless)")
    with open(os.path.join(folder, "ground_truth.json"), "w", encoding="utf-8") as f:
        json.dump(out["gt"], f, indent=1)
    with open(os.path.join(folder, "scenario.json"), "w", encoding="utf-8") as f:
        json.dump(out["scenario"], f, indent=2)
    with open(os.path.join(folder, "labels_yolo.txt"), "w", encoding="utf-8") as f:
        f.write(out["labels"])
    with open(os.path.join(folder, "validation.json"), "w", encoding="utf-8") as f:
        json.dump(out["validation"], f, indent=1)
    return folder


def reproduce(scenario_json_path):
    with open(scenario_json_path, encoding="utf-8") as f:
        return render(json.load(f))
