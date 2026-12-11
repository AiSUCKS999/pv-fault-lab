"""
PV Fault Lab v3: physically based thermal simulation.

  1. PHYSICAL TEMPERATURE of every surface
       modules  : operating temperature from irradiance + per-cell mismatch, cooler cell gaps, frame-edge
                  cooling, mounting-rail contact bands, junction box behind the glass
       ground   : from the material the photo shows (grass, dry soil, concrete/gravel), shade under the table
       faults   : heat sources inside the module with a class-specific signature, spread by conduction
  2. WHAT THE CAMERA SEES (8-14 um): emissivity and reflected cold sky
       glass e=0.86, anodised aluminium frame e=0.65, ground e=0.95, clear sky -10 C
  3. THE CAMERA: 640x512 microbolometer, 50 deg HFOV, flight height sets the ground sample distance;
       pixel integration (3x supersampling), optics blur, NETD noise, column/row fixed-pattern noise,
       vignetting, auto-gain like a drone camera, palette.

RGB = the real drone photo (Real farm) or real module photos on real ground (Generative).
Fault location and irregularity come from real InfraredSolarModules samples of the same class.

Run:  py -m streamlit run app.py
"""
import json
import os

import cv2
import numpy as np
import streamlit as st

HERE = os.path.dirname(os.path.abspath(__file__))
BANK = os.path.join(HERE, "fault_bank.npz")
SCENE = os.path.join(HERE, "scene")
PHOTOS = os.path.join(SCENE, "photos") if os.path.isdir(os.path.join(SCENE, "photos")) else HERE   # flat upload works too
GEN = os.path.join(HERE, "gen") if os.path.isdir(os.path.join(HERE, "gen")) else HERE
BGS = os.path.join(GEN, "backgrounds") if os.path.isdir(os.path.join(GEN, "backgrounds")) else GEN
SCENE_VER = 9          # bump when scene preparation changes, so cached scenes are rebuilt

# canonical module: portrait 1.0 m x 2.0 m, 6 x 12 cells, 8.3 mm per pixel
CELL, CW, CH, FR = 20, 6, 12, 4
MW, MH = CW * CELL, CH * CELL
MOD_LONG_M = 2.0

# camera
CAM_W, CAM_H, HFOV_DEG, SS = 640, 512, 50.0, 2
CELL_M = 0.166                     # cell edge, metres (IEC TS 62446-3 asks for >= 5 px across a cell)
T_SKY, T_AMB = -10.0, 34.0
EPS_GLASS, EPS_FRAME, EPS_GROUND = 0.86, 0.65, 0.95

# Root-cause faults only, the 10 most covered in the literature matrix (162 included papers):
# shading 65, debris/bird drops 27, soiling 26, cracks/broken glass 13, bypass diode 8, open circuit 8,
# short circuit 7, interconnect 3, junction box 2, PID 2 (vegetation, 1 paper, is a kind of shading).
# Hot cells / hotspots are how faults APPEAR (P-33, P-03, P-20, P-48), so they are not classes.
CLASSES = ["Shadowing", "Debris", "Soiling", "Cracking", "Diode", "Offline-Module", "Short-Circuit",
           "Junction-Box", "PID"]       # interconnect failure dropped (looked unconvincing; only 3 matrix papers)
NICE = {"Shadowing": "Shading (objects, poles, vegetation)", "Debris": "Debris / bird drops",
        "Soiling": "Soiling / dust band", "Cracking": "Cracks / broken glass", "Diode": "Bypass diode / substring",
        "Offline-Module": "Module open circuit", "Short-Circuit": "Short circuit (substring / module)",
        "Interconnect": "Cell interconnect failure", "Junction-Box": "Junction box overheating",
        "PID": "PID (potential-induced degr.)"}
PAPERS = {"Shadowing": 65, "Debris": 27, "Soiling": 26, "Cracking": 13, "Diode": 8, "Offline-Module": 8,
          "Short-Circuit": 7, "Interconnect": 3, "Junction-Box": 2, "PID": 2}
AMP = {"Shadowing": (8, 18), "Debris": (6, 15), "Soiling": (3, 10), "Cracking": (3, 8), "Diode": (5, 12),
       "Offline-Module": (5, 9), "Short-Circuit": (5, 12), "Interconnect": (2, 5), "Junction-Box": (10, 30),
       "PID": (2, 6)}
AMP_SEVERE = {"Cracking": (8, 20)}
SEVERITY_NOTE = {"Cracking": {"Low": "micro-crack: faint partial-cell warming (P-03)",
                              "Medium": "micro-crack: faint partial-cell warming (P-03)",
                              "High": "broken glass / severe crack: radial pattern + overheated cells (P-33)"}}
REPRESENTATION = {
    "Shadowing": "cold region + hot cell(s)", "Debris": "hot cell(s) / hotspot under the covered spot",
    "Soiling": "hot cells along the lower edge", "Cracking": "partial-cell warming → overheated cells / radial",
    "Diode": "substring pattern (1/3 or 2/3 of module)", "Offline-Module": "whole-module pattern",
    "Short-Circuit": "patchwork of hot cells (substring or module)", "Interconnect": "elongated streak (busbar)",
    "Junction-Box": "local hotspot at the box", "PID": "edge cells / chessboard"}
SIGNATURE = {
    "Shadowing": "shaded area cooler, cells in reverse bias overheat",
    "Debris": "bright or dark spots; covered cells heat up",
    "Soiling": "dust band at the lower edge, cells under it heat up",
    "Cracking": "mild: 1–4 K partial cell; severe: radial texture and heated cells",
    "Diode": "one or two substrings brighter, fairly uniform",
    "Offline-Module": "whole module uniformly warmer than its neighbours",
    "Short-Circuit": "irregular, unevenly heated cells",
    "Interconnect": "elongated warm streak along the busbar, 2–5 K",
    "Junction-Box": "hot area at the junction box position",
    "PID": "warmer cells along the module edge / chessboard"}
SOURCE = {"Shadowing": "P-33 PVF-10, P-48", "Debris": "P-33 PVF-10, P-03 DTU, P-20", "Soiling": "P-33 PVF-10, P-03 DTU",
          "Cracking": "P-03 DTU (mild), P-33 PVF-10 (broken glass)", "Diode": "P-33 PVF-10, P-03 DTU",
          "Offline-Module": "P-33 PVF-10", "Short-Circuit": "P-33 PVF-10", "Interconnect": "P-03 DTU",
          "Junction-Box": "P-33 PVF-10", "PID": "P-03 DTU"}
BANK_KEY = {"Shadowing": "Shadowing", "Debris": "Hot-Spot", "Soiling": "Soiling", "Cracking": "Cracking",
            "Diode": "Diode", "Offline-Module": "Offline-Module", "Short-Circuit": "Cell-Multi"}

_y, _x = np.mgrid[0:MH, 0:MW].astype(np.float32)
GAPMASK = ((_x % CELL == 0) | (_y % CELL == 0)).astype(np.float32)
FRAME = ((_x < FR) | (_x >= MW - FR) | (_y < FR) | (_y >= MH - FR)).astype(np.float32)
_d_edge = np.minimum(np.minimum(_x - FR, MW - 1 - FR - _x), np.minimum(_y - FR, MH - 1 - FR - _y)).clip(0)
EDGE_COOL = np.exp(-_d_edge / 4.0).astype(np.float32)                    # ~3 cm conduction into the frame
RAILS = (np.exp(-((_y - 0.22 * MH) / 3.0) ** 2) + np.exp(-((_y - 0.78 * MH) / 3.0) ** 2)).astype(np.float32)
JBOX = np.exp(-(((_x - MW / 2) / (CELL * 1.1)) ** 2 + ((_y - CELL * 1.0) / (CELL * 0.6)) ** 2)).astype(np.float32)


# ---------------------------------------------------------------- helpers
def smooth_noise(rng, h, w, sigma):
    n = cv2.GaussianBlur(rng.standard_normal((h, w)).astype(np.float32), (0, 0), sigma)
    return n / (n.std() + 1e-6)


def lut_from(points):
    xs = [p[0] for p in points]
    t = np.linspace(0, 1, 256)
    return np.stack([np.interp(t, xs, [p[1][c] for p in points]) for c in range(3)], 1).astype(np.uint8)


IRONBOW = lut_from([(0, (0, 0, 10)), (0.15, (30, 0, 90)), (0.33, (120, 0, 150)), (0.5, (200, 30, 90)),
                    (0.65, (240, 90, 20)), (0.8, (255, 170, 0)), (0.92, (255, 230, 80)), (1, (255, 255, 235))])
GREY = lut_from([(0, (0, 0, 0)), (1, (255, 255, 255))])


def colorize(T, lo, hi, lut):
    return lut[np.clip((T - lo) / max(hi - lo, 1e-3) * 255, 0, 255).astype(np.uint8)]


def warp_canon(dst, src_img, Hc, alpha=None):
    """Warp a canonical-module image into dst through homography Hc (canonical -> dst pixels)."""
    q = cv2.perspectiveTransform(np.float32([[[0, 0]], [[MW, 0]], [[MW, MH]], [[0, MH]]]), Hc).reshape(4, 2)
    Hd, Wd = dst.shape[:2]
    x0, y0 = np.floor(q.min(0)).astype(int)
    x1, y1 = np.ceil(q.max(0)).astype(int) + 1
    x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, Wd), min(y1, Hd)
    if x1 <= x0 or y1 <= y0:
        return
    T = np.array([[1, 0, -x0], [0, 1, -y0], [0, 0, 1]], np.float64) @ Hc
    size = (x1 - x0, y1 - y0)
    w = cv2.warpPerspective(src_img, T, size, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    a = cv2.warpPerspective(np.ones((MH, MW), np.float32) if alpha is None else alpha, T, size,
                            flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    reg = dst[y0:y1, x0:x1]
    if reg.ndim == 3:
        a = a[..., None]
    reg[:] = reg * (1 - a) + w * a


def warp_into(dst, src_img, m, alpha=None):
    warp_canon(dst, src_img, m["Hm"], alpha)


# ---------------------------------------------------------------- data
@st.cache_resource(max_entries=4)
def load_bank(mtime):
    z = np.load(BANK, allow_pickle=False)
    bank = {}
    for k in z.files:
        if k.startswith("src_"):
            continue
        kind, cls = k.split("__", 1)
        if kind != "module":
            continue
        bank[cls] = (np.stack([clean(p, cls) for p in z[k].astype(np.float32)]), z["src_" + k])
    return bank


def clean(p, cls):
    h, w = p.shape
    p = cv2.resize(p[2:h - 2, 2:w - 2], (w, h), interpolation=cv2.INTER_CUBIC)
    if cls in ("Healthy", "Offline-Module"):
        return p
    out = np.sign(p) * np.clip(np.abs(p) - 0.2, 0, None) / 0.8
    if cls not in ("Shadowing", "Vegetation"):
        out = np.maximum(out, -0.12)
    return out.astype(np.float32)


def finish_scene(rgb, mods, fill_edges=False):
    """Homographies, scale (photo px per metre) and the ground's PHYSICAL temperature from its material."""
    H, W = rgb.shape[:2]
    src = np.float32([[0, 0], [MW, 0], [MW, MH], [0, MH]])
    longs = []
    for m in mods:
        q = np.float32(m["quad"])
        m["Hm"] = cv2.getPerspectiveTransform(src, q)
        m["c"] = q.mean(0)
        longs.append(np.linalg.norm(q[3] - q[0]))
    ppm = float(np.median(longs)) / MOD_LONG_M
    pmask = np.zeros((H, W), np.uint8)
    for m in mods:
        cv2.fillConvexPoly(pmask, np.int32(np.round(m["quad"])), 1)
    f = rgb.astype(np.float32) / 255
    r, g, b = f[..., 0], f[..., 1], f[..., 2]
    lum = 0.3 * r + 0.59 * g + 0.11 * b
    sat = f.max(-1) - f.min(-1)
    veg = np.clip((g - (r + b) / 2) * 7, 0, 1)
    soil = np.clip((r - b) * 4.5, 0, 1) * (1 - veg)
    gray = np.clip((lum - 0.45) * 3, 0, 1) * np.clip(1 - sat * 5, 0, 1) * (1 - veg)
    shade = np.clip((0.33 - lum) * 4, 0, 1)
    water = np.clip((b - np.maximum(r, g)) * 6, 0, 1) * np.clip((0.6 - lum) * 3, 0, 1)
    # sunlit material temperatures (C): grass transpires, dry soil bakes, concrete/gravel in between
    T = T_AMB + 6 + 18 * soil + 13 * gray
    T = T * (1 - veg) + (T_AMB + 7) * veg                              # sunlit grass ~40 C (P-16: 38-42 C)
    T = T * (1 - shade) + (T_AMB + 1.5) * shade
    T = T * (1 - water) + (T_AMB - 4) * water                           # open water stays below air temperature
    # the table shades the ground right under it
    under = cv2.dilate(pmask, np.ones((5, 5), np.uint8))
    under = cv2.GaussianBlur(under.astype(np.float32), (0, 0), max(1.0, ppm * 0.15))
    T = T * (1 - under) + (T_AMB + 1) * under
    T = cv2.GaussianBlur(T.astype(np.float32), (0, 0), max(0.6, ppm * 0.03))     # ~3 cm lateral heat spread
    detail = (lum - cv2.GaussianBlur(lum, (0, 0), max(1.0, ppm * 0.1))).astype(np.float32)
    # panel glass the photo shows but no module outline covers (cut-off modules at the edges):
    # render it as plain healthy panel - solid glass at module temperature, the photo's white frames cooler
    rb = rgb.astype(np.int16)
    glass = ((rb[..., 2] > rb[..., 0] + 12) & (rb[..., 2] >= rb[..., 1] - 8) & (rb[..., 2] > 50)).astype(np.uint8)
    frame_px = ((lum > 0.68) & (sat < 0.12)).astype(np.uint8)                 # white module frames / rails
    panel = cv2.morphologyEx(glass | frame_px, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    panel = cv2.morphologyEx(panel, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
    panel = panel & (1 - cv2.dilate(pmask, np.ones((5, 5), np.uint8)))
    n_, lab_, st_, _ = cv2.connectedComponentsWithStats(panel)
    big = np.zeros_like(panel)
    for i in range(1 if fill_edges else n_, n_):                              # real photos only; panel-sized pieces
        if st_[i, cv2.CC_STAT_AREA] > (0.5 * ppm) ** 2:
            big[lab_ == i] = 1
    fr = (frame_px & big).astype(np.float32)
    big_f = cv2.GaussianBlur(big.astype(np.float32), (0, 0), 0.8)
    T_panel = 61.5 - 9.0 * fr
    T = T * (1 - big_f) + T_panel * big_f
    eps0 = (EPS_GROUND * (1 - big_f) + (EPS_GLASS * (1 - fr) + EPS_FRAME * fr) * big_f).astype(np.float32)
    detail = detail * (1 - big_f)                                             # glass has no ground texture
    return {"rgb": rgb, "mods": mods, "ppm": ppm, "Tg": T.astype(np.float32), "gdetail": detail,
            "pmask": pmask.astype(bool), "eps0": eps0}


def photo_catalog():                                        # re-read each run; skip photos whose files are gone
    cat = json.load(open(os.path.join(PHOTOS, "catalog.json"), encoding="utf-8"))
    return [c_ for c_ in cat if os.path.exists(os.path.join(PHOTOS, c_["id"] + ".jpg"))
            and os.path.exists(os.path.join(PHOTOS, c_["id"] + ".json"))]


def load_real_scene(pid):
    f_ = os.path.join(PHOTOS, pid + ".jpg")
    return _load_real_scene(pid, os.path.getmtime(f_), os.path.getmtime(os.path.join(PHOTOS, pid + ".json")), SCENE_VER)


@st.cache_resource(max_entries=4)
def _load_real_scene(pid, _m1, _m2, _ver):
    rgb = cv2.cvtColor(cv2.imread(os.path.join(PHOTOS, pid + ".jpg")), cv2.COLOR_BGR2RGB)
    meta = json.load(open(os.path.join(PHOTOS, pid + ".json"), encoding="utf-8"))
    return finish_scene(rgb, meta["modules"] if meta.get("no_extend") else extend_edges(rgb, meta["modules"]), fill_edges=True)


def extend_edges(rgb, mods, passes=3):
    """Panels the photo shows but nobody outlined (cut by the frame, or skipped): add them as
    'partial' modules by stepping one module pitch from an outlined neighbour, so they render
    as real modules (frame, cells) instead of a flat strip. Partial modules never get faults."""
    H, W = rgb.shape[:2]
    rb = rgb.astype(np.int16)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    glass = ((rb[..., 2] > rb[..., 0] + 12) & (rb[..., 2] >= rb[..., 1] - 8) & (rb[..., 2] > 50)) | \
            ((hsv[..., 2] > 173) & (hsv[..., 1] < 31))
    glass = cv2.morphologyEx(glass.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    cover = np.zeros((H, W), np.uint8)
    for m in mods:
        cv2.fillPoly(cover, [np.array(m["quad"], np.int32)], 1)
    out = [dict(m) for m in mods]
    frontier = list(out)
    for _ in range(passes):
        new = []
        for m in frontier:
            q = np.array(m["quad"], np.float64)
            h, v = q[1] - q[0], q[3] - q[0]
            for step in (h * 1.025, -h * 1.025, v * 1.02, -v * 1.02):
                c = q + step
                full = np.zeros((H + 2 * 400, W + 2 * 400), np.uint8)
                cv2.fillPoly(full, [(c + 400).astype(np.int32)], 1)
                area = full.sum()
                cm = full[400:400 + H, 400:400 + W]
                inside = cm.sum()
                if area == 0 or inside < 0.08 * area or inside > 0.9 * area:
                    continue                                  # only panels cut by the photo edge
                if (cm & cover).sum() > 0.25 * inside:
                    continue
                if (cm & glass).sum() < 0.6 * inside:
                    continue
                nm = {"quad": c.round(2).tolist(), "partial": True, "id": m.get("id", "") + "+",
                      "row": m.get("row"), "col": m.get("col"), "array": m.get("array"),
                      "cx": float(c[:, 0].mean()), "cy": float(c[:, 1].mean())}
                cover |= cm
                new.append(nm)
        out += new
        frontier = new
        if not new:
            break
    return out


@st.cache_resource(max_entries=4)
def gen_assets():
    mods = np.load(os.path.join(GEN, "real_modules.npz"))["rgb"]
    rd = lambda f: cv2.cvtColor(cv2.imread(os.path.join(GEN, f)), cv2.COLOR_BGR2RGB)
    grounds = {"grass": [rd("ground_grass.jpg")], "dry": [rd("ground_dry1.jpg"), rd("ground_dry2.jpg")]}
    return mods, grounds


def synth_ground(texs, H, W, rng, patch=220):
    """Ground of any size from real ground photos: overlapping random patches, feathered."""
    patch = int(min([patch] + [min(t.shape[0], t.shape[1]) - 1 for t in texs]))
    acc = np.zeros((H, W, 3), np.float32)
    wsum = np.zeros((H, W), np.float32)
    win = np.outer(np.hanning(patch), np.hanning(patch)).astype(np.float32) + 1e-3
    step = patch // 2
    for y in range(-step, H, step):
        for x in range(-step, W, step):
            tex = texs[int(rng.integers(len(texs)))]
            ty, tx = rng.integers(0, tex.shape[0] - patch + 1), rng.integers(0, tex.shape[1] - patch + 1)
            p = tex[ty:ty + patch, tx:tx + patch].astype(np.float32)
            if rng.random() < 0.5:
                p = p[:, ::-1]
            y0, x0 = max(y, 0), max(x, 0)
            y1, x1 = min(y + patch, H), min(x + patch, W)
            if y1 <= y0 or x1 <= x0:
                continue
            pp = p[y0 - y:y1 - y, x0 - x:x1 - x]
            ww = win[y0 - y:y1 - y, x0 - x:x1 - x]
            acc[y0:y1, x0:x1] += pp * ww[..., None]
            wsum[y0:y1, x0:x1] += ww
    return acc / wsum[..., None]


LOCATIONS = {  # the old tool's five generative sites; safe region = where arrays may stand (fractions)
    "grass_open": ("Open grass field", "bg_grass_open.png", (0.07, 0.08, 0.93, 0.92)),
    "agri_field_new": ("Agricultural field", "bg_agri_field_new.png", (0.10, 0.12, 0.92, 0.90)),
    "desert_track": ("Desert utility site", "bg_desert_track.png", (0.12, 0.12, 0.88, 0.80)),
    "rooftop_warehouse": ("Warehouse rooftop", "bg_rooftop_warehouse.png", (0.05, 0.08, 0.95, 0.85)),
    "floating_water": ("Floating PV water site", "bg_floating_water.png", (0.20, 0.16, 0.80, 0.80)),
}


@st.cache_resource(max_entries=4)
def gen_scene(location, rows, arrays_per_row, lseed, irregular=True, _ver=None):
    """Old-tool layouts: 1-6 rows x 1-6 arrays per row, every array a 2x2 group of modules.
    Modules are real module photos (image_11) laid on the old tool's site backgrounds."""
    real_mods, _ = gen_assets()
    name, fname, (sx0, sy0, sx1, sy1) = LOCATIONS[location]
    bg = cv2.cvtColor(cv2.imread(os.path.join(BGS, fname)), cv2.COLOR_BGR2RGB)
    S = 2048 / bg.shape[1]
    bg = cv2.resize(bg, (2048, int(round(bg.shape[0] * S))), interpolation=cv2.INTER_CUBIC)
    H, W = bg.shape[:2]
    rgb = bg.astype(np.float32)
    rng = np.random.default_rng(lseed)
    rx0, ry0, rx1, ry1 = sx0 * W, sy0 * H, sx1 * W, sy1 * H
    # landscape modules (2 m x 1 m), array = 2 x 2 modules
    gap_r = 0.03
    pitch_x, pitch_y = 1.45, 2.1                                      # array spacing (x) and row spacing for shadows (y)
    mh = min((rx1 - rx0) / (arrays_per_row * pitch_x * (4 + gap_r)), (ry1 - ry0) / (rows * pitch_y * (2 + gap_r)))
    mh = min(mh, 0.045 * W)                                           # keep small layouts at a realistic scale
    mw, g = 2 * mh, gap_r * mh
    aw, ah = 2 * mw + g, 2 * mh + g
    tot_w = arrays_per_row * aw * pitch_x - aw * (pitch_x - 1)
    tot_h = rows * ah * pitch_y - ah * (pitch_y - 1)
    ox = (rx0 + rx1) / 2 - tot_w / 2
    oy = (ry0 + ry1) / 2 - tot_h / 2
    sh = np.zeros((H, W), np.float32)
    mods = []
    order = rng.permutation(len(real_mods))
    k = 0
    for r_ in range(rows):
        for a_ in range(arrays_per_row):
            jx = rng.normal(0, 0.06 * aw) if irregular else 0
            jy = rng.normal(0, 0.05 * ah) if irregular else 0
            stagger = (0.35 * aw if (irregular and r_ % 2) else 0)
            ax = ox + a_ * aw * pitch_x + jx + stagger * (1 if tot_w + stagger < rx1 - rx0 else 0)
            ay = oy + r_ * ah * pitch_y + jy
            cv2.rectangle(sh, (int(ax + 0.10 * aw), int(ay + 0.25 * ah)), (int(ax + aw * 1.12), int(ay + ah * 1.28)), 1, -1)
            for mr in range(2):
                for mc in range(2):
                    x, y = ax + mc * (mw + g), ay + mr * (mh + g)
                    q = np.float32([[x, y], [x + mw, y], [x + mw, y + mh], [x, y + mh]])
                    q = np.roll(q, -1, axis=0)                        # landscape: canonical long side along x
                    mods.append({"quad": q.tolist(), "row": r_ + 1, "col": a_ * 2 + mc + 1, "ncols": arrays_per_row * 2,
                                 "array": f"R{r_ + 1}A{a_ + 1}", "id": f"R{r_ + 1} A{a_ + 1} M{mr * 2 + mc + 1}",
                                 "partial": False, "_img": real_mods[order[k % len(order)]]})
                    k += 1
    sh = cv2.GaussianBlur(sh, (0, 0), max(2.0, 0.06 * ah))
    rgb *= (1 - 0.5 * sh)[..., None]
    finish_scene(np.zeros((H, W, 3), np.uint8), mods)               # homographies for placing the photos
    target = real_mods.reshape(-1, 3).mean(0) * rng.uniform(0.95, 1.04)
    for m in mods:                                                    # one site = one lighting
        img = cv2.resize(m.pop("_img"), (MW, MH), interpolation=cv2.INTER_CUBIC).astype(np.float32)
        img = img - img.mean((0, 1)) + target * rng.uniform(0.98, 1.02)
        warp_into(rgb, img, m)
    return finish_scene(np.clip(rgb, 0, 255).astype(np.uint8), mods)


# ---------------------------------------------------------------- fault in module coordinates
# Each class has its own thermal signature (IEC TS 62446-3 style); a real InfraredSolarModules sample of the
# same class decides WHERE it sits on the module and adds its real irregularity.
def cellbox(c, r):
    m = np.zeros((MH, MW), np.float32)
    m[r * CELL + 1:(r + 1) * CELL, c * CELL + 1:(c + 1) * CELL] = 1
    return m


def hot_cell(c, r, rng):
    """A heated cell as UAV thermography shows it (PVF-10): cell-shaped, but not a flat square.
    The defect point inside the cell is hottest, the fill is uneven, corners and edges are soft."""
    cx, cy = (c + rng.uniform(0.25, 0.75)) * CELL, (r + rng.uniform(0.25, 0.75)) * CELL
    peak = np.exp(-(((_x - cx) ** 2 + (_y - cy) ** 2) / (2 * (CELL * rng.uniform(0.3, 0.5)) ** 2)))
    box = cv2.GaussianBlur(cellbox(c, r), (0, 0), 1.3)
    uneven = 1 + 0.06 * smooth_noise(rng, MH, MW, 4)
    return (box * (0.55 + 0.45 * peak) * uneven).astype(np.float32)


def substring(k):                                  # 3 bypass-diode substrings = 2 cell columns each
    m = np.zeros((MH, MW), np.float32)
    m[1:MH - 1, 2 * k * CELL + 1:(2 * k + 2) * CELL] = 1
    return m


def blades(rng, x_lo, x_hi, max_h):
    """Grass blades growing up from the module's lower edge: (polylines, thickness)."""
    out = []
    for _ in range(int((x_hi - x_lo) * 1.4)):
        x0 = rng.uniform(x_lo, x_hi)
        h = rng.uniform(0.25, 1.0) ** 1.2 * max_h
        lean = rng.normal(0, 0.45)
        pts = np.array([(x0 + lean * h * t ** 2, MH - 1 - h * t) for t in np.linspace(0, 1, 7)], np.int32)
        out.append(pts)
    return out


def make_fault(cls, pat, rng, severity="Medium"):
    """Returns (thermal field in -1..1 relative units, RGB colour or None, RGB alpha or None)."""
    if pat is not None:
        p = pat.copy()
        if rng.random() < 0.5:
            p = p[:, ::-1]
        if rng.random() < 0.5:
            p = p[::-1]
        tex = cv2.resize(np.abs(p), (MW, MH), interpolation=cv2.INTER_CUBIC)
        tex = tex / (tex.max() + 1e-6)
        pc = cv2.resize(np.abs(p), (CW, CH), interpolation=cv2.INTER_AREA)
        order = np.argsort(pc.ravel())[::-1]       # cells ranked by the real sample's heat
    else:
        tex = np.full((MH, MW), 0.5, np.float32)
        order = rng.permutation(CW * CH)
    cells = [(int(i % CW), int(i // CW)) for i in order]
    f = np.zeros((MH, MW), np.float32)
    col = a = None

    if cls == "Cell":                              # one whole cell, uniformly hot, sharp cell edges
        c, r = cells[0]
        f = hot_cell(c, r, rng)
    elif cls == "Cell-Multi":                      # 2-5 separate hot cells
        n = int(rng.integers(2, 6))
        pick = [cells[0]] + [cells[i] for i in rng.choice(np.arange(3, len(cells)), n - 1, replace=False)]
        for c, r in pick:
            f += hot_cell(c, r, rng) * rng.uniform(0.55, 1.0)
    elif cls in ("Hot-Spot", "Hot-Spot-Multi"):    # small point inside a cell, very hot, round
        n = 1 if cls == "Hot-Spot" else int(rng.integers(2, 5))
        pick = cells[:1] + [cells[i] for i in rng.choice(np.arange(2, len(cells)), n - 1, replace=False)]
        for c, r in pick:
            cx, cy = (c + rng.uniform(0.25, 0.75)) * CELL, (r + rng.uniform(0.25, 0.75)) * CELL
            sg = CELL * rng.uniform(0.2, 0.32)          # 3-5 cm across: what a real defect hotspot spans
            f = np.maximum(f, np.exp(-(((_x - cx) ** 2 + (_y - cy) ** 2) / (2 * sg * sg))) + 0.15 * cellbox(c, r))
    elif cls == "Diode":          # one (or two) full substrings, uniform, warmer near the box
        k = int(rng.integers(3))
        ks = [k] if rng.random() < 0.7 else [k, (k + int(rng.integers(1, 3))) % 3]   # 1 or 2 diodes
        for kk in ks:
            f = np.maximum(f, substring(kk))
        cellf = rng.normal(1.0, 0.12, (CH, CW)).astype(np.float32)
        for _ in range(int(rng.integers(1, 4))):                  # P-03: a few cells noticeably hotter
            cellf[int(rng.integers(CH)), 2 * ks[0] + int(rng.integers(2))] *= rng.uniform(1.2, 1.45)
        uneven = cv2.GaussianBlur(cv2.resize(cellf, (MW, MH), interpolation=cv2.INTER_NEAREST), (0, 0), 1.6)
        f = cv2.GaussianBlur(f, (0, 0), 2.0) * uneven * (1 + 0.1 * (1 - _y / MH))
    elif cls == "Offline-Module":                  # whole module evenly warm
        f[FR:MH - FR, FR:MW - FR] = 1
        f *= 0.92 + 0.08 * tex
    elif cls == "Cracking" and severity == "High":  # P-33 broken panel: radial texture + heated cells
        cls = "Broken-Glass"
    if cls == "Cracking":                          # cracked cells: warm area cut sharply along one crack line
        c, r = cells[0]                            # that runs across 2-3 neighbouring cells
        cx, cy = (c + rng.uniform(0.3, 0.7)) * CELL, (r + rng.uniform(0.3, 0.7)) * CELL
        ang = rng.uniform(0, np.pi)
        d = (_x - cx) * np.sin(ang) - (_y - cy) * np.cos(ang)
        along = (_x - cx) * np.cos(ang) + (_y - cy) * np.sin(ang)
        reach = rng.uniform(1.2, 2.2) * CELL
        band = np.exp(-np.maximum(np.abs(along) - reach, 0) / 4.0)          # crack length
        warm = np.clip(d / (0.7 * CELL), 0, 1) ** 0.5 * (d > 0)               # one side of the crack heats
        cellsmask = np.zeros((MH, MW), np.float32)
        for dc in (-1, 0, 1):
            for dr in (-1, 0, 1):
                if 0 <= c + dc < CW and 0 <= r + dr < CH:
                    cellsmask = np.maximum(cellsmask, cellbox(c + dc, r + dr))
        f = cv2.GaussianBlur(cellsmask, (0, 0), 1.0) * warm * band * (1 + 0.1 * smooth_noise(rng, MH, MW, 3))
        f += 0.25 * np.exp(-(d / 1.2) ** 2) * band * cellsmask                # the crack line itself
    elif cls == "Interconnect":                    # P-03: elongated streak from the busbar, 2-5 C
        c, r = cells[0]
        bx = c * CELL + CELL * rng.choice([0.2, 0.4, 0.6, 0.8])
        n = int(rng.integers(1, 3))
        y0, y1 = r * CELL + 2, min(MH - FR, (r + n) * CELL - 2)
        streak = ((np.abs(_x - bx) < CELL * 0.18) & (_y > y0) & (_y < y1)).astype(np.float32)
        f = cv2.GaussianBlur(streak, (0, 0), 1.5) * (0.8 + 0.2 * np.exp(-((_y - (y0 + y1) / 2) / (CELL * 0.6)) ** 2))
        f += 0.35 * cv2.GaussianBlur(cellbox(c, r), (0, 0), 1.5)
    elif cls == "Broken-Glass":                    # P-33 broken panel: radial crack texture + heated cells
        cx, cy = rng.uniform(0.25, 0.75) * MW, rng.uniform(0.2, 0.8) * MH
        layer = np.zeros((MH, MW), np.float32)
        tips = []
        for k in range(int(rng.integers(8, 13))):                # radial cracks, slightly kinked
            ang = 2 * np.pi * k / 10 + rng.normal(0, 0.22)
            L = rng.uniform(1.2, 3.2) * CELL
            pts = [np.array([cx, cy])]
            for _ in range(8):
                ang += rng.normal(0, 0.12)
                pts.append(pts[-1] + np.array([np.cos(ang), np.sin(ang)]) * L / 8)
            cv2.polylines(layer, [np.int32(pts)], False, 1.0, 1, cv2.LINE_AA)
            tips.append(pts)
        for _ in range(int(rng.integers(3, 6))):                 # short cross-links between neighbouring cracks
            i_ = int(rng.integers(len(tips)))
            p1 = tips[i_][int(rng.integers(2, 8))]
            p2 = tips[(i_ + 1) % len(tips)][int(rng.integers(2, 8))]
            cv2.line(layer, tuple(np.int32(p1)), tuple(np.int32(p2)), 1.0, 1, cv2.LINE_AA)
        c0, r0 = int(np.clip(cx // CELL, 0, CW - 1)), int(np.clip(cy // CELL, 0, CH - 1))
        hot = [(c0, r0)] + [(c0 + dc, r0 + dr) for dc, dr in rng.permutation([(1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (-1, -1)])[:int(rng.integers(1, 4))]]
        for c_, r_ in hot:                                          # separate cell-shaped hot spots near the impact
            if 0 <= c_ < CW and 0 <= r_ < CH:
                f += hot_cell(int(c_), int(r_), rng) * rng.uniform(0.45, 1.0)
        f += 0.45 * cv2.GaussianBlur(layer, (0, 0), 0.6)            # cracks show as thin warm lines in IR
        col = np.zeros((MH, MW, 3), np.float32)
        col[:] = (210, 218, 230)
        a = 0.75 * cv2.GaussianBlur(layer, (0, 0), 0.4)
    elif cls == "Junction-Box":                    # P-33: hot area where the junction box sits
        jx = MW / 2 + rng.choice([0, -1, 1]) * CELL * rng.uniform(0, 1.2)
        f = np.exp(-(((_x - jx) / (CELL * 0.9)) ** 2 + ((_y - CELL * 1.0) / (CELL * 0.55)) ** 2))
    elif cls == "Short-Circuit":                   # P-33: irregular, unevenly heated cells
        k = int(rng.integers(3))
        cols_ = range(2 * k, 2 * k + 2) if rng.random() < 0.6 else range(CW)        # substring or whole module
        frac = rng.uniform(0.25, 0.45)
        for c_ in cols_:
            for r_ in range(CH):
                if rng.random() < frac:
                    f += hot_cell(c_, r_, rng) * rng.uniform(0.35, 1.0)
    elif cls == "PID":                             # P-03: edge cells / chess pattern in advanced PID
        for c_ in range(CW):
            for r_ in range(CH):
                edge = c_ in (0, CW - 1) or r_ in (0, CH - 1)
                chess = (c_ + r_) % 2 == 0
                w = (rng.uniform(0.6, 1.0) if edge else 0) + (rng.uniform(0.0, 0.45) if chess else 0)
                if w > 0.05:
                    f += hot_cell(c_, r_, rng) * min(w, 1.0)
    elif cls == "Shadowing" and rng.random() < 0.3:  # vegetation shading the lower edge
        cls = "Vegetation"
    if cls == "Shadowing":                         # soft shadow, a few K cooler; worst-shaded cell turns hot
        sm = np.zeros((MH, MW), np.float32)
        if rng.random() < 0.5:                     # pole / mast: broad soft band across the module
            x0 = rng.uniform(0.2, 0.8) * MW
            w = rng.uniform(0.7, 1.3) * CELL
            slope = rng.uniform(-0.35, 0.35)
            sm = (np.abs(_x - (x0 + slope * (_y - MH / 2))) < w).astype(np.float32)
        else:                                      # object near an edge: large soft elongated shadow
            cx = rng.uniform(0.15, 0.85) * MW
            cy = rng.choice([rng.uniform(-0.05, 0.15), rng.uniform(0.85, 1.05)]) * MH
            ax, ay = rng.uniform(1.8, 3.0) * CELL, rng.uniform(2.5, 4.5) * CELL
            sm = ((((_x - cx) / ax) ** 2 + ((_y - cy) / ay) ** 2) < 1).astype(np.float32)
        sm = cv2.GaussianBlur(sm, (0, 0), CELL * 0.6)              # penumbra: shadows have soft edges
        sm = sm / (sm.max() + 1e-6)
        cov = cv2.resize(sm, (CW, CH), interpolation=cv2.INTER_AREA)
        r, c = np.unravel_index(np.argmax(cov), cov.shape)
        f = -0.16 * sm + hot_cell(int(c), int(r), rng)
        col = np.zeros((MH, MW, 3), np.float32)
        col[:] = (8, 12, 20)
        a = 0.5 * sm
    elif cls == "Soiling":                         # P-33 dust band: cells under the band heat up
        hgt = rng.uniform(0.5, 1.4) * CELL
        edge = MH - FR - hgt + 0.3 * CELL * smooth_noise(rng, 9, MW, 10)[4]
        band = cv2.GaussianBlur((_y > edge).astype(np.float32), (0, 0), 2.0)
        fbm = 0.6 * smooth_noise(rng, MH, MW, 2) + 0.4 * smooth_noise(rng, MH, MW, 6)
        fbm = (fbm - fbm.min()) / (np.ptp(fbm) + 1e-6)
        cov = cv2.resize(band, (CW, CH), interpolation=cv2.INTER_AREA)
        for c_ in range(CW):
            for r_ in range(CH):
                if cov[r_, c_] > 0.15:
                    f += hot_cell(c_, r_, rng) * min(1.0, cov[r_, c_] * 1.6) * rng.uniform(0.5, 1.0)
        f += 0.15 * band
        col = np.zeros((MH, MW, 3), np.float32)
        col[:] = (156, 132, 98)
        a = band * (0.45 + 0.45 * fbm)
    elif cls == "Debris":                          # P-33 debris, P-03 punctual soiling: shaded cells -> hotspots
        col = np.zeros((MH, MW, 3), np.float32)
        a = np.zeros((MH, MW), np.float32)
        for c_, r_ in cells[:int(rng.integers(1, 4))]:
            cx, cy = (c_ + rng.uniform(0.2, 0.8)) * CELL, (r_ + rng.uniform(0.2, 0.8)) * CELL
            bird = rng.random() < 0.65
            blob = np.zeros((MH, MW), np.float32)
            if bird:                               # bird drop: white irregular splat
                for _ in range(int(rng.integers(3, 7))):
                    cv2.circle(blob, (int(cx + rng.normal(0, CELL * 0.12)), int(cy + rng.normal(0, CELL * 0.12))),
                               int(rng.uniform(0.08, 0.2) * CELL), 1.0, -1, cv2.LINE_AA)
                tint = np.array([232, 228, 216], np.float32)
            else:                                  # leaf: brown elongated
                cv2.ellipse(blob, (int(cx), int(cy)), (int(CELL * rng.uniform(0.3, 0.5)), int(CELL * rng.uniform(0.12, 0.2))),
                            rng.uniform(0, 180), 0, 360, 1.0, -1, cv2.LINE_AA)
                tint = np.array([120, 84, 44], np.float32) * rng.uniform(0.8, 1.2)
            blob = cv2.GaussianBlur(blob, (0, 0), 0.7)
            col = col * (1 - blob[..., None]) + tint * blob[..., None]
            a = np.maximum(a, 0.92 * blob)
            f += hot_cell(c_, r_, rng) * rng.uniform(0.6, 1.0) - 0.25 * blob
        k = int(cells[0][0] // 2)                  # the affected substring warms slightly (P-03)
        f += 0.03 * cv2.GaussianBlur(substring(k), (0, 0), 3)
    elif cls == "Vegetation":                      # grass over the lower edge: blades cool, shaded cells hot
        c0 = float(rng.uniform(0, CW - 2.5)) * CELL
        span = rng.uniform(1.5, 3.5) * CELL
        bl = blades(rng, c0, min(MW, c0 + span), rng.uniform(1.8, 3.2) * CELL)
        bmask = np.zeros((MH, MW), np.float32)
        col = np.zeros((MH, MW, 3), np.float32)
        for pts in bl:
            th = int(rng.integers(1, 3))
            g = np.array([72, 100, 48]) * rng.uniform(0.6, 1.25)
            cv2.polylines(col, [pts], False, tuple(float(v) for v in g), th, cv2.LINE_AA)
            cv2.polylines(bmask, [pts], False, 1.0, th, cv2.LINE_AA)
        shade = cv2.resize(cv2.GaussianBlur(bmask, (0, 0), 3), (CW, CH), interpolation=cv2.INTER_AREA)
        hot = np.zeros((MH, MW), np.float32)
        for r in range(CH):
            for c in range(CW):
                if shade[r, c] > 0.12:
                    hot += hot_cell(c, r, rng) * min(1.0, shade[r, c] * 3)
        f = 0.9 * hot - 0.5 * cv2.GaussianBlur(bmask, (0, 0), 0.8)
        a = np.clip(bmask, 0, 1) * 0.92
    # lateral conduction through glass/backsheet: sharp core plus a few-cm halo
    f = (0.75 * cv2.GaussianBlur(f, (0, 0), 0.8) + 0.25 * cv2.GaussianBlur(f, (0, 0), 6)) * (1 - FRAME)
    f = np.where(f > 0, f * (1 - 0.45 * GAPMASK), f)
    if a is not None:
        a = (a * (1 - FRAME)).astype(np.float32)
    return f.astype(np.float32), col, a


# ---------------------------------------------------------------- thermal engine
def to_K(t):
    return t + 273.15


def apparent(T, eps, t_refl=T_SKY):
    """Temperature a broadband LWIR camera reads: emitted + reflected sky (Stefan-Boltzmann weighting)."""
    return (eps * to_K(T) ** 4 + (1 - eps) * to_K(t_refl) ** 4) ** 0.25 - 273.15


def module_physical(rng, m, healthy, fault_field=None, amp=0.0):
    """Physical temperature (C) and emissivity of one module in canonical coordinates."""
    n = m.get("ncols", 20)
    Tm = 62.0 + rng.normal(0, 0.25) - (0.4 if m.get("col") in (1, n) else 0.0)     # small spread (PVF-10: ~0.5 C)
    cells = cv2.resize(rng.normal(0, 0.2, (CH, CW)).astype(np.float32), (MW, MH), interpolation=cv2.INTER_NEAREST)
    cells = cv2.GaussianBlur(cells, (0, 0), 1.0)                                      # per-cell mismatch
    tex = 0
    if healthy is not None:
        tex = cv2.resize(healthy[0][int(rng.integers(len(healthy[0])))], (MW, MH), interpolation=cv2.INTER_CUBIC) * 0.2
    T = Tm + cells + tex - 0.7 * GAPMASK - 3.0 * EDGE_COOL - 1.1 * RAILS + 1.8 * JBOX
    if fault_field is not None:
        T = T + amp * fault_field
    T = T * (1 - FRAME) + (Tm - 9.0) * FRAME
    tilt = (_y / MH - 0.5) * 0.4                                                       # sky reflection varies along the tilt
    eps = EPS_GLASS * (1 - FRAME) + EPS_FRAME * FRAME
    return (T + tilt).astype(np.float32), eps.astype(np.float32)


def render_scene(scene, rng, bank, faults, gain, seed, out_w=2400):
    """Render the WHOLE scene as one large drone-style thermal image (for the LED screen) plus the RGB."""
    Hp, Wp = scene["rgb"].shape[:2]
    ppm = scene["ppm"]
    k = Wp / out_w                                                         # photo px per output px
    out_h = int(round(Hp / k))
    gsd = k / ppm
    A = np.array([[k, 0, 0], [0, k, 0], [0, 0, 1]], np.float64)
    Ainv = np.linalg.inv(A)
    Tg = cv2.resize(scene["Tg"], (out_w, out_h), interpolation=cv2.INTER_AREA if k > 1 else cv2.INTER_LINEAR)
    gd = cv2.resize(scene["gdetail"], (out_w, out_h), interpolation=cv2.INTER_AREA if k > 1 else cv2.INTER_LINEAR)
    fine = smooth_noise(rng, out_h, out_w, max(0.6, 0.03 / gsd)) * 0.9
    coarse = cv2.resize(smooth_noise(rng, out_h // 8 + 1, out_w // 8 + 1, max(0.5, 0.4 / gsd / 8)), (out_w, out_h))
    if "eps0" in scene:
        eps = cv2.resize(scene["eps0"], (out_w, out_h), interpolation=cv2.INTER_AREA if k > 1 else cv2.INTER_LINEAR)
    else:                                                    # scene cached by an older version
        eps = np.full((out_h, out_w), EPS_GROUND, np.float32)
    gw = np.clip((eps - EPS_GLASS) / (EPS_GROUND - EPS_GLASS), 0, 1)        # 1 = ground, 0 = panel glass
    T = Tg + (8 * gd + fine + 0.8 * coarse) * gw
    healthy = bank.get("Healthy")
    for i, m in enumerate(scene["mods"]):
        mrng = np.random.default_rng(hash((int(m["c"][0]), int(m["c"][1]))) % (2 ** 32) + int(seed))
        ff, amp = faults.get(i, (None, 0.0))
        Tm, em = module_physical(mrng, m, healthy, ff, amp * gain)
        Hc = Ainv @ m["Hm"]
        warp_canon(T, Tm, Hc)
        warp_canon(eps, em, Hc)
    Ta = apparent(T, eps)
    pv = eps < 0.9
    # camera look: optics blur, detector noise, fixed-pattern noise, vignetting
    Tc = cv2.GaussianBlur(Ta.astype(np.float32), (0, 0), 0.9)
    yy, xx = np.mgrid[0:out_h, 0:out_w]
    Tc -= 0.5 * (((xx - out_w / 2) / (out_w / 2)) ** 2 + ((yy - out_h / 2) / (out_h / 2)) ** 2) / 2
    Tc += rng.normal(0, 0.05, (out_h, out_w)) + rng.normal(0, 0.03, (1, out_w)) + rng.normal(0, 0.015, (out_h, 1))
    R = cv2.resize(scene["rgb_f"], (out_w, out_h), interpolation=cv2.INTER_AREA if k > 1 else cv2.INTER_CUBIC)
    return Tc.astype(np.float32), R, gsd, A, pv


def agc(T, pv=None, mode="Inspection"):
    """Inspection: a narrow span around the healthy modules, as a thermographer sets it.
    Auto: like the drone camera, robust min..max of the frame."""
    if mode == "Inspection" and pv is not None and pv.sum() > 50:
        base = float(np.median(T[pv]))
        ground = T[~pv] if (~pv).sum() > 50 else T
        g_lo = float(np.percentile(ground, 2))
        # low end just under the coolest ground, so the background stays readable (P-16: floor 38-42 C)
        return min(base - 10.0, g_lo - 3.0), base + 12.0
    return float(np.percentile(T, 0.3)), float(np.percentile(T, 99.97)) + 0.5


def mark(img, A, m, color=(80, 255, 140)):
    q = np.float32(m["quad"]).reshape(-1, 1, 2)
    p = cv2.perspectiveTransform(q, np.linalg.inv(A)).reshape(-1, 2)
    out = img.copy()
    cv2.polylines(out, [np.int32(np.round(p))], True, color, 2, cv2.LINE_AA)
    return out


def zoom(img, A, m, pad=2.2, out_h=520):
    p = cv2.perspectiveTransform(np.float32(m["quad"]).reshape(-1, 1, 2), np.linalg.inv(A)).reshape(-1, 2)
    c = p.mean(0)
    h = (p[:, 1].max() - p[:, 1].min()) * pad
    w = h * 1.4
    H, W = img.shape[:2]
    x0, x1 = int(max(0, c[0] - w / 2)), int(min(W, c[0] + w / 2))
    y0, y1 = int(max(0, c[1] - h / 2)), int(min(H, c[1] + h / 2))
    crop = img[y0:y1, x0:x1]
    s_ = out_h / max(crop.shape[0], 1)
    return cv2.resize(crop, (int(crop.shape[1] * s_), out_h), interpolation=cv2.INTER_CUBIC)


def cells_of(field):
    """Cells (row, col; 1-based, module coordinates, 6 x 12 = 72 cells) that the fault actually heats or cools."""
    if field is None:
        return []
    f = cv2.resize(np.abs(field).astype(np.float32), (CW, CH), interpolation=cv2.INTER_AREA)
    if f.max() <= 0:
        return []
    return [[int(r) + 1, int(c) + 1] for r, c in np.argwhere(f > 0.25 * f.max())]


def to_out(A, pts):
    return cv2.perspectiveTransform(np.float32(pts).reshape(-1, 1, 2), np.linalg.inv(A)).reshape(-1, 2)


def cell_quad(m, r, c):
    """Cell (1-based row, col) corners in photo px."""
    x0, x1, y0, y1 = (c - 1) * CELL, c * CELL, (r - 1) * CELL, r * CELL
    return cv2.perspectiveTransform(np.float32([[x0, y0], [x1, y0], [x1, y1], [x0, y1]]).reshape(-1, 1, 2),
                                    m["Hm"]).reshape(-1, 2)


def _clusters(vals, tol):
    order = np.argsort(vals)
    lab, cur, last = np.zeros(len(vals), int), 0, None
    for i in order:
        if last is not None and vals[i] - last > tol:
            cur += 1
        lab[i], last = cur, vals[i]
    return lab


def farm_inventory(scene):
    """What the drone will see: farm rows, arrays (tables), modules, cells. Partial = cut by the photo edge."""
    mods = scene["mods"]
    full = [i for i, m in enumerate(mods) if not m.get("partial")]
    arrays = {}
    for i in full:
        arrays.setdefault(mods[i].get("array", "A"), []).append(i)
    side = float(np.median([min(np.linalg.norm(np.subtract(mods[i]["quad"][1], mods[i]["quad"][0])),
                                np.linalg.norm(np.subtract(mods[i]["quad"][3], mods[i]["quad"][0]))) for i in full]))
    info = {}
    for a, idx in arrays.items():
        c = np.array([mods[i]["c"] for i in idx])
        nr = int(_clusters(c[:, 1], 0.5 * side).max() + 1)
        nc = int(_clusters(c[:, 0], 0.5 * side).max() + 1)
        info[a] = dict(modules=len(idx), layout=f"{nr}x{nc}", cy=float(c[:, 1].mean()), cx=float(c[:, 0].mean()),
                       h=float(np.ptp(c[:, 1]) + side))
    names = list(info)
    rowlab = _clusters(np.array([info[a]["cy"] for a in names]), 0.5 * float(np.median([info[a]["h"] for a in names])))
    for a, rl in zip(names, rowlab):
        info[a]["farm_row"] = int(rl) + 1
    for rl in set(rowlab):
        inrow = sorted([a for a, r in zip(names, rowlab) if r == rl], key=lambda a: info[a]["cx"])
        for k, a in enumerate(inrow):
            info[a]["array_in_row"] = k + 1
    n_full = len(full)
    layouts = {}
    for a in names:
        layouts[info[a]["layout"]] = layouts.get(info[a]["layout"], 0) + 1
    H, W = scene["rgb"].shape[:2]
    return dict(farm_rows=int(rowlab.max() + 1) if len(names) else 0, arrays=len(names), modules=n_full,
                modules_partial_edge=len(mods) - n_full, cells_per_module=CW * CH, cell_grid=f"{CW}x{CH}",
                cells=n_full * CW * CH, array_layouts=layouts,
                module_size_m=[round(CW * CELL_M, 2), round(CH * CELL_M, 2)],
                site_size_m=[round(W / scene["ppm"], 1), round(H / scene["ppm"], 1)],
                per_array={a: {k: v for k, v in info[a].items() if k not in ("cx", "cy", "h")} for a in names})


def annotations(scene, A, gsd, infos, shape, meta):
    """Answer key: where every fault is, by farm row / array / module / cell, in screen pixels."""
    H, W = shape[:2]
    inv = farm_inventory(scene)
    pa = inv["per_array"]
    items = []
    for k, f in enumerate(infos):
        m = scene["mods"][f["target"]]
        q = to_out(A, m["quad"])
        cq = [to_out(A, cell_quad(m, r, c)) for r, c in f["cells"]]
        pts = np.vstack(cq) if cq else q
        bx = [float(pts[:, 0].min()), float(pts[:, 1].min()), float(pts[:, 0].max()), float(pts[:, 1].max())]
        a = m.get("array", "A")
        items.append({
            "fault_no": k + 1, "fault": f["cls"], "fault_name": NICE[f["cls"]], "class_id": CLASSES.index(f["cls"]),
            "severity": f["severity"], "excess_temp_K": round(f["amp"], 2), "thermal_view": REPRESENTATION[f["cls"]],
            "visible_in_rgb": bool(f["rgb"]),
            "farm_row": pa.get(a, {}).get("farm_row"), "array_in_row": pa.get(a, {}).get("array_in_row"),
            "array_id": a, "module_id": m["id"], "module_row": m.get("row"), "module_col": m.get("col"),
            "cells": [{"row": r, "col": c} for r, c in f["cells"]],
            "module_quad_px": [[round(float(x), 1), round(float(y), 1)] for x, y in q],
            "fault_bbox_px": [round(v, 1) for v in bx],
            "fault_bbox_norm": [round(bx[0] / W, 5), round(bx[1] / H, 5), round(bx[2] / W, 5), round(bx[3] / H, 5)],
            "cell_quads_px": [[[round(float(x), 1), round(float(y), 1)] for x, y in cqq] for cqq in cq]})
    return {"tool": "PV Fault Lab", **meta, "image_size_px": [int(W), int(H)], "gsd_m_per_px": round(float(gsd), 4),
            "coordinates": "pixels of the thermal image as shown full-screen; _norm = 0..1 of width/height",
            "cell_numbering": "row 1-12 along the module's long side, col 1-6 across; module row/col as in the farm map",
            "inventory": inv, "n_faults": len(items),
            "n_faulty_modules": len({i["module_id"] for i in items}), "faults": items}


def annotation_zip(th, R, ann):
    import io, zipfile, csv
    W, H = ann["image_size_px"]
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("thermal.png", cv2.imencode(".png", cv2.cvtColor(th, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_PNG_COMPRESSION, 1])[1].tobytes())
        z.writestr("rgb.jpg", cv2.imencode(".jpg", cv2.cvtColor(R, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tobytes())
        z.writestr("annotations.json", json.dumps(ann, indent=1))
        yolo = []
        for f in ann["faults"]:
            x0, y0, x1, y1 = f["fault_bbox_px"]
            yolo.append(f"{f['class_id']} {(x0 + x1) / 2 / W:.6f} {(y0 + y1) / 2 / H:.6f} {(x1 - x0) / W:.6f} {(y1 - y0) / H:.6f}")
        z.writestr("thermal.txt", "\n".join(yolo) + ("\n" if yolo else ""))
        z.writestr("classes.txt", "\n".join(CLASSES) + "\n")
        s = io.StringIO()
        w = csv.writer(s)
        w.writerow(["fault_no", "fault", "severity", "excess_temp_K", "farm_row", "array_in_row", "array_id", "module_id",
                    "module_row", "module_col", "cells(row-col)", "bbox_x0", "bbox_y0", "bbox_x1", "bbox_y1"])
        for f in ann["faults"]:
            w.writerow([f["fault_no"], f["fault"], f["severity"], f["excess_temp_K"], f["farm_row"], f["array_in_row"],
                        f["array_id"], f["module_id"], f["module_row"], f["module_col"],
                        " ".join(f"{c['row']}-{c['col']}" for c in f["cells"]), *f["fault_bbox_px"]])
        z.writestr("faults.csv", s.getvalue())
        inv = ann["inventory"]
        z.writestr("inventory.csv", "item,value\n" + "\n".join(
            f"{k},{v}" for k, v in inv.items() if k != "per_array" and not isinstance(v, (dict, list))) + "\n")
    return buf.getvalue()


def simulate(bank, scene, seed, plan, gain):
    """plan: list of (module index, fault class, severity). Returns frame + one info dict per fault."""
    rng = np.random.default_rng(seed)
    rgb = scene["rgb"].astype(np.float32).copy()
    faults, infos = {}, []
    for target, cls, severity in plan:
        key = BANK_KEY.get(cls)
        if key in bank:
            pats, srcs = bank[key]
            idx = int(rng.integers(len(pats)))
            pat, src = pats[idx], str(srcs[idx])
        else:
            pat, src = None, ""
        field, fcol, falpha = make_fault(cls, pat, rng, severity)
        lo_, hi_ = AMP_SEVERE.get(cls, AMP[cls]) if severity == "High" else AMP[cls]
        band = {"Low": (0.0, 0.34), "Medium": (0.33, 0.67), "High": (0.66, 1.0)}[severity]
        amp = float(lo_ + (hi_ - lo_) * rng.uniform(*band))
        prev, _ = faults.get(target, (None, 1.0))
        faults[target] = ((prev if prev is not None else 0) + amp * field, 1.0)   # faults on one module add up
        if fcol is not None:
            warp_into(rgb, fcol, scene["mods"][target], falpha)
        infos.append(dict(target=target, cls=cls, severity=severity, amp=amp, src=src, rgb=fcol is not None,
                          cells=cells_of(field)))
    scene = dict(scene, rgb_f=np.clip(rgb, 0, 255).astype(np.uint8))
    return render_scene(scene, np.random.default_rng(seed * 7 + 1), bank, faults, gain, seed), infos


def random_plan(rng, selectable, n, types, sev_mode):
    n = min(n, len(selectable))
    targets = rng.choice(selectable, n, replace=False)
    plan = []
    for k, t in enumerate(targets):
        cls = types[k % len(types)] if k < len(types) else types[int(rng.integers(len(types)))]
        sev = sev_mode if sev_mode != "Mixed" else ["Low", "Medium", "High"][int(rng.integers(3))]
        plan.append((int(t), cls, sev))
    return plan


def rng_plan(rng, selectable, n_panels, counts, sev_mode):
    """RNG: pick n_panels random modules, then spread the requested faults over them.
    Every chosen module gets at least one fault; a module gets a given type at most once while other
    modules can still take it, so faulty modules end up with several DIFFERENT faults, like real ones."""
    pool = [c for c, n in counts.items() for _ in range(int(n))]
    if not pool:
        return []
    rng.shuffle(pool)
    n_panels = max(1, min(n_panels, len(pool), len(selectable)))
    panels = [int(t) for t in rng.choice(selectable, n_panels, replace=False)]
    has = {t: set() for t in panels}
    plan = []
    for k, cls in enumerate(pool):
        if k < n_panels:
            t = panels[k]                                   # first pass: one fault per panel
        else:
            free = [t for t in panels if cls not in has[t]]
            t = free[int(rng.integers(len(free)))] if free else panels[int(rng.integers(n_panels))]
        has[t].add(cls)
        sev = sev_mode if sev_mode != "Mixed" else ["Low", "Medium", "High"][int(rng.integers(3))]
        plan.append((t, cls, sev))
    return plan


def ground_truth(scene, A, infos, gain, img_shape, meta):
    """Answer key for scoring a detector afterwards (never fed to the detector)."""
    Ainv = np.linalg.inv(A)
    items = []
    for f in infos:
        m = scene["mods"][f["target"]]
        q = cv2.perspectiveTransform(np.float32(m["quad"]).reshape(-1, 1, 2), Ainv).reshape(-1, 2)
        items.append({"module_id": m["id"], "row": m.get("row"), "col": m.get("col"), "array": m.get("array"),
                      "fault": f["cls"], "fault_name": NICE[f["cls"]], "severity": f["severity"],
                      "excess_temp_K": round(f["amp"] * gain, 2), "thermal_view": REPRESENTATION[f["cls"]],
                      "visible_in_rgb": bool(f["rgb"]), "literature": SOURCE[f["cls"]],
                      "bbox_px": [round(float(q[:, 0].min()), 1), round(float(q[:, 1].min()), 1),
                                  round(float(q[:, 0].max()), 1), round(float(q[:, 1].max()), 1)],
                      "quad_px": [[round(float(x), 1), round(float(y), 1)] for x, y in q]})
    return {"tool": "PV Fault Lab", "image_size_px": [int(img_shape[1]), int(img_shape[0])], **meta,
            "n_faults": len(items), "faults": items}


# ---------------------------------------------------------------- UI
OLIVE = dict(bg="#22261f", panel="#2b3029", line="#4b5243", ink="#e7dcc0", mute="#9a9480", acc="#e8661c")


def survey_overlay(img, A, gsd, infos, mods, show_marks):
    """Map furniture drawn on a COPY for viewing: metre grid, north arrow, scale bar, fault callouts."""
    out = img.copy()
    H, W = out.shape[:2]
    step = max(1, int(round(5.0 / gsd)))                         # 5 m grid
    ov = out.copy()
    for x in range(0, W, step):
        cv2.line(ov, (x, 0), (x, H), (255, 255, 255), 1)
    for y in range(0, H, step):
        cv2.line(ov, (0, y), (W, y), (255, 255, 255), 1)
    out = cv2.addWeighted(ov, 0.12, out, 0.88, 0)
    s = max(1.0, W / 1600)
    f = cv2.FONT_HERSHEY_SIMPLEX
    # scale bar 5 m
    x0, y0 = int(24 * s), H - int(26 * s)
    cv2.rectangle(out, (x0 - 8, y0 - int(26 * s)), (x0 + step + int(70 * s), y0 + int(12 * s)), (20, 20, 18), -1)
    cv2.line(out, (x0, y0), (x0 + step, y0), (231, 220, 192), max(2, int(2 * s)))
    for xx in (x0, x0 + step):
        cv2.line(out, (xx, y0 - int(6 * s)), (xx, y0 + int(6 * s)), (231, 220, 192), max(2, int(2 * s)))
    cv2.putText(out, "5 m", (x0 + step + int(10 * s), y0 + int(5 * s)), f, 0.6 * s, (231, 220, 192), max(1, int(1.5 * s)), cv2.LINE_AA)
    # north arrow
    nx, ny = W - int(40 * s), int(30 * s)
    cv2.rectangle(out, (nx - int(18 * s), ny - int(14 * s)), (nx + int(18 * s), ny + int(44 * s)), (20, 20, 18), -1)
    cv2.fillPoly(out, [np.int32([[nx, ny - int(8 * s)], [nx - int(9 * s), ny + int(14 * s)], [nx + int(9 * s), ny + int(14 * s)]])], (231, 220, 192))
    cv2.putText(out, "N", (nx - int(7 * s), ny + int(38 * s)), f, 0.65 * s, (231, 220, 192), max(1, int(1.5 * s)), cv2.LINE_AA)
    if show_marks:
        for fi in infos:
            m = mods[fi["target"]]
            q = cv2.perspectiveTransform(np.float32(m["quad"]).reshape(-1, 1, 2), np.linalg.inv(A)).reshape(-1, 2)
            cv2.polylines(out, [np.int32(q)], True, (232, 102, 28), max(2, int(2 * s)), cv2.LINE_AA)
            tx, ty = int(q[:, 0].max() + 8 * s), int(q[:, 1].min() + 4 * s)
            txt = f"{m['id']}  {NICE[fi['cls']].split(' (')[0]}  +{fi['amp']:.1f}K"
            (tw, th_), _ = cv2.getTextSize(txt, f, 0.5 * s, max(1, int(s)))
            cv2.rectangle(out, (tx - 4, ty - th_ - 6), (tx + tw + 6, ty + 6), (20, 20, 18), -1)
            cv2.line(out, (tx - 4, ty - th_ - 6), (tx - 4, ty + 6), (232, 102, 28), max(2, int(2 * s)))
            cv2.putText(out, txt, (tx + 2, ty), f, 0.5 * s, (240, 236, 224), max(1, int(s)), cv2.LINE_AA)
    return out


import base64
import streamlit.components.v1 as components


def fullscreen_button(th, rgb, faults):
    """Full-screen viewer (like F11) with thermal/RGB switch and previous/next fault.
    Keys in full screen: T = thermal/RGB, Right/N/Space = next fault, Left/P = previous, H = hide marker, Esc = exit."""
    def enc(im):
        ok_, buf = cv2.imencode(".jpg", cv2.cvtColor(im, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 93])
        return base64.b64encode(buf.tobytes()).decode()
    H, W = th.shape[:2]
    fl = [{"label": f"F{f['fault_no']} · {NICE[f['fault']].split(' (')[0].split(' /')[0]} · {f['module_id']}",
           "q": [[x / W, y / H] for x, y in f["module_quad_px"]]} for f in faults]
    components.html(f"""
<style>
 html,body{{margin:0;background:transparent;font-family:'IBM Plex Mono',monospace;color:#e7dcc0;}}
 .bar{{display:flex;gap:6px;align-items:stretch;}}
 .bar button{{all:unset;cursor:pointer;box-sizing:border-box;text-align:center;padding:9px 12px;border:2px solid #4b5243;
   color:#e7dcc0;letter-spacing:.12em;font-size:12px;text-transform:uppercase;white-space:nowrap;background:#2b3029;}}
 .bar button:hover{{border-color:#e8661c;}}
 .bar button.on{{background:#e8661c;border-color:#e8661c;color:#14140f;}}
 .bar #fs{{flex:1;border-color:#e8661c;color:#e8661c;}}
 .bar #fs:hover{{background:#e8661c;color:#14140f;}}
 .bar .st{{padding:9px 10px;font-size:12px;color:#9a9480;letter-spacing:.08em;white-space:nowrap;min-width:150px;}}
 #stage{{display:none;}}
 body.fs{{background:#000;}}
 body.fs #top{{display:none;}}
 body.fs #stage{{display:block;position:fixed;inset:0;background:#000;cursor:none;}}
 body.fs.mv #stage{{cursor:default;}}
 #img{{position:absolute;inset:0;width:100%;height:100%;object-fit:contain;}}
 #ov{{position:absolute;inset:0;width:100%;height:100%;pointer-events:none;}}
 #hud{{position:fixed;left:50%;bottom:18px;transform:translateX(-50%);opacity:0;transition:opacity .25s;background:rgba(20,20,15,.85);padding:8px;border:1px solid #4b5243;}}
 body.fs.mv #hud{{opacity:1;}}
</style>
<div id=top class=bar>
 <button id=fs>⛶ Full screen</button>
 <button id=bt class=on>Thermal</button><button id=br>RGB</button>
 <button id=bp>◀ Prev</button><button id=bn>Next fault ▶</button>
 <span class=st id=s1></span>
</div>
<div id=stage>
 <img id=img><svg id=ov></svg>
 <div id=hud class=bar>
  <button id=ht class=on>Thermal</button><button id=hr>RGB</button>
  <button id=hp>◀ Prev</button><button id=hn>Next ▶</button><span class=st id=s2></span>
 </div>
</div>
<script>
 const IM={{thermal:"data:image/jpeg;base64,{enc(th)}", rgb:"data:image/jpeg;base64,{enc(rgb)}"}};
 const F={json.dumps(fl)}, NW={W}, NH={H};
 const fr=window.frameElement, doc=fr?fr.ownerDocument:document, $=id=>document.getElementById(id);
 let view='thermal', k=-1, showMark=true, hideT=null;
 function status(){{ const t=(document.body.classList.contains('fs')?'':'Full screen shows: ')+(view==='thermal'?'THERMAL':'RGB')+' · '+(k<0?'no fault marked':F[k].label)+(F.length?'  ('+(k+1)+'/'+F.length+')':'  (no faults)');
   $('s1').textContent=t; $('s2').textContent=t;
   for (const [a,b] of [['bt','ht'],['br','hr']]) {{ const on=(a==='bt')===(view==='thermal'); $(a).classList.toggle('on',on); $(b).classList.toggle('on',on); }} }}
 function draw(){{
   $('img').src=IM[view];
   const sv=$('ov'); sv.innerHTML='';
   if(k<0||!showMark) {{ status(); return; }}
   const w=sv.clientWidth, h=sv.clientHeight, s=Math.min(w/NW,h/NH), ox=(w-NW*s)/2, oy=(h-NH*s)/2;
   const P=F[k].q.map(([x,y])=>[ox+x*NW*s, oy+y*NH*s]);
   const xs=P.map(p=>p[0]), ys=P.map(p=>p[1]), pad=Math.max(5,Math.max(Math.max(...xs)-Math.min(...xs),Math.max(...ys)-Math.min(...ys))*0.08);
   const x0=Math.min(...xs)-pad, y0=Math.min(...ys)-pad, x1=Math.max(...xs)+pad, y1=Math.max(...ys)+pad;
   sv.innerHTML=`<rect x="${{x0}}" y="${{y0}}" width="${{x1-x0}}" height="${{y1-y0}}" fill="none" stroke="#00ff88" stroke-width="3"/>`
    +`<text x="${{x0}}" y="${{y0-8}}" fill="#00ff88" font-size="18" font-family="IBM Plex Mono,monospace" font-weight="600">${{F[k].label}}</text>`;
   status();
 }}
 function setView(v){{ view=v; draw(); }}
 function step(d){{ if(!F.length) return; k=k+d; if(k>=F.length) k=-1; if(k<-1) k=F.length-1; showMark=true; draw(); }}
 for (const [id,fn] of [['bt',()=>setView('thermal')],['ht',()=>setView('thermal')],['br',()=>setView('rgb')],['hr',()=>setView('rgb')],
                         ['bp',()=>step(-1)],['hp',()=>step(-1)],['bn',()=>step(1)],['hn',()=>step(1)]]) $(id).onclick=fn;
 $('fs').onclick=async()=>{{ document.body.classList.add('fs'); draw();
   try{{ await (fr?fr.requestFullscreen():document.documentElement.requestFullscreen()); }}
   catch(e){{ document.body.classList.remove('fs'); alert('Full screen blocked by the browser: '+e); }} }};
 doc.addEventListener('fullscreenchange',()=>{{ if(!doc.fullscreenElement) document.body.classList.remove('fs'); else setTimeout(draw,60); }});
 window.addEventListener('resize',()=>{{ if(document.body.classList.contains('fs')) draw(); }});
 document.addEventListener('mousemove',()=>{{ if(!document.body.classList.contains('fs')) return;
   document.body.classList.add('mv'); clearTimeout(hideT); hideT=setTimeout(()=>document.body.classList.remove('mv'),2000); }});
 document.addEventListener('keydown',e=>{{ if(!document.body.classList.contains('fs')) return; const c=e.key.toLowerCase();
   if(c==='t') setView(view==='thermal'?'rgb':'thermal');
   else if(c==='arrowright'||c==='n'||c===' ') {{ e.preventDefault(); step(1); }}
   else if(c==='arrowleft'||c==='p') step(-1);
   else if(c==='h') {{ showMark=!showMark; draw(); }} }});
 status(); $('img').src=IM.thermal;
</script>""", height=46)


st.set_page_config(page_title="PV Fault Lab", layout="wide", initial_sidebar_state="collapsed")
st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500&family=IBM+Plex+Sans+Condensed:wght@600;700&family=IBM+Plex+Sans:wght@400;500&display=swap');
#MainMenu, header, footer, [data-testid="stSidebar"], [data-testid="collapsedControl"] {{display:none !important;}}
:root {{--bg:{OLIVE['bg']}; --panel:{OLIVE['panel']}; --line:{OLIVE['line']}; --ink:{OLIVE['ink']}; --mute:{OLIVE['mute']}; --acc:{OLIVE['acc']};}}
.stApp {{background:var(--bg);
  background-image:linear-gradient(rgba(231,220,192,.035) 1px,transparent 1px),linear-gradient(90deg,rgba(231,220,192,.035) 1px,transparent 1px);
  background-size:24px 24px;}}
html, body, .stMarkdown, label, input, button, [data-baseweb] {{font-family:'IBM Plex Mono', monospace;}}
.block-container {{padding:0 1.4rem 1.4rem 1.4rem; max-width:1760px;}}
.topbar {{display:flex; align-items:center; gap:28px; background:var(--panel); border-bottom:2px solid var(--line);
          margin:0 -1.4rem 16px -1.4rem; padding:12px 1.6rem;}}
.topbar .brand {{font:700 24px 'IBM Plex Sans Condensed', sans-serif; letter-spacing:.2em; color:var(--ink);}}
.topbar .sheet {{font-size:11.5px; color:var(--mute); letter-spacing:.08em;}}
.topbar .lamps {{margin-left:auto; display:flex; gap:16px; font-size:11.5px; color:var(--mute); letter-spacing:.06em;}}
.lamp {{display:inline-block; width:11px; height:11px; border-radius:50%; border:1px solid #000; margin-right:6px; vertical-align:-1px;}}
.lamp.g {{background:#4fbf5a; box-shadow:0 0 7px #4fbf5a;}} .lamp.o {{background:var(--acc); box-shadow:0 0 7px var(--acc);}}
.lamp.off {{background:#555a4d;}}
[data-testid="stDownloadButton"] button {{background:var(--panel) !important; color:var(--ink) !important; border:2px solid var(--line) !important; border-radius:0 !important; letter-spacing:.1em; text-transform:uppercase; font-size:12px;}}
[data-testid="stDownloadButton"] button:hover {{border-color:var(--acc) !important; color:var(--acc) !important;}}
.sec {{color:var(--acc); font-size:11.5px; letter-spacing:.16em; border-bottom:1px solid var(--line); padding-bottom:3px; margin:4px 0 10px 0;}}
.mh {{display:flex; justify-content:space-between; font-size:11px; color:var(--mute); letter-spacing:.1em; margin-bottom:4px;}}
.ticks {{display:flex; justify-content:space-between; font-size:10.5px; color:var(--mute); border-top:1px dashed var(--line); padding-top:3px; margin-top:4px;}}
div[data-testid="stVerticalBlockBorderWrapper"] {{background:var(--panel); border:1px solid var(--line) !important; border-radius:10px;}}
label p, [data-testid="stWidgetLabel"] p {{font-size:10.5px !important; letter-spacing:.1em; text-transform:uppercase; color:var(--mute) !important;}}
div[data-baseweb="select"] > div, .stNumberInput input {{border-radius:0 !important; background:#23271f !important; border:1px solid var(--line) !important;}}
.stSelectbox *, .stMultiSelect *, .stNumberInput * {{border-radius:0 !important;}}
[data-testid="stButtonGroup"] button, [data-testid="stSegmentedControl"] button {{border-radius:0 !important; font-size:11.5px; letter-spacing:.06em;}}
.stButton button {{border-radius:0 !important; background:transparent !important; border:2px solid var(--acc) !important; color:var(--acc) !important;
                  letter-spacing:.14em; text-transform:uppercase; font-size:12px;}}
.stButton button:hover {{background:var(--acc) !important; color:#14140f !important;}}
[data-testid="stImage"] img {{border:1px solid var(--ink); border-radius:0;}}
.legend {{height:12px; border:1px solid var(--ink);}}
.ll {{display:flex; justify-content:space-between; font-size:10.5px; color:var(--mute); margin-bottom:10px;}}
table.rec {{width:100%; border-collapse:collapse; font-size:11.5px;}}
table.rec td {{border-top:1px solid var(--line); padding:5px 2px; vertical-align:top; color:var(--ink);}}
table.rec td:first-child {{color:var(--mute); width:38%; letter-spacing:.06em;}}
table.rec td.a {{color:var(--acc); font-weight:500;}}
.tag {{border:1px solid var(--line); padding:0 6px; font-size:10.5px;}} .tag.on {{border-color:#4fbf5a; color:#4fbf5a;}}
[data-testid="stExpander"] details {{border-radius:0; border:1px solid var(--line); background:var(--panel);}}
span[data-baseweb="tag"] {{border-radius:0 !important; background:var(--line) !important;}}
.cnt {{font-size:12px; color:var(--ink); border-left:2px solid var(--acc); padding-left:8px;}}
.tot {{font-size:11px; color:var(--mute); letter-spacing:.1em; text-align:right; border-top:1px solid var(--line); padding-top:4px; margin:2px 0 6px;}}
[data-testid="stPills"] button, div[data-testid="stButtonGroup"] button[kind^="pills"] {{border-radius:0 !important; font-size:11.5px;}}
.stNumberInput input {{padding-top:2px !important; padding-bottom:2px !important; min-height:30px;}}
</style>""", unsafe_allow_html=True)

need = [BANK, os.path.join(PHOTOS, "catalog.json"), os.path.join(GEN, "real_modules.npz")]
missing = [p_ for p_ in need if not os.path.exists(p_)]
if missing:
    st.error("Missing: " + ", ".join(missing))
    st.stop()

bank = load_bank(os.path.getmtime(BANK))
available = list(CLASSES)
for k_, v_ in (("seed", 7), ("lseed", 3)):
    st.session_state.setdefault(k_, v_)


def new_seed():
    st.session_state.seed = int(np.random.randint(0, 1_000_000))


def new_layout():
    st.session_state.lseed = int(np.random.randint(0, 1_000_000))


def sec(t):
    st.markdown(f"<div class='sec'>{t}</div>", unsafe_allow_html=True)


top = st.empty()
left, mid, right = st.columns([1.05, 3.4, 1.25], gap="medium")

with left:
    with st.container(border=True):
        sec("01 · SCENE")
        mode = st.segmented_control("Source", ["Real farm", "Generative"], default="Real farm") or "Real farm"
        if mode == "Real farm":
            cat = photo_catalog()
            pid = st.selectbox("Photo", [c_["id"] for c_ in cat],
                               format_func=lambda i: next(c_["name"] for c_ in cat if c_["id"] == i))
            scene = load_real_scene(pid)
        else:
            pid = "generative"
            loc = st.selectbox("Site", list(LOCATIONS), format_func=lambda k: LOCATIONS[k][0])
            g1, g2 = st.columns(2)
            rows = g1.selectbox("Rows", [1, 2, 3, 4, 5, 6], index=2)
            apr = g2.selectbox("Arrays / row", [1, 2, 3, 4, 5, 6], index=2)
            irregular = st.toggle("Irregular placement", value=True)
            st.button("⟳ New layout", on_click=new_layout, width="stretch")
            scene = gen_scene(loc, int(rows), int(apr), int(st.session_state.lseed), irregular, SCENE_VER)
        mods = scene["mods"]
        selectable = [i for i, m_ in enumerate(mods) if not m_.get("partial")]

        sec("02 · FAULT")
        scen = st.segmented_control("Scenario", ["One", "Random set", "RNG"], default="One") or "One"
        if scen == "One":
            fault = st.selectbox("Root cause", ["None"] + available, index=1,
                                 format_func=lambda k: "— healthy array —" if k == "None" else NICE[k])
            default_t = next((i for i in selectable if mods[i]["id"] in ("T03 R2-M8", "R2-M8")), selectable[len(selectable) // 2])
            target = st.selectbox("Module", selectable, index=selectable.index(default_t), format_func=lambda i: mods[i]["id"])
            severity = st.segmented_control("Severity", ["Low", "Medium", "High"], default="High") or "High"
            plan = [(target, fault, severity)] if fault in CLASSES else []
        elif scen == "RNG":
            short = {c_: NICE[c_].split(" (")[0].split(" /")[0] for c_ in available}
            picked = st.pills("Faults to scatter", available, selection_mode="multi",
                              default=["Shadowing", "Debris", "Soiling", "Cracking"], format_func=lambda k: short[k])
            picked = list(picked or [])
            n_tot = st.slider("Number of faults", 1, 30, max(6, len(picked)))
            n_pan = st.slider("Spread over panels", 1, n_tot, max(1, (n_tot + 1) // 2))
            # RNG split of the total over the picked types: each picked type at least once, the rest at random
            r_ = np.random.default_rng(int(st.session_state.seed) + 41)
            counts = {c_: 0 for c_ in picked}
            for k_, c_ in enumerate(picked[:n_tot]):
                counts[c_] += 1
            for _ in range(max(0, n_tot - len(picked))):
                if picked:
                    counts[picked[int(r_.integers(len(picked)))]] += 1
            severity = st.segmented_control("Severity", ["Low", "Medium", "High", "Mixed"], default="High") or "High"
            plan = rng_plan(np.random.default_rng(int(st.session_state.seed) + 29), selectable, int(n_pan), counts, severity)
            fault = plan[0][1] if plan else "None"
            target = plan[0][0] if plan else selectable[0]
        else:
            types = st.multiselect("Fault types", available, default=available, format_func=lambda k: NICE[k])
            n_f = st.number_input("Number of faults", 1, 30, 6)
            severity = st.segmented_control("Severity", ["Low", "Medium", "High", "Mixed"], default="High") or "High"
            plan = random_plan(np.random.default_rng(int(st.session_state.seed) + 17), selectable, int(n_f),
                               types or available, severity)
            fault = plan[0][1] if plan else "None"
            target = plan[0][0] if plan else selectable[0]
        st.button("⟳ New sample", on_click=new_seed, width="stretch")

        sec("03 · DISPLAY")
        palette = st.segmented_control("Palette", ["Ironbow", "White-hot"], default="Ironbow") or "Ironbow"
        span_mode = st.segmented_control("Span", ["Inspection", "Auto"], default="Inspection") or "Inspection"
        box = st.toggle("Mark faulty modules", value=False)

gain = 1.0
lut = IRONBOW if palette == "Ironbow" else GREY
(Tc, R, gsd, A, pv), infos = simulate(bank, scene, int(st.session_state.seed), plan, gain)
lo, hi = agc(Tc, pv, span_mode)
th = colorize(Tc, lo, hi, lut)
m = mods[target]
info = infos[0] if infos else {}


def marks_only(img):
    out = img
    for f_ in infos:
        out = mark(out, A, mods[f_["target"]], (232, 102, 28))
    return out


th_show = marks_only(th) if box else th
scene_name = (next(c_["name"] for c_ in photo_catalog() if c_["id"] == pid) if mode == "Real farm"
              else f"{LOCATIONS[loc][0]} · {rows}×{apr} arrays")

top.markdown(
    "<div class='topbar'><div class='brand'>PV·FAULT·LAB</div>"
    f"<div class='sheet'>SHEET 01 · PHYSICS SIM · {scene_name.upper()} · SEED {st.session_state.seed}</div>"
    "<div class='lamps'><span><span class='lamp g'></span>RENDER OK</span>"
    f"<span><span class='lamp {'o' if infos else 'off'}'></span>{len(infos)} FAULT{'S' if len(infos) != 1 else ''} ACTIVE</span>"
    f"<span><span class='lamp {'g' if gsd <= 0.03 else 'o'}'></span>{gsd * 100:.1f} CM/PX {'· IEC OK' if gsd <= 0.03 else '· > IEC 3 CM'}</span></div></div>",
    unsafe_allow_html=True)

with mid:
    st.markdown(f"<div class='mh'><span>A · THERMAL — SCREEN OUTPUT</span><span>{th.shape[1]}×{th.shape[0]} PX · "
                f"SPAN {lo:.1f}–{hi:.1f} °C · {palette.upper()}</span></div>", unsafe_allow_html=True)
    st.image(th_show, width="stretch")
    ann = annotations(scene, A, gsd, infos, th.shape,
                      {"scene": scene_name, "mode": mode, "seed": int(st.session_state.seed), "scenario": scen,
                       "palette": palette, "span_C": [round(lo, 2), round(hi, 2)]})
    fullscreen_button(th, R, ann["faults"])
    st.download_button("⬇ Download annotations (ground truth)", data=annotation_zip(th, R, ann),
                       file_name=f"pvlab_{pid}_seed{st.session_state.seed}.zip", mime="application/zip",
                       width="stretch")
    with st.expander("B · RGB — same scene"):
        st.image(marks_only(R) if box else R, width="stretch")
    if scen == "One" and st.toggle("Compare all 10 causes on this module", value=False):
        cols = st.columns(5)
        for j, cl in enumerate(available):
            (Tg, _, _, Ag, pvg), _ = simulate(bank, scene, int(st.session_state.seed), [(target, cl, severity)], gain)
            l2, h2 = agc(Tg, pvg, span_mode)
            cols[j % 5].image(zoom(colorize(Tg, l2, h2, lut), Ag, m, out_h=300), caption=NICE[cl], width="stretch")

with right:
    with st.container(border=True):
        sec("LEGEND")
        grad = ",".join(f"rgb({r},{g},{b})" for r, g, b in lut[::32].tolist() + [lut[-1].tolist()])
        st.markdown(f"<div class='legend' style='background:linear-gradient(90deg,{grad})'></div>"
                    f"<div class='ll'><span>{lo:.0f} °C</span><span>{(lo + hi) / 2:.0f}</span><span>{hi:.0f} °C</span></div>",
                    unsafe_allow_html=True)
        sec("FAULT RECORD")
        if len(infos) > 1:
            by = {}
            for f_ in infos:
                by.setdefault(f_["target"], []).append(f_)
            rows_ = "".join(
                f"<tr><td>{mods[t_]['id']}<br><span style='color:var(--acc)'>{len(fs_)} fault{'s' if len(fs_) > 1 else ''}</span></td><td>"
                + "<br>".join(f"{NICE[f_['cls']].split(' (')[0]} · <span style='color:var(--acc)'>{f_['severity'][0]} +{f_['amp']:.1f} K</span>"
                              for f_ in fs_) + "</td></tr>" for t_, fs_ in by.items())
            st.markdown(f"<div class='ll' style='margin-bottom:6px'><span>{len(infos)} faults on {len(by)} panels</span></div>"
                        f"<table class='rec'>{rows_}</table>", unsafe_allow_html=True)
        elif fault in CLASSES and info.get("amp"):
            sev_ = info["severity"]
            note = SEVERITY_NOTE.get(fault, {}).get(sev_)
            vis = "<span class='tag on'>VISIBLE IN RGB</span>" if info.get("rgb") else "<span class='tag'>THERMAL ONLY</span>"
            st.markdown(
                "<table class='rec'>"
                f"<tr><td>CAUSE</td><td>{NICE[fault]}</td></tr>"
                f"<tr><td>MODULE</td><td>{m['id']}</td></tr>"
                f"<tr><td>SEVERITY</td><td>{sev_.upper()}" + (f"<br><span style='color:var(--mute)'>{note}</span>" if note else "") + "</td></tr>"
                f"<tr><td>ΔT</td><td class='a'>+{info['amp']:.1f} K</td></tr>"
                f"<tr><td>VIEW</td><td>{REPRESENTATION[fault]}</td></tr>"
                f"<tr><td>REF</td><td>{SOURCE[fault]}</td></tr>"
                f"<tr><td>PHOTO</td><td>{vis}</td></tr></table>", unsafe_allow_html=True)
        else:
            st.markdown("<table class='rec'><tr><td>ARRAY</td><td>healthy</td></tr></table>", unsafe_allow_html=True)
        sec("FARM INVENTORY")
        inv_ = ann["inventory"]
        lay_ = ", ".join(f"{n_}× {l_}" for l_, n_ in sorted(inv_["array_layouts"].items(), key=lambda t: -t[1]))
        st.markdown(
            "<table class='rec'>"
            f"<tr><td>FARM ROWS</td><td>{inv_['farm_rows']}</td></tr>"
            f"<tr><td>ARRAYS</td><td>{inv_['arrays']}<br><span style='color:var(--mute)'>{lay_} modules</span></td></tr>"
            f"<tr><td>MODULES</td><td>{inv_['modules']}" + (f"<br><span style='color:var(--mute)'>+{inv_['modules_partial_edge']} cut by edge</span>" if inv_['modules_partial_edge'] else "") + "</td></tr>"
            f"<tr><td>CELLS</td><td>{inv_['cells']:,}<br><span style='color:var(--mute)'>{inv_['cells_per_module']} / module ({inv_['cell_grid']})</span></td></tr>"
            f"<tr><td>SITE</td><td>{inv_['site_size_m'][0]:.0f} × {inv_['site_size_m'][1]:.0f} m · {gsd * 100:.1f} cm/px</td></tr>"
            f"<tr><td>FAULTY</td><td class='a'>{ann['n_faulty_modules']} modules · {ann['n_faults']} faults</td></tr></table>",
            unsafe_allow_html=True)
        sec(f"ZOOM · {m['id']}")
        st.image(zoom(th, A, m, out_h=320), width="stretch")
        st.image(zoom(R, A, m, out_h=320), width="stretch")
