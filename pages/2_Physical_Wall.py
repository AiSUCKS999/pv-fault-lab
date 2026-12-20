"""PV Fault Lab - Physical wall mode (Streamlit page).

Opens as a second page of the existing app:  py -m streamlit run app.py   (sidebar: "Physical Wall")
or on its own:                               py -m streamlit run pages/2_Physical_Wall.py
"""
import base64
import copy
import io
import json
import os
import sys
import zipfile

import cv2
import numpy as np
import streamlit as st
import streamlit.components.v1 as components

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import wall_lab as W  # noqa: E402

st.set_page_config(page_title="PV Fault Lab · Physical wall", layout="wide")
st.title("Physical wall mode")
st.caption("Panels and AprilTag at true physical size on a calibrated display. Sizes per axis: px = round(cm × px/cm). "
           "Nothing is shrunk to fit. The main PV Fault Lab page is unchanged.")

ss = st.session_state
if "wall_scn" not in ss:
    ss.wall_scn = W.default_scenario()
profiles = W.load_profiles()
scn = ss.wall_scn


def rows_to_text(rows):
    return " | ".join(",".join(str(n) for n in r) for r in rows)


def text_to_rows(t):
    rows = []
    for part in t.split("|"):
        part = part.strip()
        if part:
            rows.append([int(x) for x in part.replace(" ", "").split(",") if x != ""])
    return rows


tabs = st.tabs(["1 Display", "2 Calibration pattern", "3 Farm and tag", "4 Faults", "5 Render and export"])

# ---------------------------------------------------------------- 1 display
with tabs[0]:
    names = list(profiles) + ["Custom"]
    cur = scn["profile_name"] if scn["profile_name"] in names else "Custom"
    pick = st.selectbox("Display profile", names, index=names.index(cur))
    if pick != scn["profile_name"] and pick in profiles:
        scn["profile_name"], scn["profile"] = pick, copy.deepcopy(profiles[pick])
    P = scn["profile"]
    c1, c2, c3 = st.columns(3)
    P["res_px"] = [c1.number_input("Output width (px)", 1, 20000, int(P["res_px"][0])),
                   c1.number_input("Output height (px)", 1, 20000, int(P["res_px"][1]))]
    P["screen_cm"] = [c2.number_input("Screen width (cm)", 0.0, 10000.0, float(P.get("screen_cm", [0, 0])[0])),
                      c2.number_input("Screen height (cm)", 0.0, 10000.0, float(P.get("screen_cm", [0, 0])[1]))]
    P["footprint_cm"] = [c3.number_input("Rendered image footprint width (cm)", 0.0, 10000.0, float(P.get("footprint_cm", [0, 0])[0])),
                         c3.number_input("Rendered image footprint height (cm)", 0.0, 10000.0, float(P.get("footprint_cm", [0, 0])[1]))]
    d1, d2, d3 = st.columns(3)
    P["px_per_cm"] = [d1.number_input("Horizontal px/cm", 0.01, 1000.0, float(P["px_per_cm"][0]), format="%.4f"),
                      d2.number_input("Vertical px/cm", 0.01, 1000.0, float(P["px_per_cm"][1]), format="%.4f")]
    if d3.button("Set px/cm from footprint") and all(P["footprint_cm"]):
        P["px_per_cm"] = [round(P["res_px"][0] / P["footprint_cm"][0], 4), round(P["res_px"][1] / P["footprint_cm"][1], 4)]
        P["source"] = "from measured footprint"
        st.rerun()
    P["settings"] = st.text_input("Display settings when calibrated (resolution, scaling, zoom, stretch)", P.get("settings", ""))
    P["source"] = st.text_input("Source of the px/cm values", P.get("source", ""))
    st.info(P.get("note", "px/cm values are valid only while the output resolution and display settings stay unchanged."))
    st.markdown("**Is the display still set up the same way?**")
    e1, e2, e3 = st.columns(3)
    now_res = [e1.number_input("Current output width (px)", 1, 20000, int(P["res_px"][0]), key="now_rx"),
               e1.number_input("Current output height (px)", 1, 20000, int(P["res_px"][1]), key="now_ry")]
    now_fp = [e2.number_input("Current footprint width (cm)", 0.0, 10000.0, float(P["footprint_cm"][0]), key="now_fw"),
              e2.number_input("Current footprint height (cm)", 0.0, 10000.0, float(P["footprint_cm"][1]), key="now_fh")]
    now_set = e3.text_input("Current display settings", P.get("settings", ""), key="now_set")
    warns = W.check_display(P, now_res, now_fp, now_set)
    for w in warns:
        st.warning(w)
    if not warns:
        st.success(f"Profile consistent. Fingerprint {W.profile_fingerprint(P)}.")
    n1, n2 = st.columns([3, 1])
    newname = n1.text_input("Save as profile", scn["profile_name"])
    if n2.button("Save profile"):
        W.save_profile(newname, P)
        scn["profile_name"] = newname
        st.success(f"Saved '{newname}' to wall_profiles.json")

# ---------------------------------------------------------------- 2 calibration
with tabs[1]:
    P = scn["profile"]
    a1, a2 = st.columns(2)
    rect = (a1.number_input("Reference rectangle width (cm)", 1.0, 1000.0, 50.0),
            a1.number_input("Reference rectangle height (cm)", 1.0, 1000.0, 50.0))
    bar = (a2.number_input("Bar width (cm)", 1.0, 2000.0, 100.0), a2.number_input("Bar height (cm)", 1.0, 1000.0, 20.0))
    pat, refs = W.calibration_pattern(P, rect, bar)
    ok_, buf = cv2.imencode(".png", pat)
    st.download_button("Download calibration pattern (lossless PNG, native resolution)", buf.tobytes(),
                       f"calibration_{P['res_px'][0]}x{P['res_px'][1]}.png", "image/png")
    st.image(cv2.cvtColor(pat, cv2.COLOR_BGR2RGB), caption=f"{P['res_px'][0]} × {P['res_px'][1]} px (preview)")
    st.markdown("Show the PNG full screen on the display, then measure each rectangle's **outer edges** with a tape:")
    meas = {}
    for r in refs:
        m1, m2, m3 = st.columns([2, 1, 1])
        m1.write(f"**{r['name']}**: drawn {r['cm'][0]:g} × {r['cm'][1]:g} cm = {r['px'][0]} × {r['px'][1]} px")
        meas[r["name"]] = (m2.number_input("measured width cm", 0.0, 5000.0, 0.0, key="mw_" + r["name"]),
                           m3.number_input("measured height cm", 0.0, 5000.0, 0.0, key="mh_" + r["name"]))
    k, per, warn = W.solve_calibration(P, refs, meas)
    for w in warn:
        st.warning(w)
    if k:
        st.write(per)
        st.success(f"New factors: horizontal {k[0]} px/cm, vertical {k[1]} px/cm "
                   f"(now {P['px_per_cm'][0]} × {P['px_per_cm'][1]}).")
        if st.button("Use these factors in the profile"):
            P["px_per_cm"] = list(k)
            P["source"] = "tape calibration with the pattern"
            st.rerun()

# ---------------------------------------------------------------- 3 farm and tag
with tabs[2]:
    Pn, T, L = scn["panel"], scn["tag"], scn["layout"]
    scn["model_scale"] = st.number_input("Model scale (1 = true size; 0.1 = 1:10 model for small screens)", 0.01, 1.0,
                                         float(scn.get("model_scale", 1.0)), 0.01)
    p1, p2, p3 = st.columns(3)
    Pn["width_cm"] = p1.number_input("Panel long side (cm)", 1.0, 500.0, float(max(Pn["width_cm"], Pn["height_cm"])))
    Pn["height_cm"] = p1.number_input("Panel short side (cm)", 1.0, 500.0, float(min(Pn["width_cm"], Pn["height_cm"])))
    Pn["orientation"] = p2.radio("Orientation", ["horizontal", "vertical"], index=0 if Pn["orientation"] == "horizontal" else 1,
                                 horizontal=True)
    Pn["cells_long"] = int(p3.number_input("Cells along the long side", 6, 30, int(Pn["cells_long"])))
    Pn["cells_short"] = int(p3.number_input("Cells along the short side (>= 6)", 6, 20, int(Pn["cells_short"])))
    t1, t2, t3 = st.columns(3)
    T["enabled"] = t1.toggle("AprilTag 36h11 · ID 0", T.get("enabled", True))
    T["black_cm"] = t1.number_input("Tag black square (cm)", 1.0, 500.0, float(T["black_cm"]))
    T["gap_cm"] = t2.number_input("Gap tag → farm (cm)", 0.0, 500.0, float(T.get("gap_cm", 25.0)))
    T["quiet_cells"] = int(t2.number_input("Extra white quiet cells around the ring", 0, 4, int(T.get("quiet_cells", 1))))
    preset = t3.selectbox("Layout preset", ["Keep", "Campus 3 x 4", "Continuous rows", "Separated left/right blocks",
                                            "Unequal rows"])
    presets = {"Campus 3 x 4": [[4], [4], [4]], "Continuous rows": [[12], [12]],
               "Separated left/right blocks": [[4, 4], [4, 4]], "Unequal rows": [[6], [4], [5]]}
    if preset in presets:
        L["rows"] = presets[preset]
    txt = st.text_input("Rows (top to bottom, '|' between rows, ',' between blocks of one row)", rows_to_text(L["rows"]))
    try:
        L["rows"] = text_to_rows(txt)
    except ValueError:
        st.error("Rows must look like: 4 | 4 | 4   or   4,4 | 3,5")
    g1, g2, g3 = st.columns(3)
    L["panel_gap_cm"] = g1.number_input("Gap between panels (cm)", 0.0, 200.0, float(L["panel_gap_cm"]))
    L["row_gap_cm"] = g1.number_input("Row spacing (cm)", 0.0, 500.0, float(L["row_gap_cm"]))
    L["aisle_cm"] = g2.number_input("Aisle between blocks (cm)", 0.0, 1000.0, float(L["aisle_cm"]))
    L["margin_cm"] = [g2.number_input("Margin x (cm)", 0.0, 1000.0, float(L["margin_cm"][0])),
                      g2.number_input("Margin y (cm)", 0.0, 1000.0, float(L["margin_cm"][1]))]
    L["vertical"] = g3.radio("Vertical placement", ["center", "top"], index=0 if L.get("vertical") == "center" else 1)
    L["horizontal"] = g3.radio("Horizontal placement", ["center", "left"], index=0 if L.get("horizontal", "center") == "center" else 1)
    (pwc, phc), (pw, ph) = W._panel_px(scn)
    kx, ky = scn["profile"]["px_per_cm"]
    s = scn["model_scale"]
    st.markdown(f"**Panel on the display:** {pwc:g} × {phc:g} cm → **{pw} × {ph} px** · "
                f"**tag black square:** {T['black_cm'] * s:g} cm → **{W.cm2px(T['black_cm'] * s, kx)} × "
                f"{W.cm2px(T['black_cm'] * s, ky)} px**")
    try:
        geo = W.plan_layout(scn)
        st.success(f"Fits: {len(geo['panels'])} panels, farm area {geo['farm_bbox'][2] - geo['farm_bbox'][0]} × "
                   f"{geo['farm_bbox'][3] - geo['farm_bbox'][1]} px on a {geo['res'][0]} × {geo['res'][1]} px display.")
    except ValueError as e:
        st.error(str(e))

# ---------------------------------------------------------------- 4 faults
with tabs[3]:
    F = scn["faults"]
    E = W.engine_for(scn["panel"]["cells_short"], scn["panel"]["cells_long"])
    F["mode"] = st.radio("Faults", ["random", "explicit"], index=0 if F.get("mode") == "random" else 1, horizontal=True)
    if F["mode"] == "random":
        f1, f2 = st.columns(2)
        F["n_faulty"] = int(f1.number_input("Faulty panels (0 = healthy control)", 0, 500, int(F.get("n_faulty", 4))))
        F["simultaneous"] = int(f1.number_input("…of which with a second, simultaneous fault", 0, 500, int(F.get("simultaneous", 0))))
        F["severity"] = f2.selectbox("Severity", ["Mixed", "Low", "Medium", "High"],
                                     index=["Mixed", "Low", "Medium", "High"].index(F.get("severity", "Mixed")))
        F["classes"] = f2.multiselect("Fault classes", list(E.CLASSES), F.get("classes") or list(E.CLASSES))
    else:
        try:
            ids = [p["id"] for p in W.plan_layout(scn)["panels"]]
        except ValueError:
            ids = []
        rows = F.get("explicit") or [dict(panel=ids[0] if ids else "R1-P01", **{"class": "Diode"}, severity="Medium")]
        ed = st.data_editor(rows, num_rows="dynamic", column_config={
            "panel": st.column_config.SelectboxColumn("panel", options=ids),
            "class": st.column_config.SelectboxColumn("class", options=list(E.CLASSES)),
            "severity": st.column_config.SelectboxColumn("severity", options=["Low", "Medium", "High"])})
        F["explicit"] = [dict(r) for r in ed if r.get("panel") and r.get("class")]
        st.caption("Two rows with the same panel = simultaneous faults on that panel.")

# ---------------------------------------------------------------- 5 render and export
with tabs[4]:
    R = scn["render"]
    r1, r2, r3 = st.columns(3)
    R["seed"] = int(r1.number_input("Seed", 0, 10 ** 9, int(R["seed"])))
    R["palette"] = r1.radio("Palette", ["Ironbow", "Grey"], index=0 if R.get("palette") == "Ironbow" else 1, horizontal=True)
    R["agc"] = r2.radio("Span", ["Inspection", "Auto"], index=0 if R.get("agc") == "Inspection" else 1, horizontal=True)
    R["camera_blur_cm"] = r2.number_input("Camera blur (cm on the wall)", 0.0, 5.0, float(R.get("camera_blur_cm", 0.4)))
    R["noise"] = r3.toggle("Sensor noise", R.get("noise", True))
    up = r3.file_uploader("Load scenario.json (reproduce)", type="json")
    if up is not None and st.button("Load"):
        ss.wall_scn = json.load(up)
        st.rerun()
    name = st.text_input("Scenario name (folder under wall_scenarios)", "my_scenario")
    if st.button("Render", type="primary"):
        try:
            ss.wall_out = W.render(scn)
        except ValueError as e:
            st.error(str(e))
    out = ss.get("wall_out")
    if out:
        v = out["validation"]
        (st.success if v["passed"] else st.error)("All checks passed." if v["passed"] else "Some checks failed: not exportable.")
        with st.expander("Checks"):
            for c in v["checks"]:
                st.write(("✅ " if c["ok"] else "❌ ") + c["check"] + (f" — {c['detail']}" if c["detail"] else ""))
        view = st.radio("Preview", ["clean (what the wall shows)", "annotated (evaluation only)"], horizontal=True)
        img = out["clean"] if view.startswith("clean") else out["annotated"]
        RX, RY = img.shape[1], img.shape[0]
        kx_, ky_ = out["scenario"]["profile"]["px_per_cm"]
        prev = cv2.resize(img, (1600, max(1, int(round(1600 * RY / RX * kx_ / ky_)))), interpolation=cv2.INTER_AREA)
        st.image(cv2.cvtColor(prev, cv2.COLOR_BGR2RGB), caption="Preview drawn with physical proportions (pixels are not square on the wall)")
        if v["passed"]:
            folder = os.path.join(ROOT, "wall_scenarios", name)
            if st.button("Export to wall_scenarios/" + name):
                W.export(out, folder)
                st.success("Written: " + folder)
            mem = io.BytesIO()
            with zipfile.ZipFile(mem, "w", zipfile.ZIP_DEFLATED) as z:
                z.writestr("clean.png", cv2.imencode(".png", out["clean"])[1].tobytes())
                z.writestr("annotated.png", cv2.imencode(".png", out["annotated"])[1].tobytes())
                z.writestr("ground_truth.json", json.dumps(out["gt"], indent=1))
                z.writestr("scenario.json", json.dumps(out["scenario"], indent=2))
                z.writestr("labels_yolo.txt", out["labels"])
                z.writestr("validation.json", json.dumps(v, indent=1))
            st.download_button("⬇ Download all files (.zip)", mem.getvalue(), f"{name}.zip", "application/zip")
            png = base64.b64encode(cv2.imencode(".png", out["clean"])[1].tobytes()).decode()
            components.html(f"""
<style>body{{margin:0}} #f{{display:none}} #f:fullscreen{{display:block;background:#000;cursor:none}}
#f img{{width:{RX}px;height:{RY}px;image-rendering:pixelated;display:block}}</style>
<button onclick="document.getElementById('f').requestFullscreen()" style="padding:8px 14px">
⛶ Full screen · clean image only · {RX}×{RY}</button>
<div id=f><img src="data:image/png;base64,{png}"></div>""", height=50)
            st.caption("Full screen shows clean.png pixel for pixel. The display must run at exactly "
                       f"{RX} × {RY} with browser zoom 100 % and OS scaling as when calibrated.")
