"""
app.py -- the bridge.

Serves index.html (the UI) and exposes POST /api/analyze, which runs the
SAME core.py functions inspector.py (the CLI) uses -- find_bore_circle,
find_boss, detect_ruler_scale, check_tolerance, annotate_* -- against
whatever image the browser sends (uploaded file or camera-captured frame).

The HTML no longer does any detection itself. It's just UI: it POSTs an
image + settings to this server and renders back whatever this server
returns (annotated image + JSON measurements).

RUN:
    pip install flask opencv-python numpy scipy
    python app.py
    -> open http://127.0.0.1:5000 in a browser
"""

import base64
import io
import json
import os
from datetime import datetime, timezone

import cv2
import numpy as np
from flask import Flask, request, jsonify, send_from_directory

import core

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CONFIG_PATH = os.path.join(BASE_DIR, "config.json")
CALIB_PATH = os.path.join(BASE_DIR, "calibration.json")

app = Flask(__name__, static_folder="static", static_url_path="/static")


def parse_point(s):
    x, y = s.split(",")
    return (float(x), float(y))


def decode_image(file_storage):
    """Read an uploaded/captured image (from a Flask FileStorage) into a
    cv2 BGR frame, same shape as cv2.imread() would give inspector.py."""
    data = file_storage.read()
    arr = np.frombuffer(data, dtype=np.uint8)
    frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    return frame


def encode_image(frame):
    """BGR frame -> base64 JPEG string, ready to drop into an <img src>."""
    ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    if not ok:
        raise RuntimeError("could not encode annotated image")
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


def load_saved_calibration():
    """Read the one-time rig calibration, if one has been saved. None if not."""
    if not os.path.exists(CALIB_PATH):
        return None
    try:
        with open(CALIB_PATH) as f:
            return json.load(f)
    except (json.JSONDecodeError, OSError):
        return None


def save_calibration_record(record):
    with open(CALIB_PATH, "w") as f:
        json.dump(record, f, indent=2)


@app.route("/")
def index():
    return send_from_directory(BASE_DIR, "index.html")


@app.route("/api/calibration", methods=["GET"])
def get_calibration():
    """Current saved rig calibration, or {} if none exists yet."""
    return jsonify(load_saved_calibration() or {})


@app.route("/api/calibrate", methods=["POST"])
def calibrate():
    """One-time (or after the rig moves) calibration: figure out px_per_mm
    from a single reference photo and save it to disk. After this, the
    'saved' calibration mode on /api/analyze reuses this value without
    needing a ruler in every inspection photo -- valid as long as the
    camera stays at the same height/angle/distance."""
    if "image" not in request.files:
        return jsonify({"error": "no image uploaded"}), 400

    method = request.form.get("method", "auto_ruler")
    frame = decode_image(request.files["image"])
    if frame is None:
        return jsonify({"error": "could not decode image -- unsupported format or corrupt file"}), 400

    if method == "auto_ruler":
        tick_mm = float(request.form.get("tick_mm", 1.0))
        ruler = core.detect_ruler_scale(frame, tick_mm=tick_mm)
        if ruler is None:
            return jsonify({"error": (
                "No ruler/tick pattern detected in this calibration photo -- "
                "check it's fully in frame, flat, and well lit, or use the "
                "2-point manual option instead."
            )}), 400
        px_per_mm = ruler["px_per_mm"]
        detail = {"tick_count": ruler["tick_count"], "tick_mm": tick_mm}

    elif method == "manual_points":
        p1s, p2s = request.form.get("calib_p1"), request.form.get("calib_p2")
        calib_mm = float(request.form.get("calib_mm", 50.0))
        if not p1s or not p2s:
            return jsonify({"error": "manual_points calibration needs calib_p1 and calib_p2"}), 400
        p1, p2 = parse_point(p1s), parse_point(p2s)
        px_per_mm = core.px_per_mm_from_points(p1, p2, calib_mm)
        detail = {"points": [p1, p2], "known_mm": calib_mm}

    else:
        return jsonify({"error": f"unknown calibration method '{method}'"}), 400

    record = {
        "px_per_mm": px_per_mm,
        "method": method,
        "detail": detail,
        "calibrated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    save_calibration_record(record)
    return jsonify(record)


@app.route("/api/analyze", methods=["POST"])
def analyze():
    # ---------------- inputs ----------------
    if "image" not in request.files:
        return jsonify({"error": "no image uploaded"}), 400

    step = request.form.get("step", "boreB")
    if step not in ("boreA", "boreB"):
        return jsonify({"error": f"unknown step '{step}'"}), 400

    calib_mode = request.form.get("calib_mode", "no_calib")
    tick_mm = float(request.form.get("tick_mm", 1.0))
    calib_mm = float(request.form.get("calib_mm", 50.0))

    frame = decode_image(request.files["image"])
    if frame is None:
        return jsonify({"error": "could not decode image -- unsupported format or corrupt file"}), 400

    cfg = core.load_config(CONFIG_PATH)

    # per-request tolerance overrides from the UI's "settings" panel, if sent
    override_key = "bore_B" if step == "boreB" else "bore_A"
    nominal = request.form.get(f"{override_key}_nominal")
    tol_plus = request.form.get(f"{override_key}_tol_plus")
    tol_minus = request.form.get(f"{override_key}_tol_minus")
    if nominal and tol_plus and tol_minus:
        cfg[override_key] = {
            "nominal": float(nominal),
            "tol_plus": float(tol_plus),
            "tol_minus": float(tol_minus),
        }

    annotated = frame.copy()
    result = {"step": step}

    # ---------------- calibration ----------------
    px_per_mm = None
    if calib_mode == "saved":
        saved = load_saved_calibration()
        if saved is None:
            return jsonify({"error": (
                "No saved rig calibration yet. Open 'Calibrate rig' below, do it "
                "once with a ruler in frame, then Analyze will reuse it automatically "
                "-- no ruler needed in future photos, as long as the camera doesn't move."
            )}), 400
        px_per_mm = saved["px_per_mm"]
        result["calibration"] = {
            "px_per_mm": px_per_mm, "method": "saved",
            "calibrated_at": saved.get("calibrated_at"),
        }

    elif calib_mode == "auto_ruler":
        ruler = core.detect_ruler_scale(frame, tick_mm=tick_mm)
        if ruler is None:
            result["calibration_warning"] = (
                "Auto-ruler: no ruler/tick pattern detected -- check it's fully in "
                "frame, flat, and well lit. Falling back to uncalibrated (px only)."
            )
        else:
            px_per_mm = ruler["px_per_mm"]
            result["calibration"] = {
                "px_per_mm": px_per_mm, "method": "auto_ruler",
                "tick_count": ruler["tick_count"], "tick_mm": tick_mm,
            }

    elif calib_mode == "manual_points":
        p1s, p2s = request.form.get("calib_p1"), request.form.get("calib_p2")
        if not p1s or not p2s:
            return jsonify({"error": "manual_points calibration needs calib_p1 and calib_p2"}), 400
        p1, p2 = parse_point(p1s), parse_point(p2s)
        px_per_mm = core.px_per_mm_from_points(p1, p2, calib_mm)
        result["calibration"] = {
            "px_per_mm": px_per_mm, "points": [p1, p2],
            "known_mm": calib_mm, "method": "manual_points",
        }
        cv2.line(annotated, tuple(map(int, p1)), tuple(map(int, p2)), (0, 200, 255), 2)

    # calib_mode == "no_calib" -> px_per_mm stays None, report pixels only

    # ---------------- manual circle fallback (optional) ----------------
    manual_pts_raw = request.form.get("manual_circle")
    manual_pts = None
    if manual_pts_raw:
        manual_pts = [parse_point(p) for p in manual_pts_raw.split(";")]
        if len(manual_pts) != 3:
            return jsonify({"error": "manual_circle needs exactly 3 points 'x1,y1;x2,y2;x3,y3'"}), 400

    def get_circle():
        if manual_pts is not None:
            cx, cy, r = core.manual_circle_3pts(manual_pts)
            return {"cx": cx, "cy": cy, "radius_px": r, "circularity": None, "manual": True}
        return core.find_bore_circle(frame, cfg)

    # ---------------- run the same logic as inspector.py ----------------
    if step == "boreB":
        circle = get_circle()
        if circle is None:
            result["bore_B"] = {"detected": False}
        else:
            core.annotate_circle(annotated, circle, "Bore B")
            entry = {
                "detected": True, "radius_px": circle["radius_px"],
                "circularity": (round(circle["circularity"], 3)
                                 if circle.get("circularity") is not None else "manual"),
                "manual": circle.get("manual", False),
                "method": circle.get("method", "manual" if circle.get("manual") else "?"),
            }
            if px_per_mm:
                diameter_mm = 2 * circle["radius_px"] / px_per_mm
                entry["diameter_mm"] = round(diameter_mm, 3)
                entry["tolerance_check"] = core.check_tolerance(diameter_mm, cfg["bore_B"])
            result["bore_B"] = entry

            boss = core.find_boss(frame, cfg,
                                   exclude_center=(circle["cx"], circle["cy"]),
                                   exclude_radius_px=circle["radius_px"] * 1.3)
            if boss is None:
                result["boss"] = {"detected": False}
            else:
                core.annotate_boss(annotated, boss, "Boss")
                entry_b = {"detected": True, "w_px": boss["w"], "h_px": boss["h"], "angle_deg": boss["angle"]}
                if px_per_mm:
                    entry_b["w_mm"] = round(boss["w"] / px_per_mm, 3)
                    entry_b["h_mm"] = round(boss["h"] / px_per_mm, 3)
                result["boss"] = entry_b

    else:  # boreA
        circle = get_circle()
        if circle is None:
            result["bore_A"] = {"detected": False}
        else:
            core.annotate_circle(annotated, circle, "Bore A")
            entry = {
                "detected": True, "radius_px": circle["radius_px"],
                "circularity": (round(circle["circularity"], 3)
                                 if circle.get("circularity") is not None else "manual"),
                "manual": circle.get("manual", False),
                "method": circle.get("method", "manual" if circle.get("manual") else "?"),
            }
            if px_per_mm:
                diameter_mm = 2 * circle["radius_px"] / px_per_mm
                entry["diameter_mm"] = round(diameter_mm, 3)
                entry["tolerance_check"] = core.check_tolerance(diameter_mm, cfg["bore_A"])
            result["bore_A"] = entry

    lines = [f"step: {step}"]
    for key in ("bore_A", "bore_B", "boss"):
        if key in result:
            e = result[key]
            if not e.get("detected"):
                lines.append(f"{key}: not detected")
            elif "diameter_mm" in e:
                tc = e["tolerance_check"]
                lines.append(f"{key}: {e['diameter_mm']}mm [{tc['lower']}-{tc['upper']}] "
                              f"{'PASS' if tc['pass'] else 'FAIL'}")
            elif "w_mm" in e:
                lines.append(f"{key}: {e['w_mm']}x{e['h_mm']}mm")
            else:
                lines.append(f"{key}: {e.get('radius_px', '?')}px (uncalibrated)")
    core.put_result_text(annotated, lines)

    result["annotated_image"] = encode_image(annotated)
    return jsonify(result)


if __name__ == "__main__":
    print("Bore Inspection bridge running -- open http://127.0.0.1:5000 in your browser")
    app.run(host="127.0.0.1", port=5000, debug=True)
