"""
app.py
------
Flask backend for the Object Size Checker.

The browser (templates/index.html) captures frames from the top camera
via getUserMedia + <canvas>, and POSTs base64 JPEG frames to this server.

Endpoints:
  GET  /                -> serves the UI

  POST /calibrate         body: {"image": "<base64 jpeg>"}
                           Expects exactly ONE object in frame (the reference).
                           Auto-detects whether it's a CIRCLE or a RECTANGLE
                           (via contour circularity) and returns its pixel
                           measurements so the browser can ask for the right
                           real-world value(s):
                             - circle    -> just a diameter
                             - rectangle -> width + height
                           No real-world size is required at this step --
                           that's supplied by the user afterwards and used
                           only in /analyze.

  POST /analyze            body: {"image": "<base64 jpeg>",
                                    "reference_centroid": [x, y],
                                    "reference_shape": "circle" | "rectangle",
                                    "reference_pixel_width": ...,
                                    "reference_pixel_height": ...,
                                    "reference_diameter_px": ...,       (circle only)
                                    "reference_real_diameter": ...,     (circle only)
                                    "reference_real_width": ...,        (rectangle only)
                                    "reference_real_height": ...,       (rectangle only)
                                    "unit": "cm"}
                           Expects reference object + 1..N unknown objects.
                           Each detected object is independently classified
                           as circle or rectangle:
                             - circle objects   -> only diameter is reported
                             - rectangle objects -> width + height reported
                           Returns measurements for every non-reference
                           object plus an annotated JPEG (base64).

State is kept entirely on the client (calibration data returned by
/calibrate is echoed back to /analyze) so the server stays stateless --
same pattern as inspector_beta's /analyze.
"""

import base64

import cv2
import numpy as np
from flask import Flask, jsonify, render_template, request

import detection

app = Flask(__name__)


def decode_image(b64_string):
    """Decode a (possibly data-URI-prefixed) base64 JPEG/PNG string to a BGR frame."""
    if "," in b64_string:
        b64_string = b64_string.split(",", 1)[1]
    img_bytes = base64.b64decode(b64_string)
    np_arr = np.frombuffer(img_bytes, np.uint8)
    frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
    return frame


def encode_image(frame):
    """Encode a BGR frame to a data-URI base64 JPEG string."""
    ok, buffer = cv2.imencode(".jpg", frame)
    if not ok:
        return None
    b64 = base64.b64encode(buffer).decode("utf-8")
    return "data:image/jpeg;base64," + b64


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/calibrate", methods=["POST"])
def calibrate():
    data = request.get_json(force=True)
    image_b64 = data.get("image")

    if not image_b64:
        return jsonify({"success": False, "error": "No image provided."}), 400

    frame = decode_image(image_b64)
    if frame is None:
        return jsonify({"success": False, "error": "Could not decode image."}), 400

    results = detection.analyze_all_contours(frame)

    if len(results) == 0:
        return jsonify({"success": False,
                         "error": "No object detected. Check lighting/background."}), 200
    if len(results) > 1:
        return jsonify({"success": False,
                         "error": f"Expected exactly one object for calibration, "
                                  f"found {len(results)}. Remove extra objects."}), 200

    r = results[0]
    annotated = frame.copy()
    preview_label = "REF (circle)" if r["shape"] == "circle" else "REF (rectangle)"
    detection.draw_shape(annotated, r, preview_label, (0, 255, 0))

    return jsonify({
        "success": True,
        "shape": r["shape"],
        "centroid": r["centroid"],
        "pixel_width": r["pixel_width"],
        "pixel_height": r["pixel_height"],
        "circle_diameter_px": r["circle_diameter_px"],
        "circularity": round(r["circularity"], 3),
        "fill_ratio": round(r["fill_ratio"], 3),
        "annotated_image": encode_image(annotated),
    })


@app.route("/calibrate_checkerboard", methods=["POST"])
def calibrate_checkerboard():
    """
    Alternative to /calibrate: derive the pixels-per-unit ratio from a
    printed checkerboard instead of a single reference object. Averaging
    spacing across many known squares is far more robust than one
    reference object's single measurement, and once this ratio is known,
    no physical reference object needs to stay in frame for later
    measurements -- the checkerboard can be removed entirely.
    """
    data = request.get_json(force=True)
    image_b64 = data.get("image")
    squares_x = data.get("squares_x")
    squares_y = data.get("squares_y")
    square_size = data.get("square_size")
    unit = data.get("unit", "mm")

    if not image_b64:
        return jsonify({"success": False, "error": "No image provided."}), 400
    try:
        squares_x = int(squares_x)
        squares_y = int(squares_y)
        square_size = float(square_size)
        if squares_x < 3 or squares_y < 3 or square_size <= 0:
            raise ValueError
    except (TypeError, ValueError):
        return jsonify({"success": False,
                         "error": "squares_x/squares_y must be whole numbers >= 3, "
                                  "and square_size must be a positive number."}), 400

    frame = decode_image(image_b64)
    if frame is None:
        return jsonify({"success": False, "error": "Could not decode image."}), 400

    board = detection.detect_checkerboard(frame, squares_x, squares_y)
    if board is None:
        return jsonify({"success": False,
                         "error": f"Checkerboard not detected (expected {squares_x}x{squares_y} "
                                  f"squares). Check the square counts match the physical board, "
                                  f"improve lighting, and make sure the whole board is in frame."}), 200

    widths, heights, avg_w_px, avg_h_px = detection.checkerboard_square_sizes_px(board["grid"])
    ratio_x = avg_w_px / square_size
    ratio_y = avg_h_px / square_size

    annotated = frame.copy()
    detection.draw_checkerboard_overlay(annotated, board["grid"], ratio_x, ratio_y)

    return jsonify({
        "success": True,
        "ratio_x": ratio_x,
        "ratio_y": ratio_y,
        "avg_square_px_x": round(avg_w_px, 2),
        "avg_square_px_y": round(avg_h_px, 2),
        # per-square sizes in real units, for a consistency check -- values
        # should all sit close to `square_size`; large outliers usually mean
        # glare/shadow/tilt threw off detection at that spot on the board
        "square_sizes_x": (widths / ratio_x).round(2).tolist(),
        "square_sizes_y": (heights / ratio_y).round(2).tolist(),
        "square_size_input": square_size,
        "unit": unit,
        "annotated_image": encode_image(annotated),
    })


@app.route("/calibrate_ruler", methods=["POST"])
def calibrate_ruler():
    """
    Alternative to /calibrate and /calibrate_checkerboard: derive the
    pixels-per-unit ratio by OCR-reading the printed numbers on a ruler,
    instead of requiring a known reference object or a checkerboard.
    No real-world size needs to be typed in -- the ruler's own markings
    supply it. Like checkerboard mode, once the ratio is known the ruler
    can be removed from frame entirely for the measurement step.
    """
    data = request.get_json(force=True)
    image_b64 = data.get("image")
    unit = data.get("unit", "cm")

    if not image_b64:
        return jsonify({"success": False, "error": "No image provided."}), 400

    frame = decode_image(image_b64)
    if frame is None:
        return jsonify({"success": False, "error": "Could not decode image."}), 400

    numbers = detection.detect_ruler_numbers(frame)
    if numbers is None:
        return jsonify({"success": False,
                         "error": "OCR is not available on the server (pytesseract "
                                  "and/or the Tesseract engine isn't installed -- "
                                  "see requirements.txt)."}), 500

    ratio, axis_angle, count = detection.compute_ruler_ratio(numbers)

    annotated = frame.copy()
    detection.draw_ruler_overlay(annotated, numbers, ratio, axis_angle, unit)

    if ratio is None:
        return jsonify({
            "success": False,
            "error": f"Only {count} usable number(s) detected on the ruler "
                     f"(need at least 2 different digits). Improve lighting/"
                     f"focus, move closer so the printed numbers are larger, "
                     f"and make sure they aren't at a steep angle to the camera.",
            "annotated_image": encode_image(annotated),
        }), 200

    return jsonify({
        "success": True,
        "ratio_x": ratio,
        "ratio_y": ratio,  # a ruler only supplies one axis; treated as isotropic
        "axis_angle": axis_angle,
        "numbers_detected": [{"value": n["value"], "center": n["center"]} for n in numbers],
        "matched_count": count,
        "unit": unit,
        "annotated_image": encode_image(annotated),
    })


@app.route("/analyze", methods=["POST"])
def analyze():
    data = request.get_json(force=True)
    mode = data.get("mode", "object")
    image_b64 = data.get("image")

    if not image_b64:
        return jsonify({"success": False, "error": "No image provided."}), 400

    frame = decode_image(image_b64)
    if frame is None:
        return jsonify({"success": False, "error": "Could not decode image."}), 400

    if mode in ("checkerboard", "ruler"):
        return _analyze_ratio_mode(data, frame, mode)
    return _analyze_object_mode(data, frame)


def _analyze_ratio_mode(data, frame, mode):
    """
    /analyze when calibration came from a checkerboard OR a ruler: in
    both cases the pixels-per-unit ratio is already known ahead of time
    (from /calibrate_checkerboard or /calibrate_ruler), so there's no
    reference object to find/skip in this frame -- every detected
    contour is an object to measure directly.
    """
    ratio_x = data.get("ratio_x")
    ratio_y = data.get("ratio_y")
    unit = data.get("unit", "mm")

    try:
        ratio_x = float(ratio_x)
        ratio_y = float(ratio_y)
    except (TypeError, ValueError):
        calibrate_route = "/calibrate_checkerboard" if mode == "checkerboard" else "/calibrate_ruler"
        return jsonify({"success": False,
                         "error": f"Missing/invalid ratio_x/ratio_y. "
                                  f"Call {calibrate_route} first."}), 400

    results = detection.analyze_all_contours(frame)
    if len(results) == 0:
        return jsonify({"success": False,
                         "error": "No object detected. Check lighting/background."}), 200

    annotated = frame.copy()
    objects = []
    for r in results:
        if r["shape"] == "circle":
            ratio_avg = (ratio_x + ratio_y) / 2.0
            real_diameter = r["circle_diameter_px"] / ratio_avg
            label = f"D={real_diameter:.2f} {unit}"
            detection.draw_shape(annotated, r, label, (0, 140, 255))
            objects.append({
                "shape": "circle",
                "centroid": r["centroid"],
                "diameter": round(real_diameter, 2),
                "unit": unit,
            })
        else:
            real_w = r["pixel_width"] / ratio_x
            real_h = r["pixel_height"] / ratio_y
            label = f"{real_w:.2f} x {real_h:.2f} {unit}"
            detection.draw_shape(annotated, r, label, (0, 140, 255))
            objects.append({
                "shape": "rectangle",
                "centroid": r["centroid"],
                "width": round(real_w, 2),
                "height": round(real_h, 2),
                "unit": unit,
            })

    return jsonify({
        "success": True,
        "reference": {"mode": mode, "unit": unit},
        "objects": objects,
        "annotated_image": encode_image(annotated),
    })


def _analyze_object_mode(data, frame):
    reference_centroid = data.get("reference_centroid")
    reference_shape = data.get("reference_shape")
    reference_pixel_width = data.get("reference_pixel_width")
    reference_pixel_height = data.get("reference_pixel_height")
    reference_diameter_px = data.get("reference_diameter_px")
    reference_real_diameter = data.get("reference_real_diameter")
    reference_real_width = data.get("reference_real_width")
    reference_real_height = data.get("reference_real_height")
    unit = data.get("unit", "cm")

    if not reference_centroid or reference_shape not in ("circle", "rectangle"):
        return jsonify({"success": False,
                         "error": "Missing/invalid reference_centroid or reference_shape. "
                                  "Call /calibrate first."}), 400

    try:
        if reference_shape == "circle":
            reference_real_diameter = float(reference_real_diameter)
            if reference_real_diameter <= 0:
                raise ValueError
        else:
            reference_real_width = float(reference_real_width)
            reference_real_height = float(reference_real_height)
            if reference_real_width <= 0 or reference_real_height <= 0:
                raise ValueError
    except (TypeError, ValueError):
        return jsonify({"success": False,
                         "error": "Invalid or missing real-world reference size."}), 400

    results = detection.analyze_all_contours(frame)
    if len(results) < 2:
        return jsonify({"success": False,
                         "error": f"Expected reference + at least one object, "
                                  f"found {len(results)} object(s)."}), 200

    frame_diag = (frame.shape[0] ** 2 + frame.shape[1] ** 2) ** 0.5

    # match_reference works off bounding-box pixel_width/pixel_height, which
    # is also meaningful for circles (their box is ~diameter x diameter),
    # so the same matching logic applies to both shapes.
    ref_pixel_w = reference_pixel_width if reference_pixel_width else reference_diameter_px
    ref_pixel_h = reference_pixel_height if reference_pixel_height else reference_diameter_px

    if ref_pixel_w and ref_pixel_h:
        ref_idx = detection.match_reference(
            results, reference_centroid,
            float(ref_pixel_w), float(ref_pixel_h),
            frame_diag=frame_diag,
        )
    else:
        ref_idx = detection.closest_to(results, reference_centroid)

    ref = results[ref_idx]

    # Build the pixel-per-unit ratio(s) from the reference, depending on its shape.
    if reference_shape == "circle":
        # single isotropic ratio -- a circle only gives us one known dimension
        ratio_x = ref["circle_diameter_px"] / reference_real_diameter
        ratio_y = ratio_x
        ref_label = f"REF: diameter {reference_real_diameter} {unit}"
    else:
        # separate x/y ratios, since camera pixels aren't always perfectly square
        ratio_x = ref["pixel_width"] / reference_real_width
        ratio_y = ref["pixel_height"] / reference_real_height
        ref_label = f"REF: {reference_real_width}x{reference_real_height} {unit}"

    annotated = frame.copy()
    detection.draw_shape(annotated, ref, ref_label, (0, 255, 0))

    objects = []
    for i, r in enumerate(results):
        if i == ref_idx:
            continue

        if r["shape"] == "circle":
            # circles use the average of the two ratios so a rectangular
            # reference's x/y distortion correction still applies sensibly
            ratio_avg = (ratio_x + ratio_y) / 2.0
            real_diameter = r["circle_diameter_px"] / ratio_avg
            label = f"D={real_diameter:.2f} {unit}"
            detection.draw_shape(annotated, r, label, (0, 140, 255))
            objects.append({
                "shape": "circle",
                "centroid": r["centroid"],
                "diameter": round(real_diameter, 2),
                "unit": unit,
            })
        else:
            real_w = r["pixel_width"] / ratio_x
            real_h = r["pixel_height"] / ratio_y
            label = f"{real_w:.2f} x {real_h:.2f} {unit}"
            detection.draw_shape(annotated, r, label, (0, 140, 255))
            objects.append({
                "shape": "rectangle",
                "centroid": r["centroid"],
                "width": round(real_w, 2),
                "height": round(real_h, 2),
                "unit": unit,
            })

    return jsonify({
        "success": True,
        "reference": {
            "shape": reference_shape,
            "centroid": ref["centroid"],
            "unit": unit,
        },
        "objects": objects,
        "annotated_image": encode_image(annotated),
    })


@app.route("/measure_thickness", methods=["POST"])
def measure_thickness():
    """
    Step 3: measure the thickness of a previously-circular object by having
    the user physically place it on its side (so the top camera now sees
    its profile as a rectangle instead of its flat circular face).

    We already know that object's real diameter from Step 2 (the client
    sends it back as `expected_diameter`). Once we detect the tipped
    object's rectangle in this new frame, we don't know a priori which of
    its two sides is the diameter and which is the newly-revealed
    thickness -- so we pick whichever side is closer to the already-known
    diameter and label it "diameter (confirmed)", and call the other side
    "thickness".
    """
    data = request.get_json(force=True)
    mode = data.get("mode", "object")
    image_b64 = data.get("image")

    if not image_b64:
        return jsonify({"success": False, "error": "No image provided."}), 400

    frame = decode_image(image_b64)
    if frame is None:
        return jsonify({"success": False, "error": "Could not decode image."}), 400

    try:
        expected_diameter = float(data.get("expected_diameter"))
    except (TypeError, ValueError):
        return jsonify({"success": False, "error": "Invalid or missing expected_diameter."}), 400

    if mode in ("checkerboard", "ruler"):
        return _measure_thickness_ratio_mode(data, frame, expected_diameter, mode)
    return _measure_thickness_object_mode(data, frame, expected_diameter)


def _resolve_diameter_and_thickness(annotated, obj, ratio_x, ratio_y, expected_diameter, unit):
    """
    Shared logic for both calibration modes: measure both sides of the
    tipped object's box, decide which is diameter vs thickness, draw the
    dual-color measurement overlay, and build the response dict. Returns
    (response_dict, http_status).
    """
    real_w = obj["pixel_width"] / ratio_x
    real_h = obj["pixel_height"] / ratio_y

    both_near_diameter = (
        abs(real_w - expected_diameter) < 0.15 * expected_diameter and
        abs(real_h - expected_diameter) < 0.15 * expected_diameter
    )
    sides_indistinguishable = abs(real_w - real_h) < 0.08 * expected_diameter

    if both_near_diameter and sides_indistinguishable:
        detection.draw_shape(annotated, obj, "still circular", (0, 140, 255))
        return ({
            "success": False,
            "error": "The tipped object still measures about the same in every "
                     "direction from this angle (e.g. it may be a sphere) -- "
                     "thickness can't be read this way.",
            "annotated_image": encode_image(annotated),
        }, 200)

    if abs(real_w - expected_diameter) <= abs(real_h - expected_diameter):
        diameter_confirmed, thickness = real_w, real_h
        width_label = f"D {diameter_confirmed:.2f}{unit}"
        height_label = f"T {thickness:.2f}{unit}"
    else:
        diameter_confirmed, thickness = real_h, real_w
        width_label = f"T {thickness:.2f}{unit}"
        height_label = f"D {diameter_confirmed:.2f}{unit}"

    detection.draw_dual_measurement(annotated, obj, width_label, height_label,
                                     width_color=(0, 255, 0) if width_label.startswith("D") else (0, 165, 255),
                                     height_color=(0, 255, 0) if height_label.startswith("D") else (0, 165, 255))

    return ({
        "success": True,
        "diameter_confirmed": round(diameter_confirmed, 2),
        "thickness": round(thickness, 2),
        "unit": unit,
        "annotated_image": encode_image(annotated),
    }, 200)


def _measure_thickness_ratio_mode(data, frame, expected_diameter, mode):
    """
    Shared by checkerboard and ruler modes: both already give us the
    pixels-per-unit ratio directly, and neither has a reference object
    physically in the shot -- so we expect exactly ONE object in frame:
    the tipped item itself.
    """
    unit = data.get("unit", "mm")
    try:
        ratio_x = float(data.get("ratio_x"))
        ratio_y = float(data.get("ratio_y"))
    except (TypeError, ValueError):
        calibrate_route = "/calibrate_checkerboard" if mode == "checkerboard" else "/calibrate_ruler"
        return jsonify({"success": False,
                         "error": f"Missing/invalid ratio_x/ratio_y. "
                                  f"Call {calibrate_route} first."}), 400

    results = detection.analyze_all_contours(frame)
    if len(results) != 1:
        return jsonify({"success": False,
                         "error": f"Expected exactly the tipped object alone in frame, "
                                  f"found {len(results)}. Remove any other objects "
                                  f"(no reference object is needed in {mode} mode)."}), 200

    obj = results[0]
    annotated = frame.copy()
    body, status = _resolve_diameter_and_thickness(annotated, obj, ratio_x, ratio_y,
                                                     expected_diameter, unit)
    return jsonify(body), status


def _measure_thickness_object_mode(data, frame, expected_diameter):
    reference_centroid = data.get("reference_centroid")
    reference_shape = data.get("reference_shape")
    reference_pixel_width = data.get("reference_pixel_width")
    reference_pixel_height = data.get("reference_pixel_height")
    reference_diameter_px = data.get("reference_diameter_px")
    reference_real_diameter = data.get("reference_real_diameter")
    reference_real_width = data.get("reference_real_width")
    reference_real_height = data.get("reference_real_height")
    unit = data.get("unit", "cm")

    if not reference_centroid or reference_shape not in ("circle", "rectangle"):
        return jsonify({"success": False,
                         "error": "Missing/invalid reference info. Call /calibrate first."}), 400
    try:
        if reference_shape == "circle":
            reference_real_diameter = float(reference_real_diameter)
        else:
            reference_real_width = float(reference_real_width)
            reference_real_height = float(reference_real_height)
    except (TypeError, ValueError):
        return jsonify({"success": False,
                         "error": "Invalid or missing reference values."}), 400

    results = detection.analyze_all_contours(frame)
    if len(results) != 2:
        return jsonify({"success": False,
                         "error": f"Expected exactly the reference + the tipped object "
                                  f"(2 total), found {len(results)}. Remove any other "
                                  f"objects from the frame."}), 200

    frame_diag = (frame.shape[0] ** 2 + frame.shape[1] ** 2) ** 0.5
    ref_pixel_w = reference_pixel_width if reference_pixel_width else reference_diameter_px
    ref_pixel_h = reference_pixel_height if reference_pixel_height else reference_diameter_px

    ref_idx = detection.match_reference(
        results, reference_centroid,
        float(ref_pixel_w), float(ref_pixel_h),
        frame_diag=frame_diag,
    )
    ref = results[ref_idx]
    obj_idx = 1 - ref_idx
    obj = results[obj_idx]

    if reference_shape == "circle":
        ratio_x = ref["circle_diameter_px"] / reference_real_diameter
        ratio_y = ratio_x
    else:
        ratio_x = ref["pixel_width"] / reference_real_width
        ratio_y = ref["pixel_height"] / reference_real_height

    annotated = frame.copy()
    detection.draw_shape(annotated, ref, "REF", (0, 255, 0))

    body, status = _resolve_diameter_and_thickness(annotated, obj, ratio_x, ratio_y,
                                                     expected_diameter, unit)
    return jsonify(body), status


if __name__ == "__main__":
    # host=0.0.0.0 so it's reachable from other devices on the LAN if needed
    app.run(host="0.0.0.0", port=5000, debug=True)
