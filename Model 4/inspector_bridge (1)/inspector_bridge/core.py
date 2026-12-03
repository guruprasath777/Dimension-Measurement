"""
core.py -- shared measurement logic used by both the image-testing CLI
and (later) the live-video workflow.

Nothing in here cares whether the frame came from a file or a camera --
that's the whole point. inspector.py (image mode) and, later, live.py
(video mode) both just hand this module a numpy BGR frame.
"""

import json
import cv2
import numpy as np


def load_config(path="config.json"):
    with open(path, "r") as f:
        return json.load(f)


# ---------------------------------------------------------------------------
# Calibration (scale -> px-per-mm)
# ---------------------------------------------------------------------------

def px_per_mm_from_points(p1, p2, known_mm):
    """p1, p2: (x, y) pixel coords of two points a known real-world distance
    apart (e.g. two marks on the ruler in-frame). Returns px/mm."""
    dist_px = float(np.hypot(p2[0] - p1[0], p2[1] - p1[1]))
    if known_mm <= 0:
        raise ValueError("known_mm must be > 0")
    return dist_px / known_mm


def interactive_calibrate(frame, known_mm, window_name="Calibrate: click 2 points on the scale"):
    """Opens a window, lets the user click two points on the in-frame ruler.
    Requires a display -- won't work headless. Returns px_per_mm."""
    points = []
    display = frame.copy()

    def on_click(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and len(points) < 2:
            points.append((x, y))
            cv2.circle(display, (x, y), 5, (0, 255, 0), -1)
            if len(points) == 2:
                cv2.line(display, points[0], points[1], (0, 255, 0), 1)
            cv2.imshow(window_name, display)

    cv2.imshow(window_name, display)
    cv2.setMouseCallback(window_name, on_click)
    print(f"Click two reference points {known_mm}mm apart, then press any key.")
    cv2.waitKey(0)
    cv2.destroyWindow(window_name)

    if len(points) != 2:
        raise RuntimeError("Calibration needs exactly 2 points, got %d" % len(points))
    return px_per_mm_from_points(points[0], points[1], known_mm), points


def detect_ruler_scale(frame, tick_mm=1.0, min_aspect=4.0, canny_low=50, canny_high=150):
    """Auto-detects a real graduated ruler in `frame` and returns px_per_mm
    by measuring the pixel spacing between its printed minor ticks --
    no OCR of the printed numbers needed, since only the *spacing*
    matters, not absolute position on the ruler. Assumes minor ticks are
    `tick_mm` mm apart (1mm on a standard metric ruler -- pass a different
    value if yours is graduated differently).

    Returns a dict: {"px_per_mm", "ruler_rect", "tick_count", "gaps_px"}
    or None if no plausible ruler / tick pattern was found.

    BETA CAVEAT: not yet validated against a real photo with a ruler in
    frame (none were available when this was written). The aspect-ratio
    threshold and Canny thresholds below are starting points -- tune them
    against your actual setup, same caveat as find_bore_circle already has.
    """
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, canny_low, canny_high)
    edges = cv2.dilate(edges, None, iterations=1)
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)

    # Find the longest long/thin contour -- a ruler reads as a long
    # rectangle, unlike the roughly-circular bores or squarish boss.
    best_rect = None
    best_long = -1
    for c in contours:
        if cv2.contourArea(c) < 500:
            continue
        rect = cv2.minAreaRect(c)  # ((cx,cy), (w,h), angle)
        (w, h) = rect[1]
        long_side, short_side = max(w, h), max(1.0, min(w, h))
        if long_side / short_side >= min_aspect and long_side > best_long:
            best_long = long_side
            best_rect = rect

    if best_rect is None:
        return None

    (cx, cy), (w, h), angle = best_rect
    vertical = h > w
    rot_angle = angle + 90 if vertical else angle
    long_side, short_side = max(w, h), min(w, h)

    M = cv2.getRotationMatrix2D((cx, cy), rot_angle, 1.0)
    rotated = cv2.warpAffine(gray, M, (gray.shape[1], gray.shape[0]))

    x0 = max(0, int(round(cx - long_side / 2)))
    y0 = max(0, int(round(cy - short_side / 2)))
    w_i = min(rotated.shape[1] - x0, int(round(long_side)))
    h_i = min(rotated.shape[0] - y0, int(round(short_side)))
    if w_i < 20 or h_i < 4:
        return None
    strip = rotated[y0:y0 + h_i, x0:x0 + w_i]

    # Column-average brightness profile along the ruler -- ticks are dark
    # dips against the lighter ruler body.
    profile = strip.astype(np.float64).mean(axis=0)

    # scipy's find_peaks (on the inverted profile, so ticks become peaks)
    # does prominence + min-distance filtering for us -- much more robust
    # to glare/noise than a hand-rolled "is this pixel a local min" scan.
    # This is exactly the kind of thing the JS/OpenCV.js version couldn't
    # do as cleanly, since scipy isn't available in the browser.
    from scipy.signal import find_peaks
    inverted = profile.max() - profile
    peaks, _ = find_peaks(inverted, distance=4, prominence=15)

    if len(peaks) < 4:
        return None  # not enough ticks found to trust a spacing estimate

    gaps = np.diff(peaks)
    median_gap_px = float(np.median(gaps))

    return {
        "px_per_mm": median_gap_px / tick_mm,
        "ruler_rect": {"center": (float(cx), float(cy)), "size": (float(w), float(h)), "angle": float(angle)},
        "tick_count": int(len(peaks)),
        "gaps_px": gaps.tolist(),
    }


# ---------------------------------------------------------------------------
# Circle fitting (bores)
# ---------------------------------------------------------------------------

def fit_circle_least_squares(pts):
    """Kasa algebraic least-squares circle fit. pts: Nx2 array of (x,y).
    Returns (cx, cy, radius). More accurate than minEnclosingCircle for a
    noisy contour since it uses every point, not just the extremes."""
    pts = np.asarray(pts, dtype=np.float64)
    x = pts[:, 0]
    y = pts[:, 1]
    A = np.column_stack([x, y, np.ones_like(x)])
    b = x ** 2 + y ** 2
    sol, *_ = np.linalg.lstsq(A, b, rcond=None)
    cx = sol[0] / 2
    cy = sol[1] / 2
    r = np.sqrt(sol[2] + cx ** 2 + cy ** 2)
    return cx, cy, r


def find_bore_circle(frame, cfg, expected_radius_px=None, search_center=None, search_radius_px=None):
    """Auto-detects the bore circle in the frame (or a search window within
    it). Tries two independent methods and reconciles them:

      1. Contour + circularity filter, least-squares fit (good on clean,
         high-contrast, fully-closed edges).
      2. HoughCircles (more tolerant of partial/broken edges from glare,
         which is what breaks method 1 on real photos).

    If both agree (centers within ~15% of the smaller radius), returns the
    contour-based fit (sub-pixel, more accurate). If they disagree or only
    one fires, returns whichever one is available, flagged accordingly.
    Returns None if neither finds anything plausible.
    """
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    k = cfg["circle_detection"]["blur_kernel"]
    blurred = cv2.GaussianBlur(gray, (k, k), 0)

    def in_search_window(x, y):
        if search_center is None or search_radius_px is None:
            return True
        return np.hypot(x - search_center[0], y - search_center[1]) <= search_radius_px

    # ---- method 1: contour + circularity ----
    edges = cv2.Canny(blurred, cfg["circle_detection"]["canny_low"],
                       cfg["circle_detection"]["canny_high"])
    edges = cv2.dilate(edges, None, iterations=1)
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)

    contour_best = None
    contour_score = -1
    for c in contours:
        area = cv2.contourArea(c)
        perim = cv2.arcLength(c, True)
        if area < 200 or perim == 0:
            continue
        circularity = 4 * np.pi * area / (perim * perim)
        if circularity < cfg["circle_detection"]["min_circularity"]:
            continue
        (mx, my), mr = cv2.minEnclosingCircle(c)
        if not in_search_window(mx, my):
            continue
        score = -abs(mr - expected_radius_px) if expected_radius_px is not None else area
        if score > contour_score:
            contour_score = score
            contour_best = c

    contour_circle = None
    if contour_best is not None:
        pts = contour_best.reshape(-1, 2)
        cx, cy, r = fit_circle_least_squares(pts)
        area = cv2.contourArea(contour_best)
        perim = cv2.arcLength(contour_best, True)
        circularity = 4 * np.pi * area / (perim * perim) if perim else 0
        contour_circle = {"cx": cx, "cy": cy, "radius_px": r,
                           "contour": contour_best, "circularity": circularity,
                           "method": "contour"}

    # ---- method 2: HoughCircles (robust to broken/glare edges) ----
    h, w = gray.shape
    min_r = int(expected_radius_px * 0.7) if expected_radius_px else int(min(h, w) * 0.05)
    max_r = int(expected_radius_px * 1.3) if expected_radius_px else int(min(h, w) * 0.45)
    med = cv2.medianBlur(gray, 5)
    hough = cv2.HoughCircles(med, cv2.HOUGH_GRADIENT, dp=1.2,
                              minDist=max(min_r, 40),
                              param1=80, param2=40,
                              minRadius=max(min_r, 10), maxRadius=max(max_r, min_r + 10))

    hough_circle = None
    if hough is not None:
        candidates = [c for c in hough[0] if in_search_window(c[0], c[1])]
        if candidates:
            if expected_radius_px is not None:
                best = min(candidates, key=lambda c: abs(c[2] - expected_radius_px))
            else:
                best = max(candidates, key=lambda c: c[2])  # biggest plausible circle
            hough_circle = {"cx": float(best[0]), "cy": float(best[1]),
                             "radius_px": float(best[2]), "contour": None,
                             "circularity": None, "method": "hough"}

    # ---- reconcile ----
    if contour_circle and hough_circle:
        d = np.hypot(contour_circle["cx"] - hough_circle["cx"],
                      contour_circle["cy"] - hough_circle["cy"])
        agree = d < 0.15 * min(contour_circle["radius_px"], hough_circle["radius_px"])
        contour_circle["method"] = "contour+hough agree" if agree else "contour (hough disagreed)"
        contour_circle["hough_fallback"] = hough_circle if not agree else None
        return contour_circle

    return contour_circle or hough_circle


def manual_circle_3pts(pts):
    """Fallback: user clicks 3 points on the bore edge, we fit a circle
    through them exactly. pts: list of 3 (x,y) tuples."""
    if len(pts) != 3:
        raise ValueError("need exactly 3 points")
    return fit_circle_least_squares(np.array(pts, dtype=np.float64))


# ---------------------------------------------------------------------------
# Boss detection
# ---------------------------------------------------------------------------

def find_boss(frame, cfg, exclude_center=None, exclude_radius_px=None):
    """Finds a rectangular raised/recessed region (the boss) via contour +
    minAreaRect, optionally excluding the area around a known bore center
    so the bore itself isn't picked up as the boss.

    Returns dict with center (x,y), size (w,h), angle, box points -- or None.
    """
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    thresh = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                    cv2.THRESH_BINARY, 25, 5)
    contours, _ = cv2.findContours(thresh, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)

    best = None
    best_area = 0
    lo = cfg["boss_detection"]["min_area_px"]
    hi = cfg["boss_detection"]["max_area_px"]

    for c in contours:
        area = cv2.contourArea(c)
        if area < lo or area > hi:
            continue

        rect = cv2.minAreaRect(c)
        (cx, cy), (w, h), angle = rect

        if exclude_center is not None and exclude_radius_px is not None:
            d = np.hypot(cx - exclude_center[0], cy - exclude_center[1])
            if d < exclude_radius_px:
                continue

        # reject near-circular blobs -- boss should look rectangular
        rect_area = w * h
        if rect_area == 0:
            continue
        fill_ratio = area / rect_area
        if fill_ratio < 0.55:
            continue

        if area > best_area:
            best_area = area
            best = rect

    if best is None:
        return None

    (cx, cy), (w, h), angle = best
    box = cv2.boxPoints(best)
    return {"cx": cx, "cy": cy, "w": w, "h": h, "angle": angle, "box": box}


# ---------------------------------------------------------------------------
# Tolerance check
# ---------------------------------------------------------------------------

def check_tolerance(value, spec):
    lo = spec["nominal"] - spec["tol_minus"]
    hi = spec["nominal"] + spec["tol_plus"]
    passed = lo <= value <= hi
    return {
        "value": round(value, 4),
        "nominal": spec["nominal"],
        "lower": round(lo, 4),
        "upper": round(hi, 4),
        "pass": bool(passed),
    }


# ---------------------------------------------------------------------------
# Annotation
# ---------------------------------------------------------------------------

def annotate_circle(frame, circle, label, color=(0, 255, 0)):
    out = frame
    cx, cy, r = int(circle["cx"]), int(circle["cy"]), int(circle["radius_px"])
    cv2.circle(out, (cx, cy), r, color, 2)
    cv2.circle(out, (cx, cy), 3, color, -1)
    cv2.putText(out, label, (cx - r, cy - r - 10), cv2.FONT_HERSHEY_SIMPLEX,
                0.7, color, 2)
    return out


def annotate_boss(frame, boss, label, color=(255, 128, 0)):
    out = frame
    box = np.intp(boss["box"])
    cv2.drawContours(out, [box], 0, color, 2)
    cv2.putText(out, label, (int(boss["cx"]) - 20, int(boss["cy"]) - 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    return out


def put_result_text(frame, lines, origin=(15, 30), color=(0, 0, 0)):
    out = frame
    y = origin[1]
    for line in lines:
        cv2.putText(out, line, (origin[0], y), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (255, 255, 255), 4, cv2.LINE_AA)  # white outline
        cv2.putText(out, line, (origin[0], y), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, color, 1, cv2.LINE_AA)
        y += 26
    return out
