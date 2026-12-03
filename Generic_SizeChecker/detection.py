"""
detection.py
------------
Core OpenCV contour-detection / measurement logic, shared by the Flask
endpoints. Kept separate from app.py so it can be unit tested or reused
(e.g. inside inspector_beta) independently of the web layer.
"""

import re

import cv2
import numpy as np
from scipy.spatial import distance as dist

try:
    import pytesseract

    # On Windows, Tesseract's installer usually does NOT add it to PATH,
    # so pytesseract can't find the binary even though it's installed.
    # Point at the default install location explicitly if it exists there;
    # if you installed it somewhere else, update this path to match.
    import os
    import platform
    if platform.system() == "Windows":
        _default_win_path = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
        if os.path.exists(_default_win_path):
            pytesseract.pytesseract.tesseract_cmd = _default_win_path
except ImportError:  # OCR is optional -- ruler mode degrades gracefully without it
    pytesseract = None

MIN_CONTOUR_AREA = 1000
CANNY_LOW, CANNY_HIGH = 50, 100
GAUSSIAN_KSIZE = (7, 7)
DILATE_ITER, ERODE_ITER = 1, 1


def order_points(pts):
    """Order 4 box points as: top-left, top-right, bottom-right, bottom-left."""
    x_sorted = pts[np.argsort(pts[:, 0]), :]
    left_most = x_sorted[:2, :]
    right_most = x_sorted[2:, :]

    left_most = left_most[np.argsort(left_most[:, 1]), :]
    (tl, bl) = left_most

    D = dist.cdist(tl[np.newaxis], right_most, "euclidean")[0]
    (br, tr) = right_most[np.argsort(D)[::-1]]

    return np.array([tl, tr, br, bl], dtype="float32")


def midpoint(ptA, ptB):
    return ((ptA[0] + ptB[0]) * 0.5, (ptA[1] + ptB[1]) * 0.5)


def find_contours(frame, min_area=MIN_CONTOUR_AREA):
    """Preprocess a BGR frame and return contours sorted left-to-right."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, GAUSSIAN_KSIZE, 0)
    edged = cv2.Canny(blurred, CANNY_LOW, CANNY_HIGH)
    edged = cv2.dilate(edged, None, iterations=DILATE_ITER)
    edged = cv2.erode(edged, None, iterations=ERODE_ITER)

    cnts, _ = cv2.findContours(edged.copy(), cv2.RETR_EXTERNAL,
                                cv2.CHAIN_APPROX_SIMPLE)
    cnts = [c for c in cnts if cv2.contourArea(c) > min_area]

    if not cnts:
        return []

    bounding_boxes = [cv2.boundingRect(c) for c in cnts]
    cnts = [c for _, c in sorted(zip(bounding_boxes, cnts), key=lambda b: b[0][0])]
    return cnts


def contour_box_and_dims(c):
    """Return (box_points_ordered[4x2 float], centroid(x,y), pixel_width, pixel_height)."""
    rect = cv2.minAreaRect(c)
    box = cv2.boxPoints(rect)
    box = np.array(box, dtype="int")
    box = order_points(box)

    (tl, tr, br, bl) = box
    (tltrX, tltrY) = midpoint(tl, tr)
    (blbrX, blbrY) = midpoint(bl, br)
    (tlblX, tlblY) = midpoint(tl, bl)
    (trbrX, trbrY) = midpoint(tr, br)

    pixel_height = dist.euclidean((tltrX, tltrY), (blbrX, blbrY))
    pixel_width = dist.euclidean((tlblX, tlblY), (trbrX, trbrY))

    M = cv2.moments(c)
    cX = int(M["m10"] / M["m00"]) if M["m00"] != 0 else 0
    cY = int(M["m01"] / M["m00"]) if M["m00"] != 0 else 0

    return box, (cX, cY), pixel_width, pixel_height


CIRCULARITY_THRESHOLD = 0.75
FILL_RATIO_THRESHOLD = 0.70
ASPECT_RATIO_THRESHOLD = 0.85  # min(w,h)/max(w,h) -- a true circle's box is ~square


def contour_shape_info(c):
    """
    Classify a contour as 'circle' or 'rectangle', and return unified
    measurement info for both cases.

    Three checks must ALL pass for something to be classified as a circle:
      1. circularity: 4*pi*area / perimeter^2, ~1 for a true circle
      2. fill_ratio: how much of its minimum enclosing circle's area the
         shape actually fills (catches stars/crosses that fool #1 alone)
      3. aspect_ratio: min(pixel_width, pixel_height) / max(...) -- a true
         circle's bounding box is always roughly square. This matters
         because an object tipped on its side (e.g. a coin standing on its
         rim, viewed top-down) produces a "stadium" shape -- a thin
         rectangle with rounded ends -- which can score deceptively high
         on circularity/fill_ratio alone despite being visibly elongated,
         not round. The aspect ratio check catches that case.

    Circularity/fill are measured on the contour's CONVEX HULL rather than
    the raw contour, since real camera frames have jagged, noisy edges
    (JPEG artifacts, motion blur, lighting gradients) that inflate the
    perimeter far more than the area -- the hull smooths that out while
    preserving the overall silhouette shape.
    """
    box, centroid, pixel_w, pixel_h = contour_box_and_dims(c)

    hull = cv2.convexHull(c)
    area = cv2.contourArea(hull)
    perimeter = cv2.arcLength(hull, True)
    circularity = (4 * np.pi * area / (perimeter ** 2)) if perimeter > 0 else 0.0

    (ecx, ecy), radius = cv2.minEnclosingCircle(c)
    circle_area = np.pi * (radius ** 2)
    fill_ratio = (area / circle_area) if circle_area > 0 else 0.0

    longer = max(pixel_w, pixel_h)
    aspect_ratio = (min(pixel_w, pixel_h) / longer) if longer > 0 else 0.0

    is_circle = (circularity > CIRCULARITY_THRESHOLD
                 and fill_ratio > FILL_RATIO_THRESHOLD
                 and aspect_ratio > ASPECT_RATIO_THRESHOLD)

    return {
        "shape": "circle" if is_circle else "rectangle",
        "box": box,
        "centroid": centroid,
        "pixel_width": pixel_w,
        "pixel_height": pixel_h,
        "circle_center": (float(ecx), float(ecy)),
        "circle_radius_px": float(radius),
        "circle_diameter_px": float(radius * 2),
        "circularity": circularity,
        "fill_ratio": fill_ratio,
        "aspect_ratio": aspect_ratio,
    }


def draw_box(frame, box, label, color=(0, 255, 0)):
    """Draw an oriented bounding box + label on frame (in place)."""
    box_int = box.astype("int")
    cv2.drawContours(frame, [box_int], -1, color, 2)
    for (x, y) in box_int:
        cv2.circle(frame, (int(x), int(y)), 4, (0, 0, 255), -1)
    x, y = box_int[0]
    cv2.putText(frame, label, (int(x), int(y) - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)


def draw_shape(frame, info, label, color=(0, 255, 0)):
    """
    Draw a detected object on the frame.

    Rectangles: bold oriented bounding box + corner dots + label (as before).
    Circles: a faint gray bounding box for context (so you can see how the
    circle sits inside its box) PLUS a bold circle outline + center dot +
    label -- the box is drawn but not used for measurement, only the
    circle's diameter is.
    """
    box_int = info["box"].astype("int")

    if info["shape"] == "circle":
        # faint box for context only
        cv2.drawContours(frame, [box_int], -1, (150, 150, 150), 1)

        cx, cy = int(info["circle_center"][0]), int(info["circle_center"][1])
        r = int(info["circle_radius_px"])
        cv2.circle(frame, (cx, cy), r, color, 2)
        cv2.circle(frame, (cx, cy), 3, (0, 0, 255), -1)
        cv2.putText(frame, label, (max(cx - r, 0), max(cy - r - 10, 15)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
    else:
        draw_box(frame, info["box"], label, color)


def draw_dual_measurement(frame, info, width_label, height_label,
                           width_color=(0, 255, 0), height_color=(0, 140, 255)):
    """
    Draw a box's two side-measurements as distinct colored lines, so you
    can visually see exactly which physical edge each label refers to --
    used for the thickness step, where "diameter" and "thickness" are two
    different sides of the same tipped-over box and a single combined
    label doesn't show which is which.
    """
    box = info["box"]
    (tl, tr, br, bl) = box

    # matches how pixel_width/pixel_height are computed in contour_box_and_dims
    w_p1 = midpoint(tl, bl)
    w_p2 = midpoint(tr, br)
    h_p1 = midpoint(tl, tr)
    h_p2 = midpoint(bl, br)

    box_int = box.astype("int")
    cv2.drawContours(frame, [box_int], -1, (170, 170, 170), 1)

    p1 = (int(w_p1[0]), int(w_p1[1]))
    p2 = (int(w_p2[0]), int(w_p2[1]))
    cv2.line(frame, p1, p2, width_color, 3)
    cv2.circle(frame, p1, 5, width_color, -1)
    cv2.circle(frame, p2, 5, width_color, -1)
    mid_w = ((p1[0] + p2[0]) // 2, (p1[1] + p2[1]) // 2 - 12)
    cv2.putText(frame, width_label, mid_w, cv2.FONT_HERSHEY_SIMPLEX, 0.55, width_color, 2)

    p3 = (int(h_p1[0]), int(h_p1[1]))
    p4 = (int(h_p2[0]), int(h_p2[1]))
    cv2.line(frame, p3, p4, height_color, 3)
    cv2.circle(frame, p3, 5, height_color, -1)
    cv2.circle(frame, p4, 5, height_color, -1)
    mid_h = ((p3[0] + p4[0]) // 2 + 14, (p3[1] + p4[1]) // 2)
    cv2.putText(frame, height_label, mid_h, cv2.FONT_HERSHEY_SIMPLEX, 0.55, height_color, 2)


def detect_checkerboard(frame, squares_x, squares_y):
    """
    Locate a checkerboard calibration pattern in the frame.

    squares_x, squares_y: number of physical squares along each axis
    (e.g. 6, 8). OpenCV's corner detector works off INNER corners, which
    is one fewer per axis than the square count -- that conversion happens
    here so callers just think in terms of "squares," matching how you'd
    read the spec off the printed board.

    Returns None if the board isn't found (bad square counts, poor
    lighting, board not fully in frame, etc). Otherwise returns the
    subpixel-refined corner grid, shaped (inner_rows, inner_cols, 2).
    """
    pattern_size = (squares_x - 1, squares_y - 1)  # (inner_cols, inner_rows)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    flags = cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE
    found, corners = cv2.findChessboardCorners(gray, pattern_size, flags=flags)
    if not found:
        return None

    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
    corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)

    # corners come back row-major, pattern_size[0] points per row
    grid = corners.reshape(pattern_size[1], pattern_size[0], 2)
    return {"pattern_size": pattern_size, "grid": grid}


def checkerboard_square_sizes_px(grid):
    """
    Given the (inner_rows, inner_cols, 2) corner grid, compute the pixel
    width/height of every individual square cell (distance between
    adjacent corners), plus the overall averages across the whole board.
    Averaging over many squares is far more robust than a single
    reference object's one measurement.
    """
    rows, cols, _ = grid.shape
    widths = np.zeros((rows, cols - 1))
    heights = np.zeros((rows - 1, cols))

    for r in range(rows):
        for c in range(cols - 1):
            widths[r, c] = dist.euclidean(grid[r, c], grid[r, c + 1])

    for r in range(rows - 1):
        for c in range(cols):
            heights[r, c] = dist.euclidean(grid[r, c], grid[r + 1, c])

    return widths, heights, float(np.mean(widths)), float(np.mean(heights))


def draw_checkerboard_overlay(frame, grid, ratio_x, ratio_y):
    """
    Draw the detected grid lines over each square, plus a real-world size
    label in the middle of every cell -- lets you visually confirm the
    square_size you entered actually matches what the camera is seeing
    (each label should read close to your input; if one is way off, that
    square was probably mis-detected due to glare/shadow/tilt there).
    """
    rows, cols, _ = grid.shape
    grid_int = grid.astype(int)

    for r in range(rows):
        for c in range(cols - 1):
            cv2.line(frame, tuple(grid_int[r, c]), tuple(grid_int[r, c + 1]), (0, 255, 0), 1)
    for r in range(rows - 1):
        for c in range(cols):
            cv2.line(frame, tuple(grid_int[r, c]), tuple(grid_int[r + 1, c]), (0, 255, 0), 1)

    for r in range(rows):
        for c in range(cols):
            cv2.circle(frame, tuple(grid_int[r, c]), 3, (0, 0, 255), -1)

    for r in range(rows - 1):
        for c in range(cols - 1):
            p_tl, p_tr, p_bl = grid[r, c], grid[r, c + 1], grid[r + 1, c]
            cx = int((grid[r, c][0] + grid[r, c + 1][0] + grid[r + 1, c][0] + grid[r + 1, c + 1][0]) / 4)
            cy = int((grid[r, c][1] + grid[r, c + 1][1] + grid[r + 1, c][1] + grid[r + 1, c + 1][1]) / 4)

            w_real = dist.euclidean(p_tl, p_tr) / ratio_x
            h_real = dist.euclidean(p_tl, p_bl) / ratio_y

            label = f"{w_real:.1f}x{h_real:.1f}"
            cv2.putText(frame, label, (cx - 26, cy + 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.32, (255, 140, 0), 1)


def analyze_all_contours(frame):
    """Return a list of shape-classified dicts describing every object in the frame."""
    cnts = find_contours(frame)
    return [contour_shape_info(c) for c in cnts]


def closest_to(results, point):
    """Return index of the result whose centroid is closest to `point`."""
    best_idx, best_dist = None, float("inf")
    for i, r in enumerate(results):
        d = dist.euclidean(r["centroid"], point)
        if d < best_dist:
            best_dist = d
            best_idx = i
    return best_idx


RULER_MIN_DIGIT_CONF = 35      # pytesseract per-token confidence, 0-100
RULER_MIN_NUMBERS = 2          # need at least 2 numbers to fit a ratio
RULER_OCR_UPSCALE = 4          # printed/etched ruler digits are tiny -- upscale hard
RULER_CROP_PAD_FRAC = 0.20     # padding around the located ruler bbox, as a fraction of its size
RULER_DEDUP_DIST_PX = 12       # merge detections from multiple PSM passes within this distance


def _locate_ruler_bbox(frame):
    """
    Find the ruler's bounding box in the frame so OCR can run on a tight
    crop instead of the full frame. This matters more than any
    thresholding trick: a ruler is usually a small fraction of a full
    camera frame, so its printed digits end up only a few pixels tall
    after the same fixed upscale factor -- cropping first means the
    upscale is applied to the ruler alone, making the digits far larger
    (and thus readable) in the image OCR actually sees.

    Picks the largest contour by area (on a plain background, the ruler
    is normally the single largest object in frame -- same assumption
    size_checker.py's workflow already relies on). Returns (x, y, w, h)
    in original-frame pixel coordinates, padded, or None if nothing
    contour-detectable was found.
    """
    cnts = find_contours(frame, min_area=2000)
    if not cnts:
        return None
    c = max(cnts, key=cv2.contourArea)
    x, y, w, h = cv2.boundingRect(c)

    pad_x, pad_y = int(w * RULER_CROP_PAD_FRAC), int(h * RULER_CROP_PAD_FRAC)
    x0 = max(0, x - pad_x)
    y0 = max(0, y - pad_y)
    x1 = min(frame.shape[1], x + w + pad_x)
    y1 = min(frame.shape[0], y + h + pad_y)
    return x0, y0, x1 - x0, y1 - y0


def _ocr_pass(thresh, psm, scale, offset_x, offset_y):
    """Run one Tesseract pass over an already-thresholded crop and return
    number dicts with coordinates mapped back to original-frame space."""
    config = f"--psm {psm} -c tessedit_char_whitelist=0123456789"
    data = pytesseract.image_to_data(thresh, config=config, output_type=pytesseract.Output.DICT)

    found = []
    for i in range(len(data["text"])):
        text = data["text"][i].strip()
        try:
            conf = float(data["conf"][i])
        except (ValueError, TypeError):
            conf = -1.0
        if not text or conf < RULER_MIN_DIGIT_CONF or not re.fullmatch(r"\d{1,3}", text):
            continue

        x, y, w, h = (data["left"][i], data["top"][i], data["width"][i], data["height"][i])
        # map back: undo the OCR upscale, then undo the crop offset
        x, y, w, h = (x / scale + offset_x, y / scale + offset_y, w / scale, h / scale)
        found.append({
            "value": int(text),
            "center": (x + w / 2.0, y + h / 2.0),
            "box": (x, y, w, h),
            "confidence": conf,
        })
    return found


def _dedup_numbers(numbers):
    """Multiple PSM passes over the same crop often re-detect the same
    digit -- merge detections that are close in space, keeping the
    higher-confidence one, so a single physical digit doesn't get
    double-counted in the ratio regression."""
    numbers = sorted(numbers, key=lambda n: -n["confidence"])
    kept = []
    for n in numbers:
        if any(dist.euclidean(n["center"], k["center"]) < RULER_DEDUP_DIST_PX for k in kept):
            continue
        kept.append(n)
    return kept


def detect_ruler_numbers(frame, psms=(11, 6)):
    """
    Run OCR over the frame to find printed digits on a ruler.

    Returns a list of dicts: {"value": int, "center": (x, y), "box": (x, y, w, h),
    "confidence": float}. Returns None (not an empty list) if pytesseract /
    the Tesseract engine isn't installed, so callers can tell "not
    installed" apart from "installed but found nothing."

    Strategy:
      1. Crop to the ruler's own bounding box first (see _locate_ruler_bbox)
         so digits become large relative to the OCR'd image.
      2. Upscale that crop heavily and adaptive-threshold it -- adaptive
         (local) thresholding copes far better than one global threshold
         with the lighting gradients and specular glare common on
         reflective metal rulers.
      3. Try two PSM modes (sparse text, and uniform block) since a
         single row of separated digits can be read differently depending
         on how Tesseract segments the page; merge + dedup the results.

    Only clean 1-3 digit integer tokens are kept -- ruler printing is
    always whole numbers (0, 1, 2, ... or 0, 5, 10, ...), so any OCR
    token that isn't a clean integer is almost certainly a misread and is
    discarded rather than guessed at.
    """
    if pytesseract is None:
        return None

    bbox = _locate_ruler_bbox(frame)
    if bbox is not None:
        cx, cy, cw, ch = bbox
        crop = frame[cy:cy + ch, cx:cx + cw]
    else:
        cx, cy = 0, 0
        crop = frame

    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(gray, None, fx=RULER_OCR_UPSCALE, fy=RULER_OCR_UPSCALE,
                          interpolation=cv2.INTER_CUBIC)
    thresh = cv2.adaptiveThreshold(resized, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                    cv2.THRESH_BINARY, 31, 15)

    all_numbers = []
    for psm in psms:
        try:
            all_numbers.extend(_ocr_pass(thresh, psm, RULER_OCR_UPSCALE, cx, cy))
        except pytesseract.TesseractNotFoundError:
            # engine binary genuinely isn't found (wrong/missing install path) --
            # treat exactly like pytesseract itself being unavailable
            return None

    return _dedup_numbers(all_numbers)


def compute_ruler_ratio(numbers):
    """
    Given detected {value, center} ruler numbers, fit a pixels-per-unit
    ratio.

    Approach: find the ruler's dominant axis via PCA over all the number
    centers (a ruler's numbers are printed in a straight line), project
    every center onto that axis to get a 1D position along the ruler,
    then fit position = ratio * value + offset by linear regression using
    EVERY detected number at once. Regressing over all points is more
    robust to any single misread digit than averaging only adjacent
    pairs would be -- one bad token just becomes a small residual instead
    of corrupting one whole pairwise segment.

    Returns (ratio_px_per_unit, axis_angle_rad, count) or
    (None, None, count) if fewer than 2 usable numbers were found.
    """
    count = len(numbers) if numbers else 0
    if count < RULER_MIN_NUMBERS:
        return None, None, count

    pts = np.array([n["center"] for n in numbers], dtype=np.float64)
    values = np.array([n["value"] for n in numbers], dtype=np.float64)

    if np.ptp(values) == 0:
        # every detected token read the same digit -- can't derive a scale
        return None, None, count

    mean_pt = pts.mean(axis=0)
    centered = pts - mean_pt
    _, _, vt = np.linalg.svd(centered)
    axis = vt[0]
    axis_angle = float(np.arctan2(axis[1], axis[0]))

    projections = centered @ axis

    A = np.vstack([values, np.ones_like(values)]).T
    ratio, _offset = np.linalg.lstsq(A, projections, rcond=None)[0]
    ratio = abs(float(ratio))

    if ratio <= 0:
        return None, None, count
    return ratio, axis_angle, count


def draw_ruler_overlay(frame, numbers, ratio, axis_angle, unit):
    """Draw detected ruler digit boxes, the fitted axis line, and the ratio label."""
    for n in numbers or []:
        x, y, w, h = [int(v) for v in n["box"]]
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 1)
        cv2.putText(frame, str(n["value"]), (x, max(y - 6, 12)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1)

    if numbers and axis_angle is not None:
        pts = np.array([n["center"] for n in numbers], dtype=np.float64)
        mean_pt = pts.mean(axis=0)
        axis = np.array([np.cos(axis_angle), np.sin(axis_angle)])
        length = max(float(np.linalg.norm(p - mean_pt)) for p in pts) + 30
        p1 = mean_pt - axis * length
        p2 = mean_pt + axis * length
        cv2.line(frame, tuple(p1.astype(int)), tuple(p2.astype(int)), (255, 140, 0), 1)

    label = f"{ratio:.2f} px/{unit}" if ratio else "ratio unavailable"
    cv2.putText(frame, label, (10, frame.shape[0] - 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 140, 0), 2)


def match_reference(results, ref_centroid, ref_pixel_w, ref_pixel_h,
                     frame_diag=None, position_weight=0.5, size_weight=0.5):
    """
    Identify which detected contour is the reference object.

    Pure position-matching breaks if the reference object shifts even
    slightly between the calibration and measurement frames (or if an
    unknown object happens to land closer to the old reference position
    than the reference itself did). This combines two signals:

      - position: how close the contour's centroid is to where the
        reference was last seen (normalized by the frame diagonal so it's
        scale-independent)
      - size: how close the contour's pixel width/height are to the
        reference's calibrated pixel width/height (normalized by the
        calibrated size) -- the true reference shouldn't change size in
        pixels between frames even if it moves a bit, whereas an unknown
        object usually will differ.

    Returns the index of the best-matching contour in `results`.
    """
    if frame_diag is None:
        frame_diag = max(1.0, dist.euclidean((0, 0), ref_centroid) * 2 + 1)

    best_idx, best_score = None, float("inf")
    for i, r in enumerate(results):
        pos_err = dist.euclidean(r["centroid"], ref_centroid) / frame_diag
        w_err = abs(r["pixel_width"] - ref_pixel_w) / max(ref_pixel_w, 1.0)
        h_err = abs(r["pixel_height"] - ref_pixel_h) / max(ref_pixel_h, 1.0)
        size_err = (w_err + h_err) / 2.0

        score = position_weight * pos_err + size_weight * size_err
        if score < best_score:
            best_score = score
            best_idx = i
    return best_idx
