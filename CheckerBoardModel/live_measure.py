"""
Live dimensional measurement using a single camera + checkerboard reference plane.

FIXED VERSION - changes from original:
  1. Capture resolution is forced to match the calibration image_size and
     verified at startup (mismatch = wrong camera matrix = garbage numbers).
  2. Autofocus / auto-exposure / auto-white-balance are locked so the
     background reference stays valid and the intrinsics stay applicable.
  3. Undistortion maps are precomputed once (initUndistortRectifyMap + remap)
     instead of recomputing getOptimalNewCameraMatrix every frame (~5-10x faster).
     alpha=0 so no black warped borders enter the mask.
  4. Circle measurement: the WHOLE contour is transformed to mm space and a
     least-squares circle is fitted there (replaces single-direction
     minEnclosingCircle radius, which is biased and direction-dependent).
  5. Parallax compensation: solvePnP on the checkerboard recovers the camera's
     true 3D position above the board. Given the part's measurement-plane
     height (PartHeight slider), every measured point is corrected for the
     projection offset. Without this, a 30mm-tall part ~500mm below the camera
     reads ~6% oversize on every dimension.
  6. New 'g' key: re-grab ONLY the background. Recommended workflow: capture
     the board once with 'b', then slide a PLAIN matte sheet over the board
     (board and camera must not move!) and press 'g'. A part on a plain
     background segments far more cleanly than on a checkerboard, where dark
     part regions over dark squares produce holes in the mask.

Keys while running:
    b - capture board: homography + camera pose + background, all at once
    g - re-grab background only (use after sliding a plain sheet over the board)
    s - save current measurements to a JSON snapshot
    q - quit

Usage:
    python live_measure.py --calib camera_calib.json --camera 0 --part-height 30
"""

import argparse
import json
import time

import cv2
import numpy as np

CHECKERBOARD = (5, 7)     # internal corners (rows-1, cols-1)
SQUARE_SIZE_MM = 25.0

MIN_CONTOUR_AREA_PX = 400
CIRCLE_MIN_CIRCULARITY = 0.75

# Roundness tolerance (mm). This file has no named-nominal tolerance table
# (see live_measure_dual.py, which uses tolerances.py and can use a bore's
# own H7 band instead) -- so a single fixed threshold is used for every
# detected circle here.
DEFAULT_ROUNDNESS_TOL_MM = 0.05


# ---------------------------------------------------------------------------
# Calibration + camera setup
# ---------------------------------------------------------------------------

def load_calibration(path):
    with open(path, "r") as f:
        data = json.load(f)
    mtx = np.array(data["camera_matrix"])
    dist = np.array(data["dist_coeffs"])
    calib_size = tuple(data["image_size"])  # (width, height)
    return mtx, dist, calib_size


def open_camera(index, calib_size, exposure=None, keep_auto=False):
    """
    Open camera, force resolution to match calibration, lock auto controls.
    Aborts with a clear error if the resolution can't be matched, because
    applying a camera matrix to a differently-sized frame silently produces
    wrong measurements.
    """
    cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open camera index {index}")

    w, h = calib_size
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)

    actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"Camera {index}: requested {w}x{h}, got {actual_w}x{actual_h}")

    if (actual_w, actual_h) != (w, h):
        cap.release()
        raise RuntimeError(
            f"Camera {index} delivers {actual_w}x{actual_h} but calibration was "
            f"done at {w}x{h}. The camera matrix is only valid at the calibration "
            f"resolution. Either re-calibrate at {actual_w}x{actual_h}, or check "
            f"the camera supports {w}x{h} via this backend."
        )

    if not keep_auto:
        # SETTLE THEN LOCK: let auto-exposure/focus converge on the real
        # scene first, then freeze the converged values so they can't drift
        # mid-session. Locking at startup (before convergence) can freeze
        # the camera dark/blurry and break board detection.
        print(f"Camera {index}: letting auto-exposure/focus settle (3 s)...")
        t0 = time.time()
        while time.time() - t0 < 3.0:
            cap.read()
        settled_exposure = cap.get(cv2.CAP_PROP_EXPOSURE)
        settled_focus = cap.get(cv2.CAP_PROP_FOCUS)
        cap.set(cv2.CAP_PROP_AUTOFOCUS, 0)
        cap.set(cv2.CAP_PROP_AUTO_WB, 0)
        if not cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25):
            cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0)
        if exposure is not None:
            cap.set(cv2.CAP_PROP_EXPOSURE, exposure)
        elif settled_exposure not in (0.0, -1.0):
            cap.set(cv2.CAP_PROP_EXPOSURE, settled_exposure)
        if settled_focus not in (0.0, -1.0):
            cap.set(cv2.CAP_PROP_FOCUS, settled_focus)
        print(f"Camera {index}: locked at exposure={settled_exposure}, "
              f"focus={settled_focus} (verify image stays bright and sharp).")

    return cap


def build_undistort_maps(mtx, dist, size):
    """Precompute undistortion maps once. alpha=0 crops to valid pixels only."""
    w, h = size
    new_mtx, _ = cv2.getOptimalNewCameraMatrix(mtx, dist, (w, h), 0, (w, h))
    map1, map2 = cv2.initUndistortRectifyMap(
        mtx, dist, None, new_mtx, (w, h), cv2.CV_16SC2
    )
    return map1, map2, new_mtx


# ---------------------------------------------------------------------------
# Board detection: homography + camera pose (for parallax correction)
# ---------------------------------------------------------------------------


def _find_corners_robust(gray):
    """
    Try multiple detection strategies, strongest first:
      1. findChessboardCornersSB (modern sector-based detector, OpenCV>=4.0)
         -- markedly more robust to blur, glare, low contrast, and oblique
         views than the classic detector, and sub-pixel accurate by itself.
      2. Classic findChessboardCorners + cornerSubPix.
      3. Both again on a histogram-equalized image (rescues low-contrast
         frames from a frozen/misconverged exposure).
    Returns corners or None.
    """
    variants = [gray, cv2.equalizeHist(gray)]
    for i, g in enumerate(variants):
        if hasattr(cv2, "findChessboardCornersSB"):
            found, corners = cv2.findChessboardCornersSB(
                g, CHECKERBOARD,
                flags=cv2.CALIB_CB_EXHAUSTIVE + cv2.CALIB_CB_ACCURACY)
            if found:
                if i == 1:
                    print("(board found only after contrast equalization -- "
                          "your exposure is marginal, consider more light)")
                return corners
        found, corners = cv2.findChessboardCorners(
            g, CHECKERBOARD,
            flags=cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE)
        if found:
            criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
            corners = cv2.cornerSubPix(g, corners, (11, 11), (-1, -1), criteria)
            if i == 1:
                print("(board found only after contrast equalization -- "
                      "your exposure is marginal, consider more light)")
            return corners
    return None


def _report_detection_failure(gray):
    """Save a diagnostic image and print WHY detection likely failed."""
    fname = f"board_fail_{int(time.time())}.png"
    cv2.imwrite(fname, gray)
    mean_b = float(gray.mean())
    std_b = float(gray.std())
    sharp = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    print(f"Board NOT detected. Saved diagnostic frame: {fname}")
    print(f"  brightness mean={mean_b:.0f}/255, contrast std={std_b:.0f}, "
          f"sharpness={sharp:.0f}")
    hints = []
    if mean_b < 60:
        hints.append("image is DARK -> exposure frozen too low; add light or use --keep-auto / --exposure")
    if mean_b > 200:
        hints.append("image is BLOWN OUT -> exposure too high / glare on the board")
    if std_b < 30:
        hints.append("LOW CONTRAST -> glare, or board not actually in view")
    if sharp < 50:
        hints.append("image looks BLURRY -> focus frozen wrong; restart or use --keep-auto")
    if not hints:
        hints.append("exposure looks OK -> check the WHOLE board (all 6x8 squares "
                     "plus a white border) is inside the frame; the alpha=0 "
                     "undistortion crops the frame edges slightly")
    for h in hints:
        print(f"  HINT: {h}")


def detect_board(gray_frame, new_mtx):
    """
    Detect the checkerboard in an (already undistorted) frame.

    Returns (H, cam_center_mm) or (None, None).
      H              : homography, image px -> board-plane mm
      cam_center_mm  : camera optical center in board coordinates (x, y, z),
                       z = height above the board plane. Used for parallax
                       correction of features that sit above the board.
    """
    corners = _find_corners_robust(gray_frame)
    if corners is None:
        _report_detection_failure(gray_frame)
        return None, None

    objp2d = np.zeros((CHECKERBOARD[0] * CHECKERBOARD[1], 2), np.float32)
    objp2d[:, :2] = np.mgrid[0:CHECKERBOARD[0], 0:CHECKERBOARD[1]].T.reshape(-1, 2)
    objp2d *= SQUARE_SIZE_MM

    H, _ = cv2.findHomography(corners.reshape(-1, 2), objp2d, cv2.RANSAC)

    # Camera pose relative to the board. Frame is already undistorted with
    # new_mtx, so distortion is zeros here.
    objp3d = np.hstack([objp2d, np.zeros((len(objp2d), 1), np.float32)])
    ok, rvec, tvec = cv2.solvePnP(objp3d, corners, new_mtx, None)
    if not ok:
        return H, None

    R, _ = cv2.Rodrigues(rvec)
    cam_center = (-R.T @ tvec).flatten()  # camera optical center in board coords
    return H, cam_center


def px_to_mm(H, point_px):
    pts = np.array([[point_px]], dtype=np.float32)
    return cv2.perspectiveTransform(pts, H)[0][0]


def contour_to_mm(H, contour):
    """Transform every point of a pixel-space contour into board-plane mm."""
    pts = contour.reshape(-1, 1, 2).astype(np.float32)
    return cv2.perspectiveTransform(pts, H).reshape(-1, 2)


def correct_parallax(pts_mm, cam_center, part_height_mm):
    """
    Exact parallax correction for features lying at height h above the board.

    The homography places an elevated point where its sight ray pierces the
    board plane -- pushed radially outward from the camera's ground position.
    Given the camera optical center C = (Cx, Cy, Cz) in board coordinates,
    the true horizontal position of a point measured at p (board-plane mm) is:

        p_true = C_xy + (p - C_xy) * (Cz - h) / Cz

    Distances and diameters between same-height features scale by the same
    factor (Cz - h) / Cz.
    """
    if cam_center is None or part_height_mm <= 0:
        return pts_mm
    c_xy = cam_center[:2]
    # solvePnP may orient the board frame with +Z pointing away from the
    # camera (sign depends on detected corner ordering). Parallax depends
    # only on the perpendicular DISTANCE camera<->plane, so use abs().
    cz = abs(cam_center[2])
    if cz <= part_height_mm:
        return pts_mm  # degenerate; don't correct
    scale = (cz - part_height_mm) / cz
    return c_xy + (np.asarray(pts_mm) - c_xy) * scale


def fit_circle_mm(pts_mm):
    """
    Least-squares (Kasa) circle fit on points already in mm space.
    Averages hundreds of edge points -> sub-pixel-class repeatability,
    and is direction-independent under perspective (unlike measuring the
    radius along +X only).
    Returns (cx, cy, r) in mm.
    """
    pts = np.asarray(pts_mm, dtype=np.float64)
    A = np.c_[2 * pts[:, 0], 2 * pts[:, 1], np.ones(len(pts))]
    b = (pts ** 2).sum(axis=1)
    sol, *_ = np.linalg.lstsq(A, b, rcond=None)
    cx, cy = sol[0], sol[1]
    r = np.sqrt(sol[2] + cx * cx + cy * cy)
    return float(cx), float(cy), float(r)


def fit_ellipse_mm(pts_mm):
    """
    Fit an ellipse -- NOT forced circular -- to the same mm-space contour
    points used by fit_circle_mm. fit_circle_mm always forces a circular
    model through the points, so an oval or lobed bore still returns some
    plausible-looking diameter with no warning. An independent ellipse
    fit exposes shape directly: major_mm == minor_mm for a round bore,
    major_mm != minor_mm for an oval one.
    Returns None if there are too few points to fit (needs >= 5).
    """
    pts = np.asarray(pts_mm, dtype=np.float32).reshape(-1, 1, 2)
    if len(pts) < 5:
        return None
    (ecx, ecy), (ax_a, ax_b), angle = cv2.fitEllipse(pts)
    major_mm, minor_mm = max(ax_a, ax_b), min(ax_a, ax_b)
    return {
        "center_mm": (float(ecx), float(ecy)),
        "major_mm": float(major_mm),
        "minor_mm": float(minor_mm),
        "angle_deg": float(angle),
    }


def roundness_check(pts_mm, cx_mm, cy_mm, r_mm, ellipse):
    """
    Two complementary shape-deviation checks, since either alone can miss
    real defects:
      1. ovality_mm = major - minor axis from the independent ellipse fit
         -- catches a bore that's uniformly stretched in one direction.
      2. max_residual_mm = worst-case distance of any single contour
         point from the fitted circle's radius -- catches a lobed/uneven
         bore whose major and minor ellipse axes could still come out
         nearly equal (an ellipse fit averages the whole shape too).
    A round bore has small values on both; an oval or mishapen one fails
    at least one.
    """
    d = np.hypot(pts_mm[:, 0] - cx_mm, pts_mm[:, 1] - cy_mm)
    residual = d - r_mm
    max_residual_mm = float(np.max(np.abs(residual)))
    rms_residual_mm = float(np.sqrt(np.mean(residual ** 2)))
    ovality_mm = float(ellipse["major_mm"] - ellipse["minor_mm"]) if ellipse else None
    return ovality_mm, max_residual_mm, rms_residual_mm


def detect_surface_circles(frame, part_mask, H, cam_center, part_height_mm,
                           min_area, min_circularity, existing_circles):
    """
    Detect circular features ON the part surface (watch face, counterbore,
    boss, printed ring) -- features visible by appearance contrast, not by
    silhouette. Runs Canny edge detection restricted to the part region,
    closes edges into contours, gates by circularity, and fits each circle
    in mm space with the same parallax correction as silhouette features.

    existing_circles: list of already-found (silhouette) circles, used to
    suppress duplicates (a through-hole's rim would otherwise be re-detected
    as a surface edge).
    """
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Split the part's own pixels into dark/light classes (Otsu on the
    # masked histogram). A circular feature that differs in brightness from
    # the rest of the part (watch face, counterbore, boss) forms its own
    # class region -- and unlike edge detection inside an eroded mask, this
    # keeps the feature's FULL boundary even where the feature is the widest
    # point and its rim coincides with the outer silhouette.
    vals = gray[part_mask > 0]
    if vals.size < 100:
        return []
    t_otsu, _ = cv2.threshold(vals.reshape(-1, 1), 0, 255,
                              cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    dark = ((gray <= t_otsu) & (part_mask > 0)).astype(np.uint8) * 255
    light = ((gray > t_otsu) & (part_mask > 0)).astype(np.uint8) * 255

    candidates = []
    for m in (dark, light):
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        candidates.extend(cnts)

    part_area = cv2.countNonZero(part_mask)

    found = []
    for c in candidates:
        area = cv2.contourArea(c)
        if area < min_area:
            continue
        # A surface FEATURE must be a strict subset of the part -- a class
        # region covering most of the part is just the part body itself
        # (whose rectangular outline can sneak past the circularity gate).
        if area > 0.7 * part_area:
            continue
        perimeter = cv2.arcLength(c, True)
        if perimeter == 0:
            continue
        circularity = 4 * np.pi * area / (perimeter * perimeter)
        if circularity <= min_circularity:
            continue

        pts_mm = contour_to_mm(H, c)
        pts_mm = correct_parallax(pts_mm, cam_center, part_height_mm)
        cx_mm, cy_mm, r_mm = fit_circle_mm(pts_mm)

        # Fit-quality gate: for a genuine circle every contour point lies on
        # the fitted radius. Rectangles/rounded shapes that pass the coarse
        # circularity ratio fail this decisively.
        d = np.hypot(pts_mm[:, 0] - cx_mm, pts_mm[:, 1] - cy_mm)
        rms_residual = float(np.sqrt(np.mean((d - r_mm) ** 2)))
        if rms_residual > 0.04 * r_mm:
            continue

        # Duplicate suppression vs silhouette circles and earlier surface hits
        dup = False
        for other in existing_circles + found:
            ocx, ocy = other["center_mm"]
            if np.hypot(cx_mm - ocx, cy_mm - ocy) < max(r_mm, other["diameter_mm"] / 2) * 0.6:
                dup = True
                break
        if dup:
            continue

        (cx_px, cy_px), r_px = cv2.minEnclosingCircle(c)
        found.append({
            "center_px": (float(cx_px), float(cy_px)),
            "center_mm": (cx_mm, cy_mm),
            "diameter_mm": 2.0 * r_mm,
            "is_hole": False,
            "is_surface": True,
        })
    return found


def cross_section_widths(outer_contour, H, cam_center, part_height_mm,
                         fractions=(0.25, 0.50, 0.75)):
    """
    Width of the part measured PERPENDICULAR to its principal (long) axis
    at given fractional stations along its length (0.50 = midspan /
    central cross-section).

    Method: contour -> mm via homography; PCA gives the part's major axis;
    for each station, intersect the perpendicular line with the contour
    polyline (exact sub-pixel crossings) and take the outermost span.
    Parallax correction is a uniform scale, so widths/length scale by the
    same factor and station fractions are unaffected.

    Returns (sections, length_mm):
      sections: [{station_frac, width_mm, p_lo_mm, p_hi_mm}, ...]
                p_lo/p_hi are UNCORRECTED board-plane mm (for drawing via
                inverse homography).
    """
    pts = contour_to_mm(H, outer_contour)
    mean = pts.mean(axis=0)
    _, _, vt = np.linalg.svd(pts - mean, full_matrices=False)
    axis, perp = vt[0], vt[1]
    t = (pts - mean) @ axis
    v = (pts - mean) @ perp
    tmin, tmax = float(t.min()), float(t.max())
    L = tmax - tmin
    if L <= 0:
        return [], 0.0

    scale = 1.0
    if cam_center is not None and part_height_mm > 0:
        cz = abs(cam_center[2])
        if cz > part_height_mm:
            scale = (cz - part_height_mm) / cz

    n = len(pts)
    sections = []
    for f in fractions:
        tf = tmin + f * L
        crossings = []
        for i in range(n):
            t1, t2 = t[i], t[(i + 1) % n]
            if (t1 - tf) * (t2 - tf) <= 0 and t1 != t2:
                a = (tf - t1) / (t2 - t1)
                crossings.append(v[i] + a * (v[(i + 1) % n] - v[i]))
        if len(crossings) >= 2:
            v_lo, v_hi = min(crossings), max(crossings)
            sections.append({
                "station_frac": float(f),
                "width_mm": float((v_hi - v_lo) * scale),
                "p_lo_mm": mean + axis * tf + perp * v_lo,
                "p_hi_mm": mean + axis * tf + perp * v_hi,
            })
    return sections, float(L * scale)


# ---------------------------------------------------------------------------
# Analysis
# ---------------------------------------------------------------------------

def fill_small_gaps(mask, max_gap_px):
    """
    Fill internal mask holes smaller than max_gap_px.
    A 'hole' that touches the image border is background -- never filled.
    Genuine bore holes are large, so they survive; spurious gaps from
    glare / low local contrast are small, so they get healed. This is far
    safer than cranking the close kernel, which distorts edges and can
    seal real bores.
    """
    if max_gap_px <= 0:
        return mask
    inv = cv2.bitwise_not(mask)
    n_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(inv, 8)
    h_img, w_img = mask.shape[:2]
    for i in range(1, n_lbl):
        x, y, w0, h0, area = stats[i]
        touches_border = (x == 0 or y == 0 or
                          x + w0 >= w_img or y + h0 >= h_img)
        if not touches_border and area < max_gap_px:
            mask[labels == i] = 255
    return mask


def analyze_object(frame, background, H, cam_center, part_height_mm,
                   threshold_val, min_area, min_circularity, close_kernel=5,
                   fill_gaps_px=300, surface_circles=False, shadow_filter=True):
    # COLOR background difference: take the strongest per-channel change.
    # Grayscale diff misses regions whose gray value coincidentally matches
    # the background even though the color differs.
    diff = cv2.absdiff(frame, background).max(axis=2).astype(np.uint8)
    diff = cv2.GaussianBlur(diff, (5, 5), 0)
    _, mask = cv2.threshold(diff, threshold_val, 255, cv2.THRESH_BINARY)

    if shadow_filter:
        # SHADOW REJECTION. A shadow darkens the background without changing
        # its color direction: pixel_live ~ k * pixel_bg with 0.5 < k < 1 and
        # the BGR vectors nearly parallel. A real object pixel changes color
        # direction and/or falls outside that brightness band. Remove pixels
        # that look like "the same surface, just dimmer" from the mask.
        f = frame.astype(np.float32)
        b = background.astype(np.float32)
        nf = np.sqrt((f * f).sum(axis=2))
        nb = np.sqrt((b * b).sum(axis=2))
        cos = (f * b).sum(axis=2) / (nf * nb + 1e-6)   # color-direction match
        ratio = nf / (nb + 1e-6)                        # brightness ratio
        shadow = (cos > 0.95) & (ratio > 0.55) & (ratio < 0.97)
        mask[shadow] = 0

    k = max(1, int(close_kernel))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    mask = fill_small_gaps(mask, fill_gaps_px)

    contours, hierarchy = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)

    annotated = frame.copy()
    circles_found = []
    outer_contour, outer_area_px = None, 0

    if hierarchy is not None:
        hierarchy = hierarchy[0]

        for idx, c in enumerate(contours):
            area = cv2.contourArea(c)
            if area < min_area:
                continue
            perimeter = cv2.arcLength(c, True)
            if perimeter == 0:
                continue
            circularity = 4 * np.pi * area / (perimeter * perimeter)
            parent = hierarchy[idx][3]
            is_hole = parent != -1

            if circularity <= min_circularity:
                # REJECTED as a circle -- show why, so sliders can be tuned
                # visually. Red outline + its circularity score and area.
                cv2.drawContours(annotated, [c], -1, (0, 0, 255), 1)
                rx, ry = c[0][0]
                cv2.putText(annotated, f"c={circularity:.2f} a={int(area)}",
                            (int(rx), int(ry) - 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 1)

            if circularity > min_circularity:
                # Full-contour transform to mm, parallax-correct, then LSQ fit
                pts_mm = contour_to_mm(H, c)
                pts_mm = correct_parallax(pts_mm, cam_center, part_height_mm)
                cx_mm, cy_mm, r_mm = fit_circle_mm(pts_mm)

                # Independent ellipse fit + residual check -- fit_circle_mm
                # ALWAYS forces a circular model through the points, so an
                # oval or lobed bore would otherwise report a plausible but
                # silently wrong diameter. This is where that gets caught.
                ellipse = fit_ellipse_mm(pts_mm)
                ovality_mm, max_residual_mm, rms_residual_mm = roundness_check(
                    pts_mm, cx_mm, cy_mm, r_mm, ellipse)
                out_of_round = (
                    (ovality_mm is not None and ovality_mm > DEFAULT_ROUNDNESS_TOL_MM)
                    or max_residual_mm > DEFAULT_ROUNDNESS_TOL_MM
                )
                roundness_status = "OUT-OF-ROUND" if out_of_round else "ROUND"

                # Pixel-space center/radius only for drawing the overlay
                (cx_px, cy_px), r_px = cv2.minEnclosingCircle(c)

                circles_found.append({
                    "center_px": (float(cx_px), float(cy_px)),
                    "center_mm": (cx_mm, cy_mm),
                    "diameter_mm": 2.0 * r_mm,
                    "is_hole": bool(is_hole),
                    "ovality_mm": ovality_mm,
                    "max_residual_mm": max_residual_mm,
                    "rms_residual_mm": rms_residual_mm,
                    "roundness_tol_mm": DEFAULT_ROUNDNESS_TOL_MM,
                    "roundness_status": roundness_status,
                })
                color = (0, 0, 255) if out_of_round else (
                    (0, 200, 255) if is_hole else (0, 255, 0))
                cv2.circle(annotated, (int(cx_px), int(cy_px)), int(r_px), color, 2)
                cv2.circle(annotated, (int(cx_px), int(cy_px)), 3, (0, 0, 255), -1)

                # Draw the independent ellipse fit as a thin magenta overlay
                # -- invisible on top of a truly round bore, visibly diverges
                # on an oval one, so ovality is visible, not just numeric.
                if len(c) >= 5:
                    ellipse_px = cv2.fitEllipse(c)
                    cv2.ellipse(annotated, ellipse_px, (255, 0, 255), 1)

                label = "HOLE" if is_hole else "CIRCLE"
                cv2.putText(annotated, f"{label} D={2*r_mm:.2f}mm",
                            (int(cx_px) - 50, int(cy_px) - int(r_px) - 26),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
                ov_txt = f"{ovality_mm:.3f}" if ovality_mm is not None else "n/a"
                cv2.putText(annotated,
                            f"ovality={ov_txt}mm resid={max_residual_mm:.3f}mm "
                            f"{roundness_status}",
                            (int(cx_px) - 50, int(cy_px) - int(r_px) - 8),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.42, color, 1)

            if parent == -1 and area > outer_area_px:
                outer_area_px, outer_contour = area, c

    # Optional second stage: appearance-based circles ON the part surface
    if surface_circles:
        surf = detect_surface_circles(frame, mask, H, cam_center,
                                      part_height_mm, min_area,
                                      min_circularity, circles_found)
        for s in surf:
            cx_px, cy_px = map(int, s["center_px"])
            # estimate a pixel radius for drawing from mm diameter via H scale
            cv2.circle(annotated, (cx_px, cy_px), 4, (255, 0, 255), -1)
            cv2.putText(annotated, f"SURF D={s['diameter_mm']:.2f}mm",
                        (cx_px - 55, cy_px - 12),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 255), 2)
        circles_found.extend(surf)

    measurements = {
        "circles": circles_found,
        "distances_between_circles_mm": [],
        "outer_part": None,
        "cross_sections": [],
        "length_along_axis_mm": None,
        "part_height_mm_assumed": float(part_height_mm),
    }

    if outer_contour is not None and len(outer_contour) >= 10:
        sections, axis_len = cross_section_widths(
            outer_contour, H, cam_center, part_height_mm)
        measurements["length_along_axis_mm"] = axis_len
        if sections:
            H_inv = np.linalg.inv(H)
            for s in sections:
                measurements["cross_sections"].append({
                    "station_pct": int(round(s["station_frac"] * 100)),
                    "width_mm": s["width_mm"],
                })
                ends_mm = np.array([[s["p_lo_mm"]], [s["p_hi_mm"]]],
                                   dtype=np.float32)
                ends_px = cv2.perspectiveTransform(ends_mm, H_inv).reshape(-1, 2)
                p1 = tuple(map(int, ends_px[0]))
                p2 = tuple(map(int, ends_px[1]))
                cv2.line(annotated, p1, p2, (255, 200, 0), 2)
                lbl = f"W@{int(round(s['station_frac']*100))}%={s['width_mm']:.2f}mm"
                cv2.putText(annotated, lbl, (p2[0] + 6, p2[1]),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 200, 0), 2)

    # Center-to-center distances, computed in corrected mm space
    for i in range(len(circles_found)):
        for j in range(i + 1, len(circles_found)):
            a = np.array(circles_found[i]["center_mm"])
            b = np.array(circles_found[j]["center_mm"])
            d = float(np.linalg.norm(a - b))
            measurements["distances_between_circles_mm"].append(
                {"from": i, "to": j, "distance_mm": d}
            )
            p1 = circles_found[i]["center_px"]
            p2 = circles_found[j]["center_px"]
            cv2.line(annotated, tuple(map(int, p1)), tuple(map(int, p2)), (255, 0, 0), 1)
            mid = ((p1[0] + p2[0]) / 2, (p1[1] + p2[1]) / 2)
            cv2.putText(annotated, f"{d:.2f}mm", tuple(map(int, mid)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 0, 0), 1)

    # Overall part L/W from the min-area rect, corners corrected in mm space
    if outer_contour is not None:
        rect = cv2.minAreaRect(outer_contour)
        box = cv2.boxPoints(rect)
        (cx_px, cy_px), _, _ = rect

        box_mm = np.array([px_to_mm(H, tuple(p)) for p in box])
        box_mm = correct_parallax(box_mm, cam_center, part_height_mm)
        length_mm = float(np.linalg.norm(box_mm[0] - box_mm[1]))
        width_mm = float(np.linalg.norm(box_mm[1] - box_mm[2]))

        centroid_mm = correct_parallax(
            np.array([px_to_mm(H, (cx_px, cy_px))]), cam_center, part_height_mm
        )[0]

        measurements["outer_part"] = {
            "length_mm": max(length_mm, width_mm),
            "width_mm": min(length_mm, width_mm),
            "centroid_mm": [float(v) for v in centroid_mm],
        }
        cv2.drawContours(annotated, [box.astype(int)], 0, (0, 165, 255), 2)
        cv2.putText(annotated, f"L={max(length_mm, width_mm):.2f}mm "
                               f"W={min(length_mm, width_mm):.2f}mm",
                    (int(cx_px) - 60, int(cy_px)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 165, 255), 2)

    return annotated, mask, measurements


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--calib", default="camera_calib.json")
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--part-height", type=float, default=0.0,
                        help="Height (mm) of the part's measured edge above the "
                             "board plane. E.g. part thickness for a flat part "
                             "viewed from above. 0 disables parallax correction.")
    parser.add_argument("--exposure", type=float, default=None,
                        help="Manual exposure value (driver-specific, often "
                             "negative, e.g. -6). Tune while watching the feed.")
    parser.add_argument("--keep-auto", action="store_true",
                        help="Skip locking autofocus/auto-exposure (not recommended).")
    args = parser.parse_args()

    mtx, dist, calib_size = load_calibration(args.calib)
    cap = open_camera(args.camera, calib_size, args.exposure, args.keep_auto)
    map1, map2, new_mtx = build_undistort_maps(mtx, dist, calib_size)

    background = None
    homography = None
    cam_center = None

    cv2.namedWindow("Controls")
    cv2.createTrackbar("Threshold", "Controls", 30, 150, lambda x: None)
    cv2.createTrackbar("MinArea", "Controls", MIN_CONTOUR_AREA_PX, 5000, lambda x: None)
    cv2.createTrackbar("Circularity x100", "Controls",
                       int(CIRCLE_MIN_CIRCULARITY * 100), 100, lambda x: None)
    cv2.createTrackbar("PartHeight mm", "Controls", int(args.part_height), 200, lambda x: None)
    cv2.createTrackbar("CloseKernel", "Controls", 5, 25, lambda x: None)
    cv2.createTrackbar("GapFill px", "Controls", 300, 3000, lambda x: None)

    print("Controls: [b] capture board+background  [g] re-grab background only")
    print("          [s] save snapshot  [q] quit")
    print("Recommended workflow for a clean mask:")
    print("  1. Empty board in view -> press 'b'")
    print("  2. WITHOUT moving board or camera, slide a plain matte sheet over")
    print("     the board -> press 'g'")
    print("  3. Place the part on the sheet and measure.")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Frame grab failed.")
            break

        frame = cv2.remap(frame, map1, map2, cv2.INTER_LINEAR)
        display = frame.copy()

        threshold_val = cv2.getTrackbarPos("Threshold", "Controls")
        min_area = cv2.getTrackbarPos("MinArea", "Controls")
        min_circ = cv2.getTrackbarPos("Circularity x100", "Controls") / 100.0
        part_h = float(cv2.getTrackbarPos("PartHeight mm", "Controls"))
        close_k = cv2.getTrackbarPos("CloseKernel", "Controls")
        gap_px = cv2.getTrackbarPos("GapFill px", "Controls")

        if background is None or homography is None:
            cv2.putText(display, "Press 'b' with EMPTY checkerboard in view",
                        (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        else:
            display, mask, measurements = analyze_object(
                frame, background, homography, cam_center, part_h,
                threshold_val, min_area, min_circ, close_k, gap_px
            )
            status = f"Circles: {len(measurements['circles'])}"
            if cam_center is not None:
                status += f" | cam height {abs(cam_center[2]):.0f}mm | part h {part_h:.0f}mm"
            cv2.putText(display, status, (20, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            cv2.imshow("Mask", mask)

        cv2.imshow("Live Measurement", display)
        key = cv2.waitKey(1) & 0xFF

        if key == ord('q'):
            break

        elif key == ord('b'):
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            H, C = detect_board(gray, new_mtx)
            if H is None:
                print("Checkerboard NOT detected -- make sure it's fully visible.")
            else:
                homography, cam_center = H, C
                background = frame.copy()
                if C is not None:
                    print(f"Board captured. Camera is {abs(C[2]):.0f}mm above the board "
                          f"plane. Parallax correction active when PartHeight > 0.")
                else:
                    print("Board captured (pose failed -- parallax correction off).")

        elif key == ord('g'):
            if homography is None:
                print("Capture the board first with 'b'.")
            else:
                background = frame.copy()
                print("Background re-grabbed (homography kept).")

        elif key == ord('s'):
            if homography is None or background is None:
                print("Nothing to save yet -- capture the board first with 'b'.")
            else:
                _, _, measurements = analyze_object(
                    frame, background, homography, cam_center, part_h,
                    threshold_val, min_area, min_circ, close_k
                )
                fname = f"measurement_{int(time.time())}.json"
                with open(fname, "w") as f:
                    json.dump(measurements, f, indent=2)
                print(f"Saved snapshot: {fname}")

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
