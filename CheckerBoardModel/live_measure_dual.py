"""
Dual-camera live dimensional measurement.

TOP camera    -> X-Y plane features: diameters, circle centers,
                 center-to-center distances, part length/width.
SIDE camera   -> Z-axis height, measured against a VERTICAL checkerboard.

FIXED VERSION - changes from original:
  1. Capture resolution forced to match each camera's calibration image_size,
     verified at startup (mismatch aborts with a clear message).
  2. Autofocus / auto-exposure / auto-WB locked on both cameras.
  3. Undistortion maps precomputed once per camera (remap per frame, alpha=0).
  4. Circle diameters via least-squares fit on the full contour in mm space.
  5. Parallax compensation on the TOP camera using the board pose from
     solvePnP + a PartHeight slider.
  6. Detection sliders (Threshold/MinArea/Circularity/PartHeight) now exist
     in this script too and are actually used (original hardcoded threshold=30).
  7. 's' snapshot guarded: warns instead of silently writing empty JSON.
  8. New 'g' key re-grabs backgrounds only (for the plain-sheet workflow).

SIDE CAMERA SETUP -- IMPORTANT:
  The side camera MUST see its own checkerboard mounted VERTICALLY
  (e.g. taped to a block or fixture), placed at the same depth from the
  camera as where parts will sit. A flat board seen edge-on cannot be
  detected, and even if it were, its homography maps the horizontal plane --
  useless for vertical heights. The homography from a vertical board maps
  that vertical plane, so pixel heights convert to true mm as long as the
  part sits in (near) that plane. Keep part placement depth repeatable.

Keys (any window focused):
    b - capture board(s): homography + pose + background for BOTH cameras
    g - re-grab backgrounds only (both cameras)
    s - save combined snapshot (top + side) to JSON
    q - quit

Usage:
    python live_measure_dual.py --top-calib camera_calib.json --top-camera 2 \
                                --side-calib camera_calib_side.json --side-camera 0
"""

import argparse
import json
import time

import cv2
import numpy as np

import tolerances

CHECKERBOARD = (5, 7)
SQUARE_SIZE_MM = 25.0

MIN_CONTOUR_AREA_PX = 400
CIRCLE_MIN_CIRCULARITY = 0.75

# The SIDE camera views a bore's face at a steep oblique angle (its axis
# is roughly parallel to the TOP camera's view, not the SIDE camera's),
# so a round hole projects as a foreshortened ellipse there, not a near
# circle. CIRCLE_MIN_CIRCULARITY (0.75) is tuned for the TOP camera's
# near-straight-on view and will reject a real bore seen from the side.
# This threshold is deliberately much looser so the side view still
# detects and reports the hole -- see the "foreshortened" caveat wired in
# below, since the diameter/ovality numbers from this angle are NOT a
# true measurement, just a visual/reference reading.
SIDE_HOLE_MIN_CIRCULARITY = 0.30

# Fallback roundness tolerance (mm) used when a bore isn't matched to a
# named nominal with its own tolerance (generic profile / unclassified
# feature). Classified bores use their own tol_plus instead (see
# analyze_top) since an H7 hole must be round within its OWN band, not
# some arbitrary separate number.
DEFAULT_ROUNDNESS_TOL_MM = 0.05


# ---------------------------------------------------------------------------
# Calibration + camera setup (shared with live_measure.py)
# ---------------------------------------------------------------------------

def load_calibration(path):
    with open(path, "r") as f:
        data = json.load(f)
    return (np.array(data["camera_matrix"]),
            np.array(data["dist_coeffs"]),
            tuple(data["image_size"]))


def open_camera(index, calib_size, label, exposure=None, keep_auto=False):
    cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open {label} camera index {index}")

    w, h = calib_size
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)

    actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"{label} camera {index}: requested {w}x{h}, got {actual_w}x{actual_h}")

    if (actual_w, actual_h) != (w, h):
        cap.release()
        raise RuntimeError(
            f"{label} camera delivers {actual_w}x{actual_h} but its calibration "
            f"was done at {w}x{h}. The camera matrix is only valid at the "
            f"calibration resolution. Re-calibrate at {actual_w}x{actual_h} or "
            f"check the camera supports {w}x{h} via this backend."
        )

    if not keep_auto:
        # SETTLE THEN LOCK (see live_measure.py for rationale)
        print(f"{label} camera: letting auto-exposure/focus settle (3 s)...")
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
        print(f"{label} camera: locked at exposure={settled_exposure}, "
              f"focus={settled_focus}.")

    return cap


def build_undistort_maps(mtx, dist, size):
    w, h = size
    new_mtx, _ = cv2.getOptimalNewCameraMatrix(mtx, dist, (w, h), 0, (w, h))
    map1, map2 = cv2.initUndistortRectifyMap(
        mtx, dist, None, new_mtx, (w, h), cv2.CV_16SC2
    )
    return map1, map2, new_mtx


# ---------------------------------------------------------------------------
# Board detection, mm conversion, parallax, circle fit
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
    """Returns (H, cam_center_mm) or (None, None). See live_measure.py docs."""
    corners = _find_corners_robust(gray_frame)
    if corners is None:
        _report_detection_failure(gray_frame)
        return None, None

    objp2d = np.zeros((CHECKERBOARD[0] * CHECKERBOARD[1], 2), np.float32)
    objp2d[:, :2] = np.mgrid[0:CHECKERBOARD[0], 0:CHECKERBOARD[1]].T.reshape(-1, 2)
    objp2d *= SQUARE_SIZE_MM

    H, _ = cv2.findHomography(corners.reshape(-1, 2), objp2d, cv2.RANSAC)

    objp3d = np.hstack([objp2d, np.zeros((len(objp2d), 1), np.float32)])
    ok, rvec, tvec = cv2.solvePnP(objp3d, corners, new_mtx, None)
    if not ok:
        return H, None
    R, _ = cv2.Rodrigues(rvec)
    cam_center = (-R.T @ tvec).flatten()
    return H, cam_center


def detect_board_full(gray_frame, new_mtx):
    """
    Like detect_board() but also returns the full board->camera pose,
    needed for cross-camera fusion. Returns (H, cam_center, R, t):
      R (3x3), t (3,)  such that  P_cam = R @ P_board + t
    or (None, None, None, None) on failure.
    """
    corners = _find_corners_robust(gray_frame)
    if corners is None:
        _report_detection_failure(gray_frame)
        return None, None, None, None

    objp2d = np.zeros((CHECKERBOARD[0] * CHECKERBOARD[1], 2), np.float32)
    objp2d[:, :2] = np.mgrid[0:CHECKERBOARD[0], 0:CHECKERBOARD[1]].T.reshape(-1, 2)
    objp2d *= SQUARE_SIZE_MM

    H, _ = cv2.findHomography(corners.reshape(-1, 2), objp2d, cv2.RANSAC)

    objp3d = np.hstack([objp2d, np.zeros((len(objp2d), 1), np.float32)])
    ok, rvec, tvec = cv2.solvePnP(objp3d, corners, new_mtx, None)
    if not ok:
        return H, None, None, None
    R, _ = cv2.Rodrigues(rvec)
    t = tvec.reshape(3)
    cam_center = (-R.T @ tvec).flatten()
    return H, cam_center, R, t


def cross_camera_center_distance(top_center_px, side_center_px,
                                 H_top, pose_top, H_side, pose_side,
                                 R_stereo, T_stereo,
                                 top_face_h_mm=0.0, side_face_depth_mm=0.0):
    """
    3D distance between two bore AXES seen by different cameras -- the
    drawing's 120mm center distance for perpendicular-axis bores.

    Each camera views its bore head-on: the bore's axis is the line through
    the bore center, perpendicular to that camera's reference board plane.
    Steps per camera: image center -> board-plane point (homography) ->
    parallax-correct for the bore face standing off the board plane ->
    3D line (point on board plane, direction = board normal) -> camera
    coordinates via the board pose. The side camera's line is then brought
    into the top camera's frame with the stereo extrinsics
    (convention: P_side_cam = R_stereo @ P_top_cam + T_stereo, as returned
    by stereo_calibrate.py) and the skew-line distance is computed.

    Returns (distance_mm, axes_angle_deg). The angle is a free
    perpendicularity check -- should be ~90 for this part.
    """
    def axis_in_own_cam(center_px, H, R, t, face_h):
        p = np.asarray(px_to_mm(H, center_px), dtype=np.float64)
        C = (-R.T @ t.reshape(3, 1)).flatten()
        cz = abs(C[2])
        if face_h > 0 and cz > face_h:
            s = (cz - face_h) / cz
            p = C[:2] + (p - C[:2]) * s
        A = np.array([p[0], p[1], 0.0])
        P = R @ A + t.reshape(3)
        D = R @ np.array([0.0, 0.0, 1.0])
        return P, D / np.linalg.norm(D)

    P1, D1 = axis_in_own_cam(top_center_px, H_top, pose_top[0], pose_top[1],
                             top_face_h_mm)
    P2s, D2s = axis_in_own_cam(side_center_px, H_side, pose_side[0],
                               pose_side[1], side_face_depth_mm)

    Rs = np.asarray(R_stereo, dtype=np.float64)
    Ts = np.asarray(T_stereo, dtype=np.float64).reshape(3)
    P2 = Rs.T @ (P2s - Ts)   # side-cam coords -> top-cam coords
    D2 = Rs.T @ D2s

    n = np.cross(D1, D2)
    nn = np.linalg.norm(n)
    angle_deg = float(np.degrees(np.arcsin(np.clip(nn, 0.0, 1.0))))
    if nn < 1e-9:  # parallel axes: point-to-line distance
        w = P2 - P1
        dist = float(np.linalg.norm(w - (w @ D1) * D1))
    else:
        dist = float(abs((P2 - P1) @ n) / nn)
    return dist, angle_deg


def px_to_mm(H, point_px):
    pts = np.array([[point_px]], dtype=np.float32)
    return cv2.perspectiveTransform(pts, H)[0][0]


def contour_to_mm(H, contour):
    pts = contour.reshape(-1, 1, 2).astype(np.float32)
    return cv2.perspectiveTransform(pts, H).reshape(-1, 2)


def correct_parallax(pts_mm, cam_center, part_height_mm):
    if cam_center is None or part_height_mm <= 0:
        return pts_mm
    c_xy = cam_center[:2]
    # solvePnP may orient the board frame with +Z pointing away from the
    # camera (sign depends on detected corner ordering). Parallax depends
    # only on the perpendicular DISTANCE camera<->plane, so use abs().
    cz = abs(cam_center[2])
    if cz <= part_height_mm:
        return pts_mm
    scale = (cz - part_height_mm) / cz
    return c_xy + (np.asarray(pts_mm) - c_xy) * scale


def fit_circle_mm(pts_mm):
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


def segment(frame, background, threshold_val, close_k=3, open_k=3,
            shadow_filter=True):
    # COLOR background difference (max over channels) -- see live_measure.py
    diff = cv2.absdiff(frame, background).max(axis=2).astype(np.uint8)
    diff = cv2.GaussianBlur(diff, (5, 5), 0)
    _, mask = cv2.threshold(diff, threshold_val, 255, cv2.THRESH_BINARY)

    if shadow_filter:
        # Shadow rejection -- see live_measure.py for the physics
        f = frame.astype(np.float32)
        b = background.astype(np.float32)
        nf = np.sqrt((f * f).sum(axis=2))
        nb = np.sqrt((b * b).sum(axis=2))
        cos = (f * b).sum(axis=2) / (nf * nb + 1e-6)
        ratio = nf / (nb + 1e-6)
        shadow = (cos > 0.95) & (ratio > 0.55) & (ratio < 0.97)
        mask[shadow] = 0
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((close_k, close_k), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((open_k, open_k), np.uint8))
    return mask


def detect_arc_circles(contour, min_radius_px=15, max_radius_px=100000,
                       inlier_tol_px=2.5, min_inlier_frac=0.25,
                       min_angular_coverage_deg=150, max_circles=3,
                       min_points_for_fit=40, iters=400, seed=12345):
    """
    Find circular ARCS embedded inside a bigger, non-circular contour --
    e.g. this part's eye/boss, whose outer edge blends straight into the
    neck and so never forms a closed circular contour of its own.

    The existing hole/circle test (circularity of the WHOLE contour) is
    correct for a bore, which really is its own closed loop, but it can
    never fire for an outer boss OD: the outer contour is the entire arm
    silhouette (eye + neck), whose perimeter^2/area is nowhere near a
    circle's. This is a separate, complementary detector: RANSAC-fit
    circles directly to contour POINTS (not the whole shape), keeping
    only fits with real angular support (a genuine arc, not a few points
    on a huge coincidental radius) -- so straight neck edges don't get
    mistaken for a giant circle.

    Repeats after removing each accepted circle's inlier points, so both
    eyes (if both are in frame) can be found in one call.

    Returns a list of dicts: {center_px, radius_px, arc_deg, inlier_pts_px}
    """
    pts = contour.reshape(-1, 2).astype(np.float64)
    if len(pts) < min_points_for_fit:
        return []

    remaining = np.ones(len(pts), dtype=bool)
    found = []
    rng = np.random.default_rng(seed)

    # max_circles limits KEPT circles. Attempts get their own (larger)
    # budget because straight edges legitimately consume attempts: they
    # win an inlier vote as a huge-radius circle, then get rejected by
    # the angular-coverage gate -- which is correct, but with a shared
    # budget the small eye was never reached (attempt slots ran out on
    # the neck edges first).
    attempts = 0
    while len(found) < max_circles and attempts < max_circles * 4:
        attempts += 1
        idxs = np.nonzero(remaining)[0]
        if len(idxs) < min_points_for_fit:
            break
        sub = pts[idxs]

        best_inliers, best_cx, best_cy, best_r = None, None, None, None
        for _ in range(iters):
            trio = rng.choice(len(sub), size=3, replace=False)
            (ax, ay), (bx, by), (cx0, cy0) = sub[trio]
            d = 2 * (ax * (by - cy0) + bx * (cy0 - ay) + cx0 * (ay - by))
            if abs(d) < 1e-6:
                continue  # near-collinear -- no stable circle
            ux = ((ax**2 + ay**2) * (by - cy0) + (bx**2 + by**2) * (cy0 - ay) +
                  (cx0**2 + cy0**2) * (ay - by)) / d
            uy = ((ax**2 + ay**2) * (cx0 - bx) + (bx**2 + by**2) * (ax - cx0) +
                  (cx0**2 + cy0**2) * (bx - ax)) / d
            r = float(np.hypot(ax - ux, ay - uy))
            if not (min_radius_px <= r <= max_radius_px):
                continue

            dist = np.hypot(sub[:, 0] - ux, sub[:, 1] - uy)
            inliers = np.abs(dist - r) <= inlier_tol_px
            n_in = int(inliers.sum())
            if best_inliers is None or n_in > int(best_inliers.sum()):
                best_inliers, best_cx, best_cy, best_r = inliers, ux, uy, r

        if best_inliers is None:
            break
        n_in = int(best_inliers.sum())
        if n_in < max(min_points_for_fit, min_inlier_frac * len(sub)):
            break

        inlier_pts = sub[best_inliers]
        ang = np.degrees(np.arctan2(inlier_pts[:, 1] - best_cy,
                                    inlier_pts[:, 0] - best_cx))
        ang_sorted = np.sort(ang)
        gaps = np.diff(np.concatenate([ang_sorted, [ang_sorted[0] + 360.0]]))
        coverage_deg = 360.0 - float(np.max(gaps))

        # Always consume these points so we don't retry the same segment
        # forever, but only KEEP the circle if the arc genuinely wraps
        # far enough around to trust the radius (a short arc + a large
        # radius is exactly the "straight edge misread as huge circle"
        # failure mode this whole function exists to avoid).
        remaining[idxs[best_inliers]] = False
        if coverage_deg < min_angular_coverage_deg:
            continue

        # Refine center/radius with a least-squares fit over ALL inliers
        # (RANSAC's 3-point pick is noisy; this uses the full arc).
        A = np.c_[2 * inlier_pts[:, 0], 2 * inlier_pts[:, 1], np.ones(len(inlier_pts))]
        b = (inlier_pts ** 2).sum(axis=1)
        sol, *_ = np.linalg.lstsq(A, b, rcond=None)
        rcx, rcy = float(sol[0]), float(sol[1])
        rr = float(np.sqrt(sol[2] + rcx * rcx + rcy * rcy))

        found.append({
            "center_px": (rcx, rcy),
            "radius_px": rr,
            "arc_deg": coverage_deg,
            "inlier_pts_px": inlier_pts,
        })

    return found


def _status_color(status):
    return {"PASS": (0, 150, 0), "ROUND": (0, 150, 0),
           "FAIL": (0, 0, 220), "OUT-OF-ROUND": (0, 0, 220)}.get(status, (120, 120, 120))


def _dashed_line(img, p1, p2, color, dash_px=6):
    p1 = np.array(p1, dtype=float)
    p2 = np.array(p2, dtype=float)
    dist = float(np.linalg.norm(p2 - p1))
    if dist < 1:
        return
    n = max(1, int(dist / (dash_px * 2)))
    for i in range(n):
        s = p1 + (p2 - p1) * (i / n)
        e = p1 + (p2 - p1) * ((i + 0.5) / n)
        cv2.line(img, (int(s[0]), int(s[1])), (int(e[0]), int(e[1])), color, 1)


def render_merged_view(top_m, side_m, cross_result, width=460, height=560):
    """
    A single schematic combining what each camera sees: the TOP camera's
    X/Y layout (outline, bore positions/diameters) in the upper area, the
    SIDE camera's Z profile (height, thickness steps) as a bar strip in
    the lower area, and the fused cross-camera bore-to-bore distance as a
    labeled dashed stub connecting them.

    This is a to-scale-in-2D SCHEMATIC, not a real 3D reconstruction --
    the TOP and SIDE measurements come from different camera planes that
    are only related through the single scalar cross-camera distance, not
    a full pose fusion, so it's drawn as two aligned panels rather than
    one false continuous 3D scene.
    """
    img = np.full((height, width, 3), 255, np.uint8)
    FONT = cv2.FONT_HERSHEY_SIMPLEX
    top_area_h = int(height * 0.58)

    cv2.putText(img, "TOP VIEW (X/Y)", (10, 20), FONT, 0.55, (40, 40, 40), 2)
    cv2.line(img, (0, top_area_h), (width, top_area_h), (210, 210, 210), 1)

    op = (top_m or {}).get("outer_part")
    circles = (top_m or {}).get("circles", [])
    outer_ods = (top_m or {}).get("outer_od_circles", [])

    if not op and not circles:
        cv2.putText(img, "Waiting for TOP capture...", (20, top_area_h // 2),
                    FONT, 0.5, (150, 150, 150), 1)
    else:
        L = op["length_mm"] if op else 150.0
        W = op["width_mm"] if op else 80.0
        margin = 70
        avail_w, avail_h = width - 2 * margin, top_area_h - 60
        scale = min(avail_w / max(L, 1.0), avail_h / max(W, 1.0))
        cx0, cy0 = width // 2, 45 + avail_h // 2
        centroid = np.array(op["centroid_mm"]) if op else np.array([0.0, 0.0])

        def place(mm_xy):
            dx = (mm_xy[0] - centroid[0]) * scale
            dy = (mm_xy[1] - centroid[1]) * scale
            return int(cx0 + dx), int(cy0 + dy)

        if op:
            half_l, half_w = (L * scale) / 2, (W * scale) / 2
            tl = (int(cx0 - half_l), int(cy0 - half_w))
            br = (int(cx0 + half_l), int(cy0 + half_w))
            cv2.rectangle(img, tl, br, (90, 90, 90), 2)
            cv2.putText(img, f"L {L:.2f}", (tl[0], tl[1] - 8), FONT, 0.42, (90, 90, 90), 1)
            cv2.putText(img, f"W {W:.2f}", (br[0] + 4, cy0), FONT, 0.42, (90, 90, 90), 1)

        for c in circles:
            px = place(c["center_mm"])
            r = max(4, int((c["diameter_mm"] / 2.0) * scale))
            col = _status_color(c.get("status"))
            cv2.circle(img, px, r, col, 2)
            cv2.putText(img, f'{c.get("feature", "?")} D{c["diameter_mm"]:.2f}',
                        (px[0] - r, min(top_area_h - 4, px[1] + r + 14)),
                        FONT, 0.38, col, 1)

        for od in outer_ods:
            px = place(od["center_mm"])
            r = max(4, int((od["diameter_mm"] / 2.0) * scale))
            cv2.circle(img, px, r, (0, 150, 150), 1, lineType=cv2.LINE_AA)
            cv2.putText(img, f'OD~{od["diameter_mm"]:.1f} ref',
                        (px[0] - r, max(14, px[1] - r - 6)), FONT, 0.36, (0, 150, 150), 1)

        if cross_result:
            match = next((c for c in circles
                         if c.get("feature") == cross_result.get("top_bore")), None)
            col = _status_color(cross_result["status"])
            if match:
                px = place(match["center_mm"])
                _dashed_line(img, px, (px[0], top_area_h - 8), col)
            cv2.putText(img, f'<-> SIDE bore: {cross_result["distance_mm"]:.2f}mm '
                              f'({cross_result["status"]})',
                        (10, top_area_h - 12), FONT, 0.4, col, 1)

    side_y0 = top_area_h + 18
    cv2.putText(img, "SIDE VIEW (Z) -- schematic only, not to true scale",
                (10, side_y0), FONT, 0.48, (40, 40, 40), 1)
    strip_top = side_y0 + 12
    strip_bottom = height - 8
    strip_h = strip_bottom - strip_top

    h_mm = (side_m or {}).get("height_mm")
    segs = (side_m or {}).get("thickness_segments", [])
    bores = (side_m or {}).get("bores", [])

    if not h_mm and not segs and not bores:
        cv2.putText(img, "Waiting for SIDE capture...", (20, strip_top + 30),
                    FONT, 0.5, (150, 150, 150), 1)
    else:
        # Real mm-space horizontal extent, gathered from BOTH segments and
        # bore centers, so the strip is one consistent to-scale x-axis
        # instead of guessing evenly-spaced bar positions.
        xs_mm = []
        for s in segs:
            xs_mm += [s["x0_mm"], s["x1_mm"]]
        for b in bores:
            xs_mm.append(b["center_mm"][0])
        if xs_mm:
            xmin, xmax = min(xs_mm), max(xs_mm)
            if xmax - xmin < 1.0:
                xmin, xmax = xmin - 25, xmax + 25
        else:
            xmin, xmax = 0.0, 100.0
        scale_x = (width - 60) / (xmax - xmin)

        def map_x(x_mm):
            return int(30 + (x_mm - xmin) * scale_x)

        max_h = max([s["thickness_mm"] for s in segs] + [h_mm or 0.0, 1.0])
        px_per_mm_y = (strip_h - 44) / max_h

        for s in segs:
            x0b, x1b = sorted((map_x(s["x0_mm"]), map_x(s["x1_mm"])))
            x1b = max(x1b, x0b + 4)
            bh = int(s["thickness_mm"] * px_per_mm_y)
            col = _status_color(s.get("status"))
            cv2.rectangle(img, (x0b, strip_bottom - bh), (x1b, strip_bottom), col, -1)
            cv2.putText(img, f'{s.get("feature", "?")} {s["thickness_mm"]:.2f}',
                        (x0b, max(strip_top + 32, strip_bottom - bh - 4)),
                        FONT, 0.34, col, 1)

        if h_mm:
            y = int(strip_bottom - h_mm * px_per_mm_y)
            cv2.line(img, (30, y), (width - 30, y), (120, 120, 200), 1)
            cv2.putText(img, f'overall H {h_mm:.2f}mm', (35, max(strip_top + 10, y - 4)),
                        FONT, 0.4, (120, 120, 200), 1)

        # Bore centers + diameters -- drawn as crosshair markers along a
        # fixed row near the top of the strip. Sized proportionally to
        # diameter (same horizontal mm scale as the bars) but NOT to the
        # same vertical scale as thickness -- overlaying a real bore
        # position on top of a thickness-magnitude bar chart would imply
        # a vertical precision this rig doesn't actually have.
        marker_y = strip_top + 16
        for b in bores:
            mx = map_x(b["center_mm"][0])
            r = int(np.clip(b["diameter_mm"] * scale_x / 2, 5, 30))
            col = _status_color(b.get("status"))
            cv2.circle(img, (mx, marker_y), r, col, 2)
            cv2.drawMarker(img, (mx, marker_y), col, cv2.MARKER_CROSS, 8, 1)
            label = f'{b.get("feature", "?")} D~{b["diameter_mm"]:.2f}mm'
            if b.get("status") not in ("SIDE-REF",):
                label += f' {b["status"]}'
            cv2.putText(img, label, (max(2, mx - r), max(12, marker_y - r - 6)),
                        FONT, 0.34, col, 1)

    return img


# ---------------------------------------------------------------------------
# TOP camera analysis: X-Y plane features
# ---------------------------------------------------------------------------

def fill_small_gaps(mask, max_gap_px):
    """Fill internal holes smaller than max_gap_px (see live_measure.py)."""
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


def cross_section_widths(outer_contour, H, cam_center, part_height_mm, fractions):
    """
    Width of the part measured PERPENDICULAR to its principal (long) axis
    at given fractional stations along its length. Ported from
    live_measure.py -- see there for the full derivation. Returns
    (sections, length_mm, axis_ends_mm); sections = [{station_frac,
    width_mm, left_mm, right_mm, p_lo_mm, p_hi_mm}, ...] (p_lo/p_hi are
    uncorrected board-plane mm, for drawing via inverse homography).
    left_mm/right_mm split the total width at the CENTROIDAL axis (mean
    of the contour), i.e. how far the part extends on each side of its
    own centerline -- not necessarily equal even for a symmetric-looking
    part if circularity/wear/lighting biases the silhouette on one side.
    axis_ends_mm = (start_mm, end_mm) of the full centerline, uncorrected
    board-plane mm, for drawing the top-to-bottom dividing line.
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
        return [], 0.0, None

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
            # left/right relative to the centroidal axis (v=0): if the
            # axis doesn't pass exactly between the two crossings (v_lo/
            # v_hi don't straddle 0), clamp so left+right still sums to
            # the true total width rather than reporting a negative side.
            left_mm = float(max(0.0, -v_lo) * scale) if v_lo < 0 else 0.0
            right_mm = float(max(0.0, v_hi) * scale) if v_hi > 0 else 0.0
            if v_lo >= 0 or v_hi <= 0:
                # axis fell outside the span at this station -- report the
                # whole width on whichever side it actually landed on
                left_mm, right_mm = (0.0, float((v_hi - v_lo) * scale)) \
                    if v_lo >= 0 else (float((v_hi - v_lo) * scale), 0.0)
            sections.append({
                "station_frac": float(f),
                "width_mm": float((v_hi - v_lo) * scale),
                "left_mm": left_mm,
                "right_mm": right_mm,
                "p_lo_mm": mean + axis * tf + perp * v_lo,
                "p_hi_mm": mean + axis * tf + perp * v_hi,
            })
    axis_ends_mm = (mean + axis * tmin, mean + axis * tmax)
    return sections, float(L * scale), axis_ends_mm


def analyze_top(frame, background, H, cam_center, part_height_mm,
                threshold_val, min_area, min_circularity, close_kernel=5,
                fill_gaps_px=300, detect_outer_od=False):
    mask = segment(frame, background, threshold_val, close_k=max(1, int(close_kernel)))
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

                (cx_px, cy_px), r_px = cv2.minEnclosingCircle(c)

                diameter_mm = 2.0 * r_mm
                name, nominal, tp, tm, status, dev = tolerances.match_nearest(
                    diameter_mm, "BORES_MM")

                # A bore must be round to within its OWN diametral tolerance
                # (an H7 hole is only truly "in tolerance" if it's round
                # within that band in every direction, not just on average),
                # so use tol_plus when this bore matched a named nominal.
                # Unclassified/generic-profile bores fall back to a fixed
                # default so they still get a meaningful check.
                roundness_tol_mm = tp if tp is not None else DEFAULT_ROUNDNESS_TOL_MM
                out_of_round = (
                    (ovality_mm is not None and ovality_mm > roundness_tol_mm)
                    or max_residual_mm > roundness_tol_mm
                )
                roundness_status = "OUT-OF-ROUND" if out_of_round else "ROUND"

                circles_found.append({
                    "center_px": (float(cx_px), float(cy_px)),
                    "center_mm": (cx_mm, cy_mm),
                    "diameter_mm": diameter_mm,
                    "is_hole": bool(is_hole),
                    "feature": name,
                    "nominal_mm": nominal,
                    "deviation_mm": dev,
                    "status": status,
                    "ovality_mm": ovality_mm,
                    "max_residual_mm": max_residual_mm,
                    "rms_residual_mm": rms_residual_mm,
                    "roundness_tol_mm": roundness_tol_mm,
                    "roundness_status": roundness_status,
                })
                color = (0, 0, 255) if (status == "FAIL" or out_of_round) else (
                    (0, 200, 255) if is_hole else (0, 255, 0))
                cv2.circle(annotated, (int(cx_px), int(cy_px)), int(r_px), color, 2)
                cv2.circle(annotated, (int(cx_px), int(cy_px)), 3, (0, 0, 255), -1)

                # Draw the independent ellipse fit (pixel space) as a thin
                # magenta overlay -- on a truly round bore it sits invisibly
                # on top of the green/amber circle; on an oval bore it
                # visibly diverges, so ovality is visible, not just numeric.
                if len(c) >= 5:
                    ellipse_px = cv2.fitEllipse(c)
                    cv2.ellipse(annotated, ellipse_px, (255, 0, 255), 1)

                # Crosshair through the bore's midpoint -- horizontal + vertical
                # line spanning the full detected diameter, so the center is
                # visually verifiable at a glance, not just marked by a dot.
                cxi, cyi, rpi = int(cx_px), int(cy_px), int(r_px)
                cv2.line(annotated, (cxi - rpi, cyi), (cxi + rpi, cyi),
                          (255, 255, 255), 1)
                cv2.line(annotated, (cxi, cyi - rpi), (cxi, cyi + rpi),
                          (255, 255, 255), 1)

                cv2.putText(annotated,
                            f"{name} D={diameter_mm:.2f}mm ({dev:+.2f}) {status}",
                            (int(cx_px) - 60, int(cy_px) - int(r_px) - 26),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
                ov_txt = f"{ovality_mm:.3f}" if ovality_mm is not None else "n/a"
                cv2.putText(annotated,
                            f"ovality={ov_txt}mm resid={max_residual_mm:.3f}mm "
                            f"{roundness_status}",
                            (int(cx_px) - 60, int(cy_px) - int(r_px) - 8),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.42, color, 1)

            if parent == -1 and area > outer_area_px:
                outer_area_px, outer_contour = area, c

    measurements = {
        "circles": circles_found,
        "distances_between_circles_mm": [],
        "outer_part": None,
        "part_height_mm_assumed": float(part_height_mm),
    }

    for i in range(len(circles_found)):
        for j in range(i + 1, len(circles_found)):
            a = np.array(circles_found[i]["center_mm"])
            b = np.array(circles_found[j]["center_mm"])
            d = float(np.linalg.norm(a - b))

            pair_name, nominal, tp, tm, status, dev = tolerances.match_nearest(
                d, "CENTER_DISTANCE_MM")
            entry = {
                "from": i, "to": j, "distance_mm": d,
                "feature": pair_name, "nominal_mm": nominal,
                "deviation_mm": dev, "status": status,
            }
            measurements["distances_between_circles_mm"].append(entry)

            p1 = circles_found[i]["center_px"]
            p2 = circles_found[j]["center_px"]
            color = (0, 0, 255) if status == "FAIL" else (255, 0, 0)
            cv2.line(annotated, tuple(map(int, p1)), tuple(map(int, p2)), color, 1)
            mid = ((p1[0] + p2[0]) / 2, (p1[1] + p2[1]) / 2)
            cv2.putText(annotated, f"{d:.2f}mm ({dev:+.2f}) {status}",
                        tuple(map(int, mid)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)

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
        cv2.putText(annotated,
                    f"L={max(length_mm, width_mm):.2f}mm W={min(length_mm, width_mm):.2f}mm",
                    (int(cx_px) - 60, int(cy_px)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 165, 255), 2)

        # Outer eye/boss OD -- this is a circular ARC of the outer contour
        # (fused to the straight neck), so it can never pass the whole-
        # contour circularity test above that the bore hole passes. Off
        # by default: it's an extra RANSAC pass per frame, and the drawing
        # doesn't tolerance this diameter anyway (reference/visual only).
        measurements["outer_od_circles"] = []
        if detect_outer_od:
            for arc in detect_arc_circles(outer_contour):
                pts_mm = contour_to_mm(H, arc["inlier_pts_px"].reshape(-1, 1, 2)
                                       .astype(np.float32))
                pts_mm = correct_parallax(pts_mm, cam_center, part_height_mm)
                ocx_mm, ocy_mm, or_mm = fit_circle_mm(pts_mm)
                od_mm = 2.0 * or_mm

                name, nominal, tp, tm, status, dev = tolerances.match_nearest(
                    od_mm, "OUTER_OD_MM")

                cx_px, cy_px = arc["center_px"]
                r_px = arc["radius_px"]
                measurements["outer_od_circles"].append({
                    "center_px": (float(cx_px), float(cy_px)),
                    "center_mm": (ocx_mm, ocy_mm),
                    "diameter_mm": od_mm,
                    "arc_deg": arc["arc_deg"],
                    "feature": name,
                    "nominal_mm": nominal,
                    "deviation_mm": dev,
                    "status": status,
                })
                cv2.circle(annotated, (int(cx_px), int(cy_px)), int(r_px),
                          (0, 255, 0), 2)
                cv2.putText(annotated,
                            f"OD~{od_mm:.2f}mm (arc {arc['arc_deg']:.0f} deg, ref only)",
                            (int(cx_px) - 70, int(cy_px) + int(r_px) + 18),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1)

        # Fine-grained width scan along the part's length -> the narrowest
        # station is the "neck" (the rod's shank/neck is, by definition,
        # its minimum cross-section). Tagged against NECK_WIDTH_MM when
        # the i1050401_arm profile is active; MEASURED-only in generic mode.
        fine_fractions = np.linspace(0.05, 0.95, 19)
        sections, axis_len_mm, axis_ends_mm = cross_section_widths(
            outer_contour, H, cam_center, part_height_mm, fine_fractions)
        H_inv = np.linalg.inv(H)

        # Top-to-bottom centerline dividing the part along its own long axis.
        if axis_ends_mm is not None:
            ends_px = cv2.perspectiveTransform(
                np.array([[axis_ends_mm[0]], [axis_ends_mm[1]]], dtype=np.float32),
                H_inv).reshape(-1, 2)
            a_px, b_px = tuple(map(int, ends_px[0])), tuple(map(int, ends_px[1]))
            cv2.line(annotated, a_px, b_px, (0, 255, 255), 1)

        measurements["neck_width_mm"] = None
        measurements["midspan_split_mm"] = None

        if sections:
            neck = min(sections, key=lambda s: s["width_mm"])
            name, nominal, tp, tm, status, dev = tolerances.match_nearest(
                neck["width_mm"], "NECK_WIDTH_MM")
            measurements["neck_width_mm"] = {
                "feature": name, "width_mm": neck["width_mm"],
                "left_mm": neck["left_mm"], "right_mm": neck["right_mm"],
                "station_pct": int(round(neck["station_frac"] * 100)),
                "nominal_mm": nominal, "deviation_mm": dev, "status": status,
            }
            ends_mm = np.array([[neck["p_lo_mm"]], [neck["p_hi_mm"]]], dtype=np.float32)
            ends_px = cv2.perspectiveTransform(ends_mm, H_inv).reshape(-1, 2)
            p1, p2 = tuple(map(int, ends_px[0])), tuple(map(int, ends_px[1]))
            color = (0, 0, 255) if status == "FAIL" else (255, 200, 0)
            cv2.line(annotated, p1, p2, color, 2)
            cv2.putText(annotated,
                        f"{name}={neck['width_mm']:.2f}mm "
                        f"(L={neck['left_mm']:.2f} R={neck['right_mm']:.2f}) {status}",
                        (p2[0] + 6, p2[1]),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

            # Midspan (50%) split, shown separately from the neck -- useful
            # even when the neck happens to BE the midspan, since it shows
            # the left/right balance at the part's geometric center too.
            midspan = min(sections, key=lambda s: abs(s["station_frac"] - 0.5))
            measurements["midspan_split_mm"] = {
                "width_mm": midspan["width_mm"],
                "left_mm": midspan["left_mm"],
                "right_mm": midspan["right_mm"],
            }
            m_ends_mm = np.array([[midspan["p_lo_mm"]], [midspan["p_hi_mm"]]],
                                 dtype=np.float32)
            m_ends_px = cv2.perspectiveTransform(m_ends_mm, H_inv).reshape(-1, 2)
            mp1, mp2 = tuple(map(int, m_ends_px[0])), tuple(map(int, m_ends_px[1]))
            cv2.line(annotated, mp1, mp2, (255, 0, 255), 1)
            cv2.putText(annotated,
                        f"mid W={midspan['width_mm']:.2f}mm "
                        f"(L={midspan['left_mm']:.2f} R={midspan['right_mm']:.2f})",
                        (mp1[0] - 90, mp1[1] - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 0, 255), 1)

    return annotated, mask, measurements


# ---------------------------------------------------------------------------
# SIDE camera analysis: Z-height against a VERTICAL board's plane
# ---------------------------------------------------------------------------

def measure_thickness_profile(mask, H, min_step_px=15):
    """
    Scans COLUMNS along the part's length; for each column measures the
    silhouette's vertical extent (= local thickness at that point along
    the part). Detects step changes (e.g. 28.75mm web vs 53.50mm boss)
    instead of collapsing the whole part into one bounding-box height.
    Returns a list of {region_px, thickness_mm}.
    """
    xs = np.where(mask.any(axis=0))[0]
    if len(xs) == 0:
        return []

    x0, x1 = int(xs.min()), int(xs.max())
    heights_px = np.zeros(x1 - x0 + 1, dtype=np.float32)
    for i, x in enumerate(range(x0, x1 + 1)):
        col = np.where(mask[:, x] > 0)[0]
        heights_px[i] = (col.max() - col.min()) if len(col) else 0

    heights_smooth = cv2.GaussianBlur(
        heights_px.reshape(-1, 1), (1, 9), 0).flatten()

    deriv = np.abs(np.diff(heights_smooth))
    step_cols = []
    i = 0
    while i < len(deriv):
        if deriv[i] > min_step_px:
            step_cols.append(x0 + i)
            i += 10  # skip past this edge so it isn't counted twice
        i += 1

    boundaries = [x0] + step_cols + [x1]
    segments = []
    for i in range(len(boundaries) - 1):
        seg_start, seg_end = boundaries[i], boundaries[i + 1]
        if seg_end - seg_start < 5:
            continue
        mid_x = (seg_start + seg_end) // 2
        col = np.where(mask[:, mid_x] > 0)[0]
        if len(col) == 0:
            continue
        top_mm = px_to_mm(H, (mid_x, int(col.min())))
        bot_mm = px_to_mm(H, (mid_x, int(col.max())))
        thickness_mm = float(np.linalg.norm(top_mm - bot_mm))
        segments.append({
            "region_px": (int(seg_start), int(seg_end)),
            "mid_x_px": int(mid_x),
            "thickness_mm": thickness_mm,
        })
    return segments


def analyze_side(frame, background, H, threshold_val, min_area, head_on=False,
                 detect_outer_od=False):
    """
    Thickness profile of the largest object silhouette, converted via the
    VERTICAL board's homography. Valid only if (a) the side camera's board
    is mounted vertically and (b) the part sits at approximately the
    board's depth. Depth offset d from the board plane scales results by
    ~(Z)/(Z+d). Also reports overall bounding-box height AND horizontal
    length for reference (the same two bbox numbers TOP reports as L/W).

    Also detects any enclosed hole(s) inside that silhouette (e.g. a bore
    visible edge-on) and fits circle/ellipse to them the same way
    analyze_top() does for the top view, and (like TOP) can optionally
    RANSAC-fit an outer edge/OD arc and report center-to-center distance
    between multiple bores if more than one is found.

    IMPORTANT CAVEAT: a "diameter" measured here is only the TRUE bore
    diameter if this camera's optical axis is parallel to that bore's
    axis (looking straight down the hole). If the bore's axis is vertical
    (as seen by the TOP camera) and this camera views from the side, any
    hole it sees is a foreshortened/oblique projection and will
    UNDER-report the real diameter. Do not treat this as an independent
    cross-check of a bore already measured from the top unless the axis
    alignment has been verified on the physical rig.
    """
    mask = segment(frame, background, threshold_val, close_k=7, open_k=5)
    contours, hierarchy = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)

    annotated = frame.copy()
    measurements = {"height_mm": None, "length_mm": None,
                    "thickness_segments": [], "bores": [],
                    "distances_between_bores_mm": [], "outer_od_circles": []}

    if not contours or hierarchy is None:
        return annotated, mask, measurements

    hierarchy = hierarchy[0]
    areas = [cv2.contourArea(c) for c in contours]
    outer_candidates = [i for i, hrow in enumerate(hierarchy)
                        if hrow[3] == -1 and areas[i] > min_area]

    if outer_candidates:
        outer_idx = max(outer_candidates, key=lambda i: areas[i])
        largest = contours[outer_idx]
        x, y, w, h = cv2.boundingRect(largest)
        top_point = (x + w / 2, y)
        base_point = (x + w / 2, y + h)
        left_point = (x, y + h / 2)
        right_point = (x + w, y + h / 2)

        a = px_to_mm(H, top_point)
        b = px_to_mm(H, base_point)
        height_mm = float(np.linalg.norm(a - b))
        measurements["height_mm"] = height_mm

        la = px_to_mm(H, left_point)
        lb = px_to_mm(H, right_point)
        length_mm = float(np.linalg.norm(la - lb))
        measurements["length_mm"] = length_mm

        cv2.rectangle(annotated, (x, y), (x + w, y + h), (0, 255, 0), 1)
        cv2.putText(annotated, f"L={length_mm:.2f}mm H={height_mm:.2f}mm",
                    (x, max(20, y - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

        # Isolate this contour into its own mask so the thickness scan
        # only sees this object, not other blobs/noise in the frame.
        obj_mask = np.zeros_like(mask)
        cv2.drawContours(obj_mask, [largest], -1, 255, -1)

        segments = measure_thickness_profile(obj_mask, H)
        for seg in segments:
            name, nominal, tp, tm, status, dev = tolerances.match_nearest(
                seg["thickness_mm"], "THICKNESS_MM")
            seg["feature"] = name
            seg["nominal_mm"] = nominal
            seg["deviation_mm"] = dev
            seg["status"] = status

            sx0, sx1 = seg["region_px"]
            # Real mm-space horizontal extent of this segment (same board
            # coordinate frame as bore center_mm below), not just a pixel
            # column range -- lets the merged-view panel plot this to
            # scale instead of guessing evenly-spaced bars.
            mid_y = y + h / 2
            seg["x0_mm"] = float(px_to_mm(H, (sx0, mid_y))[0])
            seg["x1_mm"] = float(px_to_mm(H, (sx1, mid_y))[0])

            color = (0, 0, 255) if status == "FAIL" else (0, 255, 0)
            cv2.line(annotated, (sx0, y), (sx0, y + h), color, 1)
            cv2.line(annotated, (sx1, y), (sx1, y + h), color, 1)
            label = (f"{name}: {seg['thickness_mm']:.2f}mm "
                     f"({dev:+.2f}) {status}")
            cv2.putText(annotated, label, (sx0, max(20, y - 10)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

        measurements["thickness_segments"] = segments

        # Outer edge/OD arc detection -- same RANSAC arc fit TOP uses for
        # its optional eye/boss OD, run against this view's outer
        # silhouette. Off by default (extra RANSAC pass per frame); no
        # parallax correction here since SIDE never applies one (unlike
        # TOP, which knows its board height above the part).
        if detect_outer_od:
            for arc in detect_arc_circles(largest):
                pts_mm = contour_to_mm(H, arc["inlier_pts_px"].reshape(-1, 1, 2)
                                       .astype(np.float32))
                ocx_mm, ocy_mm, or_mm = fit_circle_mm(pts_mm)
                od_mm = 2.0 * or_mm

                name, nominal, tp, tm, status, dev = tolerances.match_nearest(
                    od_mm, "OUTER_OD_MM")

                ocx_px, ocy_px = arc["center_px"]
                or_px = arc["radius_px"]
                measurements["outer_od_circles"].append({
                    "center_px": (float(ocx_px), float(ocy_px)),
                    "center_mm": (ocx_mm, ocy_mm),
                    "diameter_mm": od_mm,
                    "arc_deg": arc["arc_deg"],
                    "feature": name,
                    "nominal_mm": nominal,
                    "deviation_mm": dev,
                    "status": status,
                })
                cv2.circle(annotated, (int(ocx_px), int(ocy_px)), int(or_px),
                          (0, 255, 0), 2)
                cv2.putText(annotated,
                            f"OD~{od_mm:.2f}mm (arc {arc['arc_deg']:.0f} deg, "
                            f"ref only)",
                            (int(ocx_px) - 70, int(ocy_px) + int(or_px) + 18),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1)

        # Enclosed holes -- any contour whose direct parent is this outer
        # silhouette (a true hole, not a separate blob elsewhere in frame)
        # and that's round enough to be a bore candidate in THIS view.
        for i, (c, hrow) in enumerate(zip(contours, hierarchy)):
            if hrow[3] != outer_idx or areas[i] <= min_area:
                continue
            peri = cv2.arcLength(c, True)
            if peri == 0:
                continue
            circularity = 4 * np.pi * areas[i] / (peri ** 2)
            if circularity <= SIDE_HOLE_MIN_CIRCULARITY:
                continue

            pts_mm = contour_to_mm(H, c)
            cx_mm, cy_mm, r_mm = fit_circle_mm(pts_mm)
            ellipse = fit_ellipse_mm(pts_mm)
            ovality_mm, max_residual_mm, rms_residual_mm = roundness_check(
                pts_mm, cx_mm, cy_mm, r_mm, ellipse)

            diameter_mm = 2.0 * r_mm
            name, nominal, tp, tm, tol_status, dev = tolerances.match_nearest(
                diameter_mm, "BORES_MM")
            if head_on:
                # Operator asserts this camera views the bore HEAD-ON (true
                # for the I1050401 arm's small bore in this rig): the view
                # is not foreshortened, so grade it exactly like the top
                # camera does -- full tolerance status + roundness.
                status = tol_status
                roundness_tol_mm = tp if tp is not None else DEFAULT_ROUNDNESS_TOL_MM
                out_of_round = (
                    (ovality_mm is not None and ovality_mm > roundness_tol_mm)
                    or max_residual_mm > roundness_tol_mm
                )
                roundness_status = "OUT-OF-ROUND" if out_of_round else "ROUND"
            else:
                # Oblique/unknown alignment: a foreshortened view under-reports
                # diameter and fakes ovality, so raw readings only.
                status = "SIDE-REF"
                out_of_round = False
                roundness_status = "REF-ONLY"


            (cx_px, cy_px), r_px = cv2.minEnclosingCircle(c)
            measurements["bores"].append({
                "center_px": (float(cx_px), float(cy_px)),
                "center_mm": (float(cx_mm), float(cy_mm)),
                "diameter_mm": diameter_mm,
                "feature": name,
                "nominal_mm": nominal,
                "deviation_mm": dev,
                "status": status,
                "ovality_mm": ovality_mm,
                "max_residual_mm": max_residual_mm,
                "rms_residual_mm": rms_residual_mm,
                "roundness_status": roundness_status,
                "note": ("head-on view: fully toleranced" if head_on else
                         "foreshortened side view -- reference only, not a "
                         "tolerance/roundness check"),
            })

            if head_on:
                color = (0, 0, 255) if (status == "FAIL" or out_of_round) \
                    else (0, 200, 255)
            else:
                color = (255, 200, 0)  # informational, not PASS/FAIL
            cv2.circle(annotated, (int(cx_px), int(cy_px)), int(r_px), color, 2)
            cv2.circle(annotated, (int(cx_px), int(cy_px)), 3, (0, 0, 255), -1)
            if len(c) >= 5:
                cv2.ellipse(annotated, cv2.fitEllipse(c), (255, 0, 255), 1)
            side_lbl = (f"{name} D={diameter_mm:.2f}mm ({dev:+.2f}) {status} "
                        f"@({cx_mm:.1f},{cy_mm:.1f})mm"
                        if head_on else
                        f"{name} D~{diameter_mm:.2f}mm [side, foreshortened] "
                        f"@({cx_mm:.1f},{cy_mm:.1f})mm")
            cv2.putText(annotated,
                        side_lbl,
                        (int(cx_px) - 70, int(cy_px) - int(r_px) - 22),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, color, 1)
            ov_txt = f"{ovality_mm:.3f}" if ovality_mm is not None else "n/a"
            cv2.putText(annotated,
                        f"ovality={ov_txt}mm (ref only)",
                        (int(cx_px) - 70, int(cy_px) - int(r_px) - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)

        # ---- FALLBACK: bore visible as a DARK REGION, not a see-through
        # hole. A deep bore (e.g. 52mm of Ø64) viewed head-on shows mostly
        # its shadowed inner wall, not the background sheet behind it --
        # so the mask fills solid and the hierarchy loop above never sees
        # a hole contour. Detect it instead as a dark circular region
        # INSIDE the silhouette (Otsu split of the part's own pixels +
        # circularity + strict fit-residual gate, same technique as the
        # surface-circle detector in live_measure.py).
        if not measurements["bores"]:
            gray_f = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            region = cv2.erode(obj_mask, np.ones((5, 5), np.uint8))
            vals = gray_f[region > 0]
            if vals.size > 200:
                t_otsu, _ = cv2.threshold(vals.reshape(-1, 1), 0, 255,
                                          cv2.THRESH_BINARY + cv2.THRESH_OTSU)
                darkm = ((gray_f <= t_otsu) & (region > 0)).astype(np.uint8) * 255
                darkm = cv2.morphologyEx(darkm, cv2.MORPH_OPEN,
                                         np.ones((5, 5), np.uint8))
                darkm = cv2.morphologyEx(darkm, cv2.MORPH_CLOSE,
                                         np.ones((7, 7), np.uint8))
                part_area = cv2.countNonZero(region)
                dcnts, _ = cv2.findContours(darkm, cv2.RETR_EXTERNAL,
                                            cv2.CHAIN_APPROX_NONE)
                for c in dcnts:
                    a = cv2.contourArea(c)
                    if a < min_area or a > 0.7 * part_area:
                        continue
                    peri = cv2.arcLength(c, True)
                    if peri == 0:
                        continue
                    if 4 * np.pi * a / (peri ** 2) <= SIDE_HOLE_MIN_CIRCULARITY:
                        continue

                    pts_mm = contour_to_mm(H, c)
                    cx_mm, cy_mm, r_mm = fit_circle_mm(pts_mm)
                    # strict fit-quality gate: every edge point near the
                    # fitted radius, so shadows/glare blobs don't pass
                    dpt = np.hypot(pts_mm[:, 0] - cx_mm, pts_mm[:, 1] - cy_mm)
                    if float(np.sqrt(np.mean((dpt - r_mm) ** 2))) > 0.04 * r_mm:
                        continue

                    ellipse = fit_ellipse_mm(pts_mm)
                    ovality_mm, max_residual_mm, rms_residual_mm = \
                        roundness_check(pts_mm, cx_mm, cy_mm, r_mm, ellipse)

                    diameter_mm = 2.0 * r_mm
                    name, nominal, tp, tm, tol_status, dev = \
                        tolerances.match_nearest(diameter_mm, "BORES_MM")
                    if head_on:
                        status = tol_status
                        rtol = tp if tp is not None else DEFAULT_ROUNDNESS_TOL_MM
                        oor = ((ovality_mm is not None and ovality_mm > rtol)
                               or max_residual_mm > rtol)
                        roundness_status = "OUT-OF-ROUND" if oor else "ROUND"
                    else:
                        status = "SIDE-REF"
                        oor = False
                        roundness_status = "REF-ONLY"

                    (cx_px, cy_px), r_px = cv2.minEnclosingCircle(c)
                    measurements["bores"].append({
                        "center_px": (float(cx_px), float(cy_px)),
                        "center_mm": (float(cx_mm), float(cy_mm)),
                        "diameter_mm": diameter_mm,
                        "feature": name,
                        "nominal_mm": nominal,
                        "deviation_mm": dev,
                        "status": status,
                        "ovality_mm": ovality_mm,
                        "max_residual_mm": max_residual_mm,
                        "rms_residual_mm": rms_residual_mm,
                        "roundness_status": roundness_status,
                        "note": ("dark-region detection (bore rim; not "
                                 "see-through)" +
                                 ("; head-on: toleranced" if head_on
                                  else "; reference only")),
                    })
                    col = ((0, 0, 255) if (status == "FAIL" or oor)
                           else (0, 200, 255)) if head_on else (255, 200, 0)
                    cv2.circle(annotated, (int(cx_px), int(cy_px)),
                               int(r_px), col, 2)
                    cv2.circle(annotated, (int(cx_px), int(cy_px)), 3,
                               (0, 0, 255), -1)
                    if len(c) >= 5:
                        cv2.ellipse(annotated, cv2.fitEllipse(c),
                                    (255, 0, 255), 1)
                    lbl = (f"{name} D={diameter_mm:.2f}mm ({dev:+.2f}) {status}"
                           if head_on else
                           f"{name} D~{diameter_mm:.2f}mm [dark-region]")
                    cv2.putText(annotated, lbl,
                                (int(cx_px) - 70, int(cy_px) - int(r_px) - 8),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 2)

        # Center-to-center distance between SIDE bores, if more than one
        # was found -- same pairwise treatment TOP gives its circles.
        bores_list = measurements["bores"]
        for i in range(len(bores_list)):
            for j in range(i + 1, len(bores_list)):
                bp1 = np.array(bores_list[i]["center_mm"])
                bp2 = np.array(bores_list[j]["center_mm"])
                d = float(np.linalg.norm(bp1 - bp2))

                pair_name, nominal, tp, tm, status, dev = tolerances.match_nearest(
                    d, "CENTER_DISTANCE_MM")
                measurements["distances_between_bores_mm"].append({
                    "from": i, "to": j, "distance_mm": d,
                    "feature": pair_name, "nominal_mm": nominal,
                    "deviation_mm": dev, "status": status,
                })

                p1 = bores_list[i]["center_px"]
                p2 = bores_list[j]["center_px"]
                color = (0, 0, 255) if status == "FAIL" else (255, 0, 0)
                cv2.line(annotated, tuple(map(int, p1)), tuple(map(int, p2)),
                         color, 1)
                mid = ((p1[0] + p2[0]) / 2, (p1[1] + p2[1]) / 2)
                cv2.putText(annotated, f"{d:.2f}mm ({dev:+.2f}) {status}",
                            tuple(map(int, mid)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)

    return annotated, mask, measurements


# ---------------------------------------------------------------------------
# Main dual-camera loop
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--top-calib", default="camera_calib.json")
    parser.add_argument("--top-camera", type=int, default=2)
    parser.add_argument("--side-calib", default="camera_calib_side.json")
    parser.add_argument("--side-camera", type=int, default=0)
    parser.add_argument("--part-height", type=float, default=0.0,
                        help="Height (mm) of the part's measured edge above the "
                             "top camera's board plane. 0 = no correction.")
    parser.add_argument("--top-exposure", type=float, default=None)
    parser.add_argument("--side-exposure", type=float, default=None)
    parser.add_argument("--keep-auto", action="store_true")
    args = parser.parse_args()

    top_mtx, top_dist, top_size = load_calibration(args.top_calib)
    side_mtx, side_dist, side_size = load_calibration(args.side_calib)

    cap_top = open_camera(args.top_camera, top_size, "TOP",
                          args.top_exposure, args.keep_auto)
    cap_side = open_camera(args.side_camera, side_size, "SIDE",
                           args.side_exposure, args.keep_auto)

    top_map1, top_map2, top_new_mtx = build_undistort_maps(top_mtx, top_dist, top_size)
    side_map1, side_map2, side_new_mtx = build_undistort_maps(side_mtx, side_dist, side_size)

    top_bg = top_H = top_cam_center = None
    side_bg = side_H = None
    top_measurements, side_measurements = {}, {}

    cv2.namedWindow("Controls")
    cv2.createTrackbar("Threshold", "Controls", 30, 150, lambda x: None)
    cv2.createTrackbar("MinArea", "Controls", MIN_CONTOUR_AREA_PX, 5000, lambda x: None)
    cv2.createTrackbar("Circularity x100", "Controls",
                       int(CIRCLE_MIN_CIRCULARITY * 100), 100, lambda x: None)
    cv2.createTrackbar("PartHeight mm", "Controls", int(args.part_height), 200, lambda x: None)
    cv2.createTrackbar("CloseKernel", "Controls", 5, 25, lambda x: None)
    cv2.createTrackbar("GapFill px", "Controls", 300, 3000, lambda x: None)

    # TOP camera / SIDE camera exist for the whole session; TOP mask / SIDE
    # mask only appear once boards are captured. Create the two long-lived
    # ones as WINDOW_NORMAL now (imshow()'s default AUTOSIZE can't be
    # flipped to fullscreen); the mask windows get the same treatment
    # lazily, right after their first imshow(), via _show().
    cv2.namedWindow("TOP camera", cv2.WINDOW_NORMAL)
    cv2.namedWindow("SIDE camera", cv2.WINDOW_NORMAL)
    known_windows = {"TOP camera", "SIDE camera", "Controls"}
    fullscreen_on = False

    def set_all_fullscreen(on):
        prop = cv2.WINDOW_FULLSCREEN if on else cv2.WINDOW_NORMAL
        for _wname in known_windows:
            cv2.setWindowProperty(_wname, cv2.WND_PROP_FULLSCREEN, prop)

    def _show(name, img):
        """imshow() wrapper: on a window's first appearance, make it
        WINDOW_NORMAL and apply whatever fullscreen state is currently
        active, so windows that pop up mid-session (the masks) don't get
        left behind as small AUTOSIZE windows once 'f' has been pressed."""
        first_time = name not in known_windows
        if first_time:
            known_windows.add(name)
        cv2.imshow(name, img)
        if first_time:
            cv2.setWindowProperty(name, cv2.WND_PROP_FULLSCREEN,
                                  cv2.WINDOW_FULLSCREEN if fullscreen_on else cv2.WINDOW_NORMAL)

    print("Controls: [b] capture boards+backgrounds  [g] re-grab backgrounds only")
    print("          [s] save snapshot  [f] toggle fullscreen (all windows)  [q] quit")
    print("REMINDER: the SIDE camera needs its own VERTICAL checkerboard.")

    while True:
        ret_t, frame_t = cap_top.read()
        ret_s, frame_s = cap_side.read()
        if not ret_t or not ret_s:
            print("Frame grab failed on one or both cameras.")
            break

        frame_t = cv2.remap(frame_t, top_map1, top_map2, cv2.INTER_LINEAR)
        frame_s = cv2.remap(frame_s, side_map1, side_map2, cv2.INTER_LINEAR)

        threshold_val = cv2.getTrackbarPos("Threshold", "Controls")
        min_area = cv2.getTrackbarPos("MinArea", "Controls")
        min_circ = cv2.getTrackbarPos("Circularity x100", "Controls") / 100.0
        part_h = float(cv2.getTrackbarPos("PartHeight mm", "Controls"))
        close_k = cv2.getTrackbarPos("CloseKernel", "Controls")
        gap_px = cv2.getTrackbarPos("GapFill px", "Controls")

        if top_bg is None or top_H is None:
            disp_t = frame_t.copy()
            cv2.putText(disp_t, "Press 'b' - empty board in view", (20, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
            top_measurements = {}
        else:
            disp_t, mask_t, top_measurements = analyze_top(
                frame_t, top_bg, top_H, top_cam_center, part_h,
                threshold_val, min_area, min_circ, close_k, gap_px
            )
            _show("TOP mask", mask_t)

        if side_bg is None or side_H is None:
            disp_s = frame_s.copy()
            cv2.putText(disp_s, "Press 'b' - VERTICAL board in view", (20, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
            side_measurements = {}
        else:
            disp_s, mask_s, side_measurements = analyze_side(
                frame_s, side_bg, side_H, threshold_val, min_area
            )
            _show("SIDE mask", mask_s)

        cv2.imshow("TOP camera", disp_t)
        cv2.imshow("SIDE camera", disp_s)

        key = cv2.waitKey(1) & 0xFF

        if key == ord('q'):
            break

        elif key == ord('f'):
            fullscreen_on = not fullscreen_on
            set_all_fullscreen(fullscreen_on)

        elif key == ord('b'):
            gray_t = cv2.cvtColor(frame_t, cv2.COLOR_BGR2GRAY)
            gray_s = cv2.cvtColor(frame_s, cv2.COLOR_BGR2GRAY)
            H_t, C_t = detect_board(gray_t, top_new_mtx)
            H_s, _ = detect_board(gray_s, side_new_mtx)

            if H_t is None:
                print("TOP: checkerboard NOT detected.")
            else:
                top_bg, top_H, top_cam_center = frame_t.copy(), H_t, C_t
                if C_t is not None:
                    print(f"TOP: board captured. Camera {abs(C_t[2]):.0f}mm above plane.")
                else:
                    print("TOP: board captured (pose failed -- no parallax correction).")

            if H_s is None:
                print("SIDE: checkerboard NOT detected. Is a VERTICAL board "
                      "mounted in the side camera's view?")
            else:
                side_bg, side_H = frame_s.copy(), H_s
                print("SIDE: vertical board captured.")

        elif key == ord('g'):
            if top_H is not None:
                top_bg = frame_t.copy()
                print("TOP: background re-grabbed.")
            if side_H is not None:
                side_bg = frame_s.copy()
                print("SIDE: background re-grabbed.")
            if top_H is None and side_H is None:
                print("Capture boards first with 'b'.")

        elif key == ord('s'):
            if not top_measurements and not side_measurements:
                print("Nothing to save yet -- capture boards first with 'b'.")
            else:
                combined = {"top": top_measurements, "side": side_measurements}
                fname = f"measurement_{int(time.time())}.json"
                with open(fname, "w") as f:
                    json.dump(combined, f, indent=2)
                print(f"Saved combined snapshot: {fname}")

    cap_top.release()
    cap_side.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
