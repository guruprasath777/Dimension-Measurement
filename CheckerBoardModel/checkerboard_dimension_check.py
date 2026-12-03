"""
Standalone checkerboard dimension check -- fully self-contained.

Does NOT import anything from your other scripts. Only needs a camera
calibration JSON (camera_matrix, dist_coeffs, image_size) as produced by
calibration.py.

WHAT IT DOES:
  Detects a checkerboard live and reports its measured size against the
  KNOWN true size (since a checkerboard's geometry is exact and known),
  so you can sanity-check calibration accuracy on a real object instead
  of just looking at abstract pixel RMS numbers.

WHY IT ISN'T CIRCULAR:
  Press 'b' ONCE to lock in a homography computed from the board's pose
  at that moment. From then on, every new frame re-detects the board's
  corners fresh and reprojects them through that SAME locked homography
  (it is not re-fit each frame). If the board moves even slightly, or if
  the calibration has real error, the reported square size / board size
  will visibly drift away from the true 25mm squares and true overall
  board size -- that drift is the actual accuracy signal.

Keys:
    b - lock in reference homography from current board pose
    r - reset (unlock), so you can re-capture
    q - quit

Usage:
    python checkerboard_dimension_check.py --calib camera_calib.json --camera 1
"""

import argparse
import json

import cv2
import numpy as np

# ---- Checkerboard spec: must match the physical board you calibrated with ----
CHECKERBOARD = (5, 7)     # internal corners (rows-1, cols-1) for a 6x8 square board
SQUARE_SIZE_MM = 25.0
TRUE_WIDTH_MM = (CHECKERBOARD[0] - 1) * SQUARE_SIZE_MM    # 100mm
TRUE_HEIGHT_MM = (CHECKERBOARD[1] - 1) * SQUARE_SIZE_MM   # 150mm


def load_calibration(path):
    with open(path, "r") as f:
        data = json.load(f)
    mtx = np.array(data["camera_matrix"])
    dist = np.array(data["dist_coeffs"])
    size = tuple(data["image_size"])
    return mtx, dist, size


def open_camera(index, size):
    cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open camera index {index}")
    w, h = size
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
    got_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    got_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"Requested {w}x{h}, camera delivered {got_w}x{got_h}")
    if (got_w, got_h) != (w, h):
        cap.release()
        raise RuntimeError(
            f"Camera delivers {got_w}x{got_h} but calibration was done at "
            f"{w}x{h}. The camera matrix is only valid at that resolution."
        )
    return cap


def build_undistort_maps(mtx, dist, size):
    w, h = size
    new_mtx, _ = cv2.getOptimalNewCameraMatrix(mtx, dist, (w, h), 0, (w, h))
    map1, map2 = cv2.initUndistortRectifyMap(mtx, dist, None, new_mtx, (w, h), cv2.CV_16SC2)
    return map1, map2, new_mtx


def find_corners(gray):
    """Try the modern sector-based detector first, fall back to classic."""
    if hasattr(cv2, "findChessboardCornersSB"):
        found, corners = cv2.findChessboardCornersSB(
            gray, CHECKERBOARD, flags=cv2.CALIB_CB_EXHAUSTIVE + cv2.CALIB_CB_ACCURACY)
        if found:
            return corners
    found, corners = cv2.findChessboardCorners(
        gray, CHECKERBOARD, flags=cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE)
    if not found:
        return None
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
    return cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)


def compute_homography(corners, new_mtx):
    """Homography mapping this frame's board-plane pixels -> real-world mm."""
    objp2d = np.zeros((CHECKERBOARD[0] * CHECKERBOARD[1], 2), np.float32)
    objp2d[:, :2] = np.mgrid[0:CHECKERBOARD[0], 0:CHECKERBOARD[1]].T.reshape(-1, 2)
    objp2d *= SQUARE_SIZE_MM
    H, _ = cv2.findHomography(corners.reshape(-1, 2), objp2d, cv2.RANSAC)
    return H


def compute_field_of_view(H, frame_size):
    """
    Reuse the locked board-plane homography to figure out how much real-world
    area (in mm) the ENTIRE camera frame covers at that same distance/plane --
    not just the checkerboard region. This assumes the scene of interest lies
    on (or near) the same plane as the board did when the homography was locked.
    """
    w, h = frame_size
    img_corners = np.array(
        [[0, 0], [w - 1, 0], [0, h - 1], [w - 1, h - 1]], dtype=np.float32
    ).reshape(-1, 1, 2)
    mm_corners = cv2.perspectiveTransform(img_corners, H).reshape(-1, 2)
    top_left, top_right, bottom_left, bottom_right = mm_corners

    fov_width_top_mm = float(np.linalg.norm(top_right - top_left))
    fov_width_bottom_mm = float(np.linalg.norm(bottom_right - bottom_left))
    fov_height_left_mm = float(np.linalg.norm(bottom_left - top_left))
    fov_height_right_mm = float(np.linalg.norm(bottom_right - top_right))

    return {
        "fov_width_mm": (fov_width_top_mm + fov_width_bottom_mm) / 2.0,
        "fov_height_mm": (fov_height_left_mm + fov_height_right_mm) / 2.0,
        "fov_width_top_mm": fov_width_top_mm,
        "fov_width_bottom_mm": fov_width_bottom_mm,
        "fov_height_left_mm": fov_height_left_mm,
        "fov_height_right_mm": fov_height_right_mm,
    }


def draw_double_arrow(img, pt1, pt2, color, thickness=2, tip_length=0.03):
    pt1 = (int(round(pt1[0])), int(round(pt1[1])))
    pt2 = (int(round(pt2[0])), int(round(pt2[1])))
    cv2.arrowedLine(img, pt1, pt2, color, thickness, cv2.LINE_AA, tipLength=tip_length)
    cv2.arrowedLine(img, pt2, pt1, color, thickness, cv2.LINE_AA, tipLength=tip_length)


def put_label_near(img, pt1, pt2, text, color, offset=(0, -10)):
    """Draw `text` centered on the midpoint of pt1->pt2, nudged by `offset`,
    with a black outline so it stays readable over any background."""
    mid_x = (pt1[0] + pt2[0]) / 2.0
    mid_y = (pt1[1] + pt2[1]) / 2.0
    (tw, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
    org = (int(mid_x + offset[0] - tw / 2), int(mid_y + offset[1]))
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1, cv2.LINE_AA)


def draw_fov_overlay(disp, fov, frame_size, margin=25, color=(255, 200, 0)):
    """Double-headed arrows spanning the whole frame, labeled with the
    real-world mm the camera covers at the locked plane."""
    w, h = frame_size

    top_y = margin
    draw_double_arrow(disp, (margin, top_y), (w - margin, top_y), color, tip_length=0.03)
    put_label_near(disp, (margin, top_y), (w - margin, top_y),
                   f"FOV W: {fov['fov_width_mm']:.3f} mm", color, offset=(0, -10))

    left_x = margin
    draw_double_arrow(disp, (left_x, margin + 20), (left_x, h - margin), color, tip_length=0.03)
    put_label_near(disp, (left_x, margin + 20), (left_x, h - margin),
                   f"FOV H: {fov['fov_height_mm']:.3f} mm", color, offset=(55, 0))


def draw_board_overlay(disp, pixel_grid, stats, tol_mm=0.5):
    """Double-headed arrows along the board's actual top and left edges (in
    the image), labeled with the measured mm and error against true size."""
    top_left = pixel_grid[0, 0]
    top_right = pixel_grid[0, -1]
    bottom_left = pixel_grid[-1, 0]

    w_err = stats["width_mm"] - TRUE_WIDTH_MM
    h_err = stats["height_mm"] - TRUE_HEIGHT_MM
    w_color = (0, 255, 0) if abs(w_err) <= tol_mm else (0, 0, 255)
    h_color = (0, 255, 0) if abs(h_err) <= tol_mm else (0, 0, 255)

    draw_double_arrow(disp, top_left, top_right, w_color, tip_length=0.05)
    put_label_near(disp, top_left, top_right,
                   f"{stats['width_mm']:.3f}mm ({w_err:+.3f})", w_color, offset=(0, -12))

    draw_double_arrow(disp, top_left, bottom_left, h_color, tip_length=0.05)
    put_label_near(disp, top_left, bottom_left,
                   f"{stats['height_mm']:.3f}mm ({h_err:+.3f})", h_color, offset=(-80, 0))


def corners_to_mm_grid(corners, H):
    pts_mm = cv2.perspectiveTransform(corners.reshape(-1, 1, 2), H).reshape(-1, 2)
    # reshape into (rows=CHECKERBOARD[1], cols=CHECKERBOARD[0], 2)
    return pts_mm.reshape(CHECKERBOARD[1], CHECKERBOARD[0], 2)


def analyze_grid(grid):
    row_spacings = [
        np.linalg.norm(grid[r, c + 1] - grid[r, c])
        for r in range(grid.shape[0])
        for c in range(grid.shape[1] - 1)
    ]
    col_spacings = [
        np.linalg.norm(grid[r + 1, c] - grid[r, c])
        for c in range(grid.shape[1])
        for r in range(grid.shape[0] - 1)
    ]
    width_mm = float(np.linalg.norm(grid[0, -1] - grid[0, 0]))
    height_mm = float(np.linalg.norm(grid[-1, 0] - grid[0, 0]))
    return {
        "row_spacing_mean": float(np.mean(row_spacings)),
        "row_spacing_std": float(np.std(row_spacings)),
        "col_spacing_mean": float(np.mean(col_spacings)),
        "col_spacing_std": float(np.std(col_spacings)),
        "width_mm": width_mm,
        "height_mm": height_mm,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--calib", default="camera_calib.json")
    ap.add_argument("--camera", type=int, default=1)
    args = ap.parse_args()

    mtx, dist, size = load_calibration(args.calib)
    cap = open_camera(args.camera, size)
    map1, map2, new_mtx = build_undistort_maps(mtx, dist, size)

    H_ref = None
    fov = None  # dict of field-of-view stats, computed once when H_ref is locked

    print(f"True square size: {SQUARE_SIZE_MM:.3f}mm")
    print(f"True board size (internal corners span): "
          f"{TRUE_WIDTH_MM:.3f} x {TRUE_HEIGHT_MM:.3f} mm")
    print("Press 'b' to lock reference homography, 'r' to reset, 'q' to quit.")

    while True:
        ok, raw = cap.read()
        if not ok:
            print("Frame grab failed.")
            break

        frame = cv2.remap(raw, map1, map2, cv2.INTER_LINEAR)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        disp = frame.copy()

        corners = find_corners(gray)

        if corners is not None:
            cv2.drawChessboardCorners(disp, CHECKERBOARD, corners, True)

        if H_ref is None:
            cv2.putText(disp, "Press 'b' to lock reference homography",
                        (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        else:
            lines = []

            # Field of view is derived purely from the locked homography + frame
            # size, so it's available even on frames where the board itself
            # isn't detected (board can move out of view once locked).
            if fov is not None:
                draw_fov_overlay(disp, fov, (frame.shape[1], frame.shape[0]))
                lines.append(
                    f"Camera FOV @ this plane: {fov['fov_width_mm']:.3f} x "
                    f"{fov['fov_height_mm']:.3f} mm"
                )

            if corners is None:
                lines.append("Board not detected this frame")
            else:
                grid = corners_to_mm_grid(corners, H_ref)
                stats = analyze_grid(grid)
                pixel_grid = corners.reshape(-1, 2).reshape(CHECKERBOARD[1], CHECKERBOARD[0], 2)
                draw_board_overlay(disp, pixel_grid, stats)

                sq_err_row = stats["row_spacing_mean"] - SQUARE_SIZE_MM
                sq_err_col = stats["col_spacing_mean"] - SQUARE_SIZE_MM
                w_err = stats["width_mm"] - TRUE_WIDTH_MM
                h_err = stats["height_mm"] - TRUE_HEIGHT_MM

                lines += [
                    f"Square (row): {stats['row_spacing_mean']:.3f}mm "
                    f"(err {sq_err_row:+.3f}, std {stats['row_spacing_std']:.3f})",
                    f"Square (col): {stats['col_spacing_mean']:.3f}mm "
                    f"(err {sq_err_col:+.3f}, std {stats['col_spacing_std']:.3f})",
                    f"Board width:  {stats['width_mm']:.3f}mm "
                    f"(true {TRUE_WIDTH_MM:.3f}, err {w_err:+.3f})",
                    f"Board height: {stats['height_mm']:.3f}mm "
                    f"(true {TRUE_HEIGHT_MM:.3f}, err {h_err:+.3f})",
                ]

            color = (0, 255, 0) if corners is not None else (0, 0, 255)
            for i, line in enumerate(lines):
                cv2.putText(disp, line, (20, disp.shape[0] - 20 - (len(lines) - 1 - i) * 22),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
                print(line)
            print("-")

        cv2.imshow("Checkerboard dimension check", disp)
        key = cv2.waitKey(1) & 0xFF

        if key == ord('q'):
            break
        elif key == ord('r'):
            H_ref = None
            fov = None
            print("Reference homography reset.")
        elif key == ord('b'):
            if corners is None:
                print("Board NOT detected -- cannot lock homography.")
            else:
                H_ref = compute_homography(corners, new_mtx)
                fov = compute_field_of_view(H_ref, size)
                print("Reference homography locked.")
                print(
                    f"Camera field of view at this plane: "
                    f"{fov['fov_width_mm']:.3f} x {fov['fov_height_mm']:.3f} mm "
                    f"(top {fov['fov_width_top_mm']:.3f} / bottom "
                    f"{fov['fov_width_bottom_mm']:.3f}, left "
                    f"{fov['fov_height_left_mm']:.3f} / right "
                    f"{fov['fov_height_right_mm']:.3f})"
                )

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
