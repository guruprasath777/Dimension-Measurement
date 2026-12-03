"""
One-time STEREO EXTRINSIC calibration between the TOP and SIDE cameras.
Produces stereo_calib.json containing R, T such that:

    P_side_cam = R @ P_top_cam + T      (OpenCV stereoCalibrate convention)

dual_measure_app.py loads this to compute the cross-camera bore center
distance (the drawing's 120mm between the perpendicular-axis bores).

PHYSICAL SETUP:
  - Both cameras rigidly mounted in their final measurement positions.
    If either camera is EVER moved or refocused afterward, re-run this.
  - Hold the checkerboard tilted ~45 degrees between the two viewing
    directions so BOTH cameras see it at a workable angle. Vary position,
    distance, and tilt between captures. 15-20 good pairs minimum for two
    cameras this far apart (90 degrees).
  - Board must be FULLY visible in both frames simultaneously.

ORIENTATION CAUTION (READ THIS -- this is the #1 cause of a garbage
result like RMS=70px or RMS=170px with this rig):
  From two very different viewpoints the corner detector can pick
  DIFFERENT starting corners in each image -- e.g. corner index 0 is the
  board's top-left in TOP's image but the board's bottom-right in SIDE's
  image. stereoCalibrate() has no way to detect this; it just silently
  fits garbage correspondences pair after pair, and MORE bad pairs makes
  the RMS WORSE, not better.
  This script now shows you corner #0 (big RED circle) and the corner
  at the far end of the grid (big BLUE circle) on BOTH frozen images
  after every capture. YOU must visually confirm they land on the SAME
  physical corners of the board in both windows before accepting the
  pair -- [a]ccept or [r]eject.

Usage:
    python stereo_calibrate.py --top-camera 2 --side-camera 4
Keys (during live preview):
    SPACE - try to capture a synchronized pair (board must be in both)
    c     - run stereo calibration on captured pairs and save
    q     - quit without saving
Keys (during the frozen verify step after each SPACE):
    a     - accept this pair, keep going
    r     - reject this pair, keep going
"""

import argparse
import json
import time

import cv2
import numpy as np

CHECKERBOARD = (5, 7)
SQUARE_SIZE_MM = 25.0
MIN_PAIRS = 15


def load_calibration(path):
    with open(path) as f:
        d = json.load(f)
    return (np.array(d["camera_matrix"]), np.array(d["dist_coeffs"]),
            tuple(d["image_size"]))


def open_cam(index, size, label):
    cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open {label} camera {index}")
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, size[0])
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, size[1])
    got = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
           int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    if got != tuple(size):
        cap.release()
        raise RuntimeError(f"{label}: wanted {size}, camera gave {got}. "
                           f"Calibration resolution must match.")

    # SETTLE THEN LOCK -- critical here, not just in the measurement apps.
    # CALIB_FIX_INTRINSIC assumes the intrinsics are constant across all
    # captured pairs, but focal length shifts with focus position. With
    # autofocus live, the camera refocuses on every new board pose, so
    # each pair is taken with slightly different (unknown) intrinsics --
    # producing an irreducible ~2-3px RMS floor that no amount of extra
    # pairs or pair-deletion can fix.
    print(f"{label}: letting auto-exposure/focus settle (3 s)...")
    t0 = time.time()
    while time.time() - t0 < 3.0:
        cap.read()
    settled_exposure = cap.get(cv2.CAP_PROP_EXPOSURE)
    settled_focus = cap.get(cv2.CAP_PROP_FOCUS)
    cap.set(cv2.CAP_PROP_AUTOFOCUS, 0)
    cap.set(cv2.CAP_PROP_AUTO_WB, 0)
    if not cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25):
        cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0)
    if settled_exposure not in (0.0, -1.0):
        cap.set(cv2.CAP_PROP_EXPOSURE, settled_exposure)
    if settled_focus not in (0.0, -1.0):
        cap.set(cv2.CAP_PROP_FOCUS, settled_focus)
    print(f"{label}: locked at exposure={settled_exposure}, "
          f"focus={settled_focus}")
    return cap


def find_corners(gray):
    """Corners on the RAW (distorted) frame -- stereoCalibrate wants that."""
    if hasattr(cv2, "findChessboardCornersSB"):
        ok, c = cv2.findChessboardCornersSB(
            gray, CHECKERBOARD,
            flags=cv2.CALIB_CB_EXHAUSTIVE + cv2.CALIB_CB_ACCURACY)
        if ok:
            return c
    ok, c = cv2.findChessboardCorners(
        gray, CHECKERBOARD,
        flags=cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE)
    if not ok:
        return None
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
    return cv2.cornerSubPix(gray, c, (11, 11), (-1, -1), crit)


def _annotate_endpoints(frame, corners, display_scale):
    """
    Draws the FULL corner-scan path (0->1->2->...->N-1) as a color
    gradient (blue=early -> red=late), not just the two endpoints.
    A transpose (rows read as columns) between the two cameras can leave
    corner 0 and corner N-1 on the CORRECT opposite corners of the board
    by coincidence while scrambling everything in between -- a 2-point
    check misses that entirely. The full path shape does not: it should
    trace the same simple raster zig-zag in both windows. If one window
    shows a path running along the board's short edge first and the
    other along its long edge first, that's a transpose -- reject it.
    """
    disp = cv2.resize(frame, (int(frame.shape[1] * display_scale),
                              int(frame.shape[0] * display_scale)))
    n = len(corners)
    pts = (corners.reshape(-1, 2) * display_scale).astype(int)
    for i in range(n - 1):
        t = i / max(1, n - 2)
        # BGR: start RED (matches the '0' circle) -> end BLUE (matches
        # the 'LAST' circle), so the path colors agree with the markers.
        color = (int(255 * t), 0, int(255 * (1 - t)))
        cv2.line(disp, tuple(pts[i]), tuple(pts[i + 1]), color, 2)
    cv2.circle(disp, tuple(pts[0]), 14, (0, 0, 255), 3)
    cv2.putText(disp, "0", (pts[0][0] + 16, pts[0][1]),
               cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
    cv2.circle(disp, tuple(pts[n - 1]), 14, (255, 0, 0), 3)
    cv2.putText(disp, "LAST", (pts[n - 1][0] + 16, pts[n - 1][1]),
               cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 0, 0), 2)
    # Highlight corner index 4 (end of row 0, since CHECKERBOARD[0]=5) in
    # GREEN -- this is the single most useful transpose tell: in a
    # correct (non-transposed) detection this sits at the END of the
    # FIRST short row, immediately adjacent to corner 0. If it instead
    # appears far down an edge of the board, the scan direction differs
    # between cameras.
    row0_end = CHECKERBOARD[0] - 1
    if row0_end < n:
        cv2.circle(disp, tuple(pts[row0_end]), 10, (0, 255, 0), 3)
        cv2.putText(disp, "R0END", (pts[row0_end][0] + 14, pts[row0_end][1] + 20),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    return disp


def verify_pair(f1, c1, f2, c2, pair_num):
    """Freeze both frames with corner-0 (red) / corner-last (blue)
    highlighted. Returns True (accept) or False (reject) based on the
    operator visually confirming the SAME physical corners are marked
    in both windows."""
    scale1 = 640 / f1.shape[1]
    scale2 = 640 / f2.shape[1]
    d1 = _annotate_endpoints(f1, c1, scale1)
    d2 = _annotate_endpoints(f2, c2, scale2)
    msg = (f"Pair {pair_num}: RED(0)->BLUE(LAST) path + GREEN(R0END) marker -- "
           f"does the path trace the SAME shape/direction in both windows, "
           f"and does GREEN sit right next to RED in both? [a]ccept / [r]eject")
    for d in (d1, d2):
        cv2.putText(d, "a=accept  r=reject", (10, d.shape[0] - 14),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
    print(f"  {msg}")
    cv2.imshow("TOP (stereo calib)", d1)
    cv2.imshow("SIDE (stereo calib)", d2)
    while True:
        k = cv2.waitKey(0) & 0xFF
        if k == ord('a'):
            return True
        if k == ord('r'):
            return False


def report_per_pair_errors(obj_pts, img_pts1, img_pts2, K1, d1, K2, d2,
                           size1, R, T):
    """
    If this OpenCV build supports stereoCalibrateExtended (per-view
    errors), re-solve with it and print each pair's individual RMS so a
    still-elevated overall RMS can be traced to specific bad pair(s) to
    delete and recapture, instead of re-guessing which of N pairs is bad.
    """
    if not hasattr(cv2, "stereoCalibrateExtended"):
        return
    try:
        crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 200, 1e-6)
        ret = cv2.stereoCalibrateExtended(
            obj_pts, img_pts1, img_pts2, K1, d1, K2, d2, size1,
            R.copy(), T.copy(), criteria=crit, flags=cv2.CALIB_FIX_INTRINSIC)
        # Return signature varies by OpenCV version; perViewErrors is
        # the LAST element in every 4.x layout, hence ret[-1] below.
        per_view = np.asarray(ret[-1], dtype=np.float64).reshape(len(obj_pts), 2)
        worst = float(per_view.max())
        print("  Per-pair RMS (px):")
        for i, row in enumerate(per_view):
            t_err, s_err = float(row[0]), float(row[1])
            tag = "  <-- worst" if max(t_err, s_err) == worst else ""
            print(f"    pair {i+1}: TOP={t_err:.2f}px  SIDE={s_err:.2f}px{tag}")

        # Judge each CAMERA's column separately. A few bad pairs show up
        # as outliers above an otherwise low floor; stale intrinsics show
        # up as the whole column being elevated -- the FLOOR is the tell.
        top_col, side_col = per_view[:, 0], per_view[:, 1]
        for cam, col, calib in (("TOP", top_col, "camera_calib.json"),
                                ("SIDE", side_col, "camera_calib_side.json")):
            cmin, cmed = float(col.min()), float(np.median(col))
            if cmin > 2.0:
                print(f"  VERDICT {cam}: SYSTEMIC -- even its best pair is "
                      f"{cmin:.2f}px (median {cmed:.2f}px). Deleting pairs "
                      f"cannot fix a floor. {calib} no longer matches this "
                      f"camera (autofocus/zoom/crop drift, or images were "
                      f"captured via the webcam's photo app instead of this "
                      f"pipeline). Recapture intrinsic calibration images "
                      f"THROUGH THIS PIPELINE (capture_calib_images.py), "
                      f"re-run calibration.py, then redo stereo.")
            elif float(col.max()) > max(3.0 * cmed, 2.0):
                bad = [str(i + 1) for i, v in enumerate(col)
                       if v > max(3.0 * cmed, 2.0)]
                print(f"  VERDICT {cam}: mostly fine (median {cmed:.2f}px) "
                      f"but pair(s) {', '.join(bad)} are outliers -- press "
                      f"'d' in the video window to delete the worst pair.")
            else:
                print(f"  VERDICT {cam}: healthy (median {cmed:.2f}px).")
        return per_view
    except Exception as e:
        print(f"  (per-pair diagnostics unavailable: {e})")
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--top-camera", type=int, default=2)
    ap.add_argument("--side-camera", type=int, default=4)
    ap.add_argument("--top-calib", default="camera_calib.json")
    ap.add_argument("--side-calib", default="camera_calib_side.json")
    ap.add_argument("--output", default="stereo_calib.json")
    args = ap.parse_args()

    K1, d1, size1 = load_calibration(args.top_calib)
    K2, d2, size2 = load_calibration(args.side_calib)
    cap1 = open_cam(args.top_camera, size1, "TOP")
    cap2 = open_cam(args.side_camera, size2, "SIDE")

    objp = np.zeros((CHECKERBOARD[0] * CHECKERBOARD[1], 3), np.float32)
    objp[:, :2] = np.mgrid[0:CHECKERBOARD[0],
                           0:CHECKERBOARD[1]].T.reshape(-1, 2)
    objp *= SQUARE_SIZE_MM

    obj_pts, img_pts1, img_pts2 = [], [], []
    last_per_view = None

    print(__doc__)
    print("SPACE=capture pair | c=calibrate+save | q=quit")

    while True:
        ok1, f1 = cap1.read()
        ok2, f2 = cap2.read()
        if not ok1 or not ok2:
            print("frame grab failed")
            break

        disp1 = cv2.resize(f1, (640, int(640 * f1.shape[0] / f1.shape[1])))
        disp2 = cv2.resize(f2, (640, int(640 * f2.shape[0] / f2.shape[1])))
        for d, name in ((disp1, "TOP"), (disp2, "SIDE")):
            cv2.putText(d, f"{name}  pairs: {len(obj_pts)}/{MIN_PAIRS}+",
                        (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                        (0, 255, 0), 2)
        cv2.imshow("TOP (stereo calib)", disp1)
        cv2.imshow("SIDE (stereo calib)", disp2)

        k = cv2.waitKey(1) & 0xFF
        if k == ord('q'):
            break

        elif k == ord(' '):
            g1 = cv2.cvtColor(f1, cv2.COLOR_BGR2GRAY)
            g2 = cv2.cvtColor(f2, cv2.COLOR_BGR2GRAY)
            c1 = find_corners(g1)
            c2 = find_corners(g2)
            if c1 is None or c2 is None:
                print(f"  pair rejected: board found in "
                      f"TOP={c1 is not None}, SIDE={c2 is not None}. "
                      f"Tilt the board so BOTH cameras see all corners.")
                continue

            if verify_pair(f1, c1, f2, c2, len(obj_pts) + 1):
                obj_pts.append(objp)
                img_pts1.append(c1)
                img_pts2.append(c2)
                print(f"  pair {len(obj_pts)} ACCEPTED. Move/tilt the board "
                      f"and capture the next one.")
            else:
                print("  pair REJECTED (corner mismatch) -- recapture this pose.")

        elif k == ord('c'):
            if len(obj_pts) < MIN_PAIRS:
                print(f"Need at least {MIN_PAIRS} pairs, have {len(obj_pts)}.")
                continue
            print(f"Running stereoCalibrate on {len(obj_pts)} pairs...")
            flags = cv2.CALIB_FIX_INTRINSIC
            crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER,
                    200, 1e-6)
            rms, _, _, _, _, R, T, E, F = cv2.stereoCalibrate(
                obj_pts, img_pts1, img_pts2,
                K1, d1, K2, d2, size1,
                criteria=crit, flags=flags)
            baseline = float(np.linalg.norm(T))
            print(f"  RMS reprojection error: {rms:.3f} px "
                  f"({'GOOD' if rms < 1.0 else 'HIGH - consider recapturing'})")
            print(f"  camera separation: {baseline:.1f} mm "
                  f"(sanity-check with a tape measure!)")
            last_per_view = report_per_pair_errors(
                obj_pts, img_pts1, img_pts2, K1, d1, K2, d2, size1, R, T)
            out = {
                "R": R.tolist(), "T": T.reshape(3).tolist(),
                "rms_px": float(rms), "pairs_used": len(obj_pts),
                "convention": "P_side_cam = R @ P_top_cam + T",
                "top_calib": args.top_calib, "side_calib": args.side_calib,
                "timestamp": int(time.time()),
            }
            with open(args.output, "w") as f:
                json.dump(out, f, indent=2)
            print(f"  saved {args.output}")
            if rms < 1.5:
                break
            # No input() here: it fights OpenCV for keyboard focus (keys
            # typed into a video window go nowhere, and while input()
            # blocks, the video windows freeze into "Not Responding" --
            # the "terminal stuck" symptom). Instead: press 'd' IN THE
            # VIDEO WINDOW to delete the worst pair, capture more with
            # SPACE, and press 'c' again.
            print("  RMS still high. In the VIDEO window: press 'd' to "
                  "delete the worst pair, SPACE to capture more, 'c' to "
                  "re-solve. (Click on a video window first -- keys go "
                  "to whichever window has focus.)")

        elif k == ord('d'):
            if last_per_view is None or len(obj_pts) == 0:
                print("  nothing to delete -- run 'c' first to get "
                      "per-pair errors.")
            else:
                idx = int(np.argmax(last_per_view.max(axis=1)))
                worst_val = float(last_per_view[idx].max())
                del obj_pts[idx], img_pts1[idx], img_pts2[idx]
                last_per_view = np.delete(last_per_view, idx, axis=0)
                print(f"  deleted pair {idx + 1} (worst, {worst_val:.2f}px). "
                      f"{len(obj_pts)} pairs remain -- capture replacements "
                      f"with SPACE, then press 'c' again.")

    cap1.release()
    cap2.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
