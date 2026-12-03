"""
Board detection diagnostic -- runs ONE camera through every relevant
configuration and reports where detection succeeds or fails.

Usage:
    python diagnose_board.py --camera 2 --calib camera_calib.json

It will:
  1. Grab a frame at the camera's DEFAULT resolution (what your OLD code used)
  2. Grab a frame at the CALIBRATION resolution (what the NEW code forces)
  3. Try board detection on: raw default-res, raw calib-res,
     undistorted alpha=1 (old style), undistorted alpha=0 (new style)
  4. Save every frame as a PNG so you can see exactly what the camera sees
  5. Print a verdict

Keep the checkerboard exactly where you normally place it, then run this.
Send the printed output + the saved PNGs for review.
"""

import argparse
import json
import time

import cv2
import numpy as np

CHECKERBOARD = (5, 7)


def try_detect(gray, label):
    results = []
    if hasattr(cv2, "findChessboardCornersSB"):
        found, _ = cv2.findChessboardCornersSB(
            gray, CHECKERBOARD, flags=cv2.CALIB_CB_EXHAUSTIVE + cv2.CALIB_CB_ACCURACY)
        results.append(("SB detector", found))
    found, _ = cv2.findChessboardCorners(
        gray, CHECKERBOARD,
        flags=cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE)
    results.append(("classic detector", found))

    mean_b = gray.mean()
    sharp = cv2.Laplacian(gray, cv2.CV_64F).var()
    status = " | ".join(f"{name}: {'FOUND' if ok else 'not found'}" for name, ok in results)
    print(f"[{label}]")
    print(f"    size={gray.shape[1]}x{gray.shape[0]}  brightness={mean_b:.0f}/255  sharpness={sharp:.0f}")
    print(f"    {status}")
    return any(ok for _, ok in results)


def grab(cap, n_warm=10):
    for _ in range(n_warm):
        cap.read()
    ret, frame = cap.read()
    return frame if ret else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", type=int, default=2)
    ap.add_argument("--calib", default="camera_calib.json")
    args = ap.parse_args()

    with open(args.calib) as f:
        calib = json.load(f)
    mtx = np.array(calib["camera_matrix"])
    dist = np.array(calib["dist_coeffs"])
    calib_w, calib_h = calib["image_size"]

    ts = int(time.time())
    print("=" * 60)

    # ---- Test A: camera default resolution (old-code behavior) ----
    cap = cv2.VideoCapture(args.camera, cv2.CAP_DSHOW)
    if not cap.isOpened():
        print(f"Cannot open camera {args.camera}")
        return
    time.sleep(2.0)  # let auto-exposure settle
    frame_def = grab(cap)
    def_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    def_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()

    if frame_def is None:
        print("Could not grab frame at default resolution")
        return

    print(f"\nCamera default resolution: {def_w}x{def_h} "
          f"(calibration was done at {calib_w}x{calib_h})")
    if (def_w, def_h) != (calib_w, calib_h):
        print("NOTE: your OLD code ran at this default resolution -- its camera")
        print("matrix was therefore WRONG for those frames even though board")
        print("detection worked. Detection working != measurements being right.")

    fn = f"diag_A_default_{ts}.png"
    cv2.imwrite(fn, frame_def)
    ok_a = try_detect(cv2.cvtColor(frame_def, cv2.COLOR_BGR2GRAY),
                      f"A: raw frame at default {def_w}x{def_h} -> {fn}")

    # ---- Test B: calibration resolution, raw ----
    cap = cv2.VideoCapture(args.camera, cv2.CAP_DSHOW)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, calib_w)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, calib_h)
    time.sleep(2.0)
    frame_cal = grab(cap)
    got_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    got_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()

    print(f"\nRequested {calib_w}x{calib_h}, camera delivered {got_w}x{got_h}")
    if frame_cal is None:
        print("Could not grab frame at calibration resolution")
        return

    fn = f"diag_B_calibres_{ts}.png"
    cv2.imwrite(fn, frame_cal)
    ok_b = try_detect(cv2.cvtColor(frame_cal, cv2.COLOR_BGR2GRAY),
                      f"B: raw frame at {got_w}x{got_h} -> {fn}")

    # ---- Test C: undistorted alpha=1 (old-code style, no crop) ----
    h, w = frame_cal.shape[:2]
    new_mtx1, _ = cv2.getOptimalNewCameraMatrix(mtx, dist, (w, h), 1, (w, h))
    und1 = cv2.undistort(frame_cal, mtx, dist, None, new_mtx1)
    fn = f"diag_C_alpha1_{ts}.png"
    cv2.imwrite(fn, und1)
    ok_c = try_detect(cv2.cvtColor(und1, cv2.COLOR_BGR2GRAY),
                      f"C: undistorted alpha=1 (old style) -> {fn}")

    # ---- Test D: undistorted alpha=0 (new-code style, cropped) ----
    new_mtx0, _ = cv2.getOptimalNewCameraMatrix(mtx, dist, (w, h), 0, (w, h))
    und0 = cv2.undistort(frame_cal, mtx, dist, None, new_mtx0)
    fn = f"diag_D_alpha0_{ts}.png"
    cv2.imwrite(fn, und0)
    ok_d = try_detect(cv2.cvtColor(und0, cv2.COLOR_BGR2GRAY),
                      f"D: undistorted alpha=0 (new style) -> {fn}")

    # ---- Verdict ----
    print("\n" + "=" * 60)
    print("VERDICT:")
    if ok_d:
        print("  Detection WORKS in the exact configuration the new code uses.")
        print("  -> The problem is elsewhere (window focus when pressing 'b'?,")
        print("     lighting changed?, board moved?). Run live_measure.py again.")
    elif ok_b and not ok_d:
        print("  Board visible at calib resolution but LOST after undistortion crop")
        print("  -> alpha=0 crop is clipping the board. Move the board a few cm")
        print("     toward the image center, or we relax alpha.")
    elif ok_a and not ok_b:
        print("  Board visible at default res but NOT at calibration resolution")
        print("  -> the camera changes field of view / image quality between modes.")
        print("     Compare diag_A and diag_B images side by side.")
    elif not ok_a:
        print("  Board not detected even at default resolution in this script")
        print("  -> lighting/positioning changed vs the old working setup.")
        print("     Look at diag_A png: is the whole board visible and sharp?")
    print("Send all diag_*.png files + this printout for review.")


if __name__ == "__main__":
    main()
