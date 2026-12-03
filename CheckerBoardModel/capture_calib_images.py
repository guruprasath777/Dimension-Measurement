"""
Capture checkerboard images for INTRINSIC calibration through the EXACT
pipeline the measurement apps use: cv2.VideoCapture + CAP_DSHOW + MJPG +
forced resolution + settle-then-lock focus/exposure.

WHY THIS SCRIPT EXISTS:
  Intrinsics captured any other way (the webcam's own photo app, Windows
  Camera, a phone, different resolution/crop mode, autofocus at a
  different distance) can silently differ from the live stream by a few
  percent of focal length -- which shows up as a uniform ~3px per-pair
  floor in stereo calibration that no amount of pair deletion fixes.
  Capture with THIS script, then run calibration.py on the folder.

Usage (side camera example):
    python capture_calib_images.py --camera 4 --calib camera_calib_side.json --out SideCalibImages
    python calibration.py --images SideCalibImages --output camera_calib_side.json

    (then REDO stereo_calibrate.py -- new intrinsics invalidate old extrinsics)

--calib is used ONLY to read the target resolution; its old intrinsics are
not applied to the saved images (calibration wants raw frames).

Keys (with a video window focused):
    SPACE - save current frame (board must be fully visible; script checks)
    q     - finish

Aim for 15-20 saved frames: vary board tilt (+-30 deg both axes), rotation,
and position across ALL parts of the frame including corners. Keep the
board within the depth the camera focused at during the settle phase.
"""

import argparse
import json
import os
import time

import cv2
import numpy as np

CHECKERBOARD = (5, 7)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", type=int, required=True)
    ap.add_argument("--calib", required=True,
                    help="existing calib JSON (used only for the resolution)")
    ap.add_argument("--out", required=True, help="output image folder")
    args = ap.parse_args()

    with open(args.calib) as f:
        w, h = json.load(f)["image_size"]

    os.makedirs(args.out, exist_ok=True)

    cap = cv2.VideoCapture(args.camera, cv2.CAP_DSHOW)
    if not cap.isOpened():
        raise SystemExit(f"cannot open camera {args.camera}")
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
    got = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
           int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    print(f"requested {w}x{h}, camera delivered {got[0]}x{got[1]}")
    if got != (w, h):
        raise SystemExit("resolution mismatch -- calibration must be done "
                         "at the runtime resolution")

    # settle then lock -- the SAME state the measurement apps run in
    print("letting auto-exposure/focus settle (3 s)... aim at the board "
          "at your typical working distance NOW")
    t0 = time.time()
    while time.time() - t0 < 3.0:
        cap.read()
    se = cap.get(cv2.CAP_PROP_EXPOSURE)
    sf = cap.get(cv2.CAP_PROP_FOCUS)
    cap.set(cv2.CAP_PROP_AUTOFOCUS, 0)
    cap.set(cv2.CAP_PROP_AUTO_WB, 0)
    if not cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25):
        cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0)
    if se not in (0.0, -1.0):
        cap.set(cv2.CAP_PROP_EXPOSURE, se)
    if sf not in (0.0, -1.0):
        cap.set(cv2.CAP_PROP_FOCUS, sf)
    print(f"locked at exposure={se}, focus={sf}")
    print("SPACE = save frame (board must be detected) | q = finish")

    saved = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            continue
        disp = cv2.resize(frame, (960, int(960 * frame.shape[0] / frame.shape[1])))
        cv2.putText(disp, f"saved: {saved}  (SPACE=save, q=finish)",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        cv2.imshow("capture_calib_images", disp)
        k = cv2.waitKey(1) & 0xFF
        if k == ord('q'):
            break
        if k == ord(' '):
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            found = False
            if hasattr(cv2, "findChessboardCornersSB"):
                found, _ = cv2.findChessboardCornersSB(
                    gray, CHECKERBOARD,
                    flags=cv2.CALIB_CB_EXHAUSTIVE + cv2.CALIB_CB_ACCURACY)
            if not found:
                found, _ = cv2.findChessboardCorners(
                    gray, CHECKERBOARD,
                    flags=cv2.CALIB_CB_ADAPTIVE_THRESH
                    + cv2.CALIB_CB_NORMALIZE_IMAGE)
            if not found:
                print("  board NOT fully detected -- not saved. Make sure "
                      "every square + a white margin is in frame and sharp.")
                continue
            saved += 1
            path = os.path.join(args.out, f"calib_{saved:02d}.png")
            cv2.imwrite(path, frame)
            print(f"  saved {path}")

    cap.release()
    cv2.destroyAllWindows()
    print(f"\n{saved} frames in '{args.out}'. Next:")
    print(f"  python calibration.py --images {args.out} --output {args.calib}")
    print("  then REDO stereo_calibrate.py (new intrinsics -> old extrinsics invalid)")


if __name__ == "__main__":
    main()
