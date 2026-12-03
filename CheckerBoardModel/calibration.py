"""
Camera calibration using checkerboard images.

Usage:
    python calibration.py --images CheckerBoardImages --output camera_calib.json

Expects a folder of .jpg images, all of the same 6x8-square (25mm) checkerboard,
captured from different angles/positions with the same camera.

Outputs a JSON file containing:
    - camera_matrix       (3x3 intrinsic matrix)
    - dist_coeffs         (distortion coefficients)
    - reprojection_error  (RMS error in pixels -- lower is better, <0.5 is great, <1.0 is good)
    - image_size           (width, height) used for calibration
"""

import argparse
import glob
import json
import os

import cv2
import numpy as np

# ---- Checkerboard spec (confirmed by ruler measurement) ----
CHECKERBOARD = (5, 7)   # internal corners: (rows-1, cols-1) for a 6x8 square board
SQUARE_SIZE_MM = 25.0   # confirmed measured square size


def calibrate(images_dir: str, output_path: str, show_debug: bool = False):
    # Prepare the "object points" -- the real-world 3D coordinates of each
    # internal corner, assuming the board lies flat on Z=0. Since the board
    # is a rigid known geometry, the same object_points apply to every image.
    objp = np.zeros((CHECKERBOARD[0] * CHECKERBOARD[1], 3), np.float32)
    objp[:, :2] = np.mgrid[0:CHECKERBOARD[0], 0:CHECKERBOARD[1]].T.reshape(-1, 2)
    objp *= SQUARE_SIZE_MM

    objpoints = []  # 3D points in real-world space, per successful image
    imgpoints = []  # 2D points in image plane, per successful image

    patterns = ["*.jpg", "*.JPG", "*.jpeg", "*.JPEG", "*.png", "*.PNG"]
    image_paths = []
    for pattern in patterns:
        image_paths.extend(glob.glob(os.path.join(images_dir, pattern)))
    image_paths = sorted(set(image_paths))

    if not image_paths:
        raise FileNotFoundError(f"No image files (.jpg/.jpeg/.png) found in '{images_dir}'")

    print(f"Found {len(image_paths)} images in '{images_dir}'")

    image_size = None
    used = 0

    # Sub-pixel corner refinement termination criteria
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)

    for path in image_paths:
        img = cv2.imread(path)
        if img is None:
            print(f"  [skip] Could not read {path}")
            continue

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        if image_size is None:
            image_size = (gray.shape[1], gray.shape[0])  # (width, height)

        found, corners = cv2.findChessboardCorners(
            gray, CHECKERBOARD,
            flags=cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE
        )

        if not found:
            print(f"  [skip] Checkerboard NOT found in {os.path.basename(path)}")
            continue

        # Refine corner locations to sub-pixel accuracy
        corners_refined = cv2.cornerSubPix(
            gray, corners, (11, 11), (-1, -1), criteria
        )

        objpoints.append(objp)
        imgpoints.append(corners_refined)
        used += 1
        print(f"  [ok]   Checkerboard found in {os.path.basename(path)}")

        if show_debug:
            debug_img = cv2.drawChessboardCorners(img.copy(), CHECKERBOARD, corners_refined, found)
            debug_path = os.path.join(images_dir, f"debug_{os.path.basename(path)}")
            cv2.imwrite(debug_path, debug_img)

    if used < 5:
        raise RuntimeError(
            f"Only {used} usable images found. Need at least 5-10 good detections "
            f"for a reliable calibration. Check lighting/focus/flatness of the board."
        )

    print(f"\nUsing {used}/{len(image_paths)} images for calibration...")

    ret, camera_matrix, dist_coeffs, rvecs, tvecs = cv2.calibrateCamera(
        objpoints, imgpoints, image_size, None, None
    )

    # 'ret' from calibrateCamera IS the RMS reprojection error in pixels.
    # (The previous manual loop computed a per-image mean of L2 norms, which
    # understates the error vs true RMS -- use the solver's own value.)
    mean_error = float(ret)

    result = {
        "camera_matrix": camera_matrix.tolist(),
        "dist_coeffs": dist_coeffs.tolist(),
        "reprojection_error_px": float(mean_error),
        "image_size": image_size,
        "square_size_mm": SQUARE_SIZE_MM,
        "checkerboard_internal_corners": CHECKERBOARD,
        "images_used": used,
        "images_total": len(image_paths),
    }

    with open(output_path, "w") as f:
        json.dump(result, f, indent=2)

    print(f"\nCalibration complete.")
    print(f"  RMS reprojection error: {mean_error:.4f} px "
          f"({'excellent' if mean_error < 0.5 else 'good' if mean_error < 1.0 else 'check setup - high error'})")
    print(f"  Saved to: {output_path}")

    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Calibrate a single camera using checkerboard images.")
    parser.add_argument("--images", default="CheckerBoardImages", help="Folder containing .jpg checkerboard images")
    parser.add_argument("--output", default="camera_calib.json", help="Output JSON file path")
    parser.add_argument("--debug", action="store_true", help="Save debug images with detected corners drawn")
    args = parser.parse_args()

    calibrate(args.images, args.output, show_debug=args.debug)
