"""
Generic Object Size Checker (OpenCV)
-------------------------------------
Workflow:
  1. Place ONLY the reference object under the top camera. Press 'r'.
     -> Script detects it, you type its real-world width (e.g. in cm).
  2. Add the second (unknown) object next to it, WITHOUT moving the reference.
     Press 'm'.
     -> Script re-detects the reference in this frame (matched by its
        remembered position) to get an accurate pixels-per-metric ratio,
        then measures every other object in the frame using that ratio.
  3. Press 'q' to quit.

Controls:
  r -> capture/calibrate reference object
  m -> capture measurement frame (reference + unknown objects)
  q -> quit

Notes:
  - Works best on a plain, high-contrast background (e.g. white sheet
    on a dark table, or vice versa).
  - Camera must stay fixed (top-down) between the 'r' and 'm' captures.
  - Objects must not touch/overlap each other in the frame.
"""

import cv2
import numpy as np
from scipy.spatial import distance as dist

# ----------------------------- Tunables ----------------------------- #
CAMERA_INDEX = 0          # change if you have multiple cameras
MIN_CONTOUR_AREA = 1000   # ignore noise/specks smaller than this (pixels^2)
CANNY_LOW, CANNY_HIGH = 50, 100
GAUSSIAN_KSIZE = (7, 7)
DILATE_ITER, ERODE_ITER = 1, 1
# ---------------------------------------------------------------------- #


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


def find_contours(frame):
    """Preprocess a frame and return sorted contours (left-to-right)."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, GAUSSIAN_KSIZE, 0)
    edged = cv2.Canny(blurred, CANNY_LOW, CANNY_HIGH)
    edged = cv2.dilate(edged, None, iterations=DILATE_ITER)
    edged = cv2.erode(edged, None, iterations=ERODE_ITER)

    cnts, _ = cv2.findContours(edged.copy(), cv2.RETR_EXTERNAL,
                                cv2.CHAIN_APPROX_SIMPLE)
    cnts = [c for c in cnts if cv2.contourArea(c) > MIN_CONTOUR_AREA]

    if not cnts:
        return []

    # sort left-to-right by bounding box x-coordinate
    bounding_boxes = [cv2.boundingRect(c) for c in cnts]
    cnts = [c for _, c in sorted(zip(bounding_boxes, cnts), key=lambda b: b[0][0])]
    return cnts


def contour_box_and_dims(c):
    """Return (box_points_ordered, centroid, pixel_width, pixel_height)."""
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


def draw_box(frame, box, label, color=(0, 255, 0)):
    box_int = box.astype("int")
    cv2.drawContours(frame, [box_int], -1, color, 2)
    for (x, y) in box_int:
        cv2.circle(frame, (int(x), int(y)), 4, (0, 0, 255), -1)
    x, y = box_int[0]
    cv2.putText(frame, label, (int(x), int(y) - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)


def main():
    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        print("ERROR: Could not open camera index", CAMERA_INDEX)
        return

    reference_centroid = None
    reference_real_width = None   # in whatever unit you type (cm, mm, in...)
    unit_label = "units"

    print("\nControls: [r] calibrate reference  |  [m] measure  |  [q] quit\n")

    while True:
        ok, frame = cap.read()
        if not ok:
            print("ERROR: Could not read frame from camera.")
            break

        display = frame.copy()
        cv2.putText(display, "r: set reference | m: measure | q: quit",
                    (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
        if reference_real_width is not None:
            cv2.putText(display, f"Reference set: {reference_real_width} {unit_label}",
                        (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)

        cv2.imshow("Object Size Checker", display)
        key = cv2.waitKey(1) & 0xFF

        if key == ord('q'):
            break

        elif key == ord('r'):
            cnts = find_contours(frame)
            if len(cnts) != 1:
                print(f"Expected exactly ONE object for calibration, found {len(cnts)}. "
                      f"Make sure only the reference object is in frame.")
                continue

            box, centroid, pixel_w, pixel_h = contour_box_and_dims(cnts[0])
            print(f"Reference object detected. Pixel width x height: "
                  f"{pixel_w:.1f} x {pixel_h:.1f} px")

            try:
                real_width = float(input("Enter the reference object's REAL width "
                                          "(the shorter/known side, e.g. in cm): ").strip())
            except ValueError:
                print("Invalid number, calibration cancelled.")
                continue

            unit_label = input("Unit label (e.g. cm, mm, in) [default: cm]: ").strip() or "cm"

            reference_centroid = centroid
            reference_real_width = real_width

            preview = frame.copy()
            draw_box(preview, box, f"REF: {real_width} {unit_label}")
            cv2.imshow("Calibration Result", preview)
            print("Calibration saved. You can now add the second object and press 'm'.\n")

        elif key == ord('m'):
            if reference_real_width is None or reference_centroid is None:
                print("No reference set yet. Press 'r' first.")
                continue

            cnts = find_contours(frame)
            if len(cnts) < 2:
                print(f"Expected at least 2 objects (reference + unknown), found {len(cnts)}.")
                continue

            # find the contour closest to the remembered reference centroid
            best_idx, best_dist = None, float("inf")
            info = []
            for i, c in enumerate(cnts):
                box, centroid, pixel_w, pixel_h = contour_box_and_dims(c)
                info.append((box, centroid, pixel_w, pixel_h))
                d = dist.euclidean(centroid, reference_centroid)
                if d < best_dist:
                    best_dist = d
                    best_idx = i

            ref_box, ref_centroid, ref_pixel_w, ref_pixel_h = info[best_idx]
            # use the longer of width/height as the "known" reference dimension,
            # matching whichever side is more stable; here we just use pixel_w
            pixels_per_metric = ref_pixel_w / reference_real_width

            result = frame.copy()
            draw_box(result, ref_box, f"REF: {reference_real_width} {unit_label}", (0, 255, 0))

            print("\n--- Measurement Results ---")
            for i, (box, centroid, pixel_w, pixel_h) in enumerate(info):
                if i == best_idx:
                    continue
                real_w = pixel_w / pixels_per_metric
                real_h = pixel_h / pixels_per_metric
                label = f"{real_w:.2f} x {real_h:.2f} {unit_label}"
                draw_box(result, box, label, (0, 140, 255))
                print(f"Object {i}: width={real_w:.2f} {unit_label}, "
                      f"height={real_h:.2f} {unit_label}")
            print("----------------------------\n")

            cv2.imshow("Measurement Result", result)

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
