"""
List available camera indices and preview each one, so you can identify
which physical camera (top or side) corresponds to which index number.

Usage:
    python list_cameras.py

For each detected camera, a window opens showing its live feed with the
index number overlaid. Press any key to move to the next camera.
Note down which index is your TOP camera and which is your SIDE camera,
then use those numbers with --top-camera / --side-camera in live_measure_dual.py
"""

import cv2

MAX_INDEX_TO_CHECK = 6  # checks indices 0 through 5

print("Scanning for available cameras...\n")

found_indices = []

for i in range(MAX_INDEX_TO_CHECK):
    cap = cv2.VideoCapture(i, cv2.CAP_DSHOW)
    if cap.isOpened():
        ret, frame = cap.read()
        if ret:
            found_indices.append(i)
            print(f"Camera index {i}: OK -- showing preview, press any key to continue...")
            cv2.putText(frame, f"CAMERA INDEX {i}", (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
            cv2.imshow(f"Camera {i}", frame)
            cv2.waitKey(0)
            cv2.destroyWindow(f"Camera {i}")
        else:
            print(f"Camera index {i}: opened but could not read frame -- skipping.")
    cap.release()

print(f"\nWorking camera indices found: {found_indices}")
print("Note which index showed your TOP view and which showed your SIDE view.")
