"""
test_synthetic.py -- validates detect logic against images with KNOWN
ground truth (we drew them, so we know the exact right answer). This is
the fastest way to catch math/logic bugs, independent of camera, lighting,
or having the real part -- run this any time core.py changes.

Simulates: a scale (two tick marks a known px distance apart) + a bore
circle of a known px radius, both in the same synthetic frame, at a chosen
zoom level -- exactly the "scale in frame handles zoom" setup discussed.
"""

import cv2
import numpy as np
import core


def make_synthetic_frame(width=1000, height=800,
                          bore_center=(500, 400), bore_radius_px=180,
                          boss_rect=None,  # (cx, cy, w, h, angle_deg) or None
                          scale_p1=(60, 700), scale_p2=(260, 700),
                          noise=6, blur=1):
    """Draws a dark background, a lighter bore ring, an optional boss
    rectangle, and a two-tick scale -- then adds a bit of noise/blur so
    it's not a trivial pixel-perfect edge (closer to a real camera frame)."""
    img = np.full((height, width, 3), 60, dtype=np.uint8)  # dark "part" background

    # bore: draw as a bright ring (simulating the machined bore's edge
    # catching light) around a darker hole
    cv2.circle(img, bore_center, bore_radius_px, (200, 200, 200), 4)
    cv2.circle(img, bore_center, bore_radius_px - 8, (20, 20, 20), -1)

    if boss_rect is not None:
        cx, cy, w, h, angle = boss_rect
        rect = ((cx, cy), (w, h), angle)
        box = cv2.boxPoints(rect)
        box = np.intp(box)
        cv2.drawContours(img, [box], 0, (150, 150, 150), -1)

    # scale: two tick marks + a line between them (like a ruler segment)
    cv2.line(img, scale_p1, scale_p2, (220, 220, 220), 2)
    cv2.line(img, (scale_p1[0], scale_p1[1] - 10), (scale_p1[0], scale_p1[1] + 10), (220, 220, 220), 2)
    cv2.line(img, (scale_p2[0], scale_p2[1] - 10), (scale_p2[0], scale_p2[1] + 10), (220, 220, 220), 2)

    if noise:
        n = np.random.randint(-noise, noise + 1, img.shape, dtype=np.int16)
        img = np.clip(img.astype(np.int16) + n, 0, 255).astype(np.uint8)
    if blur:
        img = cv2.GaussianBlur(img, (blur * 2 + 1, blur * 2 + 1), 0)

    return img


def run_case(name, known_mm, expected_diameter_mm, **frame_kwargs):
    frame = make_synthetic_frame(**frame_kwargs)
    cfg = core.load_config("config.json")

    px_per_mm = core.px_per_mm_from_points(frame_kwargs["scale_p1"], frame_kwargs["scale_p2"], known_mm)

    circle = core.find_bore_circle(frame, cfg,
                                    expected_radius_px=frame_kwargs["bore_radius_px"] * 1.05)
    assert circle is not None, f"[{name}] FAILED: no circle detected at all"

    measured_diameter_mm = 2 * circle["radius_px"] / px_per_mm
    err = abs(measured_diameter_mm - expected_diameter_mm)
    err_pct = 100 * err / expected_diameter_mm

    status = "PASS" if err_pct < 1.5 else "FAIL"
    print(f"[{name}] method={circle.get('method')} "
          f"expected={expected_diameter_mm:.2f}mm measured={measured_diameter_mm:.2f}mm "
          f"error={err:.3f}mm ({err_pct:.2f}%) -> {status}")

    annotated = frame.copy()
    core.annotate_circle(annotated, circle, name)
    cv2.imwrite(f"results/synthetic_{name}.jpg", annotated)
    return status == "PASS"


if __name__ == "__main__":
    import os
    os.makedirs("results", exist_ok=True)

    results = []

    # Case 1: bore B-like -- known scale 200mm, bore radius chosen so
    # diameter works out to ~71.9mm given the px/mm ratio.
    # scale spans 200px -> known_mm=20 => px_per_mm = 10
    # want diameter 71.9mm -> radius_px = 71.9/2 * 10 = 359.5
    results.append(run_case(
        "bore_B_like", known_mm=20, expected_diameter_mm=71.9,
        width=1200, height=1000, bore_center=(650, 450), bore_radius_px=360,
        boss_rect=(950, 450, 140, 260, 10),
        scale_p1=(60, 900), scale_p2=(260, 900),
    ))

    # Case 2: bore A-like, different zoom level (px/mm ratio doubled) to
    # prove the self-calibration handles zoom changes correctly.
    # scale spans 200px again but known_mm=10 this time -> px_per_mm = 20
    # want diameter 64mm -> radius_px = 32*20 = 640
    results.append(run_case(
        "bore_A_like", known_mm=10, expected_diameter_mm=64.0,
        width=1600, height=1400, bore_center=(800, 700), bore_radius_px=640,
        scale_p1=(60, 1300), scale_p2=(260, 1300),
    ))

    # Case 3: same bore, zoomed WAY out (small in frame) -- stress test that
    # self-calibration still recovers the right mm value regardless of zoom.
    # px_per_mm here is much smaller (scale itself is shrunk too).
    results.append(run_case(
        "bore_B_zoomed_out", known_mm=20, expected_diameter_mm=71.9,
        width=1200, height=1000, bore_center=(600, 400), bore_radius_px=90,
        scale_p1=(60, 850), scale_p2=(110, 850),  # 50px for 20mm -> px_per_mm=2.5
    ))

    print()
    if all(results):
        print(f"ALL {len(results)} SYNTHETIC TESTS PASSED")
    else:
        print(f"{sum(results)}/{len(results)} PASSED -- check results/synthetic_*.jpg")
