"""
inspector.py -- beta CLI for the bore/boss inspection pipeline.

BETA GOAL: let you test the full measurement pipeline against static
photos (no camera/live-video needed yet), using the exact same core.py
functions the live-video version will use later.

USAGE

  Auto everything, calibration supplied on the command line
  (use this once you have real photos with a ruler in frame):

    python inspector.py --image samples/boreB.jpg --step boreB \\
        --calib-p1 120,340 --calib-p2 560,345 --calib-mm 50

  Interactive calibration (click 2 points on the ruler in a popup window
  -- only works when you run this locally with a display, not here):

    python inspector.py --image samples/boreB.jpg --step boreB --calib-interactive

  Skip calibration and just test detection (reports pixel radius only,
  no mm conversion / pass-fail) -- useful for sanity-checking that the
  circle-fit and boss-fit are finding the right features before you
  bother with a ruler:

    python inspector.py --image samples/boreB.jpg --step boreB --no-calib

STEPS

  boreB   -- detects bore B + boss (capture 1 in the workflow)
  boreA   -- detects bore A only (capture 2)
"""

import argparse
import json
import os
import sys

import cv2
import numpy as np

import core


def parse_point(s):
    x, y = s.split(",")
    return (float(x), float(y))


def interactive_click_points(frame, n, prompt, window_name="click"):
    """Generic click-N-points helper, used for the manual circle fallback.
    Needs a display -- won't work headless."""
    points = []
    display = frame.copy()

    def on_click(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and len(points) < n:
            points.append((x, y))
            cv2.circle(display, (x, y), 5, (0, 0, 255), -1)
            cv2.imshow(window_name, display)

    cv2.imshow(window_name, display)
    cv2.setMouseCallback(window_name, on_click)
    print(prompt)
    cv2.waitKey(0)
    cv2.destroyWindow(window_name)

    if len(points) != n:
        raise RuntimeError(f"needed {n} points, got {len(points)}")
    return points


def run(args):
    cfg = core.load_config(args.config)

    frame = cv2.imread(args.image)
    if frame is None:
        print(f"ERROR: could not read image at {args.image}")
        sys.exit(1)

    annotated = frame.copy()
    result = {"step": args.step, "image": args.image}

    # ---------------- calibration ----------------
    px_per_mm = None
    if args.no_calib:
        pass
    elif args.calib_interactive:
        px_per_mm, pts = core.interactive_calibrate(frame, args.calib_mm)
        result["calibration"] = {"px_per_mm": px_per_mm, "points": pts, "known_mm": args.calib_mm}
    elif args.calib_p1 and args.calib_p2:
        p1 = parse_point(args.calib_p1)
        p2 = parse_point(args.calib_p2)
        px_per_mm = core.px_per_mm_from_points(p1, p2, args.calib_mm)
        result["calibration"] = {"px_per_mm": px_per_mm, "points": [p1, p2], "known_mm": args.calib_mm}
        cv2.line(annotated, tuple(map(int, p1)), tuple(map(int, p2)), (0, 200, 255), 2)
    else:
        print("No calibration given -- use --calib-p1/--calib-p2/--calib-mm, "
              "--calib-interactive, or --no-calib to skip. Continuing without calibration.")

    # manual override, either 3 pts on the command line or clicked live
    manual_pts = None
    if args.manual_circle:
        manual_pts = [parse_point(p) for p in args.manual_circle.split(";")]
        if len(manual_pts) != 3:
            print("ERROR: --manual-circle needs exactly 3 points, e.g. "
                  "'100,200;300,150;250,400'")
            sys.exit(1)
    elif args.manual_circle_interactive:
        manual_pts = interactive_click_points(frame, 3,
            "Click 3 points on the bore edge, then press any key")

    def get_circle():
        if manual_pts is not None:
            cx, cy, r = core.manual_circle_3pts(manual_pts)
            return {"cx": cx, "cy": cy, "radius_px": r, "circularity": None, "manual": True}
        return core.find_bore_circle(frame, cfg)

    # ---------------- bore B + boss ----------------
    if args.step == "boreB":
        circle = get_circle()
        if circle is None:
            result["bore_B"] = {"detected": False}
            print("Bore B: NOT DETECTED -- try adjusting canny thresholds in config.json, "
                  "or use --no-calib to check auto-detect in isolation.")
        else:
            core.annotate_circle(annotated, circle, "Bore B")
            entry = {"detected": True, "radius_px": circle["radius_px"],
                      "circularity": (round(circle["circularity"], 3)
                                       if circle.get("circularity") is not None else "manual"),
                      "manual": circle.get("manual", False),
                      "method": circle.get("method", "manual" if circle.get("manual") else "?")}
            if px_per_mm:
                diameter_mm = 2 * circle["radius_px"] / px_per_mm
                entry["diameter_mm"] = round(diameter_mm, 3)
                entry["tolerance_check"] = core.check_tolerance(diameter_mm, cfg["bore_B"])
            result["bore_B"] = entry

            boss = core.find_boss(frame, cfg,
                                   exclude_center=(circle["cx"], circle["cy"]),
                                   exclude_radius_px=circle["radius_px"] * 1.3)
            if boss is None:
                result["boss"] = {"detected": False}
            else:
                core.annotate_boss(annotated, boss, "Boss")
                entry_b = {"detected": True, "w_px": boss["w"], "h_px": boss["h"],
                           "angle_deg": boss["angle"]}
                if px_per_mm:
                    entry_b["w_mm"] = round(boss["w"] / px_per_mm, 3)
                    entry_b["h_mm"] = round(boss["h"] / px_per_mm, 3)
                result["boss"] = entry_b

    # ---------------- bore A ----------------
    elif args.step == "boreA":
        circle = get_circle()
        if circle is None:
            result["bore_A"] = {"detected": False}
            print("Bore A: NOT DETECTED -- try adjusting canny thresholds in config.json.")
        else:
            core.annotate_circle(annotated, circle, "Bore A")
            entry = {"detected": True, "radius_px": circle["radius_px"],
                      "circularity": (round(circle["circularity"], 3)
                                       if circle.get("circularity") is not None else "manual"),
                      "manual": circle.get("manual", False),
                      "method": circle.get("method", "manual" if circle.get("manual") else "?")}
            if px_per_mm:
                diameter_mm = 2 * circle["radius_px"] / px_per_mm
                entry["diameter_mm"] = round(diameter_mm, 3)
                entry["tolerance_check"] = core.check_tolerance(diameter_mm, cfg["bore_A"])
            result["bore_A"] = entry

    else:
        print(f"Unknown step: {args.step}")
        sys.exit(1)

    # ---------------- summary overlay + output ----------------
    lines = [f"step: {args.step}"]
    for key in ("bore_A", "bore_B", "boss"):
        if key in result:
            e = result[key]
            if not e.get("detected"):
                lines.append(f"{key}: not detected")
            elif "diameter_mm" in e:
                tc = e["tolerance_check"]
                lines.append(f"{key}: {e['diameter_mm']}mm "
                              f"[{tc['lower']}-{tc['upper']}] "
                              f"{'PASS' if tc['pass'] else 'FAIL'}")
            elif "w_mm" in e:
                lines.append(f"{key}: {e['w_mm']}x{e['h_mm']}mm")
            else:
                lines.append(f"{key}: {e.get('radius_px', '?')}px (uncalibrated)")
    core.put_result_text(annotated, lines)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    cv2.imwrite(args.out, annotated)
    result["annotated_output"] = args.out

    print(json.dumps(result, indent=2, default=str))
    print(f"\nAnnotated image saved to: {args.out}")


def main():
    p = argparse.ArgumentParser(description="Beta bore/boss inspector -- image testing mode")
    p.add_argument("--image", required=True, help="path to a still photo to test against")
    p.add_argument("--step", required=True, choices=["boreB", "boreA"])
    p.add_argument("--config", default="config.json")
    p.add_argument("--out", default="results/annotated.jpg")

    p.add_argument("--calib-p1", help="x,y pixel coords of first calibration point")
    p.add_argument("--calib-p2", help="x,y pixel coords of second calibration point")
    p.add_argument("--calib-mm", type=float, default=50.0,
                    help="real-world mm distance between calib-p1 and calib-p2")
    p.add_argument("--calib-interactive", action="store_true",
                    help="click 2 calibration points in a popup window (needs a display)")
    p.add_argument("--no-calib", action="store_true",
                    help="skip calibration, report pixel measurements only")

    p.add_argument("--manual-circle",
                    help="fallback if auto-detect picks the wrong contour: 3 edge points "
                         "as 'x1,y1;x2,y2;x3,y3'")
    p.add_argument("--manual-circle-interactive", action="store_true",
                    help="click 3 points on the bore edge in a popup window (needs a display)")

    args = p.parse_args()
    run(args)


if __name__ == "__main__":
    main()
