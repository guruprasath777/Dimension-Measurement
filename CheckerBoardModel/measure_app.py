"""
Single-window measurement app: camera view + mask view + all controls
in one place. Wraps the measurement pipeline from live_measure.py.

Requires:  pip install pillow
Must sit in the SAME FOLDER as live_measure.py (it imports the pipeline
functions from there -- one source of truth, no duplicated logic).

Usage:
    python measure_app.py --calib camera_calib.json --camera 2 --part-height 30
    python measure_app.py ... --keep-auto        (skip exposure/focus lock)

Workflow buttons (keyboard shortcuts still work):
    [Capture Board  (B)]  empty checkerboard in view -> homography + pose + background
    [Grab Background (G)] after sliding the plain sheet over the board
    [Save Snapshot  (S)]  writes measurement_<timestamp>.json
"""

import argparse
import json
import time
import tkinter as tk
from tkinter import ttk, messagebox

import cv2
import numpy as np

try:
    from PIL import Image, ImageTk
except ImportError:
    raise SystemExit("Pillow is required for the UI:  pip install pillow")

# Reuse the exact measurement pipeline -- single source of truth
from live_measure import (
    load_calibration,
    open_camera,
    build_undistort_maps,
    detect_board,
    analyze_object,
)

PANEL_W = 560  # display width of each video panel (px)


class MeasureApp:
    def __init__(self, root, args):
        self.root = root
        root.title("E16 Vision Measurement -- Top Camera")

        # ---- Camera + calibration ----
        mtx, dist, calib_size = load_calibration(args.calib)
        try:
            self.cap = open_camera(args.camera, calib_size,
                                   args.exposure, args.keep_auto)
        except RuntimeError as e:
            messagebox.showerror("Camera error", str(e))
            raise SystemExit(1)
        self.map1, self.map2, self.new_mtx = build_undistort_maps(mtx, dist, calib_size)

        self.background = None
        self.homography = None
        self.cam_center = None
        self.last_measurements = {}
        self.frame = None
        self.last_mask = None

        # ---- Layout ----
        # Row 0: two video panels | Row 1: controls | Row 2: status bar
        video_row = ttk.Frame(root)
        video_row.grid(row=0, column=0, padx=8, pady=8, sticky="nsew")

        left = ttk.LabelFrame(video_row, text="Camera")
        left.grid(row=0, column=0, padx=4)
        self.cam_label = tk.Label(left)
        self.cam_label.pack()

        right = ttk.LabelFrame(video_row, text="Mask")
        right.grid(row=0, column=1, padx=4)
        self.mask_label = tk.Label(right)
        self.mask_label.pack()

        ctrl_row = ttk.Frame(root)
        ctrl_row.grid(row=1, column=0, padx=8, pady=4, sticky="ew")

        # -- Sliders (left block) --
        sliders = ttk.LabelFrame(ctrl_row, text="Detection tuning")
        sliders.grid(row=0, column=0, padx=4, sticky="n")

        self.s_threshold = self._slider(sliders, "Threshold", 1, 150, 30, 0)
        self.s_minarea = self._slider(sliders, "Min area (px)", 50, 5000, 400, 1)
        self.s_circ = self._slider(sliders, "Circularity x100", 30, 100, 75, 2)
        self.s_parth = self._slider(sliders, "Part height (mm)",
                                    0, 200, int(args.part_height), 3)
        self.s_close = self._slider(sliders, "Close kernel", 1, 25, 5, 4)
        self.s_gap = self._slider(sliders, "Gap fill (px)", 0, 3000, 300, 5)
        self.v_surface = tk.BooleanVar(value=False)
        ttk.Checkbutton(sliders, text="Detect surface circles (watch face etc.)",
                        variable=self.v_surface).grid(row=6, column=0,
                        columnspan=3, sticky="w", padx=6, pady=4)
        self.v_shadow = tk.BooleanVar(value=True)
        ttk.Checkbutton(sliders, text="Filter shadows",
                        variable=self.v_shadow).grid(row=7, column=0,
                        columnspan=3, sticky="w", padx=6, pady=2)

        # -- Buttons (middle block) --
        buttons = ttk.LabelFrame(ctrl_row, text="Session")
        buttons.grid(row=0, column=1, padx=10, sticky="n")

        ttk.Button(buttons, text="Capture Board  (B)",
                   command=self.capture_board).pack(fill="x", pady=3, padx=6)
        ttk.Button(buttons, text="Grab Background  (G)",
                   command=self.grab_background).pack(fill="x", pady=3, padx=6)
        ttk.Button(buttons, text="Save Snapshot  (S)",
                   command=self.save_snapshot).pack(fill="x", pady=3, padx=6)
        ttk.Button(buttons, text="Save Debug Images  (D)",
                   command=self.save_debug).pack(fill="x", pady=3, padx=6)
        ttk.Button(buttons, text="Quit  (Q)",
                   command=self.quit).pack(fill="x", pady=(12, 3), padx=6)

        self.session_var = tk.StringVar(value="No board captured yet")
        ttk.Label(buttons, textvariable=self.session_var,
                  wraplength=170).pack(pady=6, padx=6)

        # -- Live readout (right block) --
        readout = ttk.LabelFrame(ctrl_row, text="Measurements")
        readout.grid(row=0, column=2, padx=4, sticky="n")
        self.readout_text = tk.Text(readout, width=42, height=12,
                                    state="disabled", font=("Consolas", 9))
        self.readout_text.pack(padx=4, pady=4)

        # -- Status bar --
        self.status_var = tk.StringVar(
            value="Step 1: place EMPTY checkerboard in view, click 'Capture Board'")
        ttk.Label(root, textvariable=self.status_var, relief="sunken",
                  anchor="w").grid(row=2, column=0, sticky="ew", padx=8, pady=(0, 6))

        # Keyboard shortcuts
        root.bind("<b>", lambda e: self.capture_board())
        root.bind("<g>", lambda e: self.grab_background())
        root.bind("<s>", lambda e: self.save_snapshot())
        root.bind("<d>", lambda e: self.save_debug())
        root.bind("<q>", lambda e: self.quit())
        root.protocol("WM_DELETE_WINDOW", self.quit)

        self._tick()

    # ------------------------------------------------------------------
    def _slider(self, parent, label, lo, hi, init, row):
        ttk.Label(parent, text=label).grid(row=row, column=0, sticky="w",
                                           padx=6, pady=2)
        var = tk.IntVar(value=init)
        scale = ttk.Scale(parent, from_=lo, to=hi, orient="horizontal",
                          length=200,
                          command=lambda v, vr=var: vr.set(int(float(v))))
        scale.set(init)
        scale.grid(row=row, column=1, padx=4, pady=2)
        val_lbl = ttk.Label(parent, width=5)
        val_lbl.grid(row=row, column=2, padx=2)

        def update_lbl(*_):
            val_lbl.config(text=str(var.get()))
        var.trace_add("write", update_lbl)
        update_lbl()
        return var

    def set_status(self, msg):
        self.status_var.set(msg)

    # ------------------------------------------------------------------
    def capture_board(self):
        if self.frame is None:
            return
        gray = cv2.cvtColor(self.frame, cv2.COLOR_BGR2GRAY)
        H, C = detect_board(gray, self.new_mtx)
        if H is None:
            self.set_status("Board NOT detected -- see terminal for the saved "
                            "diagnostic frame and hints.")
            return
        self.homography, self.cam_center = H, C
        self.background = self.frame.copy()
        if C is not None:
            self.session_var.set(f"Board captured\nCamera height: {abs(C[2]):.0f} mm\n"
                                 f"Parallax correction: ON")
            self.set_status("Step 2: slide the PLAIN SHEET over the board "
                            "(don't move board/camera), then 'Grab Background'")
        else:
            self.session_var.set("Board captured\n(pose failed -- parallax OFF)")
            self.set_status("Board captured. Grab background next.")

    def grab_background(self):
        if self.homography is None:
            self.set_status("Capture the board first.")
            return
        if self.frame is None:
            return
        self.background = self.frame.copy()
        self.set_status("Step 3: place the part and tune sliders until the mask "
                        "silhouette is solid.")

    def save_snapshot(self):
        if not self.last_measurements:
            self.set_status("Nothing to save yet.")
            return
        fname = f"measurement_{int(time.time())}.json"
        with open(fname, "w") as f:
            json.dump(self.last_measurements, f, indent=2)
        self.set_status(f"Saved {fname}")

    def save_debug(self):
        """Dump frame / background / diff / mask PNGs for troubleshooting."""
        if self.frame is None:
            return
        ts = int(time.time())
        cv2.imwrite(f"debug_frame_{ts}.png", self.frame)
        if self.background is not None:
            cv2.imwrite(f"debug_background_{ts}.png", self.background)
            diff = cv2.absdiff(self.frame, self.background).max(axis=2)
            cv2.imwrite(f"debug_diff_{ts}.png", diff)
        if self.last_mask is not None:
            cv2.imwrite(f"debug_mask_{ts}.png", self.last_mask)
        self.set_status(f"Debug images saved: debug_*_{ts}.png -- "
                        f"share these for troubleshooting")

    def quit(self):
        try:
            self.cap.release()
        finally:
            self.root.destroy()

    # ------------------------------------------------------------------
    def _show(self, label, bgr):
        h, w = bgr.shape[:2]
        scale = PANEL_W / w
        disp = cv2.resize(bgr, (PANEL_W, int(h * scale)))
        rgb = cv2.cvtColor(disp, cv2.COLOR_BGR2RGB)
        img = ImageTk.PhotoImage(Image.fromarray(rgb))
        label.configure(image=img)
        label.image = img  # keep reference

    def _update_readout(self, m):
        lines = []
        for i, c in enumerate(m.get("circles", [])):
            kind = ("SURF  " if c.get("is_surface")
                    else "HOLE  " if c["is_hole"] else "CIRCLE")
            line = f"{kind} {i}:  D = {c['diameter_mm']:7.2f} mm"
            if c.get("roundness_status"):
                line += f"   [{c['roundness_status']}, oval={c['ovality_mm']:.3f}mm]"
            lines.append(line)
        for d in m.get("distances_between_circles_mm", []):
            lines.append(f"center {d['from']}-{d['to']}:  "
                         f"{d['distance_mm']:7.2f} mm")
        op = m.get("outer_part")
        if op:
            lines.append(f"part:  L = {op['length_mm']:.2f}  "
                         f"W = {op['width_mm']:.2f} mm")
        if m.get("length_along_axis_mm"):
            lines.append(f"axis length: {m['length_along_axis_mm']:.2f} mm")
        for cs in m.get("cross_sections", []):
            tag = "midspan" if cs["station_pct"] == 50 else f"{cs['station_pct']}%"
            lines.append(f"width @ {tag}:  {cs['width_mm']:.2f} mm")
        if not lines:
            lines = ["(no features detected)"]
        self.readout_text.config(state="normal")
        self.readout_text.delete("1.0", "end")
        self.readout_text.insert("1.0", "\n".join(lines))
        self.readout_text.config(state="disabled")

    def _tick(self):
        ret, raw = self.cap.read()
        if ret:
            self.frame = cv2.remap(raw, self.map1, self.map2, cv2.INTER_LINEAR)

            if self.background is None or self.homography is None:
                display = self.frame.copy()
                cv2.putText(display, "Capture Board first", (20, 34),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
                mask_disp = np.zeros_like(display)
            else:
                display, mask, self.last_measurements = analyze_object(
                    self.frame, self.background, self.homography,
                    self.cam_center, float(self.s_parth.get()),
                    self.s_threshold.get(), self.s_minarea.get(),
                    self.s_circ.get() / 100.0, self.s_close.get(),
                    self.s_gap.get(), self.v_surface.get(),
                    self.v_shadow.get(),
                )
                self.last_mask = mask
                mask_disp = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
                self._update_readout(self.last_measurements)

            self._show(self.cam_label, display)
            self._show(self.mask_label, mask_disp)

        self.root.after(30, self._tick)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--calib", default="camera_calib.json")
    ap.add_argument("--camera", type=int, default=2)
    ap.add_argument("--part-height", type=float, default=0.0)
    ap.add_argument("--exposure", type=float, default=None)
    ap.add_argument("--keep-auto", action="store_true")
    args = ap.parse_args()

    root = tk.Tk()
    MeasureApp(root, args)
    root.mainloop()


if __name__ == "__main__":
    main()
