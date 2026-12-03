"""
Single-window UX for the dual-camera (TOP + SIDE) measurement pipeline.
Wraps live_measure_dual.py -- same source of truth, no duplicated math.

Must sit in the SAME FOLDER as live_measure_dual.py.
Requires: pip install pillow

Usage:
    python dual_measure_app.py --top-camera 2 --side-camera 4
    python dual_measure_app.py --top-camera 2 --side-camera 4 --alpha 1
    python dual_measure_app.py --top-camera 2 --side-camera 4 --keep-auto

WHY THE SIDE CAMERA LOOKED "ZOOMED IN":
    live_measure_dual.py undistorts with alpha=0 (crops to valid pixels
    only, discarding the distorted border). Your side camera has fairly
    strong distortion (k2 = -0.537 in camera_calib_side.json), so that
    crop removes a real chunk of the frame -- it looks zoomed in but is
    working as designed. Use the "View" radio buttons in this app to
    compare RAW / UNDISTORTED (alpha=1, no crop) / UNDISTORTED (alpha=0,
    cropped -- what measurements actually use) live, per camera.

Workflow:
    [Capture Boards (B)]   TOP: flat board in view. SIDE: VERTICAL board.
    [Grab Backgrounds (G)] slide plain sheet over each board.
    [Save Snapshot (S)]    writes measurement_<timestamp>.json (top+side)
"""

import argparse
import json
import time
from collections import deque
import tkinter as tk
from tkinter import ttk, messagebox

import cv2
import numpy as np

try:
    from PIL import Image, ImageTk
except ImportError:
    raise SystemExit("Pillow is required for the UI:  pip install pillow")

import os

from live_measure_dual import (
    load_calibration,
    detect_board_full,
    analyze_top,
    analyze_side,
    cross_camera_center_distance,
    render_merged_view,
)
import tolerances

PANEL_W = 560  # display width of each main camera panel (px)
PANEL_W_EXPANDED = 1100  # display width when that panel is in Full View
MASK_W = 300    # display width of the (optional, toggle-able) mask thumbnail
COMPOSITE_W = 400  # display width of the merged TOP+SIDE schematic panel
COMPOSITE_W_EXPANDED = 900  # display width when merged view is in Full View

# Simple palette so PASS/FAIL/etc are visually distinct at a glance, not
# just text you have to read carefully.
COL_BG = "#f2f2f2"
COL_PASS = "#1a7a1a"
COL_FAIL = "#c0392b"
COL_WARN = "#b9770e"
COL_MEASURED = "#666666"
COL_HEADING = "#204060"


# ---------------------------------------------------------------------------
# Camera open with MJPG forced (fixes silent res/FOV downgrade on many
# webcams that only deliver their advertised resolution via MJPG, not the
# DirectShow-default YUY2) + optional alpha for the undistort crop.
# ---------------------------------------------------------------------------

def open_camera_ux(index, calib_size, label, exposure=None, keep_auto=False):
    cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open {label} camera index {index}")

    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    w, h = calib_size
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)

    actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"{label} camera {index}: requested {w}x{h}, got {actual_w}x{actual_h}")
    if (actual_w, actual_h) != (w, h):
        cap.release()
        raise RuntimeError(
            f"{label} camera delivers {actual_w}x{actual_h} but its calibration "
            f"was done at {w}x{h}. Re-calibrate at {actual_w}x{actual_h}, or this "
            f"camera/backend can't reach that mode."
        )

    if not keep_auto:
        t0 = time.time()
        while time.time() - t0 < 3.0:
            cap.read()
        settled_exposure = cap.get(cv2.CAP_PROP_EXPOSURE)
        settled_focus = cap.get(cv2.CAP_PROP_FOCUS)
        cap.set(cv2.CAP_PROP_AUTOFOCUS, 0)
        cap.set(cv2.CAP_PROP_AUTO_WB, 0)
        if not cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25):
            cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0)
        if exposure is not None:
            cap.set(cv2.CAP_PROP_EXPOSURE, exposure)
        elif settled_exposure not in (0.0, -1.0):
            cap.set(cv2.CAP_PROP_EXPOSURE, settled_exposure)
        if settled_focus not in (0.0, -1.0):
            cap.set(cv2.CAP_PROP_FOCUS, settled_focus)
        print(f"{label} camera: locked exposure={settled_exposure}, focus={settled_focus}")

    return cap


def build_maps(mtx, dist, size, alpha):
    w, h = size
    new_mtx, _ = cv2.getOptimalNewCameraMatrix(mtx, dist, (w, h), alpha, (w, h))
    map1, map2 = cv2.initUndistortRectifyMap(mtx, dist, None, new_mtx, (w, h), cv2.CV_16SC2)
    return map1, map2, new_mtx


class CamPanel:
    """One camera's video + mask labels, its own board/background state."""

    def __init__(self, parent, title, mtx, dist, size, alpha, on_expand=None):
        self.mtx, self.dist, self.size = mtx, dist, size
        self.alpha = alpha
        self.map1, self.map2, self.new_mtx = build_maps(mtx, dist, size, alpha)
        # Measurement geometry is ALWAYS alpha=0 and never changes with the
        # View radio buttons -- fixes the bug where switching to alpha=1
        # silently ran analysis with a mismatched homography + background.
        self.mmap1, self.mmap2, self.mnew_mtx = build_maps(mtx, dist, size, 0)

        self.bg = None
        self.H = None
        self.cam_center = None  # only used by TOP
        self.pose = None        # (R, t) board->camera, for cross-cam fusion
        self.frame = None
        self.mask = None
        self.measurements = {}

        self.box = ttk.LabelFrame(parent, text=f"  {title}  ")
        self.box.pack(side="left", padx=8, pady=6, fill="both", expand=True)

        self.expand_btn = None
        if on_expand is not None:
            bar = ttk.Frame(self.box)
            bar.pack(fill="x", padx=4, pady=(2, 0))
            self.expand_btn = ttk.Button(bar, text="Full View", width=12,
                                         command=on_expand)
            self.expand_btn.pack(side="right")

        self.cam_label = tk.Label(self.box, bg="black")
        self.cam_label.pack(padx=4, pady=(4, 2))

        self.mask_frame = ttk.Frame(self.box)
        ttk.Label(self.mask_frame, text="mask", foreground=COL_MEASURED,
                 font=("Segoe UI", 8)).pack(anchor="w")
        self.mask_label = tk.Label(self.mask_frame, bg="black")
        self.mask_label.pack()
        self.mask_frame.pack(padx=4, pady=(0, 4))

    def set_mask_visible(self, visible):
        if visible:
            self.mask_frame.pack(padx=4, pady=(0, 4))
        else:
            self.mask_frame.pack_forget()

    def set_alpha(self, alpha):
        self.alpha = alpha
        self.map1, self.map2, self.new_mtx = build_maps(self.mtx, self.dist, self.size, alpha)

    def undistort(self, raw):
        return cv2.remap(raw, self.map1, self.map2, cv2.INTER_LINEAR)

    def undistort_meas(self, raw):
        """Measurement-geometry frame: always alpha=0."""
        return cv2.remap(raw, self.mmap1, self.mmap2, cv2.INTER_LINEAR)


def to_photo(bgr, target_w):
    h, w = bgr.shape[:2]
    scale = target_w / w
    disp = cv2.resize(bgr, (target_w, max(1, int(h * scale))))
    if disp.ndim == 2:
        rgb = cv2.cvtColor(disp, cv2.COLOR_GRAY2RGB)
    else:
        rgb = cv2.cvtColor(disp, cv2.COLOR_BGR2RGB)
    return ImageTk.PhotoImage(Image.fromarray(rgb))


class DualApp:
    def __init__(self, root, args):
        self.root = root
        root.title("E16 Vision Measurement -- Dual Camera")

        top_mtx, top_dist, top_size = load_calibration(args.top_calib)
        side_mtx, side_dist, side_size = load_calibration(args.side_calib)

        try:
            self.cap_top = open_camera_ux(args.top_camera, top_size, "TOP",
                                          args.top_exposure, args.keep_auto)
            self.cap_side = open_camera_ux(args.side_camera, side_size, "SIDE",
                                           args.side_exposure, args.keep_auto)
        except RuntimeError as e:
            messagebox.showerror("Camera error", str(e))
            raise SystemExit(1)

        # Stereo extrinsics for cross-camera center distance (optional).
        # RMS_GATE: a bad stereo calibration (e.g. not enough board tilt
        # variety between the two very different viewpoints) still solves
        # to SOME R/T, and every downstream distance would look like a
        # normal number, tagged and PASS/FAIL'd, with nothing on screen
        # to say it's meaningless. Refuse to trust it past this line.
        RMS_GATE_PX = 2.0
        self.stereo_R = self.stereo_T = None
        self.stereo_rms = None
        if os.path.exists(args.stereo):
            with open(args.stereo) as f:
                sd = json.load(f)
            rms = sd.get("rms_px")
            if rms is not None and rms > RMS_GATE_PX:
                print(f"REFUSING to use {args.stereo}: rms={rms:.2f}px exceeds "
                      f"the {RMS_GATE_PX}px quality gate. Cross-camera center "
                      f"distance disabled. Re-run stereo_calibrate.py with "
                      f"more pairs and more board tilt variety -- see its "
                      f"docstring.")
            else:
                self.stereo_R = np.array(sd["R"])
                self.stereo_T = np.array(sd["T"])
                self.stereo_rms = rms
                print(f"Loaded stereo extrinsics from {args.stereo} "
                      f"(rms {self.stereo_rms:.2f}px)")
        else:
            print(f"No {args.stereo} found -- cross-camera center distance "
                  f"disabled. Run stereo_calibrate.py to enable it.")
        self.cross_result = None
        # Rolling per-feature statistics for readout stabilization:
        # key -> deque of recent raw values. Sensor noise makes every raw
        # frame's contour jitter ~+-1px; showing mean +- std over a short
        # window both steadies the number and displays live repeatability.
        self.stats = {}
        self.last_composite = None

        self.view_mode = tk.StringVar(value="undistorted_cropped")  # raw | undistorted_full | undistorted_cropped
        self.alpha_map = {"undistorted_full": 1, "undistorted_cropped": 0}

        self.frozen = False
        self.frozen_disp_t = None
        self.frozen_mask_t = None
        self.frozen_disp_s = None
        self.frozen_mask_s = None

        style = ttk.Style()
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass
        root.configure(bg=COL_BG)
        root.rowconfigure(2, weight=1)
        root.columnconfigure(0, weight=1)

        # ---- Row 0: big at-a-glance result banner ----
        self.banner_var = tk.StringVar(value="Awaiting board capture...")
        self.banner = tk.Label(root, textvariable=self.banner_var,
                               font=("Segoe UI", 15, "bold"), fg="white",
                               bg="#555555", anchor="w", padx=14, pady=8)
        self.banner.grid(row=0, column=0, sticky="ew")

        # ---- Row 1: dedicated, always-on live center-distance readout --
        # this is the number you asked for: the fused 3D distance between
        # the TOP bore's center and the SIDE bore's center, updated every
        # frame. Kept separate from the pass/fail banner above so it's
        # never crowded out by whatever else is or isn't toleranced.
        self.cross_var = tk.StringVar(value="Center distance: -- (need a hole in BOTH views)")
        self.cross_label = tk.Label(root, textvariable=self.cross_var,
                                    font=("Segoe UI", 13, "bold"), fg="white",
                                    bg="#34495e", anchor="w", padx=14, pady=6)
        self.cross_label.grid(row=1, column=0, sticky="ew")

        # ---- Row 2: the two camera feeds -- the main event, gets all the
        # extra space when the window is resized/maximized ----
        video_row = ttk.Frame(root)
        video_row.grid(row=2, column=0, padx=8, pady=6, sticky="nsew")
        video_row.rowconfigure(0, weight=1)
        video_row.columnconfigure(0, weight=1)
        video_row.columnconfigure(1, weight=1)
        video_row.columnconfigure(2, weight=1)
        self.top_panel = CamPanel(video_row, "TOP camera -- X/Y (diameters, centers, L/W)",
                                  top_mtx, top_dist, top_size, 0,
                                  on_expand=lambda: self.toggle_panel_full("top"))
        self.side_panel = CamPanel(video_row, "SIDE camera -- Z (height/thickness)",
                                   side_mtx, side_dist, side_size, 0,
                                   on_expand=lambda: self.toggle_panel_full("side"))

        merged_box = ttk.LabelFrame(video_row, text="  Merged TOP + SIDE dimensions  ")
        merged_box.pack(side="left", padx=8, pady=6, fill="both", expand=True)
        merged_bar = ttk.Frame(merged_box)
        merged_bar.pack(fill="x", padx=4, pady=(2, 0))
        self.merged_expand_btn = ttk.Button(merged_bar, text="Full View", width=12,
                                            command=lambda: self.toggle_panel_full("merged"))
        self.merged_expand_btn.pack(side="right")
        self.merged_label = tk.Label(merged_box, bg="white")
        self.merged_label.pack(padx=4, pady=4)

        # ---- Per-panel "Full View" -- expand any one of the three video
        # panels to fill the whole video row, hiding the other two, without
        # touching the OS-level window fullscreen (F11) above. Same pack()
        # options for all three (side="left", fill="both", expand=True) so
        # restoring is just re-packing them in original order. ----
        self.video_row = video_row
        self.panel_widgets = {"top": self.top_panel.box, "side": self.side_panel.box,
                              "merged": merged_box}
        self.expand_buttons = {"top": self.top_panel.expand_btn,
                               "side": self.side_panel.expand_btn,
                               "merged": self.merged_expand_btn}
        self.expanded_panel = None

        # ---- Row 3: controls (tabbed, out of the way) + measurements ----
        ctrl_row = ttk.Frame(root)
        ctrl_row.grid(row=3, column=0, padx=8, pady=(0, 4), sticky="ew")
        self.ctrl_row = ctrl_row
        ctrl_row.columnconfigure(0, weight=1)
        ctrl_row.columnconfigure(1, weight=0)

        notebook = ttk.Notebook(ctrl_row)
        notebook.grid(row=0, column=0, sticky="nsew", padx=(0, 8))

        # -- Tab 1: Detection tuning --
        tuning_tab = ttk.Frame(notebook)
        notebook.add(tuning_tab, text="Detection Tuning")
        sliders = ttk.Frame(tuning_tab)
        sliders.grid(row=0, column=0, padx=8, pady=6, sticky="n")
        self.s_threshold = self._slider(sliders, "Threshold", 1, 150, 30, 0)
        self.s_minarea = self._slider(sliders, "Min area (px)", 50, 5000, 400, 1)
        self.s_circ = self._slider(sliders, "Circularity x100", 30, 100, 75, 2)
        self.s_parth = self._slider(sliders, "Part height (mm)", 0, 200, int(args.part_height), 3)
        self.s_close = self._slider(sliders, "Close kernel", 1, 25, 5, 4)
        self.s_gap = self._slider(sliders, "Gap fill (px)", 0, 3000, 300, 5)
        self.s_sidedepth = self._slider(sliders, "Side bore depth (mm)", 0, 300, 0, 6)

        opts = ttk.Frame(tuning_tab)
        opts.grid(row=0, column=1, padx=16, pady=6, sticky="n")
        ttk.Label(opts, text="Part profile", font=("Segoe UI", 9, "bold")).grid(
            row=0, column=0, sticky="w", pady=(0, 2))
        self.profile_var = tk.StringVar(value=tolerances.get_active_profile_name())
        combo = ttk.Combobox(opts, textvariable=self.profile_var,
                             values=list(tolerances.PROFILES),
                             state="readonly", width=20)
        combo.grid(row=1, column=0, sticky="w", pady=(0, 10))
        combo.bind("<<ComboboxSelected>>",
                   lambda e: tolerances.set_active_profile(self.profile_var.get()))

        self.v_headon = tk.BooleanVar(value=False)
        ttk.Checkbutton(opts, text="Side camera views bore HEAD-ON\n(full tolerancing)",
                        variable=self.v_headon).grid(row=2, column=0, sticky="w", pady=3)
        self.v_outerod = tk.BooleanVar(value=False)
        ttk.Checkbutton(opts, text="Detect outer eye/boss OD\n(TOP + SIDE, reference only)",
                        variable=self.v_outerod).grid(row=3, column=0, sticky="w", pady=3)
        self.v_showmask = tk.BooleanVar(value=True)
        ttk.Checkbutton(opts, text="Show mask thumbnails",
                        variable=self.v_showmask,
                        command=self.on_toggle_mask).grid(row=4, column=0, sticky="w", pady=3)

        # -- Tab 2: View / diagnose --
        view_tab = ttk.Frame(notebook)
        notebook.add(view_tab, text="View (diagnose zoom)")
        for val, text in [("raw", "Raw (no undistort)"),
                          ("undistorted_full", "Undistorted, alpha=1 (full FOV)"),
                          ("undistorted_cropped", "Undistorted, alpha=0 (measurement mode)")]:
            ttk.Radiobutton(view_tab, text=text, value=val, variable=self.view_mode,
                           command=self.on_view_change).pack(anchor="w", padx=10, pady=4)

        # -- Session buttons, always visible (not tabbed -- used constantly) --
        buttons = ttk.LabelFrame(ctrl_row, text="Session")
        buttons.grid(row=0, column=1, sticky="n")
        ttk.Button(buttons, text="Capture Boards  (B)",
                  command=self.capture_boards).pack(fill="x", pady=3, padx=8)
        ttk.Button(buttons, text="Grab Backgrounds  (G)",
                  command=self.grab_backgrounds).pack(fill="x", pady=3, padx=8)
        ttk.Separator(buttons).pack(fill="x", pady=5, padx=8)
        ttk.Button(buttons, text="Capture & Analyze Part  (C)",
                  command=self.capture_and_analyze).pack(fill="x", pady=3, padx=8)
        ttk.Button(buttons, text="Resume Live View  (L)",
                  command=self.resume_live).pack(fill="x", pady=3, padx=8)
        ttk.Button(buttons, text="Save Images + JSON  (S)",
                  command=self.save_snapshot).pack(fill="x", pady=3, padx=8)
        ttk.Button(buttons, text="Quit  (Q)",
                  command=self.quit).pack(fill="x", pady=(12, 3), padx=8)
        ttk.Label(buttons, text="Fullscreen: F11  (Esc to exit)",
                 foreground=COL_MEASURED, font=("Segoe UI", 8)).pack(pady=(2, 0), padx=8)
        self.session_var = tk.StringVar(value="No boards captured yet")
        ttk.Label(buttons, textvariable=self.session_var, wraplength=200,
                 foreground=COL_HEADING).pack(pady=6, padx=8)

        # ---- Row 3: measurements, full width under everything -- this is
        # what the operator actually reads, so give it real room and color ----
        readout_box = ttk.LabelFrame(root, text="Measurements")
        readout_box.grid(row=4, column=0, padx=8, pady=(0, 4), sticky="ew")
        self.readout_box = readout_box
        self.readout_text = tk.Text(readout_box, width=100, height=13, state="disabled",
                                    font=("Consolas", 10), bg="white", relief="flat")
        self.readout_text.pack(padx=6, pady=6, fill="x")
        self.readout_text.tag_configure("heading", foreground=COL_HEADING,
                                        font=("Consolas", 10, "bold"))
        self.readout_text.tag_configure("pass", foreground=COL_PASS)
        self.readout_text.tag_configure("fail", foreground=COL_FAIL,
                                        font=("Consolas", 10, "bold"))
        self.readout_text.tag_configure("warn", foreground=COL_WARN)
        self.readout_text.tag_configure("measured", foreground=COL_MEASURED)

        self.status_var = tk.StringVar(
            value="Step 1: TOP = flat board, SIDE = VERTICAL board in view -> Capture Boards")
        self.status_label = ttk.Label(root, textvariable=self.status_var, relief="sunken",
                                      anchor="w", font=("Segoe UI", 9))
        self.status_label.grid(row=5, column=0, sticky="ew", padx=8, pady=(0, 6))

        root.bind("<b>", lambda e: self.capture_boards())
        root.bind("<g>", lambda e: self.grab_backgrounds())
        root.bind("<c>", lambda e: self.capture_and_analyze())
        root.bind("<l>", lambda e: self.resume_live())
        root.bind("<s>", lambda e: self.save_snapshot())
        root.bind("<q>", lambda e: self.quit())
        root.protocol("WM_DELETE_WINDOW", self.quit)

        # ---- Fullscreen toggle ----
        # F11 flips true OS-level fullscreen (no title bar/borders, uses the
        # whole screen). Escape always drops back to a normal window rather
        # than toggling, since Esc-to-exit-fullscreen is the convention
        # people expect and it's a safe "get me out of this" key regardless
        # of current state.
        self.is_fullscreen = False
        root.bind("<F11>", lambda e: self.toggle_fullscreen())
        root.bind("<Escape>", lambda e: self.on_escape())

        self._tick()

    def toggle_fullscreen(self):
        self.set_fullscreen(not self.is_fullscreen)

    def set_fullscreen(self, on):
        self.is_fullscreen = on
        self.root.attributes("-fullscreen", on)
        if not on:
            # Landing state after leaving fullscreen: maximized (not the
            # small default size) so the two camera feeds still get real
            # screen space.
            try:
                self.root.state("zoomed")
            except tk.TclError:
                pass

    def on_escape(self):
        # Escape backs out one level at a time: an expanded video panel
        # first (most common case an operator wants out of), then true
        # OS-level fullscreen.
        if self.expanded_panel is not None:
            self.toggle_panel_full(self.expanded_panel)
        elif self.is_fullscreen:
            self.set_fullscreen(False)

    def toggle_panel_full(self, name):
        """Expand one of top/side/merged to fill the ENTIRE window -- hiding
        the other two video panels plus every other row (banner, cross
        readout, controls, measurements, status bar) -- or restore the
        normal layout if that panel is already the one expanded."""
        pack_opts = dict(side="left", padx=8, pady=6, fill="both", expand=True)
        for widget in self.panel_widgets.values():
            widget.pack_forget()

        if self.expanded_panel == name:
            self.expanded_panel = None
            for key in ("top", "side", "merged"):
                self.panel_widgets[key].pack(**pack_opts)
            self._set_chrome_visible(True)
            # Restore each camera panel's mask thumbnail to whatever the
            # checkbox says it should be (it was force-hidden below).
            self.top_panel.set_mask_visible(self.v_showmask.get())
            self.side_panel.set_mask_visible(self.v_showmask.get())
        else:
            self.expanded_panel = name
            self.panel_widgets[name].pack(fill="both", expand=True)
            self._set_chrome_visible(False)
            # Mask thumbnails eat into the vertical space a Full View panel
            # would otherwise get -- hide them while expanded regardless of
            # the checkbox state.
            self.top_panel.set_mask_visible(False)
            self.side_panel.set_mask_visible(False)

        for key, btn in self.expand_buttons.items():
            btn.config(text="Restore View" if self.expanded_panel == key else "Full View")

    def _set_chrome_visible(self, visible):
        """Show/hide every row except the video row itself, so a Full View
        panel gets the whole window instead of sharing it with controls."""
        for w in (self.banner, self.cross_label, self.ctrl_row,
                 self.readout_box, self.status_label):
            if visible:
                w.grid()
            else:
                w.grid_remove()

    def _fit_width(self, widget, img_h, img_w, fallback_w):
        """Largest display width that fits `img_h x img_w` (preserving
        aspect ratio) inside `widget`'s current on-screen size. Falls back
        to `fallback_w` before the widget has an on-screen size yet."""
        widget.update_idletasks()
        avail_w = widget.winfo_width() - 16
        avail_h = widget.winfo_height() - 50  # title bar + Full View button row
        if avail_w < 100 or avail_h < 100 or img_w <= 0 or img_h <= 0:
            return fallback_w
        scale = min(avail_w / img_w, avail_h / img_h)
        return max(200, int(img_w * scale))

    def _slider(self, parent, label, lo, hi, init, row):
        ttk.Label(parent, text=label).grid(row=row, column=0, sticky="w", padx=6, pady=2)
        var = tk.IntVar(value=init)
        scale = ttk.Scale(parent, from_=lo, to=hi, orient="horizontal", length=200,
                          command=lambda v, vr=var: vr.set(int(float(v))))
        scale.set(init)
        scale.grid(row=row, column=1, padx=4, pady=2)
        val_lbl = ttk.Label(parent, width=5)
        val_lbl.grid(row=row, column=2, padx=2)
        var.trace_add("write", lambda *_: val_lbl.config(text=str(var.get())))
        val_lbl.config(text=str(var.get()))
        return var

    def on_toggle_mask(self):
        visible = self.v_showmask.get()
        self.top_panel.set_mask_visible(visible)
        self.side_panel.set_mask_visible(visible)

    def on_view_change(self):
        mode = self.view_mode.get()
        alpha = self.alpha_map.get(mode, 0)
        if mode == "raw":
            self.set_status("RAW view: straight from the sensor, no undistortion. "
                            "Compare this FOV to the undistorted views.")
        else:
            self.top_panel.set_alpha(alpha)
            self.side_panel.set_alpha(alpha)
            self.set_status(f"View set to {mode}. Note: measurements only use "
                            f"alpha=0 (cropped) regardless of what you're viewing.")

    def set_status(self, msg):
        self.status_var.set(msg)

    def _get_frame(self, panel: CamPanel, cap):
        ret, raw = cap.read()
        if not ret:
            return None
        if self.view_mode.get() == "raw":
            return raw
        return panel.undistort(raw)

    def capture_boards(self):
        for panel, cap, name, wants_center in [
            (self.top_panel, self.cap_top, "TOP", True),
            (self.side_panel, self.cap_side, "SIDE", False),
        ]:
            # capture boards always uses measurement-mode (alpha=0) geometry,
            # regardless of what the operator is currently viewing.
            # Flush a few frames first: DirectShow buffers, so a single
            # read() can return a frame from ~200ms ago.
            for _ in range(3):
                cap.read()
            ret, raw = cap.read()
            if not ret:
                print(f"{name}: frame grab failed.")
                continue
            frame = panel.undistort_meas(raw)
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            H, C, R_b, t_b = detect_board_full(gray, panel.mnew_mtx)
            if H is None:
                print(f"{name}: checkerboard NOT detected.")
                continue
            panel.bg = frame.copy()
            panel.H = H
            panel.cam_center = C if wants_center else None
            panel.pose = (R_b, t_b) if R_b is not None else None
            print(f"{name}: board captured"
                  + ("" if panel.pose else " (pose failed -- cross-cam distance off)")
                  + ".")

        parts = []
        if self.top_panel.H is not None:
            parts.append("TOP ok")
        if self.side_panel.H is not None:
            parts.append("SIDE ok")
        self.session_var.set(", ".join(parts) if parts else "Board capture failed")
        self.set_status("Step 2: slide the plain sheet over each board, then Grab Backgrounds")

    def _grab_avg(self, cap, panel, n=8):
        """Average n frames (measurement geometry) -- cuts sensor noise by
        ~sqrt(n) before analysis. Scene must be static, which it is for a
        fixtured part."""
        acc, got = None, 0
        for _ in range(n + 4):
            ret, raw = cap.read()
            if not ret:
                continue
            f = panel.undistort_meas(raw).astype(np.float32)
            acc = f if acc is None else acc + f
            got += 1
            if got >= n:
                break
        if acc is None:
            return None
        return (acc / got).astype(np.uint8)

    def capture_and_analyze(self):
        """Freeze one frame from each camera, run the full analysis pipeline
        ONCE on it, and hold that annotated result on screen (instead of
        continuously re-analyzing live video)."""
        if self.top_panel.H is None or self.side_panel.H is None:
            self.set_status("Capture Boards first (both cameras need a board+background).")
            return

        threshold_val = self.s_threshold.get()
        min_area = self.s_minarea.get()
        min_circ = self.s_circ.get() / 100.0
        part_h = float(self.s_parth.get())
        close_k = self.s_close.get()
        gap_px = self.s_gap.get()

        for _ in range(3):
            self.cap_top.read()
            self.cap_side.read()
        # Average several frames: for the frozen "official" measurement,
        # sensor noise drops by ~sqrt(8) vs a single frame.
        frame_t = self._grab_avg(self.cap_top, self.top_panel)
        frame_s = self._grab_avg(self.cap_side, self.side_panel)
        if frame_t is None or frame_s is None:
            self.set_status("Frame grab failed -- try again.")
            return

        disp_t, mask_t, self.top_panel.measurements = analyze_top(
            frame_t, self.top_panel.bg, self.top_panel.H, self.top_panel.cam_center,
            part_h, threshold_val, min_area, min_circ, close_k, gap_px,
            detect_outer_od=self.v_outerod.get())
        disp_s, mask_s, self.side_panel.measurements = analyze_side(
            frame_s, self.side_panel.bg, self.side_panel.H, threshold_val, min_area,
            head_on=self.v_headon.get(), detect_outer_od=self.v_outerod.get())
        self._compute_cross_distance(part_h)
        self._draw_cross_callout({self.top_panel: (disp_t, mask_t),
                                  self.side_panel: (disp_s, mask_s)})
        self._update_merged_view()

        self.frozen = True
        self.frozen_disp_t, self.frozen_mask_t = disp_t, mask_t
        self.frozen_disp_s, self.frozen_mask_s = disp_s, mask_s
        self._render(self.top_panel, disp_t, mask_t)
        self._render(self.side_panel, disp_s, mask_s)
        self._update_readout()
        self.set_status("Captured + analyzed. Feed is frozen -- "
                        "'Resume Live View' to go back to continuous mode, "
                        "or 'Save Images + JSON' to keep this result.")

    def resume_live(self):
        self.frozen = False
        self.frozen_disp_t = self.frozen_mask_t = None
        self.frozen_disp_s = self.frozen_mask_s = None
        self.set_status("Live view resumed.")

    def _draw_cross_callout(self, pending):
        """Stamp the fused cross-camera center distance directly next to
        BOTH bore centers, on both video feeds -- so it reads at a glance
        on the image itself, not just as one line of text below."""
        cr = self.cross_result
        if cr is None:
            return
        color = {"PASS": (0, 200, 0), "FAIL": (0, 0, 255)}.get(cr["status"], (0, 200, 255))
        label = f"<-> {cr['distance_mm']:.2f}mm"
        if cr["status"] in ("PASS", "FAIL"):
            label += f" ({cr['deviation_mm']:+.2f}) {cr['status']}"
        for panel, key in ((self.top_panel, "top_center_px"),
                          (self.side_panel, "side_center_px")):
            if panel not in pending:
                continue
            disp, _ = pending[panel]
            cx, cy = (int(v) for v in cr[key])
            cv2.circle(disp, (cx, cy), 7, color, -1)
            cv2.circle(disp, (cx, cy), 7, (255, 255, 255), 1)
            cv2.putText(disp, label, (cx + 14, cy - 14),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)

    def _cam_width(self, panel, disp):
        key = "top" if panel is self.top_panel else "side"
        if self.expanded_panel != key:
            return PANEL_W
        img_h, img_w = disp.shape[:2]
        return self._fit_width(panel.box, img_h, img_w, PANEL_W_EXPANDED)

    def _update_merged_view(self):
        if self.expanded_panel == "merged":
            self.merged_label.master.update_idletasks()
            width = max(self.merged_label.master.winfo_width() - 16, 200)
            height = max(self.merged_label.master.winfo_height() - 50, 200)
        else:
            width, height = COMPOSITE_W, 560
        composite = render_merged_view(self.top_panel.measurements,
                                       self.side_panel.measurements,
                                       self.cross_result, width=width, height=height)
        self.last_composite = composite
        img = to_photo(composite, width)
        self.merged_label.configure(image=img)
        self.merged_label.image = img

    def _render(self, panel, disp, mask):
        img = to_photo(disp, self._cam_width(panel, disp))
        panel.cam_label.configure(image=img)
        panel.cam_label.image = img
        imk = to_photo(mask, MASK_W)
        panel.mask_label.configure(image=imk)
        panel.mask_label.image = imk

    def grab_backgrounds(self):
        if self.top_panel.H is None and self.side_panel.H is None:
            self.set_status("Capture boards first.")
            return
        if self.top_panel.H is not None:
            avg = self._grab_avg(self.cap_top, self.top_panel)
            if avg is not None:
                self.top_panel.bg = avg
        if self.side_panel.H is not None:
            avg = self._grab_avg(self.cap_side, self.side_panel)
            if avg is not None:
                self.side_panel.bg = avg
        self.stats.clear()  # new session baseline -> reset rolling stats
        self.set_status("Step 3: place the part and tune sliders until both masks are clean.")

    def save_snapshot(self):
        if not self.top_panel.measurements and not self.side_panel.measurements:
            self.set_status("Nothing to save yet.")
            return
        ts = int(time.time())
        combined = {"top": self.top_panel.measurements,
                    "side": self.side_panel.measurements,
                    "cross_camera": self.cross_result,
                    "profile": tolerances.get_active_profile_name()}
        fname = f"measurement_{ts}.json"
        with open(fname, "w") as f:
            json.dump(combined, f, indent=2)

        saved = [fname]
        if self.frozen and self.frozen_disp_t is not None:
            top_png = f"measurement_{ts}_top.png"
            side_png = f"measurement_{ts}_side.png"
            cv2.imwrite(top_png, self.frozen_disp_t)
            cv2.imwrite(side_png, self.frozen_disp_s)
            saved += [top_png, side_png]
        if self.last_composite is not None:
            merged_png = f"measurement_{ts}_merged.png"
            cv2.imwrite(merged_png, self.last_composite)
            saved.append(merged_png)

        self.set_status(f"Saved: {', '.join(saved)}")

    def _compute_cross_distance(self, top_face_h_mm):
        """Fuse the largest TOP hole + largest SIDE bore into the 3D
        axis-to-axis center distance via the stereo extrinsics."""
        self.cross_result = None
        # Rolling per-feature statistics for readout stabilization:
        # key -> deque of recent raw values. Sensor noise makes every raw
        # frame's contour jitter ~+-1px; showing mean +- std over a short
        # window both steadies the number and displays live repeatability.
        self.stats = {}
        if self.stereo_R is None:
            return
        if self.top_panel.pose is None or self.side_panel.pose is None:
            return
        top_holes = [c for c in self.top_panel.measurements.get("circles", [])
                     if c["is_hole"]]
        side_bores = self.side_panel.measurements.get("bores", [])
        if not top_holes or not side_bores:
            return
        tc = max(top_holes, key=lambda c: c["diameter_mm"])
        sc = max(side_bores, key=lambda b: b["diameter_mm"])
        dist, angle = cross_camera_center_distance(
            tc["center_px"], sc["center_px"],
            self.top_panel.H, self.top_panel.pose,
            self.side_panel.H, self.side_panel.pose,
            self.stereo_R, self.stereo_T,
            top_face_h_mm=top_face_h_mm,
            side_face_depth_mm=float(self.s_sidedepth.get()))
        name, nominal, tp, tm, status, dev = tolerances.match_nearest(
            dist, "CENTER_DISTANCE_MM")
        self.cross_result = {
            "distance_mm": dist, "axes_angle_deg": angle,
            "feature": name, "nominal_mm": nominal,
            "deviation_mm": dev, "status": status,
            "top_bore": tc.get("feature"), "side_bore": sc.get("feature"),
            "top_center_px": tc["center_px"], "side_center_px": sc["center_px"],
        }

    def _smooth(self, key, value, window=15, reset_jump_mm=1.0):
        """Rolling mean +- std for a named measurement. If the incoming
        value jumps far from the window median (part moved / new part),
        the window resets so stale history can't drag the reading."""
        if value is None:
            self.stats.pop(key, None)
            return None, None
        dq = self.stats.setdefault(key, deque(maxlen=window))
        if dq:
            med = float(np.median(dq))
            sd_prev = float(np.std(dq))
            if abs(value - med) > max(reset_jump_mm, 5.0 * sd_prev):
                dq.clear()
        dq.append(float(value))
        return float(np.mean(dq)), float(np.std(dq))

    def _smoothed_tag(self, key, raw_value, table_name):
        """Smooth a value AND re-grade its tolerance from the smoothed
        value, so PASS/FAIL stops flickering along with the number.
        Returns (display_text, status)."""
        mean, sd = self._smooth(key, raw_value)
        if mean is None:
            return None, None
        name, nominal, tp, tm, status, dev = tolerances.match_nearest(
            mean, table_name)
        base = self._fmt_tag(mean, status, dev)
        return f"{base} \u00b1{sd:.3f}", status

    def _fmt_tag(self, value_mm, status, dev):
        if status in ("MEASURED", "UNKNOWN"):
            return f"{value_mm:7.2f}mm" + (" (no nominal matched)"
                                           if status == "UNKNOWN" else "")
        return f"{value_mm:7.2f}mm ({dev:+.2f}) {status}"

    def _line_tag(self, text):
        """Pick a color tag for a readout line based on its own content."""
        if "FAIL" in text or "OUT-OF-ROUND" in text:
            return "fail"
        if "PASS" in text or " ROUND" in text:
            return "pass"
        if "ref only" in text or "reference only" in text or "MEASURED" in text \
                or "no nominal matched" in text:
            return "measured"
        return None

    def _update_readout(self):
        lines = [("Profile: " + tolerances.get_active_profile_name(), "heading"),
                 ("--- TOP ---", "heading")]
        m = self.top_panel.measurements
        for i, c in enumerate(m.get("circles", [])):
            kind = "HOLE  " if c["is_hole"] else "CIRCLE"
            tag = c.get("feature", "?")
            status = c.get("status", "")
            dev = c.get("deviation_mm", 0.0)
            sm_txt, sm_status = self._smoothed_tag(
                f"top_D:{i}:{tag}", c['diameter_mm'], "BORES_MM")
            text = f"{kind} {i} [{tag}]:  D={sm_txt}"
            lines.append((text, self._line_tag(text)))
        for d in m.get("distances_between_circles_mm", []):
            tag = d.get("feature", "?")
            status = d.get("status", "")
            dev = d.get("deviation_mm", 0.0)
            sm_txt, _ = self._smoothed_tag(
                f"top_cd:{d['from']}-{d['to']}", d['distance_mm'],
                "CENTER_DISTANCE_MM")
            text = f"center {d['from']}-{d['to']} [{tag}]: {sm_txt}"
            lines.append((text, self._line_tag(text)))
        op = m.get("outer_part")
        if op:
            lines.append((f"part: L = {op['length_mm']:.2f}  W = {op['width_mm']:.2f} mm", None))
        for i, od in enumerate(m.get("outer_od_circles", [])):
            text = (f"OUTER OD {i} [{od['feature']}]: "
                    f"{self._fmt_tag(od['diameter_mm'], od['status'], od['deviation_mm'])} "
                    f"(arc {od['arc_deg']:.0f} deg, ref only)")
            lines.append((text, self._line_tag(text)))
        neck = m.get("neck_width_mm")
        if neck:
            text = (f"{neck['feature']} @ {neck['station_pct']}%: "
                    f"{self._fmt_tag(neck['width_mm'], neck['status'], neck['deviation_mm'])} "
                    f"(L={neck['left_mm']:.2f} R={neck['right_mm']:.2f})")
            lines.append((text, self._line_tag(text)))
        mid = m.get("midspan_split_mm")
        if mid:
            lines.append((f"midspan split: W={mid['width_mm']:.2f}mm "
                          f"(L={mid['left_mm']:.2f} R={mid['right_mm']:.2f})", None))
        lines.append(("--- CROSS-CAMERA ---", "heading"))
        if self.stereo_R is None:
            lines.append(("center distance: run stereo_calibrate.py first", "measured"))
        elif self.cross_result is None:
            has_top = any(c.get("is_hole") for c in
                          self.top_panel.measurements.get("circles", []))
            has_side = bool(self.side_panel.measurements.get("bores"))
            missing = []
            if not has_top:
                missing.append("TOP")
            if not has_side:
                missing.append("SIDE")
            lines.append((f"center distance: waiting for bore in "
                          f"{' + '.join(missing) if missing else 'both views'}",
                          "measured"))
        else:
            cr = self.cross_result
            sm_txt, _ = self._smoothed_tag(
                "cross_dist", cr['distance_mm'], "CENTER_DISTANCE_MM")
            text = f"{cr['top_bore']} <-> {cr['side_bore']}: {sm_txt}"
            lines.append((text, self._line_tag(text)))
            lines.append((f"axes angle: {cr['axes_angle_deg']:.2f} deg "
                         f"(perpendicularity ref: 90)", None))
        lines.append(("--- SIDE ---", "heading"))
        h = self.side_panel.measurements.get("height_mm")
        if h is not None:
            h_mean, h_sd = self._smooth("side_height", h)
            lines.append((f"overall height: {h_mean:.2f} \u00b1{h_sd:.3f} mm", None))
        else:
            self.stats.pop("side_height", None)
            lines.append(("height: (no object)", None))
        length = self.side_panel.measurements.get("length_mm")
        if length is not None:
            l_mean, l_sd = self._smooth("side_length", length)
            lines.append((f"overall length: {l_mean:.2f} \u00b1{l_sd:.3f} mm", None))
        else:
            self.stats.pop("side_length", None)
        for seg in self.side_panel.measurements.get("thickness_segments", []):
            sm_txt, _ = self._smoothed_tag(
                f"side_th:{seg['feature']}", seg['thickness_mm'],
                "THICKNESS_MM")
            text = f"{seg['feature']}: {sm_txt}"
            lines.append((text, self._line_tag(text)))
        for i, od in enumerate(self.side_panel.measurements.get("outer_od_circles", [])):
            text = (f"OUTER OD {i} [{od['feature']}, side view]: "
                    f"{self._fmt_tag(od['diameter_mm'], od['status'], od['deviation_mm'])} "
                    f"(arc {od['arc_deg']:.0f} deg, ref only)")
            lines.append((text, self._line_tag(text)))
        for i, b in enumerate(self.side_panel.measurements.get("bores", [])):
            tag = b.get("feature", "?")
            cx_mm, cy_mm = b.get("center_mm", (None, None))
            center_txt = f"@({cx_mm:.1f},{cy_mm:.1f})mm" if cx_mm is not None else ""
            status = b.get("status", "")
            dev = b.get("deviation_mm", 0.0)
            d_txt = (self._fmt_tag(b["diameter_mm"], status, dev) if status not in
                    ("SIDE-REF",) else f"{b['diameter_mm']:.2f}mm (ref only)")
            text = (f"bore {i} [{tag}, side view]: D~{d_txt} {center_txt}, "
                    f"oval={b['ovality_mm']:.3f}mm -- {b.get('note', '')}")
            lines.append((text, self._line_tag(text)))
        for d in self.side_panel.measurements.get("distances_between_bores_mm", []):
            tag = d.get("feature", "?")
            sm_txt, _ = self._smoothed_tag(
                f"side_cd:{d['from']}-{d['to']}", d['distance_mm'],
                "CENTER_DISTANCE_MM")
            text = f"center {d['from']}-{d['to']} [{tag}, side view]: {sm_txt}"
            lines.append((text, self._line_tag(text)))

        self.readout_text.config(state="normal")
        self.readout_text.delete("1.0", "end")
        for text, tag in lines:
            if tag:
                self.readout_text.insert("end", text + "\n", tag)
            else:
                self.readout_text.insert("end", text + "\n")
        self.readout_text.config(state="disabled")

        self._update_banner(lines)
        self._update_cross_label()

    def _update_cross_label(self):
        cr = self.cross_result
        if self.stereo_R is None:
            self.cross_var.set("Center distance: -- (run stereo_calibrate.py first)")
            self.cross_label.configure(bg="#7f8c8d")
        elif cr is None:
            self.cross_var.set("Center distance: -- (need a detected hole in BOTH views)")
            self.cross_label.configure(bg="#7f8c8d")
        else:
            text = (f"Center distance  {cr['top_bore']} (TOP) <-> {cr['side_bore']} (SIDE):  "
                    f"{cr['distance_mm']:.2f} mm")
            if cr["status"] in ("PASS", "FAIL"):
                text += f"   ({cr['deviation_mm']:+.2f})   {cr['status']}"
            text += f"   |   axes angle {cr['axes_angle_deg']:.1f}\u00b0 (ref 90\u00b0)"
            self.cross_var.set(text)
            self.cross_label.configure(bg={"PASS": COL_PASS, "FAIL": COL_FAIL}
                                       .get(cr["status"], "#34495e"))

    def _update_banner(self, lines):
        """Big color-coded summary so pass/fail is visible from across
        the room, not just buried in the measurement list."""
        texts = [t for t, _ in lines]
        n_fail = sum(1 for t in texts if "FAIL" in t or "OUT-OF-ROUND" in t)
        n_pass = sum(1 for t in texts if "PASS" in t)
        has_any_reading = bool(self.top_panel.measurements.get("circles")) or \
            bool(self.side_panel.measurements)

        if not has_any_reading:
            self.banner_var.set("Awaiting board capture / part placement...")
            self.banner.configure(bg="#555555")
        elif n_fail > 0:
            self.banner_var.set(f"\u2716  {n_fail} FAILURE(S) DETECTED")
            self.banner.configure(bg=COL_FAIL)
        elif n_pass > 0:
            self.banner_var.set(f"\u2713  ALL {n_pass} TOLERANCED FEATURE(S) PASS")
            self.banner.configure(bg=COL_PASS)
        else:
            self.banner_var.set("Measuring (no toleranced features matched -- "
                                "generic/reference mode)")
            self.banner.configure(bg=COL_WARN)

    def quit(self):
        try:
            self.cap_top.release()
            self.cap_side.release()
        finally:
            self.root.destroy()

    def _tick(self):
        if self.frozen:
            # Hold the captured+analyzed frame on screen; don't touch the
            # cameras or re-run analysis until Resume Live is pressed.
            self.root.after(30, self._tick)
            return

        threshold_val = self.s_threshold.get()
        min_area = self.s_minarea.get()
        min_circ = self.s_circ.get() / 100.0
        part_h = float(self.s_parth.get())
        close_k = self.s_close.get()
        gap_px = self.s_gap.get()

        meas_view = self.view_mode.get() == "undistorted_cropped"
        pending = {}

        for panel, cap, analyze in (
            (self.top_panel, self.cap_top, "top"),
            (self.side_panel, self.cap_side, "side"),
        ):
            ret, raw = cap.read()
            if not ret:
                continue
            # Measurement path: ALWAYS alpha=0 geometry, matching the
            # captured board homography and background. The View radios
            # only change what's DISPLAYED, never what's measured.
            meas_frame = panel.undistort_meas(raw)
            panel.frame = meas_frame  # grab_backgrounds stores this

            if panel.bg is None or panel.H is None:
                disp = meas_frame.copy()
                cv2.putText(disp, "Capture Boards first", (20, 34),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
                mask = np.zeros(meas_frame.shape[:2], np.uint8)
                panel.measurements = {}
            else:
                if analyze == "top":
                    ann, mask, panel.measurements = analyze_top(
                        meas_frame, panel.bg, panel.H, panel.cam_center,
                        part_h, threshold_val, min_area, min_circ,
                        close_k, gap_px, detect_outer_od=self.v_outerod.get())
                else:
                    ann, mask, panel.measurements = analyze_side(
                        meas_frame, panel.bg, panel.H, threshold_val,
                        min_area, head_on=self.v_headon.get(),
                        detect_outer_od=self.v_outerod.get())
                if meas_view:
                    disp = ann
                else:
                    # Alternate views are for diagnosing FOV/zoom only
                    disp = raw if self.view_mode.get() == "raw" \
                        else panel.undistort(raw)
                    cv2.putText(disp, "VIEW ONLY - measurements use alpha=0",
                                (20, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                                (0, 200, 255), 2)

            pending[panel] = (disp, mask)

        self._compute_cross_distance(part_h)
        self._draw_cross_callout(pending)
        for panel, (disp, mask) in pending.items():
            img = to_photo(disp, self._cam_width(panel, disp))
            panel.cam_label.configure(image=img)
            panel.cam_label.image = img
            imk = to_photo(mask, MASK_W)
            panel.mask_label.configure(image=imk)
            panel.mask_label.image = imk
        self._update_merged_view()

        self._update_readout()
        self.root.after(30, self._tick)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--top-calib", default="camera_calib.json")
    ap.add_argument("--top-camera", type=int, default=2)
    ap.add_argument("--side-calib", default="camera_calib_side.json")
    ap.add_argument("--side-camera", type=int, default=4)
    ap.add_argument("--part-height", type=float, default=0.0)
    ap.add_argument("--top-exposure", type=float, default=None)
    ap.add_argument("--side-exposure", type=float, default=None)
    ap.add_argument("--keep-auto", action="store_true")
    ap.add_argument("--stereo", default="stereo_calib.json",
                    help="Stereo extrinsics from stereo_calibrate.py; enables "
                         "the cross-camera bore center distance.")
    ap.add_argument("--part-profile", default="generic",
                    choices=list(tolerances.PROFILES),
                    help="'generic' = measure any object, raw values only. "
                         "'i1050401_arm' = tag against that drawing's nominals.")
    args = ap.parse_args()

    tolerances.set_active_profile(args.part_profile)

    root = tk.Tk()
    try:
        root.state("zoomed")  # start maximized -- the two camera feeds want the room
    except tk.TclError:
        pass
    DualApp(root, args)
    root.mainloop()


if __name__ == "__main__":
    main()
