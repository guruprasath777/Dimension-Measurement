# E16 Vision Measurement -- Quick Reference

## Setup (one-time)
    cd "E:\E16 AI\NewGEN\CheckerBoardModel"
    pip install opencv-python numpy pillow

## Camera indices (re-check after replugging USB!)
    python list_cameras.py
    # currently: 2 = TOP, 4 = SIDE

## Stereo extrinsic calibration (one-time; redo if EITHER camera moves)
    python stereo_calibrate.py --top-camera 2 --side-camera 4
    # board tilted ~45 deg visible to BOTH cameras, SPACE x 10-15 poses, then c
    # -> writes stereo_calib.json (enables cross-camera 120mm center distance)

## Single camera (TOP only)
    python measure_app.py --calib camera_calib.json --camera 2 --part-height 30

## Single camera (SIDE only)
    python measure_app.py --calib camera_calib_side.json --camera 4

## Dual camera (TOP + SIDE + cross-camera fusion)
    python dual_measure_app.py --top-camera 1 --side-camera 3 --part-profile i1050401_arm

## Session workflow (both apps)
    1. Capture Board(s)   -- empty checkerboard(s) in view (SIDE board VERTICAL)
    2. Grab Background(s) -- plain sheet over board, NOTHING on it
    3. Place part, tune sliders until mask silhouette is solid
    4. Capture & Analyze / Save Snapshot

## Notes
    - Part profile dropdown: generic (raw values) vs i1050401_arm (PASS/FAIL)
    - "Side bore HEAD-ON" checkbox: only when part is fixtured with the
      small bore facing the side camera squarely
    - Part height / Side bore depth sliders matter at the +-0.1mm level

python checkerboard_dimension_check.py --calib camera_calib.json --camera 1