# Bore Inspection — Flask bridge (beta)

This makes the HTML page a real front end for your Python detection code.
Opening `index.html` directly no longer works (and shouldn't be used) —
instead you run `app.py`, which serves the page **and** runs `core.py`
(the same functions `inspector.py` uses on the CLI) whenever you click
"Analyze".

## Setup

```
pip install flask opencv-python numpy scipy
```

## Run

```
python app.py
```

Then open **http://127.0.0.1:5000** in your browser. Leave the terminal
window open — that's your server.

## What changed vs. the old standalone HTML

- The old `inspection_app.html` did bore/boss detection itself, in the
  browser, using OpenCV.js loaded from `docs.opencv.org`. That's gone.
- `index.html` now only captures/uploads an image and sends it to
  `POST /api/analyze` on your local server. `app.py` decodes it, runs
  `core.find_bore_circle`, `core.find_boss`, `core.detect_ruler_scale`,
  `core.check_tolerance` — the exact functions your CLI calls — and sends
  back the annotated image (base64 JPEG) plus the JSON measurements.
- Calibration modes match the CLI's: auto-ruler, click 2 points manually,
  or skip (pixel-only). There's also the same manual 3-point circle
  override the CLI has (`--manual-circle`), done by clicking on the image.
- Per-step tolerance overrides in the "Tolerances" panel are sent with
  each request and override `config.json`'s `bore_A` / `bore_B` specs for
  that call only (the file on disk isn't touched).

## Files

- `app.py` — the Flask server / bridge. This is the new thing.
- `core.py` — unchanged, copied straight from your `inspector_beta` project.
- `config.json` — unchanged, same nominal/tolerance values as the CLI.
- `index.html` — new front end, no external script dependencies (works
  fully offline once Flask is running).
- `samples/part_photo.jpg` — your existing sample image, for testing.

## Notes / known limits

- The old JS version also had a "Step 3 — Length" stage; `core.py` doesn't
  implement a length check yet, so this bridge only covers Step 1 (Bore B
  + boss) and Step 2 (Bore A), matching what `inspector.py` actually
  supports. Say the word if you want a length step added to `core.py` too.
- This is Flask's development server (`app.run(debug=True)`) — fine for
  running locally on your own machine, not meant to be exposed to the
  internet.
- If the camera won't start in the browser, that's normal outside of
  `localhost`/HTTPS — browsers block camera access on plain HTTP for any
  address other than `127.0.0.1`/`localhost`, which is what you're using.
