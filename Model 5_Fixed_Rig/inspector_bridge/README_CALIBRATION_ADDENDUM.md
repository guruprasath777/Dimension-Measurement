## New: one-time rig calibration (no ruler needed per photo)

If your camera is on a fixed stand/rig (same height & angle every time), you
no longer need a ruler in every inspection photo:

1. Open **"Calibrate rig (one-time)"** near the bottom of the page.
2. Upload one photo of a ruler on the fixture, taken from the same camera
   position you'll use going forward.
3. Click **Save calibration**. This works out pixels-per-mm at that fixed
   distance and stores it in `calibration.json`.
4. From then on, leave the main **Calibration** setting on
   **"Use saved rig calibration"** — Analyze will reuse the saved value
   automatically. No ruler needed in future photos.

If you ever move the camera, bump the stand, or change the working distance,
just redo step 1–3 once — it overwrites the old calibration.

This doesn't remove the need for *some* known reference; a single photo has
no inherent sense of scale (a small close object and a large far object can
look identical). What it removes is needing that reference *in every shot* —
you provide it once, and it holds as long as the physical setup doesn't change.
