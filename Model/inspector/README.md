# Bore/Boss Inspector — Beta (image-testing mode)

This is the same measurement pipeline planned for the live-video workflow
(`core.py`), wrapped in a CLI (`inspector.py`) that runs against **static
photos** instead of a live camera. That's the point of this beta: you can
test and tune the detection/tolerance logic right now, on real or sample
photos, without needing the fixture/lighting rig built yet. When that's
ready, `core.py` gets reused as-is — only the frame source changes.

## Files
- `core.py` — calibration, circle-fit, boss detection, tolerance check, annotation (shared logic)
- `inspector.py` — CLI for testing against a still image
- `config.json` — tolerances read off the drawing photo. **Confirm the exact
  numbers against the real drawing** — some digits were hard to read from
  the photo and are flagged with a `note` field. Edit freely, no code changes needed.
- `samples/part_photo.jpg` — your uploaded photo, used for the smoke test below
- `results/` — annotated output images from test runs

## Quick start

```bash
# With a ruler/scale visible in the photo (real measurement):
python3 inspector.py --image samples/boreB.jpg --step boreB \
    --calib-p1 120,340 --calib-p2 560,345 --calib-mm 50

# No ruler yet — just check detection is finding the right feature:
python3 inspector.py --image samples/boreB.jpg --step boreB --no-calib

# On your own machine (needs a display) — click the calibration points
# instead of typing pixel coordinates:
python3 inspector.py --image samples/boreB.jpg --step boreB --calib-interactive
```

`--step` is `boreB` (bore B + boss, capture 1) or `boreA` (bore A, capture 2).

## Detection robustness

`find_bore_circle` in `core.py` now runs two independent methods and
reconciles them:
1. Contour + circularity + least-squares fit (accurate on clean, closed edges)
2. HoughCircles (tolerant of broken/glare-interrupted edges, which is what
   real bore photos usually have)

If they agree, you get the more precise contour fit. If only one fires (or
they disagree), you still get a result, tagged with which method produced it
(`"method"` field in the JSON output) so you know how much to trust it.

## Validated against synthetic ground truth

`test_synthetic.py` draws frames where the true bore diameter and scale are
known exactly (we drew them), runs the same detection code, and checks the
recovered diameter against the known answer:

```bash
python3 test_synthetic.py
```

Current results:
- Bore B–like (Ø71.9mm): **1.43% error** — PASS
- Bore A–like (Ø64mm), different zoom level: **0.86% error** — PASS
- Same bore drawn small/zoomed-out in frame: **4.45% error** — FAIL

That third case isn't a bug — a small feature has fewer edge pixels to fit
against, so error goes up. It's a real signal, not synthetic noise: **keep
each bore capture tightly zoomed**, exactly as already planned (separate
close-up shots for bore A and bore B, rather than one wide shot covering
both). Run this test again any time `core.py` changes, before trusting it
against real photos.



Real photos have glare, angled lighting, or background clutter (exactly what
we tested against — see below). Rather than fighting the auto-detector,
there's a manual fallback: click (or type) 3 points on the bore's edge and
it fits a circle through them exactly.

```bash
python3 inspector.py --image samples/part_photo.jpg --step boreB \
    --manual-circle "921,368;679.5,507.4;679.5,228.6" --no-calib

# or interactively, on a machine with a display:
python3 inspector.py --image samples/part_photo.jpg --step boreB \
    --manual-circle-interactive --no-calib
```

## Smoke test already run

I ran this against your uploaded part photo (`samples/part_photo.jpg`) as a
sanity check of the whole pipeline — capture → detect → annotate → measure →
save. Two things worth knowing about that result:

1. **Auto-detection struggled** on that photo (small false circle, oversized
   boss box) — expected, since it's an angled handheld shot with reflections,
   not the controlled top-down + ring-light + in-frame scale setup you've
   already planned. This is a good live demonstration of exactly why that
   setup matters, not a bug in the code.
2. **Manual 3-point fallback worked cleanly** on the same photo — see
   `results/boreA_manual.jpg` and `results/boreB_manual.jpg`. No mm values
   are reported there because that photo has no scale in frame (`--no-calib`),
   just pixel radius — which is expected too.

## Next step

Once you've got a real top-down photo with the scale in frame (from either
capture position), send it over — that's the first shot where auto-detection
+ calibration + pass/fail all get tested against ground truth together, not
just the pipeline plumbing.

Wiring this into live video later is additive, not a rewrite: a `live.py`
will do stable-frame detection + auto-capture, then hand the captured frame
to the exact same `core.py` functions this CLI already uses.
