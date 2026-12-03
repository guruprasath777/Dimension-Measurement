"""
Named tolerance/nominal profiles. Add a new part by adding a new key to
PROFILES -- nothing else in the pipeline needs to change.

"generic" has empty tables on purpose: with no nominals to match against,
match_nearest() returns an "UNCLASSIFIED"/"MEASURED" result instead of
forcing every reading onto this part's Ø64/71.90/75 etc, so an arbitrary
object doesn't get mislabeled with a wrong nominal + false FAIL.
"""

PROFILES = {
    "generic": {
        "BORES_MM": {},
        "CENTER_DISTANCE_MM": {},
        "THICKNESS_MM": {},
        "NECK_WIDTH_MM": {},
        "OUTER_OD_MM": {},
    },
    "i1050401_arm": {
        "BORES_MM": {
            "bore_64":   (64.00, 0.03, 0.00),   # H7
            "bore_71_9": (71.90, 0.03, 0.00),   # H7
            "bore_75":   (75.00, 0.30, 0.00),   # H12 keyway bore
        },
        "CENTER_DISTANCE_MM": {
            "bore_64_to_71_9": (120.00, 0.10, 0.10),
        },
        "THICKNESS_MM": {
            "web":  (28.75, 0.05, 0.00),
            "boss": (53.50, 0.05, 0.00),
        },
        "NECK_WIDTH_MM": {
            "neck": (26.00, 0.10, 0.10),
        },
        # The drawing doesn't dimension/tolerance the eye/boss OUTER
        # diameters (only the bores are toleranced) -- left empty on
        # purpose so match_nearest() reports these as "unclassified"/
        # "MEASURED" reference values instead of inventing a false
        # PASS/FAIL against an unrelated bore tolerance.
        "OUTER_OD_MM": {},
    },
}

_active_profile_name = "generic"


def set_active_profile(name):
    global _active_profile_name
    if name not in PROFILES:
        raise ValueError(f"Unknown profile '{name}'. Available: {list(PROFILES)}")
    _active_profile_name = name


def get_active_profile_name():
    return _active_profile_name


def _table(key):
    return PROFILES[_active_profile_name][key]


def check(value, nominal, tol_plus, tol_minus):
    """Returns (status, deviation_mm). status is 'PASS' or 'FAIL'."""
    # round() kills float noise at tolerance boundaries: 28.80 - 28.75
    # is 0.05000000000000071 in IEEE754, which would FAIL a +0.05 band.
    dev = round(value - nominal, 6)
    ok = (dev <= tol_plus) if dev >= 0 else (abs(dev) <= tol_minus)
    return ("PASS" if ok else "FAIL"), dev


def match_nearest(value, table_name):
    """
    Given a measured value and a table name (e.g. "BORES_MM"), returns
    (name, nominal, tol_plus, tol_minus, status, deviation) for whichever
    entry in the ACTIVE profile is numerically closest. If the active
    profile's table is empty (generic mode), returns a neutral
    "unclassified/MEASURED" result with the raw value as its own nominal
    and zero deviation, instead of forcing a match onto the wrong part.
    """
    table = _table(table_name)
    if not table:
        return "unclassified", value, None, None, "MEASURED", 0.0

    name, (nominal, tp, tm) = min(
        table.items(), key=lambda kv: abs(kv[1][0] - value)
    )
    status, dev = check(value, nominal, tp, tm)

    # MATCH WINDOW: a reading far from every nominal is a different feature,
    # not a catastrophically machined one. Without this, a 68.00 hole would
    # be labeled "bore_71_9 FAIL dev=-3.90" on the report.
    window = max(0.5, 10.0 * max(tp or 0.0, tm or 0.0))
    if abs(dev) > window:
        return "unmatched", None, None, None, "UNKNOWN", 0.0
    return name, nominal, tp, tm, status, dev

