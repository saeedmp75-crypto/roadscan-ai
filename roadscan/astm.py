"""ASTM D6433-18 asphalt distress catalogue and coded severity rules.

The severity *rules* follow the definitions in ASTM D6433-18 Appendix X1. Where the standard
needs a measurement that a video cannot give (depth, ride quality), a documented proxy is used
and the event is flagged for engineer review.
"""
from __future__ import annotations

from dataclasses import dataclass

SEVERITIES = ("LOW", "MEDIUM", "HIGH")
SEV_LETTER = {"LOW": "L", "MEDIUM": "M", "HIGH": "H"}


@dataclass(frozen=True)
class Distress:
    code: int
    name: str          # name exactly as in the PAVER workbook code list
    unit: str          # m2, m or count
    clause: str        # ASTM D6433-18 clause
    in_mvp: bool       # detected automatically in the MVP
    needs_review: bool = False  # severity needs depth or ride quality
    family: str = "ASPHALT"     # ASPHALT, PAVER or UNSURFACED
    paver_col: str = ""         # column prefix in the PAVER template (paver family)
    label: str = ""             # short code shown to engineers (e.g. I1, U5)


# Asphalt-surfaced pavement distresses (codes 1-20), names as used in the engineers' workbook
CATALOGUE: dict[int, Distress] = {d.code: d for d in [
    Distress(1, "ALLIGATOR CRACKING", "m2", "X1.5", True),
    Distress(2, "BLEEDING", "m2", "X1.6", False, True),
    Distress(3, "BLOCK CRACKING", "m2", "X1.7", True),
    Distress(4, "BUMPS & SAGS", "m", "X1.8", False, True),
    Distress(5, "CORRUGATION", "m2", "X1.9", False, True),
    Distress(6, "DEPRESSION", "m2", "X1.10", False, True),
    Distress(7, "EDGE CRACKING", "m", "X1.11", True),
    Distress(8, "JT. REFLECTION CRACKING", "m", "X1.12", False),
    Distress(9, "LANE/SHOULDER DROP OFF", "m", "X1.13", False, True),
    Distress(10, "LONG & TRANS CRACKING", "m", "X1.14", True),
    Distress(11, "PATCHING & UTILITY CUT PATCHING", "m2", "X1.15", True),
    Distress(12, "POLISHED AGGREGATE", "m2", "X1.16", False),
    Distress(13, "POTHOLES", "count", "X1.17", True, True),
    Distress(14, "RAILROAD CROSSING", "m2", "X1.18", False, True),
    Distress(15, "RUTTING", "m2", "X1.19", False, True),
    Distress(16, "SHOVING", "m2", "X1.20", False, True),
    Distress(17, "SLIPPAGE CRACKING", "m2", "X1.21", False),
    Distress(18, "SWELL", "m2", "X1.22", False, True),
    Distress(19, "RAVELLING", "m2", "X1.23", True),
    Distress(20, "WEATHERING", "m2", "X1.24", True),
]}

# Interlocking concrete pavers (PAVER / ASTM E2840 interlocking-paver catalogue). Names as in the
# engineers' workbook Notes sheet (I1-I11); columns as in the PaverTemplate sheet.
_PAVER = [
    (201, "I1", "DAMAGED PAVERS", "m2", "DAMAGEPAVE", True),
    (202, "I2", "DEPRESSIONS", "m2", "DEPRESSIONPAVER", False),
    (203, "I3", "EDGE RESTRAINT", "m", "ERESTRAINT", True),
    (204, "I4", "EXCESSIVE JOINT WIDTH", "m2", "JOINT", False),
    (205, "I5", "FAULTING", "m", "FAULT", False),
    (206, "I6", "HEAVE", "m2", "HEAVE", False),
    (207, "I7", "HORIZONTAL CREEP", "m2", "HCREEP", False),
    (208, "I8", "LOSS OF SAND IN JOINTS", "m2", "JSAND", True),
    (209, "I9", "MISSING PAVERS", "m2", "MISSPAVE", True),
    (210, "I10", "PATCHING (PAVERS)", "m2", "PATCHPAVER", True),
    (211, "I11", "RUTTING (PAVERS)", "m2", "RUTTINGPAVER", False),
]
for _c, _l, _n, _u, _col, _mvp in _PAVER:
    CATALOGUE[_c] = Distress(_c, _n, _u, "ASTM E2840 / PAVER interlocking", _mvp, True, "PAVER", _col, _l)

# Unsurfaced roads (shingle / gravel and earthen): Unsurfaced Road Condition Index (URCI),
# US Army TM 5-626 / ERDC distress list, codes U1-U7.
_UNSURF = [
    (81, "U1", "IMPROPER CROSS SECTION", "m", False),
    (82, "U2", "INADEQUATE ROADSIDE DRAINAGE", "m", False),
    (83, "U3", "CORRUGATIONS", "m2", False),
    (84, "U4", "DUST", "m", False),
    (85, "U5", "POTHOLES (UNSURFACED)", "count", True),
    (86, "U6", "RUTS (UNSURFACED)", "m2", True),
    (87, "U7", "LOOSE AGGREGATE", "m", True),
]
for _c, _l, _n, _u, _mvp in _UNSURF:
    CATALOGUE[_c] = Distress(_c, _n, _u, "URCI (TM 5-626)", _mvp, True, "UNSURFACED", "", _l)

for _c in range(1, 21):
    CATALOGUE[_c] = Distress(**{**CATALOGUE[_c].__dict__, "label": str(_c)})

BY_NAME = {d.name: d for d in CATALOGUE.values()}
DISTRESS_NAMES = [d.name for d in CATALOGUE.values()]

# The five pavement types offered in the app's drop-down (first = default)
PAVEMENT_TYPES = ["ASPHALT CONCRETE", "SURFACE TREATMENT", "PAVER", "SHINGLE", "EARTHEN"]
PAVEMENT_FAMILY = {
    "ASPHALT CONCRETE": "ASPHALT",    # ASTM D6433-18 asphalt (AC) distresses 1-20
    "SURFACE TREATMENT": "ASPHALT",   # bituminous surface treatment, same AC catalogue
    "PAVER": "PAVER",                 # interlocking concrete block pavers I1-I11
    "SHINGLE": "UNSURFACED",          # gravel / shingle road, URCI U1-U7
    "EARTHEN": "UNSURFACED",          # earth road, URCI U1-U7
}
FAMILY_STANDARD = {
    "ASPHALT": "ASTM D6433-18 (asphalt-surfaced roads)",
    "PAVER": "ASTM E2840 / PAVER interlocking concrete pavement distresses",
    "UNSURFACED": "URCI, US Army TM 5-626 (unsurfaced roads)",
}
# Name written to the PAVER template's PAVEMENT_TYPE column
PAVER_TEMPLATE_TYPE = {
    "ASPHALT CONCRETE": "ASPHALT CONCRETE", "SURFACE TREATMENT": "ASPHALT CONCRETE",
    "PAVER": "INTERLOCK TILES", "SHINGLE": "UNPAVED", "EARTHEN": "EARTHEN ROAD",
}
ROAD_WIDTHS = [3.65, 5.5, 7.3]   # drop-down options in metres (default 5.5)


def family_of(pavement_type: str) -> str:
    return PAVEMENT_FAMILY.get(str(pavement_type).upper(), "ASPHALT")


def catalogue(family: str) -> list[Distress]:
    return [d for d in CATALOGUE.values() if d.family == family]


def distress_names(family: str) -> list[str]:
    return [d.name for d in catalogue(family)]


def is_astm_asphalt(pavement_type: str) -> bool:
    return family_of(pavement_type) == "ASPHALT"


# Severity rules in words, used by the report and by the AI agent
RULES = {
    1: "Alligator cracking X1.5: L fine hairline cracks, few interconnections, not spalled; M network, lightly "
       "spalled; H pieces well defined, spalled at edges, may rock. Measured in m2.",
    3: "Block cracking X1.7: blocks 0.3x0.3 m to 3x3 m; severity of the defining cracks: <10 mm L, 10-75 mm M, "
       ">75 mm H. m2.",
    7: "Edge cracking X1.11: within 0.3-0.5 m of the pavement edge; L no breakup, M some breakup and ravelling, "
       "H considerable breakup. Linear m.",
    10: "Longitudinal & transverse cracking X1.14: nonfilled width <10 mm L, 10-75 mm M, >75 mm H (or "
        "surrounded by severe random cracking). Linear m.",
    11: "Patching X1.15: L good condition, M moderately deteriorated, H badly deteriorated; m2. Distresses "
        "inside a patch are not recorded separately.",
    13: "Potholes X1.17 / Table X1.1: by average diameter (100-200, 200-450, 450-750 mm) and max depth "
        "(13-25, 25-50, >50 mm). >750 mm: area/0.5 m2 = number of holes, M if depth <=25 mm else H. Count.",
    19: "Ravelling X1.23: M >20 missing coarse particles per m2 or clusters; H very rough and pitted. m2. "
        "If ravelling is present, weathering is not recorded.",
    20: "Weathering X1.24: L beginning wear, M aggregate exposed up to 1/4 width, H more than 1/4. m2.",
    # interlocking pavers (ASTM E2840 / PAVER)
    201: "I1 Damaged pavers: cracked, chipped or broken blocks; L <10% of blocks in the area damaged, "
         "M 10-25% or loose fragments, H >25% or pieces missing. m2 of affected area.",
    203: "I3 Edge restraint: loss or damage of the kerb/edge beam; L slight movement, M visible gap or tilt, "
         "H edge restraint missing and pavers displaced. Linear m.",
    208: "I8 Loss of sand in joints: L sand slightly below block chamfer, M sand loss to >6 mm below chamfer, "
         "H joints open with vegetation or block movement. m2.",
    209: "I9 Missing pavers: blocks missing from the surface; L few single blocks, M groups of blocks, "
         "H large area missing with base exposed. m2.",
    210: "I10 Patching (pavers): area re-laid or patched with another material; L good, M moderately "
         "deteriorated, H badly deteriorated. m2.",
    # unsurfaced roads (URCI, TM 5-626)
    85: "U5 Potholes (unsurfaced): diameter <0.3 m L, 0.3-0.6 m M, >0.6 m H; depth 50-100 mm typical, "
        ">100 mm raises the severity. Count (number of potholes).",
    86: "U6 Ruts (unsurfaced): depth <25 mm L, 25-75 mm M, >75 mm H. m2 of rutted wheel path.",
    87: "U7 Loose aggregate: berm of loose stones on the surface or shoulder; L <50 mm deep, M 50-100 mm, "
        "H >100 mm. Linear m along the road.",
    83: "U3 Corrugations: ripples across the road; L <25 mm deep, M 25-75 mm, H >75 mm. m2.",
    81: "U1 Improper cross section: no crown or camber; L small ponding, M bowl-shaped, H large depressions. m.",
    82: "U2 Inadequate roadside drainage: L minor ponding or debris in ditches, M overgrown or blocked, "
        "H water running on the road. m.",
    84: "U4 Dust: L thin cloud, M moderate cloud partly blocking vision, H thick cloud, severe visibility loss. "
        "Rated per section while driving.",
}


# ---------------------------------------------------------------- severity rules

def crack_width_severity(width_mm: float) -> str:
    """X1.7 / X1.12 / X1.14: nonfilled crack width <10 mm L, 10-75 mm M, >75 mm H."""
    if width_mm < 10:
        return "LOW"
    if width_mm < 75:
        return "MEDIUM"
    return "HIGH"


def alligator_severity(mesh_density: float, spalling_index: float) -> str:
    """X1.5.1: L hairline, few interconnections, not spalled; M network, lightly spalled;
    H well-defined pieces spalled at edges.

    mesh_density: interconnection ratio of the crack network (0-1, from junction count)
    spalling_index: dark-area ratio along cracks (0-1), proxy for spalled edges
    """
    if spalling_index > 0.35 or (mesh_density > 0.6 and spalling_index > 0.2):
        return "HIGH"
    if mesh_density > 0.45 or spalling_index > 0.2:
        return "MEDIUM"
    return "LOW"


def edge_crack_severity(width_mm: float, breakup_index: float) -> str:
    """X1.11.1: L no breakup; M some breakup and raveling; H considerable breakup."""
    if breakup_index > 0.35:
        return "HIGH"
    if breakup_index > 0.15 or width_mm >= 10:
        return "MEDIUM"
    return "LOW"


def pothole_severity(diameter_mm: float, depth_mm: float | None = None) -> tuple[str, float]:
    """Table X1.1 and X1.17.1.2. Returns (severity, equivalent count).

    Depth cannot be measured from a single camera; when unknown, 25-50 mm is assumed and the
    event is flagged for review.
    """
    depth = 37.5 if depth_mm is None else depth_mm
    if diameter_mm > 750:
        # area / 0.5 m2 = equivalent number of holes; M if depth <= 25 mm else H
        area = 3.14159 * (diameter_mm / 2000.0) ** 2
        return ("MEDIUM" if depth <= 25 else "HIGH"), max(1.0, round(area / 0.5, 1))
    col = 0 if diameter_mm < 200 else (1 if diameter_mm < 450 else 2)
    if depth <= 25:
        row = ("LOW", "LOW", "MEDIUM")
    elif depth <= 50:
        row = ("LOW", "MEDIUM", "HIGH")
    else:
        row = ("MEDIUM", "MEDIUM", "HIGH")
    return row[col], 1.0


def patch_severity(roughness: float, crack_density: float) -> str:
    """X1.15.1: L good condition; M moderately deteriorated; H badly deteriorated."""
    if roughness > 0.55 or crack_density > 0.25:
        return "HIGH"
    if roughness > 0.35 or crack_density > 0.10:
        return "MEDIUM"
    return "LOW"


def ravelling_severity(pit_density_per_m2: float) -> str:
    """X1.23.1: L 5-20 missing particles per m2; M >20 per m2 or clusters; H very rough and pitted."""
    if pit_density_per_m2 > 60:
        return "HIGH"
    if pit_density_per_m2 > 20:
        return "MEDIUM"
    return "LOW"


def weathering_severity(texture_index: float) -> str:
    """X1.24.1: L beginning to show wear; M aggregate exposed up to 1/4 width; H more than 1/4."""
    if texture_index > 0.6:
        return "HIGH"
    if texture_index > 0.35:
        return "MEDIUM"
    return "LOW"


def unsurfaced_pothole_severity(diameter_mm: float) -> str:
    """URCI potholes: diameter <0.3 m L, 0.3-0.6 m M, >0.6 m H (depth assumed 50-100 mm, review)."""
    if diameter_mm < 300:
        return "LOW"
    if diameter_mm <= 600:
        return "MEDIUM"
    return "HIGH"


def paver_area_severity(index: float) -> str:
    """Paver damage / sand loss proxy: L minor, M moderate, H severe (always reviewed)."""
    if index > 0.6:
        return "HIGH"
    if index > 0.3:
        return "MEDIUM"
    return "LOW"
