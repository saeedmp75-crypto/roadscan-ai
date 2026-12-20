"""Distress detection and measurement on road-survey frames.

Two detectors are available:

* ``ClassicalDetector`` (default, CPU only): image processing on a bird's-eye view of the near
  field of the lane. Cracks come from a morphological black-hat map; the crack network is
  classified into alligator, block, edge and longitudinal/transverse cracking from its geometry;
  potholes are compact dark blobs; patches are uniform rectangular regions that differ from the
  surrounding surface; ravelling and weathering come from surface texture.
* ``YoloDetector`` (optional): any Ultralytics YOLO road-damage model (for example trained on
  RDD2022). Its boxes are projected to the road plane and measured the same way.

All quantities are in ASTM units (m2, m, count) using a calibration built from the road width.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from . import astm


# ------------------------------------------------------------------ calibration

@dataclass
class Calibration:
    """Maps the near-field road trapezoid in the frame to a metric bird's-eye view.

    Fractions are of frame width / height. Defaults suit a windshield phone mount
    (Roadroid) with the bonnet in the bottom ~15 % of the frame.
    """
    road_width_m: float = 5.5
    near_offset_m: float = 3.0     # distance from camera to bottom edge of the zone
    depth_m: float = 4.5           # length of road covered by the zone
    y_top: float = 0.66
    y_bottom: float = 0.82
    top_left: float = 0.19
    top_right: float = 0.95
    bottom_left: float = -0.10
    bottom_right: float = 1.18
    bev_width_px: int = 440
    surface: str = "ASPHALT"       # pavement family: ASPHALT, PAVER or UNSURFACED

    @property
    def m_per_px(self) -> float:
        return self.road_width_m / self.bev_width_px

    @property
    def bev_height_px(self) -> int:
        return int(round(self.depth_m / self.m_per_px))

    def src_points(self, w: int, h: int) -> np.ndarray:
        return np.float32([
            [self.top_left * w, self.y_top * h], [self.top_right * w, self.y_top * h],
            [self.bottom_right * w, self.y_bottom * h], [self.bottom_left * w, self.y_bottom * h],
        ])

    def homography(self, w: int, h: int) -> tuple[np.ndarray, np.ndarray]:
        bw, bh = self.bev_width_px, self.bev_height_px
        dst = np.float32([[0, 0], [bw, 0], [bw, bh], [0, bh]])
        H = cv2.getPerspectiveTransform(self.src_points(w, h), dst)
        return H, np.linalg.inv(H)


# ------------------------------------------------------------------ results

@dataclass
class Detection:
    code: int
    severity: str
    quantity: float
    unit: str
    confidence: float
    y0_m: float                    # start along the zone (m from zone bottom)
    y1_m: float                    # end along the zone
    x0_m: float                    # lateral offset from the left road edge
    x1_m: float
    width_mm: float | None = None
    review: bool = False
    note: str = ""
    polygon_bev: np.ndarray | None = field(default=None, repr=False)

    @property
    def name(self) -> str:
        return astm.CATALOGUE[self.code].name


# ------------------------------------------------------------------ helpers

def skeletonize(mask: np.ndarray) -> np.ndarray:
    """Morphological skeleton of a binary uint8 mask (0/255)."""
    skel = np.zeros_like(mask)
    img = mask.copy()
    k = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    for _ in range(64):
        eroded = cv2.erode(img, k)
        opened = cv2.dilate(eroded, k)
        skel = cv2.bitwise_or(skel, cv2.subtract(img, opened))
        img = eroded
        if not cv2.countNonZero(img):
            break
    return skel


def _branch_points(skel: np.ndarray) -> int:
    s = (skel > 0).astype(np.uint8)
    nb = cv2.filter2D(s, -1, np.ones((3, 3), np.float32), borderType=cv2.BORDER_CONSTANT) - s
    return int(np.count_nonzero((s == 1) & (nb >= 3)))


def road_mask_bev(bev_bgr: np.ndarray, surface: str = "ASPHALT") -> np.ndarray:
    """Road-surface pixels, 0/255 mask. Asphalt: low saturation, not vegetation, not soil.
    Pavers and unsurfaced (shingle / earthen) roads: brownish and reddish hues are road too."""
    hsv = cv2.cvtColor(bev_bgr, cv2.COLOR_BGR2HSV)
    hch, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    green = (hch > 30) & (hch < 90) & (s > 45)
    if surface == "ASPHALT":
        soil = (hch >= 8) & (hch <= 28) & (s > 70)
        m = ((s < 80) & (v > 25) & (v < 250) & ~green & ~soil).astype(np.uint8) * 255
    else:
        warm = ((hch <= 30) | (hch >= 160)) & (s < 170)
        m = (((s < 80) | warm) & (v > 25) & (v < 250) & ~green).astype(np.uint8) * 255
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
    # keep the largest component (the carriageway)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m)
    if n > 1:
        big = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        m = np.where(lab == big, 255, 0).astype(np.uint8)
    return m


# ------------------------------------------------------------------ classical detector

class ClassicalDetector:
    name = "Built-in computer vision (CPU)"

    def __init__(self, sensitivity: float = 1.0):
        # sensitivity > 1 finds more (lower thresholds); < 1 finds less
        self.k = float(sensitivity)

    def analyse(self, frame_bgr: np.ndarray, cal: Calibration) -> tuple[list[Detection], dict]:
        h, w = frame_bgr.shape[:2]
        H, Hinv = cal.homography(w, h)
        bw, bh = cal.bev_width_px, cal.bev_height_px
        bev = cv2.warpPerspective(frame_bgr, H, (bw, bh), flags=cv2.INTER_LINEAR)
        mpp = cal.m_per_px
        road = road_mask_bev(bev, cal.surface)
        road_frac = cv2.countNonZero(road) / float(bw * bh)
        info = {"bev": bev, "road_mask": road, "H": H, "Hinv": Hinv, "road_frac": road_frac,
                "crack_mask": np.zeros((bh, bw), np.uint8)}
        if road_frac < 0.25:
            info["skipped"] = "road not visible"
            return [], info

        gray = cv2.cvtColor(bev, cv2.COLOR_BGR2GRAY)
        gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4)).apply(gray)
        inner = cv2.erode(road, np.ones((7, 7), np.uint8))
        vals = gray[inner > 0]
        if vals.size < 500:
            return [], info
        med = float(np.median(vals))

        dets: list[Detection] = []

        # ---- potholes: compact, strongly dark blobs at a coarse scale
        bg = cv2.medianBlur(gray, 51)
        dark = cv2.subtract(bg, cv2.GaussianBlur(gray, (7, 7), 0))
        pot_thr = 50 / self.k
        vch = cv2.cvtColor(bev, cv2.COLOR_BGR2HSV)[..., 2]
        pot = ((dark > pot_thr) & (inner > 0)).astype(np.uint8) * 255
        pot = cv2.morphologyEx(pot, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        pot = cv2.morphologyEx(pot, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
        pot_mask = np.zeros_like(pot)
        n, lab, stats, _ = cv2.connectedComponentsWithStats(pot)
        for i in range(1, n):
            x, y, ww, hh, area = stats[i]
            area_m2 = area * mpp * mpp
            if area_m2 < 0.02 or area_m2 > 3.0 or y <= 2:
                continue
            # very dark blobs are tyres, people or object shadows, not potholes
            if float(np.median(vch[lab == i])) < 45:
                continue
            comp = (lab == i).astype(np.uint8) * 255
            cnts, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            hull = cv2.convexHull(cnts[0])
            solidity = area / max(cv2.contourArea(hull), 1)
            aspect = max(ww, hh) / max(min(ww, hh), 1)
            if solidity < 0.6 or aspect > 3.0:
                continue
            diam_mm = 2000.0 * np.sqrt(area_m2 / np.pi)
            if diam_mm < 150:
                continue
            ring = cv2.dilate(comp, np.ones((9, 9), np.uint8)) & ~comp
            edge_c = float(np.abs(cv2.Laplacian(gray, cv2.CV_16S, ksize=3)[ring > 0]).mean())
            if edge_c < 14 / self.k:
                continue  # soft edge = shadow
            sev, count = astm.pothole_severity(diam_mm, None)
            contrast = float(dark[lab == i].mean())
            conf = float(np.clip(0.45 + (contrast - pot_thr) / 80 + 0.2 * (solidity - 0.6), 0.3, 0.95))
            dets.append(Detection(13, sev, count, "count", conf,
                                  (bh - (y + hh)) * mpp, (bh - y) * mpp, x * mpp, (x + ww) * mpp,
                                  review=True, note=f"dia {diam_mm:.0f} mm, depth assumed 25-50 mm",
                                  polygon_bev=hull.reshape(-1, 2)))
            pot_mask |= comp

        # ---- cracks: black-hat map at fine scale
        bh_map = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT,
                                  cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13)))
        bh_vals = bh_map[inner > 0]
        thr = max(14.0, float(bh_vals.mean() + 3.0 * bh_vals.std())) / self.k
        crack_zone = cv2.erode(road, np.ones((19, 19), np.uint8))
        crack = ((bh_map > thr) & (crack_zone > 0) & (pot_mask == 0)).astype(np.uint8) * 255
        crack = cv2.morphologyEx(crack, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
        # remove specks
        n, lab, stats, _ = cv2.connectedComponentsWithStats(crack)
        keep = np.zeros(n, bool)
        keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= 25
        crack = np.where(keep[lab], 255, 0).astype(np.uint8)
        info["crack_mask"] = crack

        # group crack fragments into features
        joined = cv2.dilate(crack, np.ones((9, 9), np.uint8))
        n, lab, stats, _ = cv2.connectedComponentsWithStats(joined)
        road_cols = np.where(road.any(axis=0))[0]
        left_edge, right_edge = (road_cols.min(), road_cols.max()) if road_cols.size else (0, bw)
        used = np.zeros_like(crack)
        for i in range(1, n):
            x, y, ww, hh, _ = stats[i]
            region = (lab == i)
            cmask = np.where(region, crack, 0).astype(np.uint8)
            px = cv2.countNonZero(cmask)
            if px < 40:
                continue
            skel = skeletonize(cmask)
            length_m = cv2.countNonZero(skel) * mpp
            if length_m < 0.5:
                continue
            # mean crack width: pixel area / skeleton length, minus ~1.5 px of blur and threshold spread
            width_px = px / max(cv2.countNonZero(skel), 1)
            width_mm = max(1.0, (width_px - 1.5) * mpp * 1000.0)
            bpts = _branch_points(skel)
            bbox_m2 = ww * hh * mpp * mpp
            junction_rate = bpts / max(length_m, 1e-6)       # junctions per metre
            # enclosed pieces (holes in the dilated network)
            filled = region.astype(np.uint8) * 255
            cnts, hier = cv2.findContours(filled, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
            holes = [cv2.contourArea(c) * mpp * mpp for c, hh_ in zip(cnts, hier[0]) if hh_[3] >= 0]
            holes = [a for a in holes if a > 0.004]
            # spalling proxy: dark pixels in a band along the crack
            band = cv2.dilate(cmask, np.ones((7, 7), np.uint8)) & ~cmask
            spall = float(np.mean(dark[band > 0] > 22)) if np.any(band) else 0.0
            y0_m, y1_m = (bh - (y + hh)) * mpp, (bh - y) * mpp
            x0_m, x1_m = x * mpp, (x + ww) * mpp
            hull = cv2.convexHull(cv2.findNonZero(cmask)).reshape(-1, 2)
            conf_base = float(np.clip(0.4 + 0.1 * length_m + 0.02 * px / 100, 0.3, 0.9))

            is_network = bbox_m2 > 0.25 and (junction_rate > 2.0 or len(holes) >= 2)
            if is_network:
                area_m2 = float(cv2.contourArea(hull.astype(np.float32))) * mpp * mpp
                area_m2 = max(area_m2, 0.1)
                mean_piece = float(np.mean(holes)) if holes else 0.0
                if mean_piece >= 0.09 and junction_rate < 4.0:
                    sev = astm.crack_width_severity(width_mm)
                    dets.append(Detection(3, sev, area_m2, "m2", conf_base, y0_m, y1_m, x0_m, x1_m,
                                          width_mm, note=f"mean block {mean_piece:.2f} m2",
                                          polygon_bev=hull))
                else:
                    mesh = float(np.clip(junction_rate / 10.0 + 0.1 * len(holes), 0, 1))
                    sev = astm.alligator_severity(mesh, spall)
                    dets.append(Detection(1, sev, area_m2, "m2", min(conf_base + 0.1, 0.95),
                                          y0_m, y1_m, x0_m, x1_m, width_mm,
                                          note=f"{bpts} junctions, spalling {spall:.0%}",
                                          polygon_bev=hull))
            else:
                near_edge = (x - left_edge) * mpp < 0.6 or (right_edge - (x + ww)) * mpp < 0.6
                longitudinal = hh >= ww
                if near_edge and longitudinal:
                    sev = astm.edge_crack_severity(width_mm, spall)
                    dets.append(Detection(7, sev, length_m, "m", conf_base, y0_m, y1_m, x0_m, x1_m,
                                          width_mm, note="within 0.6 m of pavement edge",
                                          polygon_bev=hull))
                else:
                    sev = astm.crack_width_severity(width_mm)
                    kind = "longitudinal" if longitudinal else "transverse"
                    dets.append(Detection(10, sev, length_m, "m", conf_base, y0_m, y1_m, x0_m, x1_m,
                                          width_mm, note=kind, polygon_bev=hull))
            used |= cmask

        # ---- patching: uniform rectangular regions that differ from the surface
        smooth = cv2.GaussianBlur(gray, (21, 21), 0)
        dev = cv2.absdiff(smooth, np.full_like(smooth, int(med)))
        patch = ((dev > 22 / self.k) & (inner > 0)).astype(np.uint8) * 255
        patch = cv2.morphologyEx(patch, cv2.MORPH_OPEN, np.ones((15, 15), np.uint8))
        n, lab, stats, _ = cv2.connectedComponentsWithStats(patch)
        lap = cv2.Laplacian(gray, cv2.CV_16S, ksize=3)
        for i in range(1, n):
            x, y, ww, hh, area = stats[i]
            area_m2 = area * mpp * mpp
            extent = area / float(ww * hh)
            if area_m2 < 0.5 or extent < 0.72:
                continue
            # shadows are soft-edged; patches have sharp, straight edges
            comp = (lab == i).astype(np.uint8) * 255
            edge = cv2.morphologyEx(comp, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
            edge_strength = float(np.abs(lap[edge > 0]).mean()) if np.any(edge) else 0.0
            if edge_strength < 18:
                continue
            region = lab == i
            rough = float(np.clip(np.abs(lap[region]).mean() / 60.0, 0, 1))
            cd = float(np.count_nonzero(crack[region])) / max(area, 1)
            sev = astm.patch_severity(rough, cd)
            cnts, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            dets.append(Detection(11, sev, area_m2, "m2", 0.55,
                                  (bh - (y + hh)) * mpp, (bh - y) * mpp, x * mpp, (x + ww) * mpp,
                                  note=f"extent {extent:.2f}",
                                  polygon_bev=cv2.convexHull(cnts[0]).reshape(-1, 2)))

        # ---- surface texture: ravelling (pits) or weathering (wear) over the remaining area
        free = (inner > 0) & (cv2.dilate(used, np.ones((15, 15), np.uint8)) == 0) & (pot_mask == 0)
        free_m2 = float(np.count_nonzero(free)) * mpp * mpp
        if free_m2 > 1.0:
            hp = cv2.absdiff(gray, cv2.GaussianBlur(gray, (0, 0), 3))
            tex = float(hp[free].mean())
            pits = ((dark > 18 / self.k) & free).astype(np.uint8)
            n, _, stats, _ = cv2.connectedComponentsWithStats(pits)
            small = int(np.sum((stats[1:, cv2.CC_STAT_AREA] >= 3) & (stats[1:, cv2.CC_STAT_AREA] <= 40)))
            pit_density = small / free_m2
            info.update(texture=tex, pit_density=pit_density)
            if pit_density > 20 * self.k ** -1:
                sev = astm.ravelling_severity(pit_density)
                dets.append(Detection(19, sev, free_m2, "m2", 0.6, 0, cal.depth_m, 0, cal.road_width_m,
                                      note=f"{pit_density:.0f} pits/m2"))
            else:
                tex_idx = float(np.clip((tex - 3.0) / 10.0, 0, 1))
                sev = astm.weathering_severity(tex_idx)
                dets.append(Detection(20, sev, free_m2, "m2", 0.7, 0, cal.depth_m, 0, cal.road_width_m,
                                      note=f"texture {tex:.1f}"))
        return dets, info


# ------------------------------------------------------------------ YOLO detector (optional)

# RDD2022 / common road-damage label names -> ASTM code
YOLO_LABEL_MAP = {
    "d00": 10, "longitudinal crack": 10, "longitudinal_crack": 10,
    "d10": 10, "transverse crack": 10, "transverse_crack": 10,
    "d20": 1, "alligator crack": 1, "alligator_crack": 1, "alligator": 1,
    "d40": 13, "pothole": 13, "potholes": 13,
    "d43": None, "d44": None, "d50": None,  # markings, manholes: ignored
    "patch": 11, "patching": 11, "repair": 11,
    "block crack": 3, "edge crack": 7, "ravelling": 19, "raveling": 19,
}


class YoloDetector:
    name = "YOLO road-damage model"

    def __init__(self, weights_path: str, conf: float = 0.25):
        from ultralytics import YOLO  # optional dependency
        self.model = YOLO(weights_path)
        self.conf = conf
        self.fallback = ClassicalDetector()

    def analyse(self, frame_bgr: np.ndarray, cal: Calibration) -> tuple[list[Detection], dict]:
        base, info = self.fallback.analyse(frame_bgr, cal)
        texture = [d for d in base if d.code in (19, 20)]
        h, w = frame_bgr.shape[:2]
        H = info["H"]
        bw, bh = cal.bev_width_px, cal.bev_height_px
        mpp = cal.m_per_px
        res = self.model.predict(frame_bgr, conf=self.conf, verbose=False)[0]
        dets: list[Detection] = []
        names = res.names
        for box, cls, cf in zip(res.boxes.xyxy.cpu().numpy(), res.boxes.cls.cpu().numpy(),
                                res.boxes.conf.cpu().numpy()):
            code = YOLO_LABEL_MAP.get(str(names[int(cls)]).lower())
            if code is None:
                continue
            x0, y0, x1, y1 = box
            pts = np.float32([[x0, y0], [x1, y0], [x1, y1], [x0, y1]]).reshape(-1, 1, 2)
            bev_pts = cv2.perspectiveTransform(pts, H).reshape(-1, 2)
            bev_pts[:, 0] = np.clip(bev_pts[:, 0], 0, bw)
            bev_pts[:, 1] = np.clip(bev_pts[:, 1], 0, bh)
            bx0, by0 = bev_pts.min(axis=0)
            bx1, by1 = bev_pts.max(axis=0)
            if (bx1 - bx0) < 2 or (by1 - by0) < 2:
                continue  # outside the measured zone
            ww_m, hh_m = (bx1 - bx0) * mpp, (by1 - by0) * mpp
            y0_m, y1_m = (bh - by1) * mpp, (bh - by0) * mpp
            if code == 13:
                diam = 1000 * float(np.sqrt(ww_m * hh_m))
                sev, qty = astm.pothole_severity(diam, None)
                unit, review = "count", True
            elif code in (10, 7):
                qty, unit, review = float(max(ww_m, hh_m)), "m", False
                sev = "LOW"
            else:
                qty, unit, review = float(ww_m * hh_m), "m2", False
                sev = "MEDIUM" if code == 1 else "LOW"
            dets.append(Detection(code, sev, qty, unit, float(cf), y0_m, y1_m, bx0 * mpp, bx1 * mpp,
                                  review=review, note="YOLO",
                                  polygon_bev=np.int32([[bx0, by0], [bx1, by0], [bx1, by1], [bx0, by1]])))
        return dets + texture, info


# ------------------------------------------------------------------ drawing

SEV_COLOR = {"LOW": (80, 200, 80), "MEDIUM": (0, 180, 255), "HIGH": (40, 40, 230)}
SHORT = {1: "AC", 3: "BC", 7: "EC", 10: "LT", 11: "PA", 13: "PH", 19: "RV", 20: "WE"}


def annotate(frame_bgr: np.ndarray, dets: list[Detection], info: dict, cal: Calibration,
             chainage_m: float) -> tuple[np.ndarray, np.ndarray]:
    """Return (annotated frame, annotated bird's-eye view)."""
    out = frame_bgr.copy()
    h, w = out.shape[:2]
    src = cal.src_points(w, h).astype(np.int32)
    cv2.polylines(out, [src], True, (255, 255, 0), 2)
    bev = info.get("bev")
    bev = bev.copy() if bev is not None else np.zeros((cal.bev_height_px, cal.bev_width_px, 3), np.uint8)
    cm = info.get("crack_mask")
    if cm is not None and cm.shape == bev.shape[:2]:
        bev[cm > 0] = (0, 0, 255)
    Hinv = info.get("Hinv")
    for d in dets:
        if d.polygon_bev is None or d.code in (19, 20, 87, 208):
            continue
        col = SEV_COLOR.get(d.severity, (255, 255, 255))
        poly = d.polygon_bev.astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(bev, [poly], True, col, 2)
        label = f"{SHORT.get(d.code) or astm.CATALOGUE[d.code].label}-{d.severity[0]}"
        p = poly.reshape(-1, 2).min(axis=0)
        cv2.putText(bev, label, (int(p[0]), max(int(p[1]) - 3, 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 2)
        if Hinv is not None:
            fp = cv2.perspectiveTransform(poly.astype(np.float32), Hinv).astype(np.int32)
            cv2.polylines(out, [fp], True, col, 3)
            q = fp.reshape(-1, 2).min(axis=0)
            cv2.putText(out, label, (int(q[0]), max(int(q[1]) - 6, 20)), cv2.FONT_HERSHEY_SIMPLEX, 0.8, col, 2)
    tex = [d for d in dets if d.code in (19, 20)]
    banner = f"Ch {chainage_m:,.0f} m"
    if tex:
        banner += f" | {tex[0].name.title()} {tex[0].severity.title()}"
    cv2.rectangle(out, (0, 0), (w, 40), (0, 0, 0), -1)
    cv2.putText(out, banner, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
    return out, bev


# ------------------------------------------------------------------ pavement-type mapping

def remap_for_surface(dets: list[Detection], surface: str) -> list[Detection]:
    """Turn the image findings into the distress catalogue of the chosen pavement family.

    ASPHALT (asphalt concrete, surface treatment): ASTM D6433-18 codes, unchanged.
    PAVER (interlocking blocks): cracked/broken areas -> I1 damaged pavers, edge breaks -> I3 edge
    restraint, holes -> I9 missing pavers, patches -> I10, ravelled joints -> I8 loss of sand.
    UNSURFACED (shingle, earthen): holes -> U5 potholes, loose texture -> U7 loose aggregate,
    long wheel-path lines -> U6 ruts. Everything outside the ASTM family is flagged for review.
    """
    if surface == "ASPHALT":
        return dets
    out: list[Detection] = []
    for d in dets:
        box_m2 = max(0.05, (d.x1_m - d.x0_m) * (d.y1_m - d.y0_m))
        length = max(0.1, d.y1_m - d.y0_m)
        base = dict(y0_m=d.y0_m, y1_m=d.y1_m, x0_m=d.x0_m, x1_m=d.x1_m, width_mm=d.width_mm,
                    review=True, polygon_bev=d.polygon_bev)
        if surface == "PAVER":
            if d.code in (1, 3, 10):
                out.append(Detection(201, d.severity, round(box_m2, 3), "m2", d.confidence * 0.85,
                                     note=f"broken/cracked blocks (from {astm.CATALOGUE[d.code].name.lower()})", **base))
            elif d.code == 7:
                out.append(Detection(203, d.severity, d.quantity, "m", d.confidence * 0.85,
                                     note="edge restraint / kerb loss", **base))
            elif d.code == 13:
                out.append(Detection(209, d.severity, round(box_m2, 3), "m2", d.confidence,
                                     note=f"missing blocks; {d.note}", **base))
            elif d.code == 11:
                out.append(Detection(210, d.severity, d.quantity, "m2", d.confidence, note=d.note, **base))
            elif d.code == 19:
                out.append(Detection(208, d.severity, d.quantity, "m2", d.confidence * 0.9,
                                     note="open joints / sand loss", **base))
        else:  # UNSURFACED
            if d.code == 13:
                diam = 1000.0 * max(d.x1_m - d.x0_m, d.y1_m - d.y0_m)
                out.append(Detection(85, astm.unsurfaced_pothole_severity(diam), 1.0, "count", d.confidence,
                                     note=f"dia {diam:.0f} mm, depth to be confirmed", **base))
            elif d.code in (19, 20):
                out.append(Detection(87, d.severity, round(length, 2), "m", d.confidence,
                                     note="loose aggregate berm / surface", **base))
            elif d.code == 10 and "longitudinal" in str(d.note):
                out.append(Detection(86, d.severity, round(length * 0.6, 2), "m2", d.confidence * 0.8,
                                     note="wheel-path rut (0.6 m wide assumed)", **base))
    return out
