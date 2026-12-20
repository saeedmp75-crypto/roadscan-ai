"""Video -> frames by distance -> detections -> merged events -> interval totals."""
from __future__ import annotations

import os
import re
import tempfile
from dataclasses import asdict, dataclass
from typing import Callable

import cv2
import numpy as np
import pandas as pd

from . import astm
from .detect import remap_for_surface, Calibration, ClassicalDetector, annotate
from .srt import chainage_at, synthetic_log, time_at_chainage


@dataclass
class SurveyInfo:
    survey_id: str = "S_SB_C0019_INS_03_R4"
    road_name: str = ""
    direction: str = "Forward"
    survey_date: str = ""
    surveyor: str = ""
    road_width_m: float = 5.5
    pavement_type: str = "ASPHALT CONCRETE"
    sample_unit_m: int = 500
    pms_start_m: float = 0.0     # PMS / LRS chainage of survey chainage 0


# ------------------------------------------------------------------ video input

def download_video(url: str, dest_dir: str | None = None) -> str:
    """Download a video from a direct URL, Google Drive share link or YouTube. Returns a path."""
    dest_dir = dest_dir or tempfile.mkdtemp(prefix="roadscan_")
    url = url.strip()
    if not re.match(r"^https?://", url):
        raise ValueError("Paste a full http(s) link to the video.")
    if "youtube.com" in url or "youtu.be" in url:
        try:
            import yt_dlp
        except ImportError as e:  # pragma: no cover
            raise RuntimeError("YouTube links need the yt-dlp package.") from e
        opts = {"outtmpl": os.path.join(dest_dir, "video.%(ext)s"), "format": "mp4[height<=720]/best[height<=720]/best",
                "quiet": True, "noplaylist": True}
        with yt_dlp.YoutubeDL(opts) as ydl:
            info = ydl.extract_info(url, download=True)
            return ydl.prepare_filename(info)
    m = re.search(r"drive\.google\.com/(?:file/d/|open\?id=|uc\?id=|uc\?export=download&id=)([\w-]+)", url) \
        or re.search(r"[?&]id=([\w-]+)", url) if "google.com" in url else None
    import requests
    path = os.path.join(dest_dir, "video.mp4")
    sess = requests.Session()
    if m:
        r = _drive_response(sess, m.group(1))
    else:
        r = sess.get(url, stream=True, timeout=60)
    with r:
        r.raise_for_status()
        if "text/html" in r.headers.get("content-type", ""):
            raise ValueError("The link opened a web page, not a video file. For Google Drive, set sharing to "
                             "'Anyone with the link'; otherwise use a direct link to the .mp4 file.")
        with open(path, "wb") as f:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)
    if os.path.getsize(path) < 10_000:
        raise ValueError("The downloaded file is too small to be a video. Check that the link is public.")
    return path


def _drive_response(sess, file_id: str):
    """Open a Google Drive file for streaming. Large files first show a 'can't scan for viruses' page
    with a form; its hidden fields (confirm, uuid) are sent back to get the file itself."""
    url = "https://drive.usercontent.google.com/download"
    params = {"id": file_id, "export": "download", "confirm": "t"}
    r = sess.get(url, params=params, stream=True, timeout=60)
    if "text/html" not in r.headers.get("content-type", ""):
        return r
    html = r.text
    r.close()
    form = re.search(r'<form[^>]+action="([^"]+)"(.*?)</form>', html, re.S)
    if form:
        action = form.group(1).replace("&amp;", "&")
        fields = dict(re.findall(r'<input[^>]+name="([^"]+)"[^>]+value="([^"]*)"', form.group(2)))
        return sess.get(action, params=fields, stream=True, timeout=60)
    # older Drive pages: confirm token in a link or cookie
    tok = re.search(r"confirm=([\w-]+)", html)
    tok = tok.group(1) if tok else next((v for k, v in sess.cookies.items() if k.startswith("download_warning")), "t")
    return sess.get("https://drive.google.com/uc", params={"export": "download", "id": file_id, "confirm": tok},
                    stream=True, timeout=60)
    return path


def video_meta(path: str) -> dict:
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise ValueError("Could not open the video file.")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    return {"fps": fps, "frames": n, "width": w, "height": h, "duration_s": n / fps if fps else 0}


# ------------------------------------------------------------------ processing

def plan_frames(log: pd.DataFrame, fps: float, n_frames: int, interval_m: float) -> pd.DataFrame:
    """Pick one frame each `interval_m` of travel (drops stationary frames automatically)."""
    d0, d1 = float(log["distance_m"].min()), float(log["distance_m"].max())
    targets = np.arange(d0, d1, interval_m)
    times = time_at_chainage(log, targets)
    idx = np.clip(np.round(times * fps).astype(int), 0, max(n_frames - 1, 0))
    plan = pd.DataFrame({"frame": idx, "t_s": idx / fps})
    plan = plan.drop_duplicates("frame").reset_index(drop=True)
    plan["chainage_m"] = chainage_at(log, plan["t_s"])
    return plan


def process_video(path: str, log: pd.DataFrame | None, cal: Calibration, survey: SurveyInfo,
                  detector=None, progress: Callable[[float, str], None] | None = None,
                  max_width: int = 960, keep_frames: int = 300) -> dict:
    """Run the full pipeline. Returns dict with detections, frames (jpg bytes) and plan."""
    meta = video_meta(path)
    if log is None:
        log = synthetic_log(meta["duration_s"], 30.0, survey.survey_id)
    detector = detector or ClassicalDetector()
    cal.surface = astm.family_of(survey.pavement_type)
    plan = plan_frames(log, meta["fps"], meta["frames"], cal.depth_m)
    wanted = dict(zip(plan["frame"], range(len(plan))))
    cap = cv2.VideoCapture(path)
    rows, frames = [], {}
    i, done = 0, 0
    last = int(plan["frame"].max()) if len(plan) else -1
    while i <= last:
        ok = cap.grab()
        if not ok:
            break
        if i in wanted:
            ok, img = cap.retrieve()
            if ok:
                if img.shape[1] > max_width:
                    s = max_width / img.shape[1]
                    img = cv2.resize(img, (max_width, int(img.shape[0] * s)), interpolation=cv2.INTER_AREA)
                k = wanted[i]
                ch = float(plan.at[k, "chainage_m"])
                dets, info = detector.analyse(img, cal)
                dets = remap_for_surface(dets, cal.surface)
                zone0 = ch + cal.near_offset_m
                for d in dets:
                    rows.append({
                        "frame": i, "t_s": round(i / meta["fps"], 2), "camera_chainage_m": round(ch, 1),
                        "chainage_start": round(zone0 + d.y0_m, 1), "chainage_end": round(zone0 + d.y1_m, 1),
                        "code": d.code, "distress": d.name, "severity": d.severity,
                        "quantity": round(float(d.quantity), 3), "unit": d.unit,
                        "confidence": round(d.confidence, 2), "width_mm": None if d.width_mm is None else round(d.width_mm, 1),
                        "lateral_m": round((d.x0_m + d.x1_m) / 2, 2), "review": bool(d.review) or d.confidence < 0.45,
                        "note": d.note,
                    })
                if len(frames) < keep_frames:
                    ann, bev = annotate(img, dets, info, cal, ch)
                    small = cv2.resize(ann, (640, int(ann.shape[0] * 640 / ann.shape[1])))
                    frames[i] = {"chainage_m": ch, "jpg": cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes(),
                                 "bev": cv2.imencode(".jpg", bev, [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes(),
                                 "n": sum(1 for d in dets if d.code not in (19, 20, 87, 208))}
                done += 1
                if progress and (done % 5 == 0 or done == len(plan)):
                    progress(done / len(plan), f"Frame {done}/{len(plan)} - chainage {ch:,.0f} m")
        i += 1
    cap.release()
    det = pd.DataFrame(rows)
    return {"detections": det, "frames": frames, "plan": plan, "meta": meta, "log": log,
            "calibration": asdict(cal), "detector": getattr(detector, "name", "detector")}


# ------------------------------------------------------------------ events

EVENT_COLS = ["event_id", "code", "distress", "severity", "chainage_start", "chainage_end", "length_m",
              "quantity", "unit", "confidence", "frames", "review", "note", "edited"]


def merge_events(det: pd.DataFrame, gap_m: float = 3.0, min_conf: float = 0.0) -> pd.DataFrame:
    """Merge frame detections of the same distress and severity into events along chainage."""
    if det is None or det.empty:
        return pd.DataFrame(columns=EVENT_COLS)
    d = det[det["confidence"] >= min_conf].copy()
    events = []
    for (code, sev), g in d.groupby(["code", "severity"], sort=False):
        g = g.sort_values("chainage_start")
        unit = g["unit"].iloc[0]
        if unit == "count":
            # same pothole seen in two frames: within 1 m and similar lateral position
            used = np.zeros(len(g), bool)
            arr = g.to_dict("records")
            for a in range(len(arr)):
                if used[a]:
                    continue
                grp = [arr[a]]
                used[a] = True
                for b in range(a + 1, len(arr)):
                    if not used[b] and abs(arr[b]["chainage_start"] - arr[a]["chainage_start"]) < 1.0 \
                            and abs(arr[b]["lateral_m"] - arr[a]["lateral_m"]) < 0.5:
                        grp.append(arr[b])
                        used[b] = True
                events.append(_event(code, sev, grp, max(x["quantity"] for x in grp)))
            continue
        cur = []
        for r in g.to_dict("records"):
            if cur and r["chainage_start"] - max(x["chainage_end"] for x in cur) > gap_m:
                events.append(_event(code, sev, cur, sum(x["quantity"] for x in cur)))
                cur = []
            cur.append(r)
        if cur:
            events.append(_event(code, sev, cur, sum(x["quantity"] for x in cur)))
    ev = pd.DataFrame(events)
    ev = ev.sort_values(["chainage_start", "code"]).reset_index(drop=True)
    ev.insert(0, "event_id", np.arange(1, len(ev) + 1))
    return ev[EVENT_COLS]


def _event(code, sev, recs, qty):
    s = min(r["chainage_start"] for r in recs)
    e = max(r["chainage_end"] for r in recs)
    unit = recs[0]["unit"]
    if unit == "count":
        e = s
    return {"code": int(code), "distress": astm.CATALOGUE[int(code)].name, "severity": sev,
            "chainage_start": round(s, 1), "chainage_end": round(e, 1), "length_m": round(e - s, 1),
            "quantity": round(float(qty), 2), "unit": unit,
            "confidence": round(float(np.mean([r["confidence"] for r in recs])), 2),
            "frames": ",".join(str(r["frame"]) for r in recs[:50]),
            "review": any(r["review"] for r in recs), "note": recs[0].get("note", ""), "edited": False}


def rescale_for_width(ev: pd.DataFrame, old_w: float, new_w: float) -> pd.DataFrame:
    """Rescale quantities when road width changes after processing (lateral scale only)."""
    if ev.empty or abs(old_w - new_w) < 1e-9:
        return ev
    f = new_w / old_w
    ev = ev.copy()
    area = ev["unit"] == "m2"
    trans = (ev["unit"] == "m") & ev["note"].astype(str).str.contains("transverse")
    ev.loc[area | trans, "quantity"] = (ev.loc[area | trans, "quantity"] * f).round(2)
    return ev


# ------------------------------------------------------------------ intervals and sample units

def interval_totals(ev: pd.DataFrame, interval_m: float, start: float, end: float) -> pd.DataFrame:
    """Totals per interval by distress and severity. Events crossing a boundary are split in
    proportion; point events (potholes) go to the interval that contains them."""
    edges = np.arange(np.floor(start / interval_m) * interval_m, end + interval_m, interval_m)
    rows = []
    for r in ev.to_dict("records"):
        s, e, q = float(r["chainage_start"]), float(r["chainage_end"]), float(r["quantity"])
        if r["unit"] == "count" or e <= s:
            k = int(np.clip(np.searchsorted(edges, s, side="right") - 1, 0, len(edges) - 2))
            rows.append((edges[k], edges[k + 1], r["distress"], r["severity"], r["unit"], q))
            continue
        for k in range(len(edges) - 1):
            a, b = max(s, edges[k]), min(e, edges[k + 1])
            if b > a:
                rows.append((edges[k], edges[k + 1], r["distress"], r["severity"], r["unit"], q * (b - a) / (e - s)))
    df = pd.DataFrame(rows, columns=["from_m", "to_m", "distress", "severity", "unit", "quantity"])
    if df.empty:
        return df
    return df.groupby(["from_m", "to_m", "distress", "severity", "unit"], as_index=False)["quantity"].sum().round(2)


def sample_units(start: float, end: float, unit_m: float) -> list[tuple[float, float]]:
    """Sample units of unit_m; a last remainder shorter than half a unit joins the previous one."""
    edges = list(np.arange(start, end, unit_m)) + [end]
    if len(edges) > 2 and (edges[-1] - edges[-2]) < unit_m / 2:
        edges.pop(-2)
    return [(round(float(a), 1), round(float(b), 1)) for a, b in zip(edges[:-1], edges[1:])]


def section_summary(ev: pd.DataFrame, survey: SurveyInfo, start: float, end: float) -> pd.DataFrame:
    units = sample_units(start, end, survey.sample_unit_m)
    rows = []
    for n, (a, b) in enumerate(units, 1):
        row = {"SECTION_NUMBER": n, "SECTION_ID": f"{survey.survey_id}_{n:02d}", "SURVEY_START": a, "SURVEY_END": b,
               "PMS_START": round(survey.pms_start_m + a, 1), "PMS_END": round(survey.pms_start_m + b, 1),
               "LANE_WIDTH": survey.road_width_m, "PAVEMENT_TYPE": survey.pavement_type,
               "LENGTH": round(b - a, 1), "SECTION_AREA": round((b - a) * survey.road_width_m, 1)}
        rows.append(row)
    sec = pd.DataFrame(rows)
    # quantities per section / code / severity
    q = {}
    for r in ev.to_dict("records"):
        s, e, qty = float(r["chainage_start"]), float(r["chainage_end"]), float(r["quantity"])
        for n, (a, b) in enumerate(units, 1):
            if r["unit"] == "count" or e <= s:
                if (a <= s or n == 1) and (s < b or n == len(units)):
                    q[(n, r["code"], r["severity"])] = q.get((n, r["code"], r["severity"]), 0) + qty
                    break
            else:
                # parts of an event before the first or after the last unit belong to that end unit
                a = -1e12 if n == 1 else a
                b = 1e12 if n == len(units) else b
                lo, hi = max(s, a), min(e, b)
                if hi > lo:
                    q[(n, r["code"], r["severity"])] = q.get((n, r["code"], r["severity"]), 0) + qty * (hi - lo) / (e - s)
    for (n, code, sev), v in q.items():
        col = f"{code}_{astm.SEV_LETTER[sev]}_Qty"
        if col not in sec:
            sec[col] = 0.0
        sec.loc[sec["SECTION_NUMBER"] == n, col] = round(v, 2)
    qty_cols = [c for c in sec.columns if c.endswith("_Qty")]
    sec[qty_cols] = sec[qty_cols].fillna(0.0)
    area_cols = [c for c in qty_cols if astm.CATALOGUE[int(c.split("_")[0])].unit == "m2"
                 and int(c.split("_")[0]) not in (20, 208)]
    sec["DISTRESSED_AREA_M2"] = sec[area_cols].sum(axis=1).round(2) if area_cols else 0.0
    sec["DISTRESS_%"] = (100 * sec["DISTRESSED_AREA_M2"] / sec["SECTION_AREA"]).round(2)
    return sec
