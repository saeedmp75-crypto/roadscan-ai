"""Parse Roadroid .srt logs (one GPS record per second) into a chainage table."""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

_TIME = re.compile(r"(\d+):(\d+):(\d+)[,.](\d+)\s*-->\s*(\d+):(\d+):(\d+)[,.](\d+)")
_FIELDS = {
    "speed_kmh": re.compile(r"Speed:\s*(-?[\d.]+)"),
    "eiri": re.compile(r"Eiri:\s*(-?[\d.]+)"),
    "distance_m": re.compile(r"Distance:\s*(-?[\d.]+)"),
    "lon": re.compile(r"Lon:\s*(-?[\d.]+)"),
    "lat": re.compile(r"Lat:\s*(-?[\d.]+)"),
}
_ROAD = re.compile(r"RoadId:\s*(\S+)")


def parse_srt(text: str) -> pd.DataFrame:
    """Return one row per subtitle block: t_start (s), speed, eiri, distance, lon, lat, road_id."""
    rows = []
    for block in re.split(r"\r?\n\s*\r?\n", text.strip()):
        m = _TIME.search(block)
        if not m:
            continue
        h, mi, s, ms = (int(x) for x in m.groups()[:4])
        row = {"t_s": h * 3600 + mi * 60 + s + ms / 1000.0}
        for key, rx in _FIELDS.items():
            f = rx.search(block)
            row[key] = float(f.group(1)) if f else np.nan
        r = _ROAD.search(block)
        row["road_id"] = r.group(1) if r else None
        rows.append(row)
    df = pd.DataFrame(rows)
    if df.empty:
        raise ValueError("No Roadroid records found in the .srt file.")
    df = df.sort_values("t_s").reset_index(drop=True)
    # Distance must never go backwards
    df["distance_m"] = df["distance_m"].ffill().fillna(0).cummax()
    return df


def chainage_at(log: pd.DataFrame, t_s) -> np.ndarray:
    """Interpolate chainage (m) for one or more video timestamps (s)."""
    return np.interp(np.asarray(t_s, dtype=float), log["t_s"].to_numpy(), log["distance_m"].to_numpy())


def time_at_chainage(log: pd.DataFrame, ch_m) -> np.ndarray:
    """Inverse lookup: first video time at which the vehicle reaches chainage ch_m."""
    d = log["distance_m"].to_numpy()
    t = log["t_s"].to_numpy()
    # make strictly increasing for interpolation
    keep = np.concatenate([[True], np.diff(d) > 0])
    return np.interp(np.asarray(ch_m, dtype=float), d[keep], t[keep])


def synthetic_log(duration_s: float, speed_kmh: float, road_id: str = "ROAD") -> pd.DataFrame:
    """Chainage log for a video without .srt, assuming constant speed."""
    t = np.arange(0, max(duration_s, 1) + 1, 1.0)
    return pd.DataFrame({
        "t_s": t, "speed_kmh": speed_kmh, "eiri": np.nan,
        "distance_m": t * speed_kmh / 3.6, "lon": np.nan, "lat": np.nan, "road_id": road_id,
    })


def data_quality(log: pd.DataFrame, jump_m: float = 30.0) -> pd.DataFrame:
    """List stationary periods, chainage jumps and missing GPS in the log."""
    issues = []
    d = log["distance_m"].to_numpy()
    t = log["t_s"].to_numpy()
    step = np.diff(d, prepend=d[0])
    # stationary runs
    still = (log["speed_kmh"].fillna(0).to_numpy() <= 1) & (step <= 0.05)
    i = 0
    while i < len(still):
        if still[i]:
            j = i
            while j + 1 < len(still) and still[j + 1]:
                j += 1
            if j - i + 1 >= 3:
                issues.append({"type": "Stationary", "t_start_s": t[i], "t_end_s": t[j],
                               "chainage_m": round(d[i], 1),
                               "detail": f"Vehicle stopped {j - i + 1} s - frames dropped"})
            i = j + 1
        else:
            i += 1
    for k in np.where(step > jump_m)[0]:
        issues.append({"type": "Chainage jump", "t_start_s": t[k - 1], "t_end_s": t[k],
                       "chainage_m": round(d[k], 1), "detail": f"{step[k]:.1f} m in one record"})
    gaps = np.where(np.diff(t) > 1.5)[0]
    for k in gaps:
        issues.append({"type": "Time gap", "t_start_s": t[k], "t_end_s": t[k + 1],
                       "chainage_m": round(d[k], 1), "detail": f"{t[k + 1] - t[k]:.1f} s without record"})
    if log["lat"].isna().any():
        issues.append({"type": "Missing GPS", "t_start_s": None, "t_end_s": None, "chainage_m": None,
                       "detail": f"{int(log['lat'].isna().sum())} records without coordinates"})
    return pd.DataFrame(issues, columns=["type", "t_start_s", "t_end_s", "chainage_m", "detail"])
