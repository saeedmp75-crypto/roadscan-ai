import numpy as np
import pandas as pd

from roadscan import astm
from roadscan.pipeline import interval_totals, merge_events, sample_units
from roadscan.srt import chainage_at, parse_srt

SRT = """1
00:00:00,000 --> 00:00:00,999
Speed: 0 km/h Eiri: -1 Distance: 0 meters
Lon: 68.2 Lat: 26.4
RoadId: R1

2
00:00:01,000 --> 00:00:01,999
Speed: 36 km/h Eiri: 1.2 Distance: 10 meters
Lon: 68.2 Lat: 26.4
RoadId: R1
"""


def test_crack_width_table_x1_14():
    assert astm.crack_width_severity(5) == "LOW"
    assert astm.crack_width_severity(10) == "MEDIUM"
    assert astm.crack_width_severity(74.9) == "MEDIUM"
    assert astm.crack_width_severity(75) == "HIGH"


def test_pothole_table_x1_1():
    assert astm.pothole_severity(150, 20)[0] == "LOW"
    assert astm.pothole_severity(300, 20)[0] == "LOW"
    assert astm.pothole_severity(600, 20)[0] == "MEDIUM"
    assert astm.pothole_severity(150, 40)[0] == "LOW"
    assert astm.pothole_severity(300, 40)[0] == "MEDIUM"
    assert astm.pothole_severity(600, 40)[0] == "HIGH"
    assert astm.pothole_severity(150, 60)[0] == "MEDIUM"
    assert astm.pothole_severity(600, 60)[0] == "HIGH"
    sev, n = astm.pothole_severity(1200, 20)
    assert sev == "MEDIUM" and n >= 2


def test_catalogue_matches_paver_codes():
    assert astm.CATALOGUE[1].name == "ALLIGATOR CRACKING"
    assert astm.CATALOGUE[13].unit == "count"
    assert astm.CATALOGUE[20].name == "WEATHERING"


def test_srt_and_interpolation():
    log = parse_srt(SRT)
    assert len(log) == 2 and log.road_id[0] == "R1"
    assert np.isclose(chainage_at(log, 0.5), 5.0)


def _det(code, s, e, q, sev="LOW", unit="m", lat=1.0):
    return dict(frame=0, t_s=0, camera_chainage_m=s, chainage_start=s, chainage_end=e, code=code,
                distress=astm.CATALOGUE[code].name, severity=sev, quantity=q, unit=unit,
                confidence=0.8, width_mm=5, lateral_m=lat, review=False, note="longitudinal")


def test_merge_and_intervals_add_up():
    det = pd.DataFrame([_det(10, 95, 99, 4), _det(10, 100, 105, 5), _det(13, 150, 150, 1, "MEDIUM", "count"),
                        _det(13, 150.4, 150.4, 1, "MEDIUM", "count")])
    ev = merge_events(det, gap_m=3)
    assert len(ev) == 2  # cracks merged, pothole seen twice counted once
    it = interval_totals(ev, 100, 0, 200)
    assert np.isclose(it[it.unit == "m"].quantity.sum(), 9.0)
    assert it[it.unit == "count"].quantity.sum() == 1


def test_sample_units_merge_short_tail():
    u = sample_units(0, 7216.9, 500)
    assert u[-1][1] == 7216.9 and len(u) == 14


def test_drive_confirm_page_is_followed():
    from roadscan.pipeline import _drive_response

    class R:
        def __init__(self, ctype, text=""):
            self.headers, self.text = {"content-type": ctype}, text

        def close(self):
            pass

    page = ('<form id="download-form" action="https://drive.usercontent.google.com/download" method="get">'
            '<input type="hidden" name="id" value="ABC"><input type="hidden" name="export" value="download">'
            '<input type="hidden" name="confirm" value="t"><input type="hidden" name="uuid" value="U1"></form>')
    calls = []

    class S:
        cookies = {}

        def get(self, url, params=None, **kw):
            calls.append((url, params))
            return R("text/html", page) if len(calls) == 1 else R("video/mp4")

    assert _drive_response(S(), "ABC").headers["content-type"] == "video/mp4"
    assert calls[1][1]["uuid"] == "U1" and calls[1][1]["id"] == "ABC"
