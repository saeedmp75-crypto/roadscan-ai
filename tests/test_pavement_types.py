"""Pavement-type drop-down: catalogues, remapping, exports and the free agent."""
import io
import os

import pytest
from openpyxl import load_workbook

from roadscan import astm
from roadscan.agent import AgentState
from roadscan.detect import Calibration, Detection, remap_for_surface
from roadscan.free_agent import FreeAgent
from roadscan.pipeline import SurveyInfo
from roadscan.srt import parse_srt

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CLIP = os.path.join(HERE, "sample_data", "pilot_clip_2520-3960m.mp4")
SRT = os.path.join(HERE, "sample_data", "pilot_clip_2520-3960m.srt")


def test_dropdown_options_and_families():
    assert astm.ROAD_WIDTHS == [3.65, 5.5, 7.3]
    assert astm.PAVEMENT_TYPES == ["ASPHALT CONCRETE", "SURFACE TREATMENT", "PAVER", "SHINGLE", "EARTHEN"]
    assert [astm.family_of(p) for p in astm.PAVEMENT_TYPES] == ["ASPHALT", "ASPHALT", "PAVER", "UNSURFACED", "UNSURFACED"]
    assert len(astm.catalogue("ASPHALT")) == 20
    assert [d.label for d in astm.catalogue("PAVER")] == [f"I{i}" for i in range(1, 12)]
    assert [d.label for d in astm.catalogue("UNSURFACED")] == [f"U{i}" for i in range(1, 8)]


def _d(code, **kw):
    base = dict(severity="MEDIUM", quantity=1.0, unit="m", confidence=0.7, y0_m=0.0, y1_m=1.0, x0_m=1.0, x1_m=1.5)
    base.update(kw)
    return Detection(code, **base)


def test_remap_paver_and_unsurfaced():
    dets = [_d(10, note="longitudinal"), _d(13, unit="count"), _d(7), _d(20, unit="m2"), _d(19, unit="m2")]
    assert remap_for_surface(dets, "ASPHALT") == dets
    paver = remap_for_surface(dets, "PAVER")
    assert sorted(d.code for d in paver) == [201, 203, 208, 209]
    assert all(d.review for d in paver)
    uns = remap_for_surface(dets, "UNSURFACED")
    assert sorted(d.code for d in uns) == [85, 86, 87, 87]
    assert astm.unsurfaced_pothole_severity(250) == "LOW" and astm.unsurfaced_pothole_severity(800) == "HIGH"


@pytest.mark.parametrize("pavement", ["PAVER", "EARTHEN"])
def test_free_agent_autopilot_per_pavement(pavement):
    st = AgentState(survey=SurveyInfo(pavement_type=pavement, road_width_m=3.65),
                    calibration=Calibration(road_width_m=3.65), video_path=CLIP,
                    log=parse_srt(open(SRT, encoding="utf-8").read()))
    steps = []
    ag = FreeAgent(st, on_step=lambda k, t: steps.append(k))
    out = ag.ask("autopilot up to 10")
    assert "Survey complete" in out
    fam = astm.family_of(pavement)
    assert set(st.events.code) <= {d.code for d in astm.catalogue(fam)}
    assert st.commentary and "xlsx" in st.reports and "docx" in st.reports
    wb = load_workbook(io.BytesIO(st.reports["xlsx"]))
    notes = wb["Notes"]
    assert notes["F2"].value == astm.catalogue(fam)[0].name
    if fam == "PAVER":
        hdr = [c.value for c in wb["PaverTemplate"][1]]
        row = [c.value for c in wb["PaverTemplate"][2]]
        assert row[hdr.index("PAVEMENT_TYPE")] == "INTERLOCK TILES"
        assert any(row[hdr.index(f"DAMAGEPAVE_{l}")] for l in "LMH")
    assert "width 7.3 m" in ag.ask("width 7.3")
    assert st.survey.road_width_m == 7.3
    assert "Indicative" in ag.ask("maintenance")
