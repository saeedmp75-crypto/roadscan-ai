"""Survey tools used by the free agent (no API key needed)."""
import os

import pytest

from roadscan.agent import AgentState, SurveyAgent
from roadscan.detect import Calibration
from roadscan.pipeline import SurveyInfo
from roadscan.srt import parse_srt

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CLIP = os.path.join(HERE, "sample_data", "pilot_clip_2520-3960m.mp4")
SRT = os.path.join(HERE, "sample_data", "pilot_clip_2520-3960m.srt")


def test_tools_flow():
    st = AgentState(survey=SurveyInfo(), calibration=Calibration(), video_path=CLIP,
                    log=parse_srt(open(SRT, encoding="utf-8").read()))
    ag = SurveyAgent(st)
    ag.run_tool("get_survey_status", {})
    ag.run_tool("run_analysis", {"sensitivity": 1.0, "min_confidence": 0.5})
    ag.run_tool("update_event", {"event_id": 2, "severity": "HIGH", "review": True, "reason": "test"})
    ag.run_tool("delete_event", {"event_id": 3, "reason": "shadow"})
    assert "Event 1" in ag.run_tool("view_event_frame", {"event_id": 1})
    assert "POTHOLES" in ag.run_tool("search_standard", {"query": "pothole"})
    ag.run_tool("save_commentary", {"text": "- Check potholes on site."})
    ag.run_tool("set_road_parameters", {"road_width_m": 6.0, "pavement_type": None})
    ag.run_tool("build_reports", {})
    assert 3 not in set(st.events.event_id)
    assert st.events.loc[st.events.event_id == 2, "severity"].iloc[0] == "HIGH"
    assert st.survey.road_width_m == 6.0
    assert st.reports["xlsx"][:2] == b"PK" and st.reports["docx"][:2] == b"PK"
    assert len(st.corrections) == 2 and st.commentary


def test_errors():
    ag = SurveyAgent(AgentState(survey=SurveyInfo()))
    with pytest.raises(ValueError):
        ag.run_tool("nonexistent", {})
    with pytest.raises(ValueError):
        ag.run_tool("get_summary", {})
    with pytest.raises(ValueError):
        ag.run_tool("set_road_parameters", {"pavement_type": "CONCRETE"})
