"""Survey state and the 12 agent tools (run analysis, read results, correct events, search the
standard, write commentary, build reports). The free rule-based agent in free_agent.py drives them.
Severity ratings always come from the coded rules; the agent reviews and explains them.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Callable

import pandas as pd

from . import astm
from .pipeline import interval_totals, merge_events, process_video, section_summary

@dataclass
class AgentState:
    """Everything the agent's tools can read or change. The app keeps one per session."""
    survey: Any = None                 # pipeline.SurveyInfo
    calibration: Any = None            # detect.Calibration
    detector: Any = None
    video_path: str | None = None
    log: pd.DataFrame | None = None
    result: dict | None = None
    events: pd.DataFrame | None = None
    docs: dict = field(default_factory=dict)   # name -> {"pages": [(page, text)]}
    commentary: str = ""
    corrections: list = field(default_factory=list)
    reports: dict = field(default_factory=dict)  # "xlsx"/"docx" -> bytes
    min_conf: float = 0.5
    merge_gap: float = 5.0


RULES_TEXT = astm.RULES


class SurveyAgent:
    """The survey tools. Each t_<name> method is one tool; run_tool dispatches by name."""

    def __init__(self, state: AgentState, on_step: Callable[[str, str], None] | None = None):
        self.state = state
        self.on_step = on_step or (lambda kind, text: None)

    # ------------------------------------------------------------ tools
    def run_tool(self, name: str, a: dict):
        fn = getattr(self, f"t_{name}", None)
        if fn is None:
            raise ValueError(f"unknown tool {name}")
        return fn(**a)

    def _need_events(self):
        if self.state.events is None:
            raise ValueError("No analysis yet. Call run_analysis first (a video must be loaded).")
        return self.state.events

    def _extent(self):
        log = self.state.log if self.state.log is not None else (self.state.result or {}).get("log")
        if log is None:
            return 0.0, 0.0
        return float(log["distance_m"].min()), float(log["distance_m"].max())

    def t_get_survey_status(self):
        s, ev = self.state.survey, self.state.events
        s0, s1 = self._extent()
        return json.dumps({
            "survey_id": s.survey_id, "road_width_m": s.road_width_m, "pavement_type": s.pavement_type,
            "astm_asphalt_rules_apply": astm.is_astm_asphalt(s.pavement_type),
            "pavement_family": astm.family_of(s.pavement_type),
            "distress_catalogue": astm.FAMILY_STANDARD[astm.family_of(s.pavement_type)],
            "allowed_distresses": astm.distress_names(astm.family_of(s.pavement_type)),
            "sample_unit_m": s.sample_unit_m, "video_loaded": bool(self.state.video_path),
            "chainage_log": self.state.log is not None, "chainage_range_m": [round(s0, 1), round(s1, 1)],
            "analysis_done": ev is not None, "events": 0 if ev is None else len(ev),
            "flagged_events": 0 if ev is None else int(ev["review"].sum()),
            "documents": list(self.state.docs), "commentary_saved": bool(self.state.commentary),
            "corrections_made": len(self.state.corrections),
        })

    def t_set_road_parameters(self, road_width_m=None, pavement_type=None):
        from .pipeline import rescale_for_width
        s = self.state.survey
        if road_width_m is not None:
            if not 2.0 <= road_width_m <= 30.0:
                raise ValueError("road width must be between 2 and 30 m")
            if self.state.events is not None:
                self.state.events = rescale_for_width(self.state.events, s.road_width_m, float(road_width_m))
            s.road_width_m = float(road_width_m)
            if self.state.calibration is not None:
                self.state.calibration.road_width_m = float(road_width_m)
        msg = ""
        if pavement_type is not None:
            if pavement_type not in astm.PAVEMENT_TYPES:
                raise ValueError(f"pavement type must be one of {astm.PAVEMENT_TYPES}")
            if astm.family_of(pavement_type) != astm.family_of(s.pavement_type) and self.state.events is not None:
                msg = (" The distress catalogue changed; call run_analysis again so the events use the "
                       f"{astm.FAMILY_STANDARD[astm.family_of(pavement_type)]} catalogue.")
            s.pavement_type = pavement_type
            if self.state.calibration is not None:
                self.state.calibration.surface = astm.family_of(pavement_type)
        return f"Road width {s.road_width_m} m, pavement {s.pavement_type}.{msg}"

    def t_run_analysis(self, sensitivity: float, min_confidence: float):
        from .detect import ClassicalDetector
        if not self.state.video_path:
            raise ValueError("No video loaded. Ask the user to upload or link a video in the Inputs tab.")
        det = self.state.detector
        if det is None or isinstance(det, ClassicalDetector):
            det = ClassicalDetector(min(max(sensitivity, 0.6), 1.6))
        res = process_video(self.state.video_path, self.state.log, self.state.calibration, self.state.survey,
                            det, progress=lambda f, m: self.on_step("progress", m) if f >= 1 else None)
        from .srt import data_quality
        res["dq"] = data_quality(res["log"])
        self.state.result, self.state.log = res, res["log"]
        self.state.min_conf = min(max(min_confidence, 0.0), 0.9)
        self.state.events = merge_events(res["detections"], gap_m=self.state.merge_gap, min_conf=self.state.min_conf)
        self.state.corrections, self.state.reports = [], {}
        return self.t_get_summary()

    def t_get_summary(self):
        ev = self._need_events()
        s0, s1 = self._extent()
        area = (s1 - s0) * self.state.survey.road_width_m
        summ = (ev.groupby(["distress", "severity", "unit"], as_index=False)
                .agg(events=("event_id", "count"), quantity=("quantity", "sum")))
        dist = float(ev[(ev.unit == "m2") & (~ev.code.isin([20, 208]))].quantity.sum())
        sec = section_summary(ev, self.state.survey, s0, s1)
        return json.dumps({
            "surveyed_length_m": round(s1 - s0, 1), "pavement_area_m2": round(area, 1), "events": len(ev),
            "flagged": int(ev.review.sum()), "potholes": float(ev[ev.code.isin([13, 85])].quantity.sum()),
            "distressed_area_m2_excl_weathering": round(dist, 2),
            "distressed_pct": round(100 * dist / max(area, 1), 2),
            "by_distress_severity": summ.round(2).to_dict("records"),
            "sample_units": sec[["SECTION_ID", "SURVEY_START", "SURVEY_END", "DISTRESSED_AREA_M2", "DISTRESS_%"]]
            .to_dict("records"),
        })

    def t_list_events(self, distress=None, severity=None, flagged_only=False, chainage_from=None,
                      chainage_to=None, limit=50):
        ev = self._need_events()
        v = ev
        if distress:
            v = v[v.distress.str.contains(distress, case=False, regex=False)]
        if severity:
            v = v[v.severity == severity]
        if flagged_only:
            v = v[v.review]
        if chainage_from is not None:
            v = v[v.chainage_end >= chainage_from]
        if chainage_to is not None:
            v = v[v.chainage_start <= chainage_to]
        v = v.sort_values(["review", "confidence"], ascending=[False, True]) if flagged_only else v
        cols = ["event_id", "chainage_start", "chainage_end", "distress", "severity", "quantity", "unit",
                "confidence", "review", "note"]
        return json.dumps({"total_matching": len(v), "events": v[cols].head(max(1, min(limit, 200))).to_dict("records")},
                          default=str)

    def t_view_event_frame(self, event_id: int):
        ev = self._need_events()
        row = ev[ev.event_id == event_id]
        if row.empty:
            raise ValueError(f"event {event_id} not found")
        r = row.iloc[0]
        frames = (self.state.result or {}).get("frames", {})
        ids = [int(x) for x in str(r["frames"]).split(",") if x][:2]
        shown = [f for f in ids if f in frames]
        return (f"Event {event_id}: {r.distress} {r.severity}, {r.quantity} {r.unit}, chainage {r.chainage_start}-"
                f"{r.chainage_end} m, confidence {r.confidence}, note: {r.note}. "
                + (f"Evidence frames {shown} are shown in the Review tab." if shown else "No stored frame for this event."))

    def t_update_event(self, event_id: int, distress=None, severity=None, quantity=None, review=None, reason=""):
        ev = self._need_events()
        idx = ev.index[ev.event_id == event_id]
        if len(idx) == 0:
            raise ValueError(f"event {event_id} not found")
        i = idx[0]
        old = ev.loc[i, ["distress", "severity", "quantity", "review"]].to_dict()
        if distress is not None:
            fam = astm.family_of(self.state.survey.pavement_type)
            if astm.BY_NAME[distress].family != fam:
                raise ValueError(f"{distress} is not in the {fam.lower()} catalogue; use one of "
                                 f"{astm.distress_names(fam)}")
            ev.at[i, "distress"] = distress
            ev.at[i, "code"] = astm.BY_NAME[distress].code
            ev.at[i, "unit"] = astm.BY_NAME[distress].unit
        if severity is not None:
            ev.at[i, "severity"] = severity
        if quantity is not None:
            ev.at[i, "quantity"] = round(float(quantity), 2)
        if review is not None:
            ev.at[i, "review"] = bool(review)
        ev.at[i, "edited"] = True
        new = ev.loc[i, ["distress", "severity", "quantity", "review"]].to_dict()
        self.state.corrections.append({"event_id": event_id, "action": "edit", "old": old, "new": new,
                                       "reason": reason, "by": "AI agent"})
        self.state.reports = {}
        return f"Event {event_id} updated: {old} -> {new}"

    def t_delete_event(self, event_id: int, reason: str):
        ev = self._need_events()
        row = ev[ev.event_id == event_id]
        if row.empty:
            raise ValueError(f"event {event_id} not found")
        self.state.corrections.append({"event_id": event_id, "action": "delete",
                                       "old": row.iloc[0][["distress", "severity", "quantity"]].to_dict(),
                                       "new": None, "reason": reason, "by": "AI agent"})
        self.state.events = ev[ev.event_id != event_id].reset_index(drop=True)
        self.state.reports = {}
        return f"Event {event_id} deleted."

    def t_interval_totals(self, interval_m: int):
        ev = self._need_events()
        s0, s1 = self._extent()
        it = interval_totals(ev, interval_m, s0, s1)
        return it.to_json(orient="records") if not it.empty else "[]"

    def t_search_standard(self, query: str):
        q = query.lower()
        hits = []
        for name, info in self.state.docs.items():
            for pg, txt in info.get("pages", []):
                k = txt.lower().find(q)
                if k >= 0:
                    hits.append(f"[{name}, page {pg}] ...{txt[max(0, k - 300):k + 900]}...")
                if len(hits) >= 4:
                    break
        rules = [f"{astm.CATALOGUE[c].name}: {t}" for c, t in RULES_TEXT.items()
                 if q in t.lower() or q in astm.CATALOGUE[c].name.lower()]
        if not hits and not rules:
            return "No match in the uploaded documents or coded rules. Try a distress name or clause (e.g. X1.14)."
        out = ""
        if hits:
            out += "Uploaded documents:\n" + "\n\n".join(hits)
        else:
            out += "(No uploaded standard matched; the user may not have uploaded ASTM D6433-18.)"
        if rules:
            out += "\n\nApp's coded rules:\n" + "\n".join(rules)
        return out

    def t_save_commentary(self, text: str):
        self.state.commentary = text.strip()
        self.state.reports = {}
        return "Commentary saved; it will appear in the Word report."

    def t_build_reports(self):
        from .excel_export import build_workbook
        from .word_report import build_report
        ev = self._need_events()
        s0, s1 = self._extent()
        res = self.state.result or {}
        self.state.reports["xlsx"] = build_workbook(ev, self.state.survey, s0, s1, res.get("dq"), res.get("detector", ""))
        self.state.reports["docx"] = build_report(
            ev, self.state.survey, s0, s1, res.get("frames"), res.get("dq"), res.get("meta"),
            list(self.state.docs) or None, res.get("detector", ""), res.get("calibration"),
            commentary=self.state.commentary, corrections=self.state.corrections)
        return (f"Reports built: Excel {len(self.state.reports['xlsx']) // 1024} KB, Word "
                f"{len(self.state.reports['docx']) // 1024} KB. The user can download them in the app.")
