"""Free built-in survey agent: drives the survey tools with fixed engineering rules.

No API key, no internet and no cost, so it suits a pilot. It follows the autopilot steps of the
usual survey steps (check inputs, run the analysis, screen flagged events, look up the rules, write
the commentary, build the reports) and answers questions with keyword commands.
"""
from __future__ import annotations

import json
import re
from typing import Callable

from . import astm
from .agent import AgentState, SurveyAgent

HELP = """I am the free RoadScan agent (no API key, no cost). Commands I understand:
- "run the survey" / "autopilot": full survey, screening, commentary and reports
- "summary": distress totals and sample units
- "potholes", "flagged", or a distress name: list those events
- "worst": worst sample units
- "rules <distress>": severity rule for a distress
- "width 3.65" / "width 5.5" / "width 7.3": change the road width
- "pavement paver" (asphalt concrete, surface treatment, paver, shingle, earthen): change the pavement type
- "maintenance": indicative treatment per sample unit
- "reports": build the Excel and Word reports"""


class FreeAgent(SurveyAgent):
    """Rule-based agent on the SurveyAgent tools and audit trail. No language model, no API key."""

    name = "Free built-in agent (rule-based, no API key)"

    def __init__(self, state: AgentState, on_step: Callable[[str, str], None] | None = None):
        super().__init__(state, on_step)

    # ------------------------------------------------------------ helpers
    def _call(self, name: str, **args):
        self.on_step("tool", f"{name}({', '.join(f'{k}={v!r}' for k, v in args.items())})")
        out = self.run_tool(name, args)
        s = str(out)
        self.on_step("result", s[:300] + ("..." if len(s) > 300 else ""))
        return out

    # ------------------------------------------------------------ entry point
    def ask(self, text: str) -> str:
        t = text.lower().strip()
        try:
            if any(k in t for k in ("autopilot", "run the survey", "complete survey", "run the complete")):
                n = int(m.group(1)) if (m := re.search(r"up to (\d+)", t)) else 25
                return self.autopilot(n)
            if m := re.search(r"width\D*(\d+(?:\.\d+)?)", t):
                return self._call("set_road_parameters", road_width_m=float(m.group(1)), pavement_type=None)
            if "pavement" in t:
                for p in astm.PAVEMENT_TYPES:
                    if p.lower() in t or p.lower().split()[0] in t.split():
                        return self._call("set_road_parameters", road_width_m=None, pavement_type=p)
                return "Pavement types: " + ", ".join(p.title() for p in astm.PAVEMENT_TYPES)
            if "rule" in t or "clause" in t or "severity" in t:
                q = re.sub(r"\b(rules?|clauses?|severity|of|for|the|explain|how|is|rated)\b", " ", t).strip()
                return self._call("search_standard", query=q.split()[0] if q else "pothole")
            if "report" in t:
                return self._call("build_reports")
            if "maintenance" in t or "treatment" in t:
                return self._maintenance()
            if "worst" in t:
                return self._worst()
            if "summary" in t or "condition" in t:
                return self._summary_text()
            if "flag" in t or "review" in t:
                return self._list(flagged_only=True)
            for d in astm.catalogue(astm.family_of(self.state.survey.pavement_type)):
                key = d.name.lower().split()[0].rstrip("s")
                if key in t:
                    return self._list(distress=d.name.split()[0])
            return HELP
        except ValueError as e:
            return f"I could not do that: {e}"

    # ------------------------------------------------------------ autopilot
    def autopilot(self, n: int = 25) -> str:
        st = json.loads(self._call("get_survey_status"))
        ev = self.state.events
        stale = ev is not None and len(ev) and \
            astm.CATALOGUE[int(ev.code.iloc[0])].family != astm.family_of(self.state.survey.pavement_type)
        if not st["analysis_done"] or stale:
            if not st["video_loaded"]:
                return "No video is loaded. Load the demo or upload a video in ① Inputs, then run me again."
            self._call("run_analysis", sensitivity=1.0, min_confidence=0.5)
        summ = json.loads(self._call("get_summary"))
        deleted, cleared = self._screen(n)
        fam = astm.family_of(self.state.survey.pavement_type)
        top = sorted(summ["by_distress_severity"], key=lambda r: -r["quantity"])[:3]
        for name in dict.fromkeys(r["distress"] for r in top):
            self._call("search_standard", query=name.split()[0].lower())
        summ = json.loads(self._call("get_summary"))
        self._call("save_commentary", text=self._commentary(summ, deleted, cleared, fam))
        self._call("build_reports")
        return (f"Survey complete. {summ['events']} events over {summ['surveyed_length_m']:,.0f} m; distressed "
                f"area {summ['distressed_area_m2_excl_weathering']:,.1f} m2 ({summ['distressed_pct']:.2f}%). "
                f"I removed {len(deleted)} likely false alarms, confirmed {len(cleared)} clear events and left "
                f"{summ['flagged']} flagged for the engineer. Commentary saved and reports built.")

    def _screen(self, n: int):
        """Rules applied to flagged events (no image model):
        - single-frame, low-confidence (<0.40), very small events are treated as noise and deleted;
        - asphalt crack events seen in 3+ frames with confidence >= 0.6 are confirmed (flag cleared);
        - potholes, depth-related distresses and all paver / unsurfaced events stay flagged."""
        ev = self._need_events()
        fam = astm.family_of(self.state.survey.pavement_type)
        flagged = ev[ev.review].sort_values("confidence").head(n)
        deleted, cleared = [], []
        for r in flagged.to_dict("records"):
            frames = len(str(r["frames"]).split(","))
            small = (r["unit"] == "m2" and r["quantity"] < 0.15) or (r["unit"] == "m" and r["quantity"] < 0.6)
            if r["confidence"] < 0.40 and frames == 1 and small and r["code"] not in (13, 85):
                self._call("delete_event", event_id=int(r["event_id"]),
                           reason=f"single frame, confidence {r['confidence']:.2f}, {r['quantity']} {r['unit']}: noise")
                deleted.append(int(r["event_id"]))
            elif fam == "ASPHALT" and r["code"] in (1, 3, 7, 10) and r["confidence"] >= 0.6 and frames >= 3:
                self._call("update_event", event_id=int(r["event_id"]), review=False,
                           reason=f"seen in {frames} consecutive frames with confidence {r['confidence']:.2f}")
                cleared.append(int(r["event_id"]))
        return deleted, cleared

    def _commentary(self, summ: dict, deleted, cleared, fam: str) -> str:
        su = sorted(summ["sample_units"], key=lambda r: -r["DISTRESS_%"])
        top = sorted(summ["by_distress_severity"], key=lambda r: -r["quantity"])[:4]
        pct = summ["distressed_pct"]
        cond = "good" if pct < 2 else "fair" if pct < 10 else "poor"
        lines = [
            f"- Overall: {summ['surveyed_length_m']:,.0f} m surveyed, {summ['events']} distress events, "
            f"distressed area {summ['distressed_area_m2_excl_weathering']:,.1f} m2 ({pct:.2f}% of the pavement). "
            f"On distress density alone the road appears in {cond} condition; PCI is calculated in MicroPAVER."
            if fam != "UNSURFACED" else
            f"- Overall: {summ['surveyed_length_m']:,.0f} m of unsurfaced road surveyed, {summ['events']} URCI "
            f"distress events. URCI is calculated from these quantities outside MicroPAVER.",
            "- Dominant distresses: " + "; ".join(
                f"{r['distress'].title()} {r['severity'].title()} {r['quantity']:,.1f} {r['unit']}" for r in top) + ".",
        ]
        if su:
            w = su[0]
            lines.append(f"- Worst sample unit: {w['SECTION_ID']} ({w['SURVEY_START']:,.0f}-{w['SURVEY_END']:,.0f} m) "
                         f"with {w['DISTRESS_%']:.2f}% distressed area.")
        if summ["potholes"]:
            lines.append(f"- Potholes: {summ['potholes']:.0f}. Depth must be measured on site to confirm severity.")
        lines.append(f"- Screening by the free agent: {len(deleted)} likely false alarms removed, {len(cleared)} "
                     f"clear crack events confirmed, {summ['flagged']} events still flagged for engineer review.")
        if fam != "ASPHALT":
            lines.append(f"- Pavement type {self.state.survey.pavement_type.title()}: distresses rated with "
                         f"{astm.FAMILY_STANDARD[fam]}; all severities need a site check because depth is not "
                         "measured from video.")
        return "\n".join(lines)

    # ------------------------------------------------------------ simple answers
    def _summary_text(self) -> str:
        s = json.loads(self._call("get_summary"))
        rows = "\n".join(f"- {r['distress'].title()} {r['severity'].title()}: {r['events']} events, "
                         f"{r['quantity']:,.2f} {r['unit']}" for r in s["by_distress_severity"])
        return (f"{s['surveyed_length_m']:,.0f} m surveyed, {s['events']} events ({s['flagged']} flagged), "
                f"distressed area {s['distressed_area_m2_excl_weathering']:,.1f} m2 = {s['distressed_pct']:.2f}%.\n{rows}")

    def _worst(self) -> str:
        s = json.loads(self._call("get_summary"))
        su = sorted(s["sample_units"], key=lambda r: -r["DISTRESS_%"])[:3]
        return "Worst sample units:\n" + "\n".join(
            f"- {r['SECTION_ID']}: {r['SURVEY_START']:,.0f}-{r['SURVEY_END']:,.0f} m, {r['DISTRESS_%']:.2f}%" for r in su)

    def _maintenance(self) -> str:
        s = json.loads(self._call("get_summary"))
        ev = self._need_events()
        fam = astm.family_of(self.state.survey.pavement_type)
        out = ["Indicative treatments (before PCI / URCI; confirm on site):"]
        for r in s["sample_units"]:
            a, b, pct = r["SURVEY_START"], r["SURVEY_END"], r["DISTRESS_%"]
            pot = ev[(ev.code.isin([13, 85])) & (ev.chainage_start >= a) & (ev.chainage_start < b)].quantity.sum()
            if fam == "UNSURFACED":
                t = "regravel and reshape crown" if pct > 10 else "grade and fill potholes" if pot else "routine grading"
            elif fam == "PAVER":
                t = "lift and re-lay blocks, restore bedding" if pct > 10 else \
                    "replace damaged / missing blocks, re-sand joints" if pct > 2 else "re-sand joints, routine"
            else:
                t = "rehabilitation (mill and overlay)" if pct > 10 else \
                    "patching plus crack sealing" if pct > 2 else "crack sealing / preventive seal"
            if pot:
                t += f"; repair {pot:.0f} pothole(s) first"
            out.append(f"- {r['SECTION_ID']} ({a:,.0f}-{b:,.0f} m, {pct:.2f}%): {t}")
        return "\n".join(out)

    def _list(self, **kw) -> str:
        out = json.loads(self._call("list_events", limit=15, **kw))
        if not out["events"]:
            return "No matching events."
        return f"{out['total_matching']} events (first 15):\n" + "\n".join(
            f"- #{e['event_id']} {e['chainage_start']:,.1f}-{e['chainage_end']:,.1f} m {e['distress'].title()} "
            f"{e['severity'].title()} {e['quantity']} {e['unit']}{' (review)' if e['review'] else ''}"
            for e in out["events"])
