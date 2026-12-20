"""PAVER / MicroPAVER-ready Excel workbook in the engineers' template layout."""
from __future__ import annotations

import io
import json
import os
from datetime import datetime

import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

from . import astm
from .pipeline import SurveyInfo, interval_totals, section_summary

_TPL = json.load(open(os.path.join(os.path.dirname(__file__), "paver_template.json")))
HEAD_FILL = PatternFill("solid", fgColor="1F4E78")
HEAD_FONT = Font(color="FFFFFF", bold=True)


def _header(ws, cols):
    ws.append(cols)
    for c in ws[1]:
        c.fill, c.font = HEAD_FILL, HEAD_FONT
        c.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
    ws.freeze_panes = "A2"


def _autowidth(ws, max_w=40):
    for col in ws.columns:
        letter = get_column_letter(col[0].column)
        width = max((len(str(c.value)) for c in col[:200] if c.value is not None), default=8)
        ws.column_dimensions[letter].width = min(max(10, width + 2), max_w)


def _df_sheet(wb, title, df: pd.DataFrame):
    ws = wb.create_sheet(title)
    _header(ws, list(df.columns))
    for row in df.itertuples(index=False):
        ws.append([None if (isinstance(v, float) and pd.isna(v)) else v for v in row])
    _autowidth(ws)
    return ws


def build_workbook(events: pd.DataFrame, survey: SurveyInfo, start: float, end: float,
                   dq: pd.DataFrame | None = None, detector: str = "") -> bytes:
    wb = Workbook()
    wb.remove(wb.active)
    ev = events.sort_values(["chainage_start", "code"]).reset_index(drop=True)

    # ---- VideoKeyCode (one row per event, engineers' layout)
    fam = astm.family_of(survey.pavement_type)
    ws = wb.create_sheet("VideoKeyCode")
    cols = _TPL["VideoKeyCode"]
    _header(ws, cols)
    ws.append([survey.survey_id, "ROADROID", None, round(start, 1), round(end, 1), None] + [None] * (len(cols) - 6))
    ws.cell(row=2, column=6, value="=E2-D2")
    ws.cell(row=2, column=15, value="SURVEY EXTENT")
    ws.cell(row=2, column=19, value=survey.road_width_m)
    ws.cell(row=2, column=20, value=survey.pavement_type)
    for i, r in enumerate(ev.to_dict("records"), start=3):
        frames = str(r.get("frames", "")).split(",")
        row = {c: None for c in cols}
        row.update({
            "SURVEY_ID": survey.survey_id, "CAMERA": "ROADROID", "CHAINAGE_START": r["chainage_start"],
            "CHAINAGE_END": r["chainage_end"], "FRAME_START": int(frames[0]) if frames[0] else None,
            "FRAME_END": int(frames[-1]) if frames[-1] else None, "EVENT": r["code"],
            "EVENT_DESC": r["distress"], "COMMENT": r["severity"], "COMMENT_1": round(float(r["quantity"]), 2),
            "COMMENT_2": ("REVIEW " if r.get("review") else "") + str(r.get("note", ""))[:80],
            "COMMENT_3": survey.road_width_m, "COMMENT_4": survey.pavement_type, "nID": int(r["event_id"]),
        })
        ws.append([row[c] for c in cols])
        ws.cell(row=i, column=6, value=f"=E{i}-D{i}")
    _autowidth(ws)

    # ---- Notes (distress code list and check counts, as in the template)
    ws = wb.create_sheet("Notes")
    ws.append([None, None, None, None, "CODE", "DISTRESS", "SEVERITY BLANK", "VALUE BLANK", "EVENTS", "TOTAL QTY", "UNIT",
               "LABEL", "STANDARD"])
    for c in ws[1][4:]:
        c.fill, c.font = HEAD_FILL, HEAD_FONT
    for k, d in enumerate(astm.catalogue(fam), start=2):
        ws.append([None, None, None, None, d.code, d.name,
                   f'=COUNTIFS(VideoKeyCode!$O:$O,F{k},VideoKeyCode!$P:$P,"")',
                   f'=COUNTIFS(VideoKeyCode!$O:$O,F{k},VideoKeyCode!$Q:$Q,"")',
                   f'=COUNTIF(VideoKeyCode!$O:$O,F{k})',
                   f'=SUMIF(VideoKeyCode!$O:$O,F{k},VideoKeyCode!$Q:$Q)', d.unit, d.label,
                   astm.FAMILY_STANDARD[fam]])
    ws["A8"], ws["A9"] = "SURVEY ID LIST:", survey.survey_id
    ws["A10"], ws["B10"] = "PAVEMENT TYPE:", f"{survey.pavement_type} ({fam.title()} family)"
    ws["B11"], ws["C11"] = "KEYCODES TOTAL", "=SUM(VideoKeyCode!Q3:Q100000)"
    if fam == "UNSURFACED":
        ws["B12"], ws["C12"] = "PAVER TEMPLATE TOTAL", "not used - unsurfaced roads are rated with URCI"
        ws["B13"], ws["C13"] = "CHECK", "N/A"
    else:
        if fam == "PAVER":
            pcols = {f"{d.paver_col}_{l}" for d in astm.catalogue("PAVER") for l in "LMH"}
            qcols = [j + 1 for j, c in enumerate(_TPL["PaverTemplate"]) if c in pcols]
        else:
            qcols = [j + 1 for j, c in enumerate(_TPL["PaverTemplate"]) if c and c.endswith("_Qty")]
        rng = f"PaverTemplate!{get_column_letter(min(qcols))}2:{get_column_letter(max(qcols))}1000"
        ws["B12"], ws["C12"] = "PAVER TEMPLATE TOTAL", f"=SUM({rng})"
        ws["B13"], ws["C13"] = "CHECK", '=IF(ABS(C11-C12)<0.5,"OK","CHECK")'
    _autowidth(ws)

    # ---- Sections (sample units)
    sec = section_summary(ev, survey, start, end)
    ws = wb.create_sheet("Sections")
    if fam == "ASPHALT":
        area_names = ["ALLIGATOR CRACKING", "BLEEDING", "BLOCK CRACKING", "PATCHING & UTILITY CUT PATCHING",
                      "RAVELLING", "WEATHERING"]
        n_sum = 5          # weathering is not counted as distressed area
    elif fam == "PAVER":
        area_names = ["DAMAGED PAVERS", "MISSING PAVERS", "PATCHING (PAVERS)", "DEPRESSIONS", "HEAVE",
                      "LOSS OF SAND IN JOINTS"]
        n_sum = 5          # sand loss is a joint condition, not distressed area
    else:
        area_names = ["RUTS (UNSURFACED)", "CORRUGATIONS"]
        n_sum = 2
    first, last = "J", get_column_letter(9 + n_sum)
    tot = get_column_letter(10 + len(area_names))
    _header(ws, ["SECTION_ID", "SURVEY_START", "SURVEY_END", "PMS_START", "PMS_END", "LANE_WITDH",
                 "PAVEMENT_TYPE", "LENGTH", None, *area_names, "TOTAL AREA", "CHECKER", "DISTRESS %"])
    for k, s in enumerate(sec.to_dict("records"), start=2):
        vals = []
        for nm in area_names:
            code = astm.BY_NAME[nm].code
            vals.append(round(sum(s.get(f"{code}_{l}_Qty", 0.0) for l in "LMH"), 2))
        ws.append([s["SECTION_ID"], s["SURVEY_START"], s["SURVEY_END"], s["PMS_START"], s["PMS_END"],
                   s["LANE_WIDTH"], s["PAVEMENT_TYPE"], f"=ABS(D{k}-E{k})", None, *vals,
                   f"=ABS(D{k}-E{k})*F{k}", f'=IF(SUM({first}{k}:{last}{k})>{tot}{k},"ERROR","OK")',
                   f"=ROUND(SUM({first}{k}:{last}{k})/{tot}{k}*100,2)"])
    _autowidth(ws)

    # ---- PaverTemplate / PVTSample (one row per sample unit, <code>_<L|M|H>_Qty columns)
    for title in ("PaverTemplate", "PVTSample"):
        ws = wb.create_sheet(title)
        cols = [c or "" for c in _TPL["PaverTemplate"]]
        _header(ws, cols)
        if title == "PVTSample":
            continue
        idx = {c: j for j, c in enumerate(cols)}
        for k, s in enumerate(sec.to_dict("records"), start=2):
            row = [None] * len(cols)

            def put(c, v):
                if c in idx:
                    row[idx[c]] = v
            put("SURVEY_ID", survey.survey_id)
            put("PAVEMENT_TYPE", astm.PAVER_TEMPLATE_TYPE.get(survey.pavement_type, survey.pavement_type))
            put("ROAD_NAME", survey.road_name or survey.survey_id)
            put("DIRECTION", survey.direction)
            put("PMS_CHAINAGE_START", s["PMS_START"])
            put("PMS_CHAINAGE_END", s["PMS_END"])
            put("SURVEY_CHAINAGE_START", s["SURVEY_START"])
            put("SURVEY_CHAINAGE_END", s["SURVEY_END"])
            put("SECTION_NUMBER", s["SECTION_NUMBER"])
            put("SECTION_ID", s["SECTION_ID"])
            put("SECTION_LENGTH", s["LENGTH"])
            put("SECTION_AREA", s["SECTION_AREA"])
            put("LANE", 1)
            put("LANE_WIDTH", survey.road_width_m)
            put("NUMBER_OF_LANES", 1)
            put("DATA_SOURCE", "RoadScan AI video survey")
            for c, v in s.items():
                if c.endswith("_Qty") and v:
                    code, sev = int(c.split("_")[0]), c.split("_")[1]
                    d = astm.CATALOGUE[code]
                    if d.family == "PAVER":
                        put(f"{d.paver_col}_{sev}", round(float(v), 2))
                    elif d.family == "ASPHALT":
                        put(c, round(float(v), 2))
            ws.append(row)
        _autowidth(ws, 18)

    # ---- Detail sheets
    _df_sheet(wb, "Events", ev)
    for L in (100, 200, 300, survey.sample_unit_m):
        it = interval_totals(ev, L, start, end)
        if not it.empty:
            piv = it.pivot_table(index=["from_m", "to_m"], columns=["distress", "severity"],
                                 values="quantity", aggfunc="sum", fill_value=0)
            piv.columns = [f"{a} {b}" for a, b in piv.columns]
            piv = piv.reset_index()
        else:
            piv = pd.DataFrame(columns=["from_m", "to_m"])
        name = f"Interval_{L}m"
        if name not in wb.sheetnames:
            _df_sheet(wb, name, piv)
    _df_sheet(wb, "DataQuality", dq if dq is not None and not dq.empty
              else pd.DataFrame([{"type": "None", "detail": "No data-quality issues found"}]))
    info = pd.DataFrame([
        ("Survey ID", survey.survey_id), ("Road name", survey.road_name), ("Direction", survey.direction),
        ("Survey date", survey.survey_date), ("Surveyor", survey.surveyor),
        ("Road width (m)", survey.road_width_m), ("Pavement type", survey.pavement_type),
        ("Survey start (m)", round(start, 1)), ("Survey end (m)", round(end, 1)),
        ("Sample unit (m)", survey.sample_unit_m), ("Standard", astm.FAMILY_STANDARD[fam]),
        ("Detector", detector), ("Generated", datetime.now().strftime("%Y-%m-%d %H:%M")),
        ("Note", "PCI (deduct values, CDV) is calculated in MicroPAVER from the PaverTemplate sheet."
                 if fam != "UNSURFACED" else
                 "Unsurfaced road: URCI distresses are listed in VideoKeyCode/Events; PaverTemplate is left empty."),
    ], columns=["Field", "Value"])
    _df_sheet(wb, "SurveyInfo", info)
    wb.move_sheet("SurveyInfo", offset=-(len(wb.sheetnames) - 1))

    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()
