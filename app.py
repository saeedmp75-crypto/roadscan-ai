"""RoadScan AI - Streamlit app.

Automated road distress identification from survey video, measured per ASTM D6433-18,
with a PAVER-ready Excel workbook and a Word technical support report.
"""
from __future__ import annotations

import io
import os
import shutil
import tempfile
import zipfile

import cv2
import numpy as np
import pandas as pd
import streamlit as st

from roadscan import __version__, astm
from roadscan.detect import Calibration, ClassicalDetector
from roadscan.excel_export import build_workbook
from roadscan.pipeline import (SurveyInfo, download_video, interval_totals, merge_events,
                               process_video, rescale_for_width, section_summary, video_meta)
from roadscan.srt import data_quality, parse_srt, synthetic_log
from roadscan.word_report import build_report

HERE = os.path.dirname(os.path.abspath(__file__))
DEMO_VIDEO = os.path.join(HERE, "sample_data", "pilot_clip_2520-3960m.mp4")
DEMO_SRT = os.path.join(HERE, "sample_data", "pilot_clip_2520-3960m.srt")
DEFAULT_WIDTH = 5.5
DEFAULT_PAVEMENT = "ASPHALT CONCRETE"

st.set_page_config(page_title="RoadScan AI - ASTM D6433 video distress survey", page_icon="🛣️", layout="wide")

ss = st.session_state
ss.setdefault("road_width", DEFAULT_WIDTH)
ss.setdefault("pavement", DEFAULT_PAVEMENT)
ss.setdefault("docs", {})
ss.setdefault("result", None)
ss.setdefault("events", None)
ss.setdefault("processed_width", None)
ss.setdefault("video_path", None)
ss.setdefault("video_label", None)
ss.setdefault("srt_text", None)
ss.setdefault("commentary", "")
ss.setdefault("corrections", [])
ss.setdefault("chat", [])
ss.setdefault("processed_family", None)
WIDTH_LABELS = {f"{w:g} m": w for w in astm.ROAD_WIDTHS}          # 3.65 m, 5.5 m, 7.3 m
CUSTOM = "Custom width..."
ss.setdefault("width_choice", f"{DEFAULT_WIDTH:g} m")
ss.setdefault("width_custom", DEFAULT_WIDTH)
# values changed by the AI agent are applied before the widgets are drawn
if "_pending_road_width" in ss:
    _w = float(ss.pop("_pending_road_width"))
    _lab = next((k for k, v in WIDTH_LABELS.items() if abs(v - _w) < 1e-9), None)
    ss.width_choice = _lab or CUSTOM
    if _lab is None:
        ss.width_custom = _w
if "_pending_pavement" in ss:
    ss.pavement = ss.pop("_pending_pavement")


# ====================================================================== sidebar: road inputs
with st.sidebar:
    st.title("🛣️ RoadScan AI")
    st.caption(f"Road distress survey from video (ASTM D6433-18) · v{__version__}")

    st.subheader("Road width")
    st.selectbox("Road width", list(WIDTH_LABELS) + [CUSTOM], key="width_choice",
                 help="Carriageway width surveyed. Choose 3.65 m (single lane), 5.5 m (intermediate, default) "
                      "or 7.3 m (two-lane), or a custom width.")
    if ss.width_choice == CUSTOM:
        st.number_input("Custom road width (m)", 2.0, 30.0, step=0.05, key="width_custom", format="%.2f")
        ss.road_width = float(ss.width_custom)
    else:
        ss.road_width = WIDTH_LABELS[ss.width_choice]

    st.subheader("Pavement type")
    st.selectbox("Pavement type", astm.PAVEMENT_TYPES, key="pavement",
                 format_func=lambda s: s.title() + (" (default)" if s == DEFAULT_PAVEMENT else ""),
                 help="Asphalt concrete and surface treatment use ASTM D6433-18. Paver uses the interlocking "
                      "paver catalogue. Shingle and earthen roads use the unsurfaced-road (URCI) distresses.")
    FAMILY = astm.family_of(ss.pavement)
    st.caption(f"Distress catalogue: **{astm.FAMILY_STANDARD[FAMILY]}**")
    if FAMILY != "ASPHALT":
        st.info("Severities for this pavement type depend on depth that video cannot measure; all events are "
                "flagged for engineer review.")
    if ss.events is not None and ss.processed_family and ss.processed_family != FAMILY:
        st.warning("Pavement type changed since the analysis. Run ② Process again to re-classify the events.")

    st.subheader("Survey details")
    survey_id = st.text_input("Road / survey ID", "S_SB_C0019_INS_03_R4")
    road_name = st.text_input("Road name", "")
    direction = st.selectbox("Direction", ["Forward", "Reverse", "Left lane", "Right lane"])
    survey_date = st.date_input("Survey date")
    surveyor = st.text_input("Surveyor / engineer", "")
    sample_unit = st.selectbox("Sample unit (m)", [100, 200, 300, 500], index=3)
    pms_start = st.number_input("PMS chainage at survey 0 (m)", 0.0, 1e7, 0.0, step=1.0)

survey = SurveyInfo(survey_id=survey_id, road_name=road_name, direction=direction,
                    survey_date=str(survey_date), surveyor=surveyor, road_width_m=float(ss.road_width),
                    pavement_type=ss.pavement, sample_unit_m=int(sample_unit), pms_start_m=float(pms_start))

st.title("Automated Road Distress Identification from Video")
st.markdown(f"**Road width:** {ss.road_width:.2f} m &nbsp;·&nbsp; **Pavement:** {ss.pavement.title()} "
            f"&nbsp;·&nbsp; **Standard:** {astm.FAMILY_STANDARD[FAMILY]} &nbsp;·&nbsp; **Video:** {ss.video_label or 'not selected'}")

tabs = st.tabs(["① Inputs", "② Process", "③ Review", "④ Summary", "⑤ Reports", "🤖 AI Agent", "ℹ️ How it works"])


# ====================================================================== 1 inputs
def _drop_old_video():
    """Delete the previous uploaded/downloaded video so the free server's disk and memory stay small."""
    old = ss.get("video_path")
    if old and old != DEMO_VIDEO and os.path.exists(old):
        try:
            os.remove(old)
        except OSError:
            pass
    ss.result, ss.events = None, None


def _use_video_file(up):
    """Copy the upload to disk in chunks, then release the uploader so its bytes leave memory."""
    _drop_old_video()
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(up.name)[1])
    up.seek(0)
    shutil.copyfileobj(up, tmp, 4 << 20)
    tmp.close()
    ss.video_path, ss.video_label = tmp.name, up.name
    ss.up_key = ss.get("up_key", 0) + 1   # new widget key drops the uploaded bytes


with tabs[0]:
    left, right = st.columns([1.1, 1])
    with left:
        st.subheader("Step 1 · Survey video")
        src = st.radio("Video source", ["Upload video file", "Paste video link", "Use pilot road demo clip"],
                       horizontal=True)
        if src == "Upload video file":
            up = st.file_uploader("Upload video (mp4, mov, avi, mkv), up to 200 MB", type=["mp4", "mov", "avi", "mkv"],
                                  key=f"video_up_{ss.get('up_key', 0)}")
            st.caption("Longer surveys: paste a Google Drive or direct link instead (no size limit), or split the "
                       "video into parts of about 3 km.")
            if up is not None and st.button("Use this video", type="primary"):
                _use_video_file(up)
                st.rerun()
        elif src == "Paste video link":
            url = st.text_input("Video link (direct mp4, Google Drive public link or YouTube)")
            if st.button("Load video from link", type="primary", disabled=not url):
                with st.spinner("Downloading video..."):
                    try:
                        _drop_old_video()
                        ss.video_path = download_video(url)
                        ss.video_label = url[:60]
                        st.rerun()
                    except Exception as e:  # noqa: BLE001
                        st.error(f"Could not load the video: {e}")
        else:
            st.info("Pilot road S_SB_C0019_INS_03_R4, chainage 2,510 m to 4,101 m (2 min clip, with its Roadroid log).")
            if st.button("Load demo clip", type="primary"):
                _drop_old_video()
                ss.video_path, ss.video_label = DEMO_VIDEO, "Pilot demo clip (2.5-4.1 km)"
                ss.srt_text = open(DEMO_SRT, encoding="utf-8").read()
                st.rerun()

        st.subheader("Step 2 · Chainage log (Roadroid .srt)")
        srt = st.file_uploader("Upload .srt (one GPS record per second)", type=["srt", "txt"])
        if srt is not None:
            ss.srt_text = srt.getvalue().decode("utf-8", errors="ignore")
        if ss.srt_text:
            try:
                log = parse_srt(ss.srt_text)
                st.success(f"{len(log)} records · chainage {log.distance_m.min():,.1f} to "
                           f"{log.distance_m.max():,.1f} m · road ID {log.road_id.dropna().iloc[0] if log.road_id.notna().any() else '-'}")
            except Exception as e:  # noqa: BLE001
                st.error(f"Could not read the .srt: {e}")
        else:
            st.caption("No log: chainage will be estimated from an average speed (set in Process).")

    with right:
        st.subheader("Step 3 · ASTM D6433-18 and other documents")
        docs = st.file_uploader("Upload the standard and supporting documents (PDF, DOCX, XLSX)",
                                type=["pdf", "docx", "xlsx", "xlsm", "txt"], accept_multiple_files=True)
        for d in docs or []:
            if d.name not in ss.docs:
                text_pages = []
                if d.name.lower().endswith(".pdf"):
                    try:
                        from pypdf import PdfReader
                        rd = PdfReader(io.BytesIO(d.getvalue()))
                        text_pages = [(i + 1, (p.extract_text() or "")) for i, p in enumerate(rd.pages)]
                    except Exception:  # noqa: BLE001
                        text_pages = []
                elif d.name.lower().endswith(".docx"):
                    from docx import Document
                    text_pages = [(1, "\n".join(p.text for p in Document(io.BytesIO(d.getvalue())).paragraphs))]
                ss.docs[d.name] = {"pages": text_pages, "size": d.size}
        if ss.docs:
            for name, info in ss.docs.items():
                full = " ".join(t for _, t in info["pages"])
                tag = "✅ ASTM D6433 recognised" if "D6433" in full else "📄 supporting document"
                st.write(f"**{name}** · {len(info['pages'])} pages · {tag}")
            q = st.text_input("Look up a clause in your documents (e.g. 'pothole', 'X1.14', 'raveling')")
            if q:
                hits = 0
                for name, info in ss.docs.items():
                    for pg, txt in info["pages"]:
                        k = txt.lower().find(q.lower())
                        if k >= 0 and hits < 5:
                            hits += 1
                            st.markdown(f"**{name}, page {pg}:** …{txt[max(0, k - 200):k + 500]}…")
                if not hits:
                    st.caption("No match.")
            st.caption("Documents stay in this session only; they are not stored or published.")
        else:
            st.caption("The severity rules are coded from ASTM D6433-18 Appendix X1. Uploading your licensed copy "
                       "lets you look up the clause behind every rating.")

        if ss.video_path:
            st.subheader("Selected video")
            try:
                meta = video_meta(ss.video_path)
                st.write(f"{meta['width']}×{meta['height']} px · {meta['fps']:.0f} fps · "
                         f"{meta['duration_s'] / 60:.1f} min · {meta['frames']:,} frames")
                st.video(ss.video_path)
            except Exception as e:  # noqa: BLE001
                st.error(str(e))


# ====================================================================== 2 process
def _frame_at(path, t_s, max_w=960):
    cap = cv2.VideoCapture(path)
    cap.set(cv2.CAP_PROP_POS_MSEC, t_s * 1000)
    ok, img = cap.read()
    cap.release()
    if not ok:
        return None
    if img.shape[1] > max_w:
        img = cv2.resize(img, (max_w, int(img.shape[0] * max_w / img.shape[1])))
    return img


with tabs[1]:
    if not ss.video_path:
        st.info("Select a video in ① Inputs first.")
    else:
        meta = video_meta(ss.video_path)
        a, b = st.columns([1, 1])
        with a:
            st.subheader("Calibration and settings")
            detector_choice = st.radio("Detector", ["Built-in computer vision (CPU)", "YOLO road-damage model (.pt)"])
            weights = None
            if detector_choice.startswith("YOLO"):
                weights = st.file_uploader("Upload YOLO weights (e.g. trained on RDD2022)", type=["pt"])
            sens = st.slider("Detection sensitivity", 0.6, 1.6, 1.0, 0.05,
                             help="Higher finds more distresses (and more false alarms)")
            min_conf = st.slider("Minimum confidence to keep", 0.0, 0.9, 0.5, 0.05)
            gap = st.slider("Merge detections closer than (m)", 0.0, 20.0, 5.0, 0.5)
            no_srt_speed = st.number_input("Average speed if no .srt (km/h)", 5.0, 120.0, 30.0)
            with st.expander("Camera zone (bird's-eye calibration)"):
                near = st.number_input("Zone starts ahead of camera (m)", 0.5, 20.0, 3.0, 0.5)
                depth = st.number_input("Zone length = frame interval (m)", 1.0, 20.0, 4.5, 0.5)
                y_top = st.slider("Zone top (fraction of height)", 0.4, 0.9, 0.66, 0.01)
                y_bot = st.slider("Zone bottom (above bonnet)", 0.5, 1.0, 0.82, 0.01)
                tl, tr = st.slider("Road edges at zone top", -0.5, 1.5, (0.19, 0.95), 0.01)
                bl, br = st.slider("Road edges at zone bottom", -0.5, 1.5, (-0.10, 1.18), 0.01)
        cal = Calibration(road_width_m=float(ss.road_width), near_offset_m=near, depth_m=depth, y_top=y_top,
                          y_bottom=y_bot, top_left=tl, top_right=tr, bottom_left=bl, bottom_right=br)
        ss.cal = cal
        with b:
            st.subheader("Preview")
            t_prev = st.slider("Preview time (s)", 0.0, max(meta["duration_s"] - 1, 1.0),
                               min(9.0, meta["duration_s"] / 2), 0.5)
            img = _frame_at(ss.video_path, t_prev)
            if img is not None:
                dets, info = ClassicalDetector(sens).analyse(img, cal)
                from roadscan.detect import annotate
                ann, bev = annotate(img, dets, info, cal, 0)
                st.image(cv2.cvtColor(ann, cv2.COLOR_BGR2RGB), caption="Cyan: measured zone. Adjust so it covers the lane.")
                st.image(cv2.cvtColor(bev, cv2.COLOR_BGR2RGB), caption="Bird's-eye view (red = crack pixels)", width=260)

        st.divider()
        if st.button("▶ Run distress analysis", type="primary", width="stretch"):
            log = parse_srt(ss.srt_text) if ss.srt_text else synthetic_log(meta["duration_s"], no_srt_speed, survey.survey_id)
            if detector_choice.startswith("YOLO"):
                if weights is None:
                    st.error("Upload YOLO weights or choose the built-in detector.")
                    st.stop()
                try:
                    from roadscan.detect import YoloDetector
                    wtmp = tempfile.NamedTemporaryFile(delete=False, suffix=".pt")
                    wtmp.write(weights.getbuffer())
                    wtmp.close()
                    detector = YoloDetector(wtmp.name)
                except ImportError:
                    st.error("YOLO needs the ultralytics package (pip install -r requirements-yolo.txt).")
                    st.stop()
            else:
                detector = ClassicalDetector(sens)
            with st.status("Processing video...", expanded=True) as status:
                st.write(f"1. Chainage read: {len(log)} records, {log.distance_m.min():,.0f}-{log.distance_m.max():,.0f} m")
                dq = data_quality(log)
                st.write(f"2. Data quality: {len(dq)} issue(s)")
                st.write(f"3. Sampling one frame every {cal.depth_m} m; road zone {cal.near_offset_m}-"
                         f"{cal.near_offset_m + cal.depth_m} m ahead; {cal.m_per_px * 1000:.1f} mm/px")
                bar = st.progress(0.0, "Detecting...")
                ss.result, ss.events = None, None   # free the previous run first
                res = process_video(ss.video_path, log, cal, survey, detector,
                                    progress=lambda f, m: bar.progress(min(f, 1.0), m), keep_frames=300)
                det = res["detections"]
                st.write(f"4-6. Detected, measured and rated {len(det)} distress detections in {len(res['plan'])} frames")
                ev = merge_events(det, gap_m=gap, min_conf=min_conf)
                st.write(f"7. Merged into {len(ev)} events")
                st.write("8. Interval totals and exports ready")
                res["dq"] = dq
                ss.result, ss.events, ss.processed_width = res, ev, float(ss.road_width)
                ss.processed_family = FAMILY
                ss.corrections, ss.commentary = [], ""
                status.update(label=f"Done: {len(ev)} events", state="complete")
            st.success("Analysis complete. Open ③ Review to check events, then ⑤ Reports to download.")


# ====================================================================== helpers for results
def current_events() -> pd.DataFrame | None:
    if ss.events is None:
        return None
    ev = ss.events
    if ss.processed_width and abs(ss.processed_width - ss.road_width) > 1e-9:
        ev = rescale_for_width(ev, ss.processed_width, float(ss.road_width))
        ss.events, ss.processed_width = ev, float(ss.road_width)
    return ss.events


def extent():
    log = ss.result["log"]
    return float(log.distance_m.min()), float(log.distance_m.max())


# ====================================================================== 3 review
with tabs[2]:
    ev = current_events()
    if ev is None:
        st.info("Run the analysis in ② Process first.")
    else:
        st.subheader("Review and correct events")
        f1, f2, f3 = st.columns(3)
        types = f1.multiselect("Distress", sorted(ev.distress.unique()))
        sevs = f2.multiselect("Severity", list(astm.SEVERITIES))
        only_review = f3.toggle("Only flagged for review")
        view = ev.copy()
        if types:
            view = view[view.distress.isin(types)]
        if sevs:
            view = view[view.severity.isin(sevs)]
        if only_review:
            view = view[view.review]
        edited = st.data_editor(
            view, key="editor", width="stretch", num_rows="dynamic", hide_index=True,
            column_config={
                "distress": st.column_config.SelectboxColumn("distress", options=astm.distress_names(FAMILY), required=True),
                "severity": st.column_config.SelectboxColumn("severity", options=list(astm.SEVERITIES), required=True),
                "unit": st.column_config.SelectboxColumn("unit", options=["m2", "m", "count"]),
                "quantity": st.column_config.NumberColumn("quantity", min_value=0.0, step=0.1),
                "event_id": st.column_config.NumberColumn("event_id", disabled=True),
                "frames": st.column_config.TextColumn("frames", disabled=True),
            })
        if st.button("💾 Save corrections", type="primary"):
            rest = ev[~ev.event_id.isin(view.event_id)]
            new = edited.copy()
            new["code"] = new["distress"].map(lambda n: astm.BY_NAME[n].code if n in astm.BY_NAME else None)
            new["unit"] = new.apply(lambda r: r["unit"] if pd.notna(r.get("unit")) else astm.BY_NAME[r["distress"]].unit, axis=1)
            nxt = int(ev.event_id.max()) + 1 if len(ev) else 1
            for i in new.index[new["event_id"].isna()]:
                new.at[i, "event_id"], nxt = nxt, nxt + 1
            # mark changed rows
            merged = new.merge(ev[["event_id", "distress", "severity", "quantity"]], on="event_id", how="left", suffixes=("", "_old"))
            changed = (merged["distress"] != merged["distress_old"]) | (merged["severity"] != merged["severity_old"]) | \
                      (merged["quantity"] != merged["quantity_old"])
            new["edited"] = new.get("edited", False).fillna(False).astype(bool) | changed.values
            for c in ["chainage_start", "chainage_end", "quantity"]:
                new[c] = pd.to_numeric(new[c], errors="coerce").fillna(0.0)
            new["length_m"] = (new.chainage_end - new.chainage_start).round(1)
            new["review"] = new["review"].fillna(False).astype(bool)
            out = pd.concat([rest, new[ev.columns]], ignore_index=True).sort_values(["chainage_start", "code"])
            ss.events = out.reset_index(drop=True)
            for r in merged[changed.values].itertuples():
                ss.corrections.append({"event_id": int(r.event_id), "action": "edit", "by": "Engineer",
                                       "old": {"distress": r.distress_old, "severity": r.severity_old, "quantity": r.quantity_old},
                                       "new": {"distress": r.distress, "severity": r.severity, "quantity": r.quantity},
                                       "reason": "manual review"})
            st.success(f"Saved. {int(changed.sum())} event(s) changed; totals and exports updated.")
            st.rerun()

        st.subheader("Frame viewer")
        frames = ss.result["frames"]
        if frames:
            ids = sorted(frames)
            sel_ev = st.selectbox("Open the frames of event", ["-"] + [
                f"{r.event_id}: {r.distress.title()} {r.severity.title()} @ {r.chainage_start:,.0f} m"
                for r in ev.itertuples() if r.code not in (20,)][:500])
            if sel_ev != "-":
                eid = int(sel_ev.split(":")[0])
                fr_ids = [int(x) for x in str(ev.loc[ev.event_id == eid, "frames"].iloc[0]).split(",") if x]
            else:
                k = st.slider("Browse frames", 0, len(ids) - 1, 0)
                fr_ids = [ids[k]]
            for f in fr_ids[:3]:
                if f in frames:
                    c1, c2 = st.columns([3, 1])
                    c1.image(frames[f]["jpg"], caption=f"Frame {f} · camera chainage {frames[f]['chainage_m']:,.1f} m")
                    c2.image(frames[f]["bev"], caption="Bird's-eye zone")


# ====================================================================== 4 summary
with tabs[3]:
    ev = current_events()
    if ev is None:
        st.info("Run the analysis first.")
    else:
        s0, s1 = extent()
        area = (s1 - s0) * ss.road_width
        dist = ev[(ev.unit == "m2") & (ev.code != 20)].quantity.sum()
        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Surveyed length", f"{s1 - s0:,.0f} m")
        m2.metric("Pavement area", f"{area:,.0f} m²")
        m3.metric("Events", f"{len(ev)}")
        m4.metric("Distressed area", f"{dist:,.1f} m²", f"{100 * dist / max(area, 1):.2f}% of area", delta_color="off")
        m5.metric("Potholes", f"{ev[ev.code == 13].quantity.sum():.0f}")
        summ = ev.groupby(["distress", "severity", "unit"], as_index=False).agg(events=("event_id", "count"),
                                                                                quantity=("quantity", "sum"))
        c1, c2 = st.columns([1, 1])
        c1.dataframe(summ.round(2), hide_index=True, width="stretch")
        chart = summ.pivot_table(index="distress", columns="severity", values="events", aggfunc="sum", fill_value=0)
        c2.bar_chart(chart, horizontal=True, color=["#D9534F", "#6DBE6D", "#F2A93B"][: chart.shape[1]] if chart.shape[1] == 3 else None)
        L = st.segmented_control("Interval", [100, 200, 300, int(sample_unit)], default=100, format_func=lambda x: f"{x} m")
        it = interval_totals(ev, L or 100, s0, s1)
        if not it.empty:
            piv = it.pivot_table(index=["from_m", "to_m"], columns=["distress", "severity"], values="quantity",
                                 aggfunc="sum", fill_value=0)
            piv.columns = [f"{a.title()} {b[0]}" for a, b in piv.columns]
            st.dataframe(piv.round(2), width="stretch")
        st.subheader("Sample units")
        sec = section_summary(ev, survey, s0, s1)
        st.dataframe(sec, hide_index=True, width="stretch")
        if not ss.result["dq"].empty:
            st.subheader("Data quality")
            st.dataframe(ss.result["dq"], hide_index=True, width="stretch")


# ====================================================================== 5 reports
with tabs[4]:
    ev = current_events()
    if ev is None:
        st.info("Run the analysis first.")
    else:
        s0, s1 = extent()
        res = ss.result
        flagged = int(ev.review.sum())
        if flagged:
            st.warning(f"{flagged} event(s) are still flagged for review (depth-based severity or low confidence).")
        c1, c2 = st.columns(2)
        with c1:
            st.subheader("Excel for PAVER / MicroPAVER")
            st.caption("Sheets: SurveyInfo, VideoKeyCode, Notes, Sections, PaverTemplate, PVTSample, Events, "
                       "Interval_100/200/300/500m, DataQuality")
            xls = build_workbook(ev, survey, s0, s1, res["dq"], res["detector"])
            st.download_button("⬇ Download Excel (PAVER)", xls, f"{survey.survey_id}_PAVER.xlsx",
                               "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                               type="primary", width="stretch")
            st.download_button("⬇ Events CSV", ev.to_csv(index=False).encode(), f"{survey.survey_id}_events.csv",
                               "text/csv", width="stretch")
        with c2:
            st.subheader("Word technical support report")
            st.caption("Summary, inputs, method, ASTM rules, distress tables, sample units, intervals, "
                       "event register, annotated frames, data quality, limitations, sign-off")
            if st.button("Build Word report", width="stretch"):
                with st.spinner("Writing report..."):
                    ss.docx = build_report(ev, survey, s0, s1, res["frames"], res["dq"], res["meta"],
                                           list(ss.docs) or None, res["detector"], res["calibration"],
                                           commentary=ss.commentary, corrections=ss.corrections)
            if ss.get("docx"):
                st.download_button("⬇ Download Word report", ss.docx, f"{survey.survey_id}_Technical_Report.docx",
                                   "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                                   type="primary", width="stretch")
            zbuf = io.BytesIO()
            with zipfile.ZipFile(zbuf, "w") as z:
                for f, fr in res["frames"].items():
                    if fr["n"]:
                        z.writestr(f"frame_{f:06d}_ch{fr['chainage_m']:.0f}.jpg", fr["jpg"])
            st.download_button("⬇ Annotated frames (ZIP)", zbuf.getvalue(), f"{survey.survey_id}_frames.zip",
                               "application/zip", width="stretch")



# ====================================================================== 6 AI agent
def _run_agent(prompt: str):
    from roadscan.agent import AgentState
    from roadscan.free_agent import FreeAgent
    state = AgentState(
        survey=survey, calibration=ss.get("cal") or Calibration(road_width_m=float(ss.road_width)),
        video_path=ss.video_path, log=parse_srt(ss.srt_text) if ss.srt_text else None,
        result=ss.result, events=current_events(), docs=ss.docs, commentary=ss.commentary,
        corrections=list(ss.corrections))
    if ss.result is not None:
        state.log = ss.result["log"]
    agent = FreeAgent(state)
    ss.chat.append({"role": "user", "content": prompt, "steps": []})
    steps = []
    with st.status("RoadScan AI agent is working...", expanded=True) as status:
        def on_step(kind, text):
            icon = {"tool": "🔧", "result": "↳", "error": "⚠️", "progress": "⏳"}.get(kind, "•")
            steps.append(f"{icon} {text}")
            st.write(f"{icon} {text}")
        agent.on_step = on_step
        answer = agent.ask(prompt)
        status.update(label=f"Agent finished ({len([x for x in steps if x.startswith('🔧')])} tool calls)",
                      state="complete")
    ss.chat.append({"role": "assistant", "content": answer, "steps": steps})
    # write the agent's changes back to the app
    if state.events is not None:
        ss.events, ss.result = state.events, state.result
        ss.processed_width = float(state.survey.road_width_m)
        ss.processed_family = (astm.CATALOGUE[int(state.events.code.iloc[0])].family if len(state.events)
                               else astm.family_of(state.survey.pavement_type))
    ss.commentary, ss.corrections = state.commentary, state.corrections
    if state.reports:
        ss.agent_reports = state.reports
        ss.docx = state.reports.get("docx")
    if abs(state.survey.road_width_m - ss.road_width) > 1e-9:
        ss._pending_road_width = state.survey.road_width_m
    if state.survey.pavement_type != ss.pavement:
        ss._pending_pavement = state.survey.pavement_type
    st.rerun()


with tabs[5]:
    st.subheader("🤖 RoadScan AI agent (free)")
    st.caption("A free RAMS engineer agent: no API key, no internet, no cost. It runs the analysis, screens flagged "
               "events, removes noise, checks the severity rules, writes the engineer's commentary and builds the "
               "reports. Every step it takes is shown below and every change is logged.")
    st.caption("Commands: autopilot · summary · worst · potholes · flagged · rules <distress> · maintenance · "
               "width 7.3 · pavement paver · reports")
    c2, c3 = st.columns([2, 1])
    n_check = c2.number_input("Flagged events to check on autopilot", 3, 40, 12)
    if c3.button("Clear conversation", width="stretch"):
        ss.chat = []
        st.rerun()

    if not ss.video_path:
        st.info("Load a video in ① Inputs first (or the pilot demo clip). The agent can then run everything.")
    if st.button("🚀 Autopilot: run the complete survey with the AI agent", type="primary", width="stretch",
                 disabled=not ss.video_path):
        _run_agent(f"autopilot up to {int(n_check)}")

    q1, q2, q3, q4 = st.columns(4)
    quick = None
    if q1.button("Which sections are worst?", width="stretch"):
        quick = "worst"
    if q2.button("List the potholes", width="stretch"):
        quick = "potholes"
    if q3.button("Distress summary", width="stretch"):
        quick = "summary"
    if q4.button("Maintenance advice", width="stretch"):
        quick = "maintenance"
    if quick:
        _run_agent(quick)

    for m in ss.chat:
        with st.chat_message(m["role"], avatar="🧑‍💼" if m["role"] == "user" else "🤖"):
            if m["steps"]:
                with st.expander(f"Steps ({len(m['steps'])})"):
                    st.markdown("\n\n".join(m["steps"]))
            st.markdown(m["content"])
    if ss.get("agent_reports"):
        d1, d2 = st.columns(2)
        d1.download_button("⬇ Excel (PAVER) built by agent", ss.agent_reports["xlsx"], f"{survey.survey_id}_PAVER.xlsx",
                           width="stretch")
        d2.download_button("⬇ Word report built by agent", ss.agent_reports["docx"],
                           f"{survey.survey_id}_Technical_Report.docx", width="stretch")
    if ss.corrections:
        with st.expander(f"Audit trail: {len(ss.corrections)} correction(s)"):
            st.dataframe(pd.DataFrame(ss.corrections).astype(str), hide_index=True, width="stretch")
    prompt = st.chat_input("Ask the agent (e.g. 'width 7.3', 'pavement paver', 'potholes', 'maintenance')")
    if prompt:
        _run_agent(prompt)

# ====================================================================== 7 about
with tabs[6]:
    st.markdown(open(os.path.join(HERE, "docs", "HOW_IT_WORKS.md"), encoding="utf-8").read())
