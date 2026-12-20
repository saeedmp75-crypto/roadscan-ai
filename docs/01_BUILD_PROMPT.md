# Step 1 — Build Prompt

**Project:** Automated Road Distresses Identification Through Videos (RoadScan AI)  
**Event:** Pak Angels' GenAI & Agentic AI Training & Hackathon  
**Standard:** ASTM D6433-18, Standard Practice for Roads and Parking Lots Pavement Condition Index Surveys  
(asphalt and surface treatment); PAVER interlocking-paver catalogue (ASTM E2840) for pavers; URCI (TM 5-626) for shingle and earthen roads  
**Version:** 1.2, road width and pavement type are now drop-down variables, and the AI agent is free (no paid API)  
**Prepared from:** Project description (Hackathon requirements) and the project PRD (19 Dec 2026)  

---

## The prompt

> You are a senior RAMS (Road Asset Management System) specialist and a Python engineer.
> Build a web app, deployed on Streamlit, that extracts pavement distress data from a road-survey
> video and measures each distress according to **ASTM D6433-18** (or the matching catalogue for the
> pavement type the engineer selects).
>
> ### 1. Inputs (each one has its own button or control)
> | Input | Control | Default |
> |---|---|---|
> | Road width (variable) | **Drop-down (scroll and select): 3.65 m · 5.5 m · 7.3 m**, plus *Custom width…* for any other value | **5.5 m** |
> | Pavement type (variable) | **Drop-down (scroll and select): Asphalt Concrete · Surface Treatment · Paver · Shingle · Earthen** | **Asphalt Concrete** |
> | Survey video | **Upload video** button (mp4/avi/mov/mkv) **or** **Paste video link** box (direct URL / YouTube / Google Drive) | — |
> | Chainage log | **Upload Roadroid .srt** button (optional; one GPS record per second) | — |
> | Standard & documents | **Upload ASTM D6433-18 and other documents** button (PDF/DOCX/XLSX, many files) | — |
> | Survey details | Road ID, direction, survey date, surveyor, sample-unit length (100/200/300/**500 m**), frame interval (m) | from .srt |
> | Detector | Built-in computer-vision detector **or** upload YOLO road-damage weights (`.pt`) | built-in |
>
> Changing the road width must rescale all areas, quantities and reports immediately. The pavement type
> selects the distress catalogue, shown under the drop-down:
>
> | Pavement type | Family | Distress catalogue and codes | PAVER template |
> |---|---|---|---|
> | Asphalt Concrete | Asphalt | ASTM D6433-18, codes 1–20 | `<code>_<L/M/H>_Qty` columns, type ASPHALT CONCRETE |
> | Surface Treatment | Asphalt | ASTM D6433-18, codes 1–20 (ravelling and weathering dominate) | same columns, type ASPHALT CONCRETE |
> | Paver | Interlocking pavers | ASTM E2840 / PAVER I1–I11: damaged pavers, depressions, edge restraint, excessive joint width, faulting, heave, horizontal creep, loss of sand in joints, missing pavers, patching, rutting | `DAMAGEPAVE_`, `ERESTRAINT_`, `JSAND_`, `MISSPAVE_`, `PATCHPAVER_` … columns, type INTERLOCK TILES |
> | Shingle | Unsurfaced | URCI (TM 5-626) U1–U7: improper cross section, roadside drainage, corrugations, dust, potholes, ruts, loose aggregate | not used (URCI outside MicroPAVER), events listed |
> | Earthen | Unsurfaced | URCI (TM 5-626) U1–U7 | not used, events listed |
>
> If the pavement type changes after an analysis, warn the user to run the analysis again so the events
> use the new catalogue. For paver and unsurfaced roads every severity is flagged for engineer review,
> because it depends on depth.
>
> ### 2. Processing pipeline (show every step on screen with a progress bar)
> 1. **Read chainage** from the Roadroid `.srt` (speed, eIRI, distance, lon/lat, road ID); interpolate
>    distance for every frame timestamp. If there is no `.srt`, estimate chainage from an average speed.
>    Report stationary periods, gaps and jumps in a data-quality table.
> 2. **Sample frames by distance** (e.g. every 5 m) with OpenCV; drop stationary duplicates.
> 3. **Crop the road area**: remove the overlay text at the top and the bonnet at the bottom;
>    build a bird's-eye (inverse perspective) view of the lane, scaled so the lane equals the road width.
> 4. **Detect** the distresses in scope. Asphalt / surface treatment: Alligator cracking (1), Block cracking (3),
>    Edge cracking (7), Longitudinal & transverse cracking (10), Patching (11), Potholes (13),
>    Ravelling (19), Weathering (20). The road-surface mask accepts brown and red hues for pavers and
>    unsurfaced roads. Image findings are then mapped to the selected catalogue: **Paver**: cracked areas → I1
>    damaged pavers, edge breaks → I3 edge restraint, holes → I9 missing pavers, patches → I10, open joints → I8
>    loss of sand. **Shingle / Earthen**: holes → U5 potholes (L <0.3 m, M 0.3–0.6 m, H >0.6 m),
>    loose texture → U7 loose aggregate, long wheel-path lines → U6 ruts.
> 5. **Measure** quantity in the ASTM unit: m² (area), m (linear) or count (potholes), using the
>    calibration from the road width.
> 6. **Rate severity** Low / Medium / High with coded ASTM D6433-18 rules (crack width, crack pattern,
>    spalling, pothole diameter); mark items whose severity needs depth or ride quality as *Review*.
> 7. **Merge** detections seen in several frames into one event (by chainage and distress type).
> 8. **Aggregate** totals per 100 m, 200 m, 300 m and sample unit (default 500 m). Events that cross a
>    boundary are split in proportion; potholes stay in the interval that contains them.
>
> ### 3. Review screen
> Frame viewer with the detection outlined and the chainage; an editable event table (change type,
> severity, quantity; add or delete rows). Every edit updates totals and exports immediately.
>
> ### 4. Outputs (download buttons)
> - **Excel for PAVER / MicroPAVER** with the engineers' template sheets:
>   `VideoKeyCode` (one row per event: SURVEY_ID, CHAINAGE_START/END, LENGTH, EVENT_DESC, COMMENT=severity,
>   COMMENT_1=quantity, COMMENT_3=lane width, COMMENT_4=pavement type), `Notes` (distress code list and
>   check counts), `Sections` (sample units, area, distress %), `PaverTemplate` (one row per sample unit,
>   quantities in `<code>_<L|M|H>_Qty` columns), `Intervals`, `DataQuality`.
> - **Word technical support report** (.docx): project and survey details, inputs, method,
>   ASTM D6433-18 rules used, distress summary by type and severity, interval tables, sample-unit
>   distress density, annotated frames, data-quality notes, limitations and engineer sign-off.
> - CSV of events and a ZIP of annotated frames.
>
> ### 5. AI agent (Agentic AI layer), free
> Add an **🤖 AI Agent** tab with a **free agent only: no API key, no paid service, runs offline.** It is a
> rule-based senior RAMS engineer that works through these tools on the open survey:
> `get_survey_status`, `set_road_parameters`, `run_analysis`, `get_summary`, `list_events`,
> `view_event_frame`, `update_event`, `delete_event`, `interval_totals`, `search_standard` (uploaded ASTM
> text + coded rules), `save_commentary`, `build_reports`.
> - **Autopilot button:** check inputs → run the analysis (again if the pavement catalogue changed) → screen
>   flagged events (delete single-frame, low-confidence, tiny detections as noise; confirm asphalt cracks seen in
>   3+ frames; keep potholes and depth-related items flagged) → look up the rules → write the engineer's
>   commentary → build Excel and Word.
> - Quick buttons: *Which sections are worst?*, *List the potholes*, *Distress summary*, *Maintenance advice*.
> - Command box: `summary`, `worst`, `potholes`, `flagged`, `rules <distress>`, `maintenance`, `width 7.3`,
>   `pavement paver`, `reports`.
> - Show every tool call live, keep an audit trail of every correction (old value, new value, reason, by whom),
>   and put the commentary and the audit trail in the Word report.
> - Zero cost: free agent, Streamlit Community Cloud (free hosting), public GitHub repository, open-source
>   libraries. No paid API anywhere in the app.
>
> ### 6. Rules
> - The rating always comes from coded rules; the AI agent reviews evidence, corrects clear errors with a reason,
>   and explains — it never invents a rating.
> - PCI (deduct values, CDV) is calculated downstream in MicroPAVER from the exported workbook.
> - Engineers review and approve; the app never replaces their sign-off.
> - Must run on Streamlit Community Cloud (free, CPU only); OpenCV, pandas, openpyxl, python-docx, all free
>   and open source.
>
> ### 7. Deliverables for the hackathon
> - **Submission link:** public Streamlit app URL.
> - **Code link:** public GitHub repository with README, requirements.txt and a sample clip.
> - Presentation slides (with all team members), PRD (Finance, Requirements, Tools & Technologies,
>   Scope), and a presentation video (slides + app demo + team contributions, Urdu/English).

---

## Submission links

| Item | Link |
|---|---|
| Submission Link (Deployment / Streamlit) | <https://roadscan-ai-pathan.streamlit.app> |
| Code Link (GitHub) | <https://github.com/saeedmp75-crypto/roadscan-ai> |
| Presentation Slides Link | <https://github.com/saeedmp75-crypto/roadscan-ai/blob/main/docs/submission/RoadScan_AI_Slides.pdf> |
| PRD Document Link | <https://github.com/saeedmp75-crypto/roadscan-ai/blob/main/docs/submission/RoadScan_AI_PRD.pdf> |
| Build Prompt Link | <https://github.com/saeedmp75-crypto/roadscan-ai/blob/main/docs/01_BUILD_PROMPT.md> |
| Presentation Video Link | *(to be recorded and uploaded by the team)* |

## Team

| Member | Role | Qualification |
|---|---|---|
| Saeed Mukhtar | Team Leader, RAMS Specialist | BE (Civil Engineering), MS (Transportation Engineering) |
| Manha Fatima Saeed | Member-1 | BS Computer Science, final-year student |
| Asad Bilal Bin Saeed | Member-2 | BE Civil Engineering, second-year student |
| Muhammad Zubair | Member-3 | BS Software Engineering, second-year student |
| Jawad Ali | Member-4 | BE Civil Engineering |
