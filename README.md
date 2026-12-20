# RoadScan AI — Automated Road Distress Identification from Video

**Pak Angels' GenAI & Agentic AI Training & Hackathon** · ASTM D6433-18 · Streamlit

RoadScan AI turns a road-survey video (Roadroid smartphone video + `.srt` GPS log) into pavement
distress data (ASTM D6433-18 for asphalt and surface treatment, PAVER interlocking catalogue for pavers,
URCI for shingle and earthen roads) — type, severity and quantity by chainage — and exports a **PAVER / MicroPAVER-ready
Excel workbook** and a **Word technical support report**.

![Summary](docs/screenshots/4_summary.png)

![Inputs](docs/screenshots/1_inputs.png)

## Inputs (each has its own control)
| Input | Default |
|---|---|
| Road width drop-down: 3.65 m · 5.5 m · 7.3 m · Custom | **5.5 m** |
| Pavement type drop-down: Asphalt Concrete · Surface Treatment · Paver · Shingle · Earthen | **Asphalt Concrete** |
| Video: upload file, paste link (direct / Google Drive / YouTube) or pilot demo clip | — |
| Roadroid `.srt` chainage log | optional |
| ASTM D6433-18 and other documents (PDF/DOCX/XLSX) with clause look-up | optional |

## Pavement types and distress catalogues
| Pavement type | Catalogue | Detected automatically |
|---|---|---|
| Asphalt Concrete, Surface Treatment | ASTM D6433-18 codes 1–20 | alligator, block, edge, long./trans. cracking, patching, potholes, ravelling, weathering |
| Paver (interlocking blocks) | PAVER / ASTM E2840 I1–I11 → `DAMAGEPAVE_`, `MISSPAVE_` … columns | damaged pavers, edge restraint, loss of joint sand, missing pavers, patching |
| Shingle, Earthen | URCI (TM 5-626) U1–U7 | potholes, ruts, loose aggregate |

## Pipeline
1. Chainage from `.srt` (interpolated per frame) and data-quality report
2. One frame per 4.5 m of travel (each strip measured once, stationary frames dropped)
3. Bird's-eye view of the near-field lane, scaled to the road width
4. Detection: alligator, block, edge, longitudinal & transverse cracking, potholes, patching, ravelling, weathering
   (built-in OpenCV detector, or your own YOLO road-damage weights)
5. Quantity in ASTM units (m², m, count)
6. Severity by coded ASTM D6433-18 Appendix X1 rules (depth-based items flagged for review)
7. Event merging and totals per 100 / 200 / 300 m and sample unit (500 m)
8. Review screen (edit / add / delete events) → Excel for PAVER + Word report + CSV + annotated frames

## 🤖 AI agent (Agentic AI), free
The **AI Agent** tab is a free RAMS engineer agent: no API key, no internet, no cost. It works through 12
tools on the open survey. **Autopilot** runs the analysis (again if the pavement type changed), screens flagged
events (removes single-frame noise, confirms cracks seen in several frames, keeps potholes flagged), looks up the
severity rules, writes the engineer's commentary and builds the Excel and Word reports, showing every step and
logging every correction. Commands: `summary`, `worst`, `potholes`, `flagged`, `rules <distress>`,
`maintenance`, `width 7.3`, `pavement paver`, `reports`. Ratings always come from the coded rules.

PCI (deduct values, CDV) is calculated downstream in MicroPAVER from the `PaverTemplate` sheet.

## Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```
Optional YOLO detector: `pip install -r requirements-yolo.txt`.

## Deploy on Streamlit Community Cloud
Push this repo to GitHub → share.streamlit.io → *New app* → main file `app.py`.

## Repository
```
app.py                    Streamlit UI (inputs, process, review, summary, reports)
roadscan/srt.py           Roadroid .srt parser, chainage interpolation, data quality
roadscan/detect.py        Calibration, classical CV detector, optional YOLO detector, annotation
roadscan/astm.py          Pavement types, distress catalogues (ASTM D6433, paver, URCI) and severity rules
roadscan/agent.py         Survey state and the 12 agent tools (audit trail)
roadscan/free_agent.py    Free rule-based agent (autopilot, commands; no API key)
roadscan/pipeline.py      Video processing, event merging, intervals, sample units
roadscan/excel_export.py  PAVER workbook (VideoKeyCode, Notes, Sections, PaverTemplate ...)
roadscan/word_report.py   Word technical support report
sample_data/              2-minute pilot clip (2.5–4.1 km) with its .srt log
tests/                    Unit tests for severity tables, merging and intervals
docs/                     Build prompt, how it works, hackathon deliverables
```

## Limitations
Depth and ride quality are not visible in video; crack widths below the ground resolution are estimated;
haze, glare and shadows cause false alarms. The built-in detector is a baseline — accuracy targets in the PRD
(≥95 % type accuracy) need a YOLO/U-Net model trained on labelled frames from the client's roads. Engineers
review every result before PCI. ASTM D6433-18 text is copyrighted and is not included in this repository.

## Submission links
- App: https://roadscan-ai-pathan.streamlit.app
- Code: https://github.com/saeedmp75-crypto/roadscan-ai
- Slides: [docs/submission/RoadScan_AI_Slides.pdf](docs/submission/RoadScan_AI_Slides.pdf)
- PRD: [docs/submission/RoadScan_AI_PRD.pdf](docs/submission/RoadScan_AI_PRD.pdf)
- Build prompt: [docs/01_BUILD_PROMPT.md](docs/01_BUILD_PROMPT.md)

## Team
- Saeed Mukhtar, Team Leader: BE (Civil Engineering), MS (Transportation Engineering), RAMS Specialist
- Manha Fatima Saeed, Member-1: BS Computer Science, final-year student
- Asad Bilal Bin Saeed, Member-2: BE Civil Engineering, second-year student
- Muhammad Zubair, Member-3: BS Software Engineering, second-year student
- Jawad Ali, Member-4: BE Civil Engineering
