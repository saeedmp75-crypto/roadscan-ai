## How RoadScan AI works

| Step | What happens | Tools |
|---|---|---|
| 1. Inputs | Road width drop-down 3.65 / **5.5** / 7.3 m or custom, pavement type drop-down (**Asphalt Concrete**, Surface Treatment, Paver, Shingle, Earthen), video (upload or link), Roadroid `.srt`, ASTM D6433-18 and other documents | Streamlit |
| 2. Chainage | Every frame gets a chainage from the `.srt` log (one GPS record per second, interpolated) | pandas, NumPy |
| 3. Frames | One frame per zone length of travel (default 4.5 m), so each strip of road is measured once; stationary frames are dropped | OpenCV |
| 4. Road area | Overlay and bonnet excluded; near-field lane projected to a bird's-eye view scaled to the road width | OpenCV homography |
| 5. Detect | Crack map, network geometry (alligator / block / edge / longitudinal & transverse), potholes, patches, ravelling, weathering; or a YOLO road-damage model | OpenCV, Ultralytics (optional) |
| 6. Measure | m², m or count in ASTM units | calibration |
| 7. Severity | Coded ASTM D6433-18 Appendix X1 rules; depth-based items flagged for review | Python rules engine |
| 8. Events | Detections in consecutive frames merged; totals per 100/200/300 m and sample unit | pandas |
| 9. Outputs | PAVER-ready Excel (VideoKeyCode, Notes, Sections, PaverTemplate) and Word technical report | openpyxl, python-docx |
| Pavement catalogue | Findings are mapped to the catalogue of the chosen pavement type: ASTM D6433 (asphalt, surface treatment), PAVER I1–I11 (pavers), URCI U1–U7 (shingle, earthen) | roadscan/astm.py |
| AI agent | Free agent (no API key, no cost) works through 12 tools: runs analysis, screens flagged events, removes noise, cites the rules, writes commentary, builds reports | roadscan/free_agent.py (rule-based) |
| 10. Downstream | MicroPAVER computes deduct values, CDV and PCI; GIS maps for RAMS planning | MicroPAVER, QGIS |

**Severity rules used** — L&T and block cracking: nonfilled width < 10 mm Low, 10–75 mm Medium, > 75 mm High (X1.14, X1.7).
Alligator: hairline/no spalling Low, network/light spalling Medium, spalled pieces High (X1.5). Potholes: Table X1.1
diameter × depth (depth assumed 25–50 mm and flagged). Ravelling: > 20 missing particles per m² Medium (X1.23).

**Limits** — depth and ride quality are not visible in video; crack widths below the ground resolution are estimated;
haze, glare and shadows cause false alarms. Every result is reviewed by an engineer before PCI.
