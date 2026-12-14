# CITIES — DMV paper V3.1: code, figures and tables

**DOI:** https://doi.org/10.5281/zenodo.25173848

**Zenodo record (v1.0.1):** https://zenodo.org/records/25173849

**Anonymous repository:** https://anonymous.4open.science/r/CITIES-58AC/

**Author:** Shih-Che Peng (corresponding author)
Department of Computer Science and Engineering, Tatung University, Taipei, Taiwan
Email: d11406004@o365.ttu.edu.tw

**Cite as:** Peng, S.-C. (2026). *CITIES: code, data, figures and tables for the DMV paper (V3.1)* (v1.0.1). https://anonymous.4open.science/r/CITIES-58AC/

```
data/                 input CSVs (+ data/geo: Natural Earth countries for the Taiwan coastline)
code/run_all.py       runs everything in paper order (python code/run_all.py [--force])
output/figures/       Fig1–Fig5 (PNG 300 dpi + PDF)
output/tables/        Table1–Table4 (CSV + Markdown with note) + supplementary CSVs
output/cache/         cached predictions (delete or use --force to recompute)
```

| Section | Output | Script |
|---|---|---|
| 3.2 | Fig1_taxonomy_transfer_failure | s00_concept_figures.py |
| 3.3 | Fig2_DMV_framework, Fig3a_PhaseA…, Fig3b_PhaseB… | s00_concept_figures.py |
| 4.1 | Table1_validation_designs | s01, s02, s04 |
| 4.2 | Table2_failure_diagnostics_by_station | s03 |
| 4.3 | Fig4_spatial_bias_maps, TableS_spatial_equity_stats | s06 |
| 4.5 | Table3_few_shot_calibration, Fig5_few_shot_calibration | s05 |
| 4.6 | Table4_deployment_decisions_failing_stations, Table4b_gate_decisions_all_stations | s07 |

Full recompute ≈ 25 min on 2 CPU cores (`DMV_SEEDS=0,1`, `DMV_THREADS=2`).

## Data handling decisions (see common.py)
* 68,468 rows of the transaction file are column-shifted (extra field after Floor, no
  Station Distance) — repaired on read; distance recomputed by haversine.
* Hub coordinates in the file are wrong for Keelung, Yilan, Hualien, Taitung, Pingtung
  (30–50 km off) and Tainan (TRA vs THSR); replaced (HUB_FIX). Without this fix those
  five station areas disappear under the 10-km filter.
* Filters: unit price ≥ 10,000, ≤ 10 km from hub, Aug 2012–May 2026 → 299,742 sales.
* Parking field contains prices in some rows → binary indicator.
* MRT / THSR ridership files are not used: F0 in §3.5 does not include ridership.
* California: top-coded values and missing rows removed (19,475); counties by
  point-in-polygon (2016 Census cartographic boundaries); model features = block-group
  attributes + county identifier (no coordinates), the analogue of Taiwan F0.
