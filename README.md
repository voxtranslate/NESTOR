# NESTOR

Daily Flood Hazard and Exposure Mapping in Data-Scarce Urbanizing Watersheds: Integrating Multi-Source Geospatial and Reanalysis Data through Machine Learning

This repository holds the **dataset** (`DjadoFlood-30m.zip`) and the **training and inference code** of NESTOR (41,567 parameters).

## Dataset: DjadoFlood-30m

Daily 30 m HAND-FIM flood labels, GR4J discharge, climate drivers and 23 terrain layers of the Djadombé basin (Bertoua, East Cameroon), 1985–2026. The archive contains every file read by the code (see `README.txt` inside the zip). It is used as is: the code extracts it by itself when the folder is not found.

## Code

| File | Content |
|---|---|
| `Config.py` | `Config` class: every setting (paths, splits, model, optimisation, sampling, seeds) |
| `Datasets.py` | `DjadoFloodDataset`: loading, splits (3 km blocks, zones A/B), on-the-fly labels, exact critical discharge, static features |
| `Model.py` | NESTOR: production-routing reservoir encoder (PRRE), onset-discharge encoder (RC-MOC), exceedance head |
| `Loss.py` | `DischargeLoss`, `FloodLoss`, `NestorLoss` |
| `Trainer.py` | `Trainer`: EMA, warm-up + cosine schedule, checkpoints every `CKPT_EVERY` steps with automatic resume, train vs validation curves |
| `Inferencer.py` | `Inferencer`: all test-period evaluations, tables, figures, maps and interpretability outputs; `ComplexityProfiler` |
| `Utils.py` | metrics, Gumbel fit, parameter counters, LaTeX (booktabs) export |
| `main.py` | trains the seeds in `Config.SEEDS`, then runs the full inference |

## Run (Kaggle or local)

1. Put `DjadoFlood-30m.zip` (or its extracted folder) and the `.py` files in the same working folder / notebook inputs.
2. `python main.py`

Outputs (tables, figures, maps, run folders with checkpoints) are written to `Config.OUT_DIR`. Training resumes automatically from the last checkpoint if a session is interrupted.
