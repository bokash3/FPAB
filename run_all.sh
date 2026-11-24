#!/usr/bin/env bash
# Runs every stage of the pipeline in order. Paths: FPAB_DATA, FPAB_MODELS, FPAB_OUT (see README.md).
set -euo pipefail
cd "$(dirname "$0")"
python scripts/01_protocol.py
python scripts/02_rois.py
python scripts/03_palm_matching.py
python scripts/04_palm_quality.py
python scripts/05_face.py
python scripts/06_llr.py
python scripts/07_more_models.py
python scripts/08_baselines.py
python scripts/09_bootstrap.py --B 10000
python scripts/10_analyses.py
python scripts/11_tables.py
python scripts/12_figures.py
