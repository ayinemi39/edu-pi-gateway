#!/usr/bin/env bash
# Whole pipeline on synthetic data with the offline mock detector. No keys, no downloads, no cost.
# Every table and figure it makes carries the watermark "SYNTHETIC DEMO DATA - not a result".
set -euo pipefail
cd "$(dirname "$0")"
PY="${PYTHON:-python}"
start=$(date +%s)
$PY 04_src/00_check_env.py
$PY 04_src/make_demo_data.py
$PY 04_src/02_tfidf_repro.py --demo
$PY 04_src/03_train.py --all --demo
$PY 04_src/04_score.py --demo
$PY 04_src/05_import_ratings.py --demo
$PY 04_src/06_agreement.py --demo
$PY 04_src/07_integrity_report.py --demo
$PY 04_src/08_thresholds.py --demo
$PY 04_src/09_evaluate.py --demo
$PY 04_src/10_figures.py --demo
end=$(date +%s)
echo ""
echo "DEMO COMPLETE in $((end-start)) seconds. Tables: 06_results/tables/demo  Figures: 06_results/figures/demo"
echo "These numbers are synthetic. Delete 05_experiments/demo, 06_results/*/demo and 02_data/synthetic before the real run."
