#!/usr/bin/env bash
# Run the flux-conformal pipeline on a local machine.
#
# Usage (from the repository root):
#   ./scripts/run_pipeline.sh            run every stage in order
#   ./scripts/run_pipeline.sh 03         run one stage (names below)
#   ./scripts/run_pipeline.sh 01 02 03   run several stages in the order given
#
# Stages: 00 download, 01 prepare, 02 models, 03 coverage, 03b controls, 03c controls re-run (figure inputs),
#         03d rlcp, 04 tessera fetch, 04b embedding features, 04c models on embedding features, 04e compare,
#         04f width-matched diagnostic, 03e locality, 03f property, 03fb permutation null, 05a CarbonBench fetch and audit,
#         05b CarbonBench models, 05c CarbonBench independent-tower test, 06a tower failures against a noise floor,
#         06b persistence across years, 06c GPP and ET failure at the same towers, persistence of the median's bias, 05 figures.
# 05c reads stage 03e's saved predictions for a known-answer check, so it comes after 03e. Stage 06 reads 02, 03, 03f and 05c.
# The order above is the default order. 03e and 03f read the embedding tables, so they come after 04b.
#
# The full pipeline is CPU only. Stage 02 (model fits) and stage 04 (TESSERA fetch) are the slow ones.
# Stage 04 needs the geotessera package, which needs Python 3.12 or newer: set PY_TESSERA to that interpreter.
#
# Settings (environment variables): FC_ROOT (default: current directory), PY (python for all stages but 04),
# PY_TESSERA (python for stage 04, default: PY), FC_BENCH_REPO (clone of the FLUXtrapolation benchmark,
# default $FC_ROOT/external/FLUXtrapolation), FC_N_THREADS, FC_N_WORKERS, FC_N_BOOT, FC_DRY=1 (small smoke run of 01 and 02).
set -euo pipefail

FC_ROOT="${FC_ROOT:-$PWD}"
PY="${PY:-python3}"
PY_TESSERA="${PY_TESSERA:-$PY}"
NCPU="$(getconf _NPROCESSORS_ONLN 2>/dev/null || echo 4)"
FC_N_THREADS="${FC_N_THREADS:-$NCPU}"
FC_N_WORKERS="${FC_N_WORKERS:-$NCPU}"
FC_N_BOOT="${FC_N_BOOT:-4000}"
FC_DRY="${FC_DRY:-0}"
FC_BENCH_REPO="${FC_BENCH_REPO:-$FC_ROOT/external/FLUXtrapolation}"
CELLS="spatial_GPP spatial_ET TA40_GPP TA40_ET"   # task index 0, 1, 2, 3
export FC_ROOT FC_N_THREADS FC_N_WORKERS FC_N_BOOT FC_DRY FC_BENCH_REPO
export OMP_NUM_THREADS="$FC_N_THREADS" MPLBACKEND=Agg

cd "$FC_ROOT"
say() { echo "== $* $(date '+%Y-%m-%dT%H:%M:%S%z')"; }

stage_00() {   # download the 207 site CSV files and check MD5
  say "stage 00 download"
  "$PY" scripts/download_data.py
}

stage_01() {   # hourly site CSV files -> data/daily/{daily.parquet,sites.csv,manifest.json}
  say "stage 01 prepare"
  [[ -f "$FC_BENCH_REPO/dataloader.py" ]] || { echo "FAIL no dataloader.py in $FC_BENCH_REPO (clone the benchmark first)"; exit 1; }
  FC_RAW="${FC_RAW:-$FC_ROOT/data/raw/sites}" FC_OUT="${FC_OUT:-$FC_ROOT/data/daily}" "$PY" stages/01_prepare.py
}

stage_02() {   # task 0 spatial-GPP, 1 spatial-ET, 2 TA40-GPP, 3 TA40-ET: 10 fold fits and 1 full fit each
  say "stage 02 models"
  local t
  for t in 0 1 2 3; do
    FC_TASK="$t" FC_DAILY="${FC_DAILY:-$FC_ROOT/data/daily}" FC_CONFIG="${FC_CONFIG:-$FC_ROOT/configs/stage02.yaml}" \
      "$PY" stages/02_models.py
  done
}

stage_03() {   # conformal calibration and coverage tables, then the stage 03 reader
  say "stage 03 coverage"
  local t
  for t in 0 1 2 3; do
    FC_TASK="$t" FC_IN_ROOT=runs/stage02 FC_OUT_ROOT=runs/stage03 "$PY" stages/03_coverage.py
  done
  FC_OUT_ROOT=runs/stage03 "$PY" stages/03_read.py | tee runs/stage03/read_03.txt
}

stage_03b() {  # validity controls from stored stage 02 predictions (no refit), then the stage 03b reader
  say "stage 03b controls"
  local t
  for t in 0 1 2 3; do
    FC_TASK="$t" FC_IN_ROOT=runs/stage02 FC_STAGE03_ROOT=runs/stage03 FC_OUT_ROOT=runs/stage03b "$PY" stages/03b_controls.py
  done
  FC_OUT_ROOT=runs/stage03b "$PY" stages/03b_read.py | tee runs/stage03b/read_03b.txt
}

stage_03c() {  # same controls written to runs/stage03c, the directory the figures and later readers read; checked against 03b
  say "stage 03c controls re-run"
  local t
  for t in 0 1 2 3; do
    FC_TASK="$t" FC_IN_ROOT=runs/stage02 FC_STAGE03_ROOT=runs/stage03 FC_OUT_ROOT=runs/stage03c "$PY" stages/03b_controls.py
  done
  FC_OUT_ROOT=runs/stage03c FC_REPRO_ROOT=runs/stage03b "$PY" stages/03b_read.py | tee runs/stage03c/read_03c.txt
}

stage_03d() {  # tower-level RLCP, width-matched controls, sensitivity; then its reader
  say "stage 03d rlcp"
  local t
  for t in 0 1 2 3; do
    FC_TASK="$t" FC_IN_ROOT=runs/stage02 FC_OUT_ROOT=runs/stage03d "$PY" stages/03d_rlcp.py
  done
  FC_RUN_ROOT=runs/stage03d FC_REPRO_ROOT=runs/stage03c "$PY" stages/03d_read.py | tee runs/stage03d/read_03d.txt
}

stage_04() {   # fetch TESSERA patches around the towers (needs network and geotessera)
  say "stage 04 tessera fetch"
  FC_DAILY="$FC_ROOT/data/daily" FC_OUT_DIR="$FC_ROOT/runs/stage04_tessera" \
    FC_TESSERA_CACHE="${FC_TESSERA_CACHE:-$FC_ROOT/cache/tessera_reads}" FC_SIZE_PX="${FC_SIZE_PX:-101}" \
    "$PY_TESSERA" stages/04_tessera_fetch.py
}

stage_04b() {  # patches -> daily embedding feature tables data/daily_emb_{spatial,TA40}
  say "stage 04b embedding features"
  FC_EMB_DIR="$FC_ROOT/runs/stage04_tessera" FC_EMB_OUT_ROOT="$FC_ROOT/data" "$PY" stages/04b_embed_features.py
}

stage_04c() {  # stage 02, 03 and 03b again on the embedding tables (spatial = tasks 0-1, TA40 = tasks 2-3)
  say "stage 04c models on embedding features"
  local t
  for t in 0 1; do
    FC_TASK="$t" FC_DAILY="$FC_ROOT/data/daily_emb_spatial" FC_OUT_ROOT=runs/stage02_emb "$PY" stages/02_models.py
  done
  for t in 2 3; do
    FC_TASK="$t" FC_DAILY="$FC_ROOT/data/daily_emb_TA40" FC_OUT_ROOT=runs/stage02_emb "$PY" stages/02_models.py
  done
  for t in 0 1 2 3; do
    FC_TASK="$t" FC_IN_ROOT=runs/stage02_emb FC_OUT_ROOT=runs/stage03_emb "$PY" stages/03_coverage.py
  done
  for t in 0 1 2 3; do
    FC_TASK="$t" FC_IN_ROOT=runs/stage02_emb FC_STAGE03_ROOT=runs/stage03_emb FC_OUT_ROOT=runs/stage03b_emb "$PY" stages/03b_controls.py
  done
}

stage_04e() {  # compare the embedding arm with the base arm; Figure 5 reads this printout
  say "stage 04e compare"
  mkdir -p runs/stage04e
  FC_BASE_03B=runs/stage03c "$PY" stages/04e_compare.py | tee runs/stage04e/read_04e.txt
}

stage_04f() {  # width-matched Delta control (T3w) and out-of-site RMSE on the calibration towers (T1c); no refit
  say "stage 04f diagnostic"
  FC_OUT_ROOT=runs/stage04f "$PY" analysis/diag_04f_t3.py
}

stage_03e() {  # locality in embedding space, per-day RLCP, floored-width controls; then its reader
  say "stage 03e locality"
  local t
  for t in 0 1 2 3; do
    FC_TASK="$t" FC_IN_ROOT=runs/stage02 FC_EMB_ROOT="$FC_ROOT/data" FC_OUT_ROOT=runs/stage03e "$PY" stages/03e_locality.py
  done
  FC_RUN_ROOT=runs/stage03e FC_REPRO_ROOT=runs/stage03c "$PY" stages/03e_read.py | tee runs/stage03e/read_03e.txt
}

stage_03f() {  # leave-one-calibration-tower-out property check, all four cells in one process
  say "stage 03f property"
  "$PY" -m pytest -q -p no:cacheprovider tests/test_property.py
  FC_OUT_ROOT=runs/stage03f_A "$PY" stages/03f_property.py
}

stage_03fb() {  # permutation null for the k20 locality kernels (14 rule-cells, 1000 draws each); then its reader
  say "stage 03f-B permutation null"
  "$PY" -m pytest -q -p no:cacheprovider tests/test_perm.py
  local t
  for t in $(seq 0 13); do
    FC_TASK_INDEX="$t" FC_OUT_ROOT=runs/stage03f_B "$PY" stages/03f_perm.py
  done
  FC_RUN_ROOT=runs/stage03f_B FC_REF_ROOT=runs/stage03f_A "$PY" stages/03f_B_read.py
  "$PY" analysis/diag_03fB_bonferroni.py   # multiplicity-adjusted bounds for the climate k20 contrast
}

stage_05a() {  # CarbonBench download (needs network) with hash checks, then the audit; reads no flux value
  say "stage 05a CarbonBench fetch and audit"
  "$PY" -m pytest -q -p no:cacheprovider tests/test_carbonbench.py
  "$PY" stages/05a_cb_fetch.py
  FC_OUT_ROOT=runs/stage05a_cb_audit "$PY" stages/05a_cb_audit.py
}

stage_05b() {  # quantile regression forests on CarbonBench: GPP, RECO and NEE, 10 fold fits and 1 full fit each (tasks 0-32)
  say "stage 05b CarbonBench models"
  local t
  for t in $(seq 0 32); do
    FC_TASK="$t" "$PY" stages/05b_cb_models.py
  done
}

stage_05c() {  # independent-tower test of predictor-similarity weighting (GPP), then its reader
  say "stage 05c CarbonBench test"
  "$PY" -m pytest -q -p no:cacheprovider tests/test_cb_stage05bc.py
  "$PY" stages/05c_cb_test.py
  "$PY" stages/05c_read.py
}

stage_06a() {  # tower-level failure against a simulated noise floor, concentration and direction; then its reader
  say "stage 06a failures"
  "$PY" -m pytest -q -p no:cacheprovider tests/test_06a_failures.py
  "$PY" stages/06a_failures.py
  "$PY" stages/06a_read.py runs/stage06 | tee runs/stage06/read.txt
  "$PY" analysis/a1_null_concentration.py "$FC_ROOT"
  for c in $CELLS; do "$PY" analysis/point_skill.py "$FC_ROOT" "$c"; done
}

stage_06b() {  # persistence of each tower's required widening across years, prediction from neighbours, targeting
  say "stage 06b persistence"
  "$PY" -m pytest -q -p no:cacheprovider tests/test_06b_persist.py
  "$PY" stages/06b_persist.py
  "$PY" stages/06b_read.py runs/stage06 | tee runs/stage06/read_06b.txt
}

stage_06c() {  # GPP and ET failure at the same towers, and persistence of the QRF median's bias
  say "stage 06c joint and sign"
  "$PY" -m pytest -q -p no:cacheprovider tests/test_06c_joint_sign.py
  "$PY" stages/06c_joint_sign.py
}

stage_05() {   # figures from the run tables
  say "stage 05 figures"
  "$PY_TESSERA" analysis/figures/fig5_delta_scene.py   # TESSERA scene around the Delta towers (needs network)
  FC_04E_LOG=runs/stage04e/read_04e.txt "$PY" analysis/figures/make_figures.py
  "$PY" analysis/figures/fig0_assets.py
  "$PY_TESSERA" analysis/figures/fig0_patch.py
  "$PY" analysis/figures/make_fig0_visual.py
}

ALL="00 01 02 03 03b 03c 03d 04 04b 04c 04e 04f 03e 03f 03fb 05a 05b 05c 06a 06b 06c 05"
if [[ $# -eq 0 ]]; then set -- $ALL; fi
for s in "$@"; do
  case " $ALL " in *" $s "*) ;; *) echo "usage: $0 [stage ...]; stages: $ALL"; exit 2;; esac
done
for s in "$@"; do "stage_${s}"; done
say "done"
