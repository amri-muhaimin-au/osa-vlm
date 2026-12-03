#!/usr/bin/env bash
# Fused variant (Section "Analysis of Expert Fusion" of the paper), e.g.  GPU=0 bash run.sh Office31 OfficeHome
# Same arguments as the reported runs: seed 0, one run, GOR on, all other arguments at their defaults.
# Options (environment variables): GPU (default 0), SEED (0), RUNS (1), WORKERS (4), DATA_ROOT (~/datasets).
set -euo pipefail
[ "$#" -eq 0 ] && { echo "Name at least one dataset: Office31 OfficeHome"; exit 1; }
[ -z "${TMUX:-}${STY:-}" ] && echo "Note: a run takes many hours; tmux or screen is recommended."
cd "$(dirname "$0")"

SEED="${SEED:-0}"
RUNS="${RUNS:-1}"
WORKERS="${WORKERS:-4}"
DATA_ROOT="${DATA_ROOT:-$HOME/datasets}"

for DATASET in "$@"; do
    RUN="experiments/${DATASET}_fused_${RUNS}runs_$(date +%Y%m%d_%H%M%S)"
    mkdir -p "$RUN"
    echo "===== fused $DATASET -> $RUN"
    CUDA_VISIBLE_DEVICES="${GPU:-0}" PYTHONUNBUFFERED=1 \
    python -u evaluate_cl.py --dataset "$DATASET" --data_root "$DATA_ROOT" --seed "$SEED" --runs "$RUNS" \
        --workers "$WORKERS" --gor --out_dir "$RUN" 2>&1 | tee "$RUN/run.log"
done
echo "ALL DONE"
