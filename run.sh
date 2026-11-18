#!/usr/bin/env bash
# Runs all domain pairs and seeds of one or more datasets, e.g.  GPU=0 RUNS=5 bash run.sh Office31
# Options (environment variables) and output folders: see README.md.
# An unfinished run folder is resumed; a finished one (DONE) is skipped.
set -euo pipefail
[ "$#" -eq 0 ] && { echo "Name at least one dataset: Office31 OfficeHome VisDA DomainNet"; exit 1; }
[ -z "${TMUX:-}${STY:-}" ] && echo "Note: a run takes many hours; tmux or screen is recommended."
cd "$(dirname "$0")"

RUNS="${RUNS:-5}"
WORKERS="${WORKERS:-4}"
DATA_ROOT="${DATA_ROOT:-$HOME/datasets}"
CACHE_ROOT="${CACHE_ROOT:-$PWD/outputs/cl}"
EXTRA="${EXTRA:-}"
PAIRS="${PAIRS:-all}"
TAG=$(echo "$EXTRA" | tr -d ' -')

for DATASET in "$@"; do
    NAME="${DATASET}_osavlm${TAG:+_$TAG}"
    [ "$PAIRS" != "all" ] && NAME="${NAME}_$(echo "$PAIRS" | tr ',' '_')"
    if ls -d experiments/"${NAME}"_${RUNS}runs_*/DONE >/dev/null 2>&1; then
        echo "Skip $NAME: already done"; continue
    fi
    RUN=$(ls -d experiments/"${NAME}"_${RUNS}runs_* 2>/dev/null | tail -1 || true)
    if [ -n "$RUN" ]; then
        echo "===== resume $DATASET $EXTRA -> $RUN"
    else
        RUN="experiments/${NAME}_${RUNS}runs_$(date +%Y%m%d_%H%M%S)"
        mkdir -p "$RUN/code"
        cp ./*.py ./*.sh "$RUN/code/"
        echo "===== $DATASET $EXTRA -> $RUN"
    fi

    CUDA_VISIBLE_DEVICES="${GPU:-0}" PYTHONUNBUFFERED=1 \
    python -u main.py --dataset "$DATASET" --data_root "$DATA_ROOT" --seed 0 --runs "$RUNS" --workers "$WORKERS" \
        --cache_root "$CACHE_ROOT" --pairs "$PAIRS" $EXTRA --out_dir "$RUN" 2>&1 | tee -a "$RUN/run.log"

    if [ "$PAIRS" = "all" ]; then
        EXPECTED=$(python -c "from data import DATASETS; print(len(DATASETS['$DATASET']['pairs']) * $RUNS)")
    else
        EXPECTED=$(( $(echo "$PAIRS" | tr ',' '\n' | grep -c .) * RUNS ))
    fi
    COUNT=$(ls "$RUN"/results/"$DATASET"/json/*.json 2>/dev/null | wc -l)
    [ "$COUNT" -ne "$EXPECTED" ] && { echo "Not complete: $COUNT/$EXPECTED. Run the same command again to resume."; exit 1; }
    touch "$RUN/DONE"
    echo "DONE: $NAME ($COUNT/$EXPECTED)"
done
echo "ALL DONE"
