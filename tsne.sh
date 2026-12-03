#!/usr/bin/env bash
# t-SNE of every domain pair of one or more datasets (seed 0 by default), e.g.
#     GPU=0 CACHE_ROOT=~/osa-vlm-cl-full-data-v4/outputs/cl bash tsne.sh Office31 OfficeHome VisDA DomainNet
# Output: tsne_out/{dataset}/{source}_to_{target}/seed{SEED}/ (tsne_class/task .png/.pdf, feats_task*.npz, experts/).
# A pair whose features are saved is not adapted again (only redrawn), so the same command resumes.
set -uo pipefail
[ "$#" -eq 0 ] && { echo "Name at least one dataset: Office31 OfficeHome VisDA DomainNet"; exit 1; }
cd "$(dirname "$0")"

SEED="${SEED:-0}"
WORKERS="${WORKERS:-4}"
DATA_ROOT="${DATA_ROOT:-$HOME/datasets}"
CACHE_ROOT="${CACHE_ROOT:-$PWD/outputs/cl}"
mkdir -p tsne_out

for DATASET in "$@"; do
    echo "===== t-SNE $DATASET (seed $SEED)"
    CUDA_VISIBLE_DEVICES="${GPU:-0}" PYTHONUNBUFFERED=1 \
    python -u tsne.py --dataset "$DATASET" --data_root "$DATA_ROOT" --cache_root "$CACHE_ROOT" \
        --seed "$SEED" --workers "$WORKERS" --pairs "${PAIRS:-all}" 2>&1 | tee -a "tsne_out/${DATASET}_seed${SEED}.log"
done
echo "ALL DONE"
