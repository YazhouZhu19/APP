#!/usr/bin/env bash
# Evaluate one trained CT checkpoint on its corresponding MRI fold.
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ $# -ne 2 || ! $1 =~ ^[0-4]$ ]]; then
    echo "Usage: bash scripts/test_ct2mr.sh FOLD CHECKPOINT.pth" >&2
    exit 2
fi
[[ -f "$2" ]] || { echo "Missing checkpoint: $2" >&2; exit 1; }
python test.py with mode=test dataset=ABDOMEN_MR eval_fold="$1" \
    supp_idx=2 n_part=3 'test_label=[1,2,3,4]' seed=2025 \
    num_workers="${NUM_WORKERS:-0}" reload_model_path="$2" path.log_dir=./results
