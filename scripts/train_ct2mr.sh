#!/usr/bin/env bash
# Train one source model per requested fold. With no arguments, train all five.
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ $# -eq 0 ]]; then set -- 0 1 2 3 4; fi
for fold in "$@"; do
    [[ $fold =~ ^[0-4]$ ]] || { echo "Expected a fold from 0 to 4" >&2; exit 2; }
    python train.py with mode=train dataset=ABDOMEN_CT eval_fold="$fold" \
        'exclude_label=[1,6]' use_gt=False num_workers="${NUM_WORKERS:-0}" \
        n_steps=45000 max_iters_per_load=3000 seed=2021 \
        save_snapshot_every=1000 lr_step_gamma=0.98 path.log_dir=./exps_train_on_ABDOMEN_CT
done
