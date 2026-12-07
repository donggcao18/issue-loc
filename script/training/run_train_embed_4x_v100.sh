#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo_dir="$(cd -- "$script_dir/../.." && pwd)"
output_dir="$repo_dir/models/swerankembed-small-neg4-v100x4"
mode=()
if [[ "${1:-}" == "--smoke" ]]; then
    shift
    mode+=(--smoke)
    output_dir="$output_dir-smoke"
fi

export NUM_GPUS=4
exec bash "$script_dir/run_train_embed.sh" "${mode[@]}" \
    --num-negatives 4 \
    --precision fp16 \
    --batch-size 16 \
    --mini-batch-size 16 \
    --gradient-accumulation-steps 1 \
    --output-dir "$output_dir" \
    "$@"
