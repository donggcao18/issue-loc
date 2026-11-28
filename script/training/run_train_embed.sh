#!/usr/bin/env bash
set -euo pipefail

repo_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
data_file="$repo_dir/data/repo_contrastive_mined_filtered.jsonl"
output_dir="$repo_dir/models/swerankembed-small"
training_args=()

if [[ "${1:-}" == "--smoke" ]]; then
    shift
    output_dir="$repo_dir/models/swerankembed-small-smoke"
    training_args+=(--max-steps 2)
fi

exec python "$repo_dir/src/train_embed.py" \
    --data "$data_file" \
    --output-dir "$output_dir" \
    "${training_args[@]}" \
    "$@"
