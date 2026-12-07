#!/usr/bin/env bash
set -euo pipefail

repo_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
num_gpus="${NUM_GPUS:-1}"

# Data and model
data_file="$repo_dir/data/repo_contrastive_mined_filtered.jsonl"
columns=(query positive_code negative_codes)
model="nomic-ai/CodeRankEmbed"
# Leave unset to use the base model's query prompt.
# query_prefix="Represent this query for searching relevant code: "
num_negatives=8
max_length=1000

# Training
batch_size=64                    # Number of examples sharing the contrastive loss.
mini_batch_size=32               # GradCache chunk size. Lower this to reduce GPU memory use.
gradient_accumulation_steps=1   # Accumulates optimizer gradients across contrastive batches.
precision="bf16"                 # bf16, fp16, or fp32
epochs=2
max_steps=-1                    # A positive value overrides epochs.
learning_rate=2e-5
optimizer="adamw_torch"
scheduler="linear"
warmup_steps=0
weight_decay=0
max_grad_norm=1
loss_scale=20
seed=42

# Checkpoints and logging
output_dir="$repo_dir/models/swerankembed-small"
resume_from_checkpoint=""        # Set to an existing checkpoint directory to resume.
save_strategy="epoch"            # epoch, steps, or no
save_steps=500                  # Used when save_strategy is steps.
save_total_limit=0              # 0 keeps all checkpoints.
logging_steps=10

if [[ "${1:-}" == "--smoke" ]]; then
    shift
    output_dir="$repo_dir/models/swerankembed-small-smoke"
    max_steps=2
    resume_from_checkpoint=""
fi

training_args=(
    --data "$data_file"
    --columns "${columns[@]}"
    --model "$model"
    --num-negatives "$num_negatives"
    --max-length "$max_length"
    --batch-size "$batch_size"
    --mini-batch-size "$mini_batch_size"
    --gradient-accumulation-steps "$gradient_accumulation_steps"
    --precision "$precision"
    --epochs "$epochs"
    --max-steps "$max_steps"
    --learning-rate "$learning_rate"
    --optimizer "$optimizer"
    --scheduler "$scheduler"
    --warmup-steps "$warmup_steps"
    --weight-decay "$weight_decay"
    --max-grad-norm "$max_grad_norm"
    --loss-scale "$loss_scale"
    --seed "$seed"
    --output-dir "$output_dir"
    --save-strategy "$save_strategy"
    --save-steps "$save_steps"
    --save-total-limit "$save_total_limit"
    --logging-steps "$logging_steps"
)

if [[ -v query_prefix ]]; then
    training_args+=(--query-prefix "$query_prefix")
fi
if [[ -n "$resume_from_checkpoint" ]]; then
    training_args+=(--resume-from-checkpoint "$resume_from_checkpoint")
fi

launcher=(python)
if [[ "$num_gpus" != 1 ]]; then
    launcher+=(-m torch.distributed.run --standalone --nproc-per-node "$num_gpus")
fi
exec "${launcher[@]}" "$repo_dir/src/train_embed.py" "${training_args[@]}" "$@"
