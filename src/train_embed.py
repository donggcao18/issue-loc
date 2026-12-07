import argparse
from pathlib import Path


MODEL_NAME = "nomic-ai/CodeRankEmbed"
NUM_NEGATIVES = 15


def load_training_rows(path, columns, num_negatives=NUM_NEGATIVES):
    from datasets import Features, Value, load_dataset

    if path.is_dir():
        dataset = load_dataset(str(path.resolve()), split="train")
    elif path.name.endswith((".json", ".jsonl", ".json.gz", ".jsonl.gz", ".parquet")):
        file_format = "parquet" if path.suffix == ".parquet" else "json"
        dataset = load_dataset(file_format, data_files=str(path.resolve()), split="train")
    else:
        raise ValueError("Pass a dataset directory or a JSON, JSONL, or Parquet file.")

    missing = set(columns) - set(dataset.column_names)
    if missing:
        raise ValueError(
            f"Missing columns: {', '.join(sorted(missing))}. "
            f"Found: {', '.join(dataset.column_names)}. "
            "Use --columns QUERY POSITIVE NEGATIVES to specify your field names."
        )

    negative_columns = [f"negative_{i}" for i in range(1, num_negatives + 1)]
    training_columns = ["query", "positive", *negative_columns]
    query_column, positive_column, negatives_column = columns

    def prepare_batch(batch):
        prepared = {column: [] for column in training_columns}
        for query, positive, candidates in zip(
            batch[query_column], batch[positive_column], batch[negatives_column]
        ):
            if not isinstance(query, str) or not query.strip():
                continue
            if not isinstance(positive, str) or not positive.strip():
                continue
            if not isinstance(candidates, list):
                continue
            negatives = list(
                dict.fromkeys(
                    code for code in candidates
                    if isinstance(code, str) and code.strip() and code != positive
                )
            )
            if len(negatives) < num_negatives:
                continue
            for column, value in zip(training_columns, [query, positive, *negatives[:num_negatives]]):
                prepared[column].append(value)
        return prepared

    prepared = dataset.map(
        prepare_batch,
        batched=True,
        remove_columns=dataset.column_names,
        features=Features({column: Value("string") for column in training_columns}),
        desc="Preparing contrastive training rows",
    )
    print(
        f"Using {len(prepared):,} of {len(dataset):,} rows "
        f"with {num_negatives} hard negatives each."
    )
    if len(prepared) < 2:
        raise ValueError("Training requires at least two usable rows.")
    return prepared


def main():
    parser = argparse.ArgumentParser(description="Fine-tune SweRankEmbed-Small with GradCache.")
    parser.add_argument("--data", required=True, type=Path, help="Local dataset directory or file")
    parser.add_argument("--output-dir", default="models/swerankembed-small", type=Path)
    parser.add_argument("--columns", nargs=3, default=["query", "positive_code", "negative_codes"])
    parser.add_argument("--model", default=MODEL_NAME, help="Base embedding model ID or local path")
    parser.add_argument("--query-prefix", help="Override the base model's query prompt")
    parser.add_argument("--num-negatives", type=int, default=NUM_NEGATIVES)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--mini-batch-size", type=int, default=16)
    parser.add_argument("--max-length", type=int, default=1024)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=1)
    parser.add_argument("--precision", choices=("bf16", "fp16", "fp32"), default="bf16")
    parser.add_argument("--epochs", type=float, default=2)
    parser.add_argument("--max-steps", type=int, default=-1, help="A positive value overrides epochs")
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--optimizer", default="adamw_torch")
    parser.add_argument("--scheduler", default="linear")
    parser.add_argument("--warmup-steps", type=int, default=0)
    parser.add_argument("--weight-decay", type=float, default=0)
    parser.add_argument("--max-grad-norm", type=float, default=1)
    parser.add_argument("--loss-scale", type=float, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume-from-checkpoint", help="Resume from a Trainer checkpoint directory")
    parser.add_argument("--save-strategy", choices=("epoch", "steps", "no"), default="epoch")
    parser.add_argument("--save-steps", type=int, default=500)
    parser.add_argument("--save-total-limit", type=int, default=0, help="Number of checkpoints to keep (0 for all)")
    parser.add_argument("--logging-steps", type=int, default=10)
    args = parser.parse_args()

    if not args.data.exists():
        parser.error(f"Dataset path does not exist: {args.data}")
    if len(set(args.columns)) != 3:
        parser.error("--columns requires three distinct field names.")
    if args.batch_size < 2 or args.mini_batch_size < 1 or args.max_length < 1:
        parser.error("Batch size must be at least 2. Mini-batch size and max length must be positive.")
    if args.num_negatives < 1 or args.loss_scale <= 0 or args.gradient_accumulation_steps < 1:
        parser.error("Hard negative count, loss scale, and gradient accumulation steps must be positive.")

    from sentence_transformers import (
        SentenceTransformer,
        SentenceTransformerTrainer,
        SentenceTransformerTrainingArguments,
        losses,
    )

    training_args = SentenceTransformerTrainingArguments(
        output_dir=str(args.output_dir),
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        num_train_epochs=args.epochs,
        learning_rate=args.learning_rate,
        optim=args.optimizer,
        lr_scheduler_type=args.scheduler,
        warmup_steps=args.warmup_steps,
        weight_decay=args.weight_decay,
        max_grad_norm=args.max_grad_norm,
        seed=args.seed,
        bf16=args.precision == "bf16",
        fp16=args.precision == "fp16",
        max_steps=args.max_steps,
        logging_steps=args.logging_steps,
        save_strategy=args.save_strategy,
        save_steps=args.save_steps,
        save_total_limit=args.save_total_limit,
        report_to="none",
    )
    # Let worker ranks reuse the prepared Arrow files instead of rebuilding them concurrently.
    with training_args.main_process_first(desc="prepare contrastive training rows"):
        train_dataset = load_training_rows(args.data, args.columns, args.num_negatives)

    model = SentenceTransformer(args.model, device=str(training_args.device), trust_remote_code=True)
    model.max_seq_length = args.max_length
    if args.query_prefix is not None:
        model.prompts["query"] = args.query_prefix
    query_prefix = model.prompts.get("query")
    training_args.prompts = {"query": query_prefix} if query_prefix else None

    trainer = SentenceTransformerTrainer(
        model=model,
        train_dataset=train_dataset,
        loss=losses.CachedMultipleNegativesRankingLoss(
            model, scale=args.loss_scale, mini_batch_size=args.mini_batch_size
        ),
        args=training_args,
    )
    # The cached loss already returns a batch mean and does not use the item count.
    trainer.model_accepts_loss_kwargs = False
    trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)
    trainer.save_model(str(args.output_dir))


if __name__ == "__main__":
    main()
