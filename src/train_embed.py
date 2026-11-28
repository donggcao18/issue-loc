import argparse
from pathlib import Path


MODEL_NAME = "nomic-ai/CodeRankEmbed"
NUM_NEGATIVES = 15


def load_training_rows(path, columns):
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

    negative_columns = [f"negative_{i}" for i in range(1, NUM_NEGATIVES + 1)]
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
            if len(negatives) < NUM_NEGATIVES:
                continue
            for column, value in zip(training_columns, [query, positive, *negatives[:NUM_NEGATIVES]]):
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
        f"with {NUM_NEGATIVES} hard negatives each."
    )
    if len(prepared) < 2:
        raise ValueError("Training requires at least two usable rows.")
    return prepared


def main():
    parser = argparse.ArgumentParser(description="Fine-tune SweRankEmbed-Small with GradCache.")
    parser.add_argument("--data", required=True, type=Path, help="Local dataset directory or file")
    parser.add_argument("--output-dir", default="models/swerankembed-small", type=Path)
    parser.add_argument("--columns", nargs=3, default=["query", "positive_code", "negative_codes"])
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--mini-batch-size", type=int, default=8)
    parser.add_argument("--max-length", type=int, default=1024)
    parser.add_argument("--max-steps", type=int, default=-1, help="Override epochs for a smoke test")
    args = parser.parse_args()

    if not args.data.exists():
        parser.error(f"Dataset path does not exist: {args.data}")
    if len(set(args.columns)) != 3:
        parser.error("--columns requires three distinct field names.")
    if args.batch_size < 2 or args.mini_batch_size < 1 or args.max_length < 1:
        parser.error("Batch size must be at least 2. Mini-batch size and max length must be positive.")

    train_dataset = load_training_rows(args.data, args.columns)

    from sentence_transformers import (
        SentenceTransformer,
        SentenceTransformerTrainer,
        SentenceTransformerTrainingArguments,
        losses,
    )

    model = SentenceTransformer(MODEL_NAME, trust_remote_code=True)
    model.max_seq_length = args.max_length
    trainer = SentenceTransformerTrainer(
        model=model,
        train_dataset=train_dataset,
        loss=losses.CachedMultipleNegativesRankingLoss(model, mini_batch_size=args.mini_batch_size),
        args=SentenceTransformerTrainingArguments(
            output_dir=str(args.output_dir),
            per_device_train_batch_size=args.batch_size,
            prompts={"query": model.prompts["query"]},
            num_train_epochs=2,
            learning_rate=2e-5,
            bf16=True,
            max_steps=args.max_steps,
            logging_steps=10,
            save_strategy="epoch",
            report_to="none",
        ),
    )
    trainer.train()
    trainer.save_model(str(args.output_dir))


if __name__ == "__main__":
    main()
