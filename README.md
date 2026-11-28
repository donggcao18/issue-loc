# Issue Localization

Issue Localization is a deep learning capstone that ranks repository functions by their relevance to a GitHub issue. It fine-tunes CodeRankEmbed, a bi-encoder that embeds issue descriptions and code functions in the same space, and evaluates how well it retrieves the functions modified by the fix.

## Setup

Run the commands below from the repository root with Python 3.11 and a CUDA GPU that supports BF16.

```bash
conda create -n issue-localization python=3.11
conda activate issue-localization
python -m pip install -r requirements.txt
```

## Train the embedding model

From the repository root, download the capstone training dataset into `./data`. [Hugging Face dataset](https://huggingface.co/datasets/donggcao18/swe-rank)

```bash
hf download donggcao18/swe-rank --repo-type dataset --local-dir ./data
```

If the dataset requires authentication, run `hf auth login` first. [Hugging Face CLI setup](https://huggingface.co/docs/huggingface_hub/en/guides/cli#getting-started)

The launcher expects `./data/repo_contrastive_mined_filtered.jsonl`. Each row contains the issue description (`query`), the relevant function (`positive_code`), and a list of hard negatives (`negative_codes`).

Edit the settings at the top of [the training launcher](script/training/run_train_embed.sh) to change the input path, model, or hyperparameters. The default uses `nomic-ai/CodeRankEmbed`, BF16, two epochs, a learning rate of `2e-5`, and 15 hard negatives per example. GradCache processes a contrastive batch of 64 in chunks of 16.

```bash
# Two-step smoke test
bash script/training/run_train_embed.sh --smoke

# Full training
bash script/training/run_train_embed.sh
```

The full run saves the trained model to `models/swerankembed-small/`. The smoke test writes to `models/swerankembed-small-smoke/`.

## Evaluate the trained model

Extract the processed SWE-Bench-Lite and LocBench benchmark folders into `datasets/`. [Processed evaluation datasets](https://drive.google.com/file/d/1pjWkpEfFRAts5hkcCGFSoBW1HiQQTsTo/view?usp=share_link)

```bash
mkdir -p results
bash script/run_retriever.sh models/swerankembed-small issue-localization datasets swe-bench-lite
```

Use `loc-bench` as the last argument to evaluate on LocBench. The evaluator prints function-level Accuracy@5 and Accuracy@10 for SWE-Bench-Lite and Accuracy@10 and Accuracy@15 for LocBench. It writes ranked predictions and retrieval metrics to `results/`.

To compare against the published model, use `Salesforce/SweRankEmbed-Small` as the first argument and a distinct result tag as the second.

## Reference

This capstone builds on the SweRank approach described by Reddy et al. (2025). [SweRank: Software Issue Localization with Code Ranking](https://arxiv.org/abs/2505.07849)
