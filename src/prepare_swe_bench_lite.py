import argparse
import csv
import json
import os
import subprocess
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory

from datasets import load_dataset
from tqdm import tqdm

from get_repo_structure.get_repo_structure import parse_python_file
from get_train_by_repo import process_instance


def read_repository_structure(repo_dir):
    tracked_files = subprocess.check_output(
        ["git", "-C", str(repo_dir), "ls-files", "-z", "--", "*.py"]
    ).split(b"\0")
    structure = {}
    for filename in filter(None, tracked_files):
        path = PurePosixPath(os.fsdecode(filename))
        source = repo_dir / path
        if source.is_symlink():
            continue
        classes, functions, lines = parse_python_file(source)
        folder = structure
        for part in path.parts[:-1]:
            folder = folder.setdefault(part, {})
        folder[path.name] = {"classes": classes, "functions": functions, "text": lines}
    return structure


def write_jsonl(path, rows):
    with path.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row) + "\n")


def write_evaluation_instance(destination, instance_id, rows):
    example = rows[0]
    positives = {row["positive_id"]: row["positive_code"] for row in rows}
    negatives = dict(zip(example["negative_ids"], example["negative_codes"]))
    with TemporaryDirectory(prefix=".swe-bench-lite-", dir=destination.parent) as temporary:
        staged = Path(temporary) / "instance"
        (staged / "qrels").mkdir(parents=True)
        write_jsonl(staged / "queries.jsonl", [{"_id": instance_id, "text": example["query"]}])
        write_jsonl(
            staged / "corpus.jsonl",
            ({"_id": doc_id, "title": "", "text": code}
             for doc_id, code in (negatives | positives).items()),
        )
        with (staged / "qrels" / "test.tsv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream, delimiter="\t")
            writer.writerow(["query-id", "corpus-id", "score"])
            writer.writerows((instance_id, doc_id, 1) for doc_id in positives)
        staged.rename(destination)


def main():
    parser = argparse.ArgumentParser(description="Build function-level SWE-Bench-Lite retrieval files.")
    parser.add_argument("--output-dir", type=Path, default=Path("datasets"))
    args = parser.parse_args()
    dataset = load_dataset("princeton-nlp/SWE-bench_Lite", split="test")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    repositories = {}
    prepared = 0
    skipped = 0
    with TemporaryDirectory(prefix="swe-bench-lite-repos-") as temporary:
        for instance in tqdm(dataset, desc="Preparing SWE-Bench-Lite"):
            instance_id = instance["instance_id"]
            destination = args.output_dir / f"swe-bench-lite-function_{instance_id}"
            if destination.exists():
                required_files = ("queries.jsonl", "corpus.jsonl", "qrels/test.tsv")
                if not all((destination / name).is_file() for name in required_files):
                    raise SystemExit(f"Incomplete evaluation directory: {destination}")
                prepared += 1
                continue

            repo = instance["repo"]
            if repo not in repositories:
                repo_dir = Path(temporary) / f"repo-{len(repositories)}"
                subprocess.run(
                    ["git", "clone", "--quiet", "--no-checkout", "--filter=blob:none",
                     f"https://github.com/{repo}.git", str(repo_dir)],
                    check=True,
                )
                repositories[repo] = repo_dir
            repo_dir = repositories[repo]
            subprocess.run(
                ["git", "-C", str(repo_dir), "checkout", "--quiet", "--detach", instance["base_commit"]],
                check=True,
            )
            instance["structure"] = {"structure": read_repository_structure(repo_dir)}
            rows = process_instance(instance)
            if not rows:
                tqdm.write(f"Skipping {instance_id}: no existing function matched the patch.")
                skipped += 1
                continue

            write_evaluation_instance(destination, instance_id, rows)
            prepared += 1

    print(f"Evaluation data in {args.output_dir}: {prepared}/{len(dataset)} ready, {skipped} skipped.")
    if not prepared:
        raise SystemExit("No function-level evaluation instances were prepared.")


if __name__ == "__main__":
    main()
