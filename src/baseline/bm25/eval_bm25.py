"""BM25 baseline for function-level issue localization.

Reads the same BEIR-style instance folders as eval_beir_sbert_canonical.py
({dataset_dir}/{dataset}-function_{instance_id}/corpus.jsonl, queries.jsonl)
and writes a results file in the format refactored_eval_localization.py reads:
one JSON line per instance with "instance_id" and "docs" (top-k corpus ids,
best first). Metrics are then computed by the repo's own evaluation code.

BM25 variant: Lucene/Elasticsearch-style (the BM25 used by BEIR and Pyserini)
  idf(t)   = ln(1 + (N - df + 0.5) / (df + 0.5))
  score    = sum_t qtf(t) * idf(t) * tf * (k1 + 1) / (tf + k1 * (1 - b + b * dl / avgdl))
Each instance gets its own index built only from that instance's corpus.

Only numpy, scipy and tqdm are needed. No GPU, no network access.
"""

import argparse
import json
import os
import re
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.sparse import csr_matrix
from tqdm import tqdm


# ---------------------------------------------------------------- tokenizer

_WORD_RE = re.compile(r"[A-Za-z0-9_]+")
_CAMEL_RE = re.compile(r"[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+|[0-9]+")


def tokenize(text):
    """Code-aware tokenizer.

    Every identifier is split on underscores and camelCase into lowercase
    sub-tokens. The whole identifier is kept as an extra token when it splits
    into more than one piece, so exact names (solve_poly_system, FFmpegInfosParser)
    still match strongly.
    Example: "FFMPEG_VideoReader.__init__" ->
             ffmpeg, video, reader, ffmpeg_videoreader, init, __init__
    """
    tokens = []
    for word in _WORD_RE.findall(text):
        pieces = []
        for part in word.split("_"):
            if part:
                pieces.extend(p.lower() for p in _CAMEL_RE.findall(part))
        tokens.extend(pieces)
        if len(pieces) > 1:
            tokens.append(word.lower())
    return tokens


# ---------------------------------------------------------------- BM25

def bm25_rank(doc_tokens, query_tokens, k1, b, top_k):
    """Return indices of the top_k documents, best first (stable on ties)."""
    vocab = {}
    indptr, indices, data = [0], [], []
    for toks in doc_tokens:
        for tok, cnt in Counter(toks).items():
            indices.append(vocab.setdefault(tok, len(vocab)))
            data.append(cnt)
        indptr.append(len(indices))

    n_docs = len(doc_tokens)
    tf = csr_matrix((np.asarray(data, dtype=np.float32), indices, indptr),
                    shape=(n_docs, max(len(vocab), 1))).tocsc()
    doc_len = np.fromiter((len(t) for t in doc_tokens), dtype=np.float32, count=n_docs)
    avgdl = max(float(doc_len.mean()), 1e-9)
    norm = k1 * (1.0 - b + b * doc_len / avgdl)

    scores = np.zeros(n_docs, dtype=np.float32)
    for tok, qtf in Counter(query_tokens).items():
        j = vocab.get(tok)
        if j is None:
            continue
        start, end = tf.indptr[j], tf.indptr[j + 1]
        rows, freqs = tf.indices[start:end], tf.data[start:end]
        df = end - start
        idf = np.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
        scores[rows] += qtf * idf * freqs * (k1 + 1.0) / (freqs + norm[rows])

    order = np.argsort(-scores, kind="stable")
    return order[:top_k]


# ---------------------------------------------------------------- data

def read_jsonl(path):
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def list_instance_dirs(dataset_dir, dataset, split, level):
    """Same folder prefix as eval_beir_sbert_canonical.py; folders only."""
    prefix = dataset if split == "test" else f"{dataset}-{split}"
    prefix += "_" if level == "file" else f"-{level}_"
    names = sorted(
        n for n in os.listdir(dataset_dir)
        if n.startswith(prefix) and os.path.isdir(os.path.join(dataset_dir, n))
    )
    return prefix, names


def run_instance(job):
    """Runs in a worker process: load one folder, rank its corpus."""
    folder, k1, b, top_k = job
    t0 = time.time()

    queries = list(read_jsonl(os.path.join(folder, "queries.jsonl")))
    if len(queries) != 1:
        raise ValueError(f"{folder}: expected 1 query, found {len(queries)}")
    query = queries[0]

    doc_ids, doc_tokens = [], []
    for doc in read_jsonl(os.path.join(folder, "corpus.jsonl")):
        doc_ids.append(doc["_id"])
        # BEIR dense search encodes title + " " + text; title is empty here.
        title = doc.get("title") or ""
        doc_tokens.append(tokenize(f"{title} {doc['text']}" if title else doc["text"]))

    top = bm25_rank(doc_tokens, tokenize(query["text"]), k1, b, top_k) if doc_ids else []
    return {
        "instance_id": query["_id"],
        "docs": [doc_ids[i] for i in top],
        "n_corpus": len(doc_ids),
        "seconds": round(time.time() - t0, 2),
    }


# ---------------------------------------------------------------- main

def load_done(results_file):
    """Instance ids already written. A broken last line (crash mid-write) is dropped."""
    done, good_lines = set(), []
    if not os.path.exists(results_file):
        return done
    with open(results_file, "r", encoding="utf-8") as f:
        for line in f:
            try:
                row = json.loads(line)
                done.add(row["instance_id"])
                good_lines.append(json.dumps(row) + "\n")
            except (json.JSONDecodeError, KeyError):
                continue
    with open(results_file, "w", encoding="utf-8") as f:
        f.writelines(good_lines)
    return done


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset_dir", required=True, help="Folder holding the {dataset}-function_* folders")
    p.add_argument("--dataset", required=True, choices=["swe-bench-lite", "swe-bench-verified", "loc-bench"])
    p.add_argument("--split", default="test")
    p.add_argument("--level", default="function")
    p.add_argument("--output_dir", default="results")
    p.add_argument("--model_tag", default="BM25")
    p.add_argument("--top_k", type=int, default=100, help="Same as the dense retriever output (100)")
    p.add_argument("--k1", type=float, default=1.5)
    p.add_argument("--b", type=float, default=0.75)
    p.add_argument("--num_workers", type=int, default=4, help="Processes; lower it if RAM runs out")
    p.add_argument("--limit", type=int, default=None, help="Only the first N folders (smoke test)")
    p.add_argument("--fresh", action="store_true", help="Delete existing results instead of resuming")
    args = p.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    # Same file name pattern as script/run_retriever.sh
    results_file = os.path.join(
        args.output_dir,
        f"model={args.model_tag}_dataset={args.dataset}_split={args.split}"
        f"_level={args.level}_evalmode=default_results.json",
    )
    log_file = results_file.replace("_results.json", "_timing.jsonl")

    if args.fresh:
        for f in (results_file, log_file):
            if os.path.exists(f):
                os.remove(f)

    prefix, names = list_instance_dirs(args.dataset_dir, args.dataset, args.split, args.level)
    if args.limit:
        names = names[: args.limit]
    done = load_done(results_file)
    todo = [n for n in names if n[len(prefix):] not in done]
    print(f"{len(names)} folders found, {len(names) - len(todo)} already done, {len(todo)} to run")
    print(f"Results file: {results_file}")

    jobs = [(os.path.join(args.dataset_dir, n), args.k1, args.b, args.top_k) for n in todo]
    with open(results_file, "a", encoding="utf-8") as out, \
         open(log_file, "a", encoding="utf-8") as log, \
         ProcessPoolExecutor(max_workers=max(1, args.num_workers)) as pool:
        for res in tqdm(pool.map(run_instance, jobs, chunksize=1), total=len(jobs)):
            # json.dumps keeps the file ASCII-only, so Windows code pages cannot break reading it.
            out.write(json.dumps({"instance_id": res["instance_id"], "docs": res["docs"]}) + "\n")
            out.flush()
            log.write(json.dumps({k: res[k] for k in ("instance_id", "n_corpus", "seconds")}) + "\n")
            log.flush()

    print("Done. Evaluate with:")
    print(f"  python src/refactored_eval_localization.py --model {args.model_tag} "
          f"--output_dir {args.output_dir} --dataset_dir {args.dataset_dir} "
          f"--output_file \"{results_file}\" --dataset {args.dataset}")


if __name__ == "__main__":  # required for multiprocessing on Windows
    main()
