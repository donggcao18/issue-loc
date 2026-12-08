"""Dense-retrieval baselines (zero-shot) for function-level issue localization.

Same input and output as src/eval_bm25.py: reads the BEIR-style folders
{dataset_dir}/{dataset}-function_{instance_id}/ and writes one JSON line per
instance with "instance_id" and "docs" (top-k corpus ids, best first), which
refactored_eval_localization.py then scores with the repo's own metrics.

Encoding: Hugging Face AutoModel, pooled last hidden state (mean over
non-padding tokens or the first token), L2-normalised, cosine similarity.
Each model's settings live in MODELS below.

Speed-up (on by default, --no_cache turns it off): instances of the same repo
share most functions, so embeddings are cached by the hash of the exact text
and reused while consecutive instances come from the same repo. The cache is
cleared when the repo changes. Rankings can differ from --no_cache only by
floating-point rounding (different batch padding).
"""

import argparse
import hashlib
import json
import os
import time

import torch
import torch.nn.functional as F
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer

from eval_bm25 import list_instance_dirs, load_done, read_jsonl


MODELS = {
    # Zero-shot pretrained CodeBERT (RoBERTa architecture, 514 positions -> 512 tokens).
    "codebert": {
        "name": "microsoft/codebert-base",
        "tag": "CodeBERT",
        "pooling": "mean",
        "max_length": 512,
        "query_prefix": "",
        "doc_prefix": "",
        "trust_remote_code": False,
    },
}

# Long functions are cut to this many characters per allowed token before
# tokenising. The tokenizer truncates to max_length anyway; this only avoids
# tokenising megabytes of text that would be thrown away.
CHARS_PER_TOKEN_CAP = 20


class Encoder:
    def __init__(self, cfg, device, dtype, batch_size):
        self.cfg = cfg
        self.device = device
        self.batch_size = batch_size
        self.char_cap = cfg["max_length"] * CHARS_PER_TOKEN_CAP
        self.tokenizer = AutoTokenizer.from_pretrained(
            cfg["name"], trust_remote_code=cfg["trust_remote_code"])
        model = AutoModel.from_pretrained(cfg["name"], trust_remote_code=cfg["trust_remote_code"])
        self.model = model.to(device=device, dtype=dtype).eval()

    @torch.inference_mode()
    def encode(self, texts, prefix="", desc=None):
        """Return L2-normalised float32 embeddings on CPU, in input order."""
        n = len(texts)
        out = None
        # Longest first: less padding per batch, and an out-of-memory error shows up at once.
        order = sorted(range(n), key=lambda i: -len(texts[i]))
        batches = range(0, n, self.batch_size)
        for start in tqdm(batches, desc=desc, leave=False, disable=desc is None):
            idx = order[start:start + self.batch_size]
            batch = self.tokenizer(
                [prefix + texts[i][: self.char_cap] for i in idx],
                padding=True, truncation=True, max_length=self.cfg["max_length"],
                return_tensors="pt",
            ).to(self.device)
            hidden = self.model(**batch).last_hidden_state
            if self.cfg["pooling"] == "cls":
                emb = hidden[:, 0]
            else:
                mask = batch["attention_mask"].unsqueeze(-1).to(hidden.dtype)
                emb = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
            emb = F.normalize(emb.float(), dim=-1).cpu()
            if out is None:
                out = torch.empty(n, emb.shape[1], dtype=torch.float32)
            out[idx] = emb
        return out


def text_key(text):
    return hashlib.sha1(text.encode("utf-8")).digest()


def repo_of(instance_id):
    # "sympy__sympy-22005" -> "sympy__sympy"
    return instance_id.rsplit("-", 1)[0]


def run_instance(folder, encoder, cache, top_k):
    t0 = time.time()
    queries = list(read_jsonl(os.path.join(folder, "queries.jsonl")))
    if len(queries) != 1:
        raise ValueError(f"{folder}: expected 1 query, found {len(queries)}")
    query = queries[0]

    doc_ids, doc_texts = [], []
    for doc in read_jsonl(os.path.join(folder, "corpus.jsonl")):
        doc_ids.append(doc["_id"])
        title = doc.get("title") or ""
        doc_texts.append(f"{title} {doc['text']}" if title else doc["text"])
    if not doc_ids:
        return {"instance_id": query["_id"], "docs": [], "n_corpus": 0, "n_encoded": 0,
                "seconds": round(time.time() - t0, 2)}

    doc_prefix = encoder.cfg["doc_prefix"]
    if cache is None:
        corpus_emb = encoder.encode(doc_texts, doc_prefix, desc="corpus")
        n_encoded = len(doc_texts)
    else:
        keys = [text_key(t) for t in doc_texts]
        missing = {}
        for k, t in zip(keys, doc_texts):
            if k not in cache and k not in missing:
                missing[k] = t
        if missing:
            new_emb = encoder.encode(list(missing.values()), doc_prefix, desc="corpus")
            for k, e in zip(missing.keys(), new_emb):
                cache[k] = e
        corpus_emb = torch.stack([cache[k] for k in keys])
        n_encoded = len(missing)

    q_emb = encoder.encode([query["text"]], encoder.cfg["query_prefix"])[0]
    scores = (corpus_emb.to(encoder.device) @ q_emb.to(encoder.device)).float()
    top = torch.topk(scores, k=min(top_k, len(doc_ids))).indices.tolist()
    return {
        "instance_id": query["_id"],
        "docs": [doc_ids[i] for i in top],
        "n_corpus": len(doc_ids),
        "n_encoded": n_encoded,
        "seconds": round(time.time() - t0, 2),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--retriever", required=True, choices=sorted(MODELS))
    p.add_argument("--dataset_dir", required=True)
    p.add_argument("--dataset", required=True, choices=["swe-bench-lite", "swe-bench-verified", "loc-bench"])
    p.add_argument("--split", default="test")
    p.add_argument("--level", default="function")
    p.add_argument("--output_dir", default="results")
    p.add_argument("--model_tag", default=None, help="Defaults to the model's tag, e.g. CodeBERT")
    p.add_argument("--model_name", default=None, help="Override the HF id or use a local folder")
    p.add_argument("--pooling", choices=["mean", "cls"], default=None, help="Override the model's pooling")
    p.add_argument("--max_length", type=int, default=None, help="Override the model's max tokens")
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--dtype", choices=["fp16", "bf16", "fp32"], default="fp16",
                   help="fp16 for T4 / RTX 20xx; ignored on CPU (always fp32)")
    p.add_argument("--top_k", type=int, default=100)
    p.add_argument("--no_cache", action="store_true", help="Encode every instance from scratch")
    p.add_argument("--limit", type=int, default=None, help="Only the first N folders (smoke test)")
    p.add_argument("--fresh", action="store_true", help="Delete existing results instead of resuming")
    args = p.parse_args()

    cfg = dict(MODELS[args.retriever])
    for key in ("model_name", "pooling", "max_length"):
        value = getattr(args, key)
        if value is not None:
            cfg["name" if key == "model_name" else key] = value
    tag = args.model_tag or cfg["tag"]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}[args.dtype]
    if device == "cpu":
        print("WARNING: no CUDA GPU found, running on CPU in fp32 (very slow).")
        dtype = torch.float32

    os.makedirs(args.output_dir, exist_ok=True)
    results_file = os.path.join(
        args.output_dir,
        f"model={tag}_dataset={args.dataset}_split={args.split}"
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
    print(f"Model: {cfg['name']} | pooling={cfg['pooling']} max_length={cfg['max_length']} "
          f"| device={device} dtype={dtype} | cache={'off' if args.no_cache else 'per repo'}")
    print(f"Results file: {results_file}")

    encoder = Encoder(cfg, device, dtype, args.batch_size)
    cache, cache_repo = None, None

    with open(results_file, "a", encoding="utf-8") as out, open(log_file, "a", encoding="utf-8") as log:
        for name in tqdm(todo, desc="instances"):
            if not args.no_cache and repo_of(name[len(prefix):]) != cache_repo:
                cache, cache_repo = {}, repo_of(name[len(prefix):])
            res = run_instance(os.path.join(args.dataset_dir, name), encoder,
                               None if args.no_cache else cache, args.top_k)
            out.write(json.dumps({"instance_id": res["instance_id"], "docs": res["docs"]}) + "\n")
            out.flush()
            log.write(json.dumps({k: res[k] for k in ("instance_id", "n_corpus", "n_encoded", "seconds")}) + "\n")
            log.flush()

    print("Done. Evaluate with:")
    print(f"  python src/refactored_eval_localization.py --model {tag} "
          f"--output_dir {args.output_dir} --dataset_dir {args.dataset_dir} "
          f"--output_file \"{results_file}\" --dataset {args.dataset}")


if __name__ == "__main__":
    main()
