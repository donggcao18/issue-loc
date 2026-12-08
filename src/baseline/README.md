# Baseline Retrieval Guide (BM25 & Dense)

## 1. Directory Structure & Setup

Place the scripts into the corresponding directories inside the `issue-loc` repository:

```text
issue-loc/
├── src/
│   ├── eval_bm25.py              # BM25 retrieval + shared dataset loader utilities
│   └── eval_dense_baseline.py    # Dense retrieval baselines (CodeBERT, etc.)
└── script/
    ├── run_bm25.ps1              # PowerShell runner for BM25 (Local)
    └── run_dense.ps1             # PowerShell runner for testing Dense models (Local)
```

**Important Pre-flight Checks:**
- Remove or move the two sample `.zip` archives (`loc-bench-function_Zulko__moviepy-2253.zip` and `swe-bench-lite-function_sympy__sympy-22005.zip`) out of the `datasets` folder. The repository's `load_qrels` function scans by prefix and will mistakenly treat `.zip` files as instance directories, causing a crash.
- If PowerShell blocks `.ps1` execution, run the following in your terminal from the `issue-loc` root directory:
  ```powershell
  Set-ExecutionPolicy -Scope Process Bypass
  ```

---

## 2. Execution Environment Allocation

| Task | Environment | Rationale |
| :--- | :--- | :--- |
| **BM25 (Full 2 datasets)** | **Local (CPU)** | CPU + RAM only, fast (~a few seconds per instance), no dataset upload needed. |
| **Dense (Dry-run test)** | **Local (RTX 2050 4GB)** | Run with `-Limit 2` to catch bugs and benchmark speed before cloud execution. |
| **Dense (Full evaluation)** | **Kaggle (2× T4 GPU)** | Run both datasets in parallel across 2 GPUs with background execution and auto-resume. |
| **Final Metric Computation** | **Local (CPU)** | Download `results/` from Kaggle and evaluate using the repository's original eval script. |

---

## 3. Pipeline 1: Sparse Retrieval (BM25) — Local

Run sequentially on each dataset from the `issue-loc` root directory (the script automatically runs retrieval and invokes the repository's evaluation script):

```powershell
# Run on LocBench
.\script\run_bm25.ps1 -Dataset loc-bench

# Run on SWE-Bench Lite
.\script\run_bm25.ps1 -Dataset swe-bench-lite
```

* **Optional Flags:**
  * `-NumWorkers 2`: Reduce parallel worker processes if system RAM is constrained (default: `4`).
  * `-Fresh`: Clear existing outputs and restart from scratch (by default, the script resumes and skips completed instances).
* **Network Requirement:** BM25 indexing runs completely offline, but the final scoring step for `loc-bench` requires internet access to fetch instance IDs from Hugging Face (`czlll/Loc-Bench_V1`).

---

## 4. Pipeline 2: Dense Retrieval (CodeBERT)

### Step 1: Local Sanity Check (RTX 2050)
Run a 2-instance test using `batch_size=16` and `fp16` (matching Kaggle T4 settings):

```powershell
.\script\run_dense.ps1 -Retriever codebert -Dataset loc-bench -Limit 2
```

### Step 2: Full Run on Kaggle (2× T4 GPU)
1. Upload the `datasets` directory (5.77 GB) as a Private Kaggle Dataset.
2. Create a new Kaggle Notebook, select **GPU T4 x2** as the accelerator, and enable **Internet** (required to download `microsoft/codebert-base` from Hugging Face).
3. Run both datasets in parallel across the two GPUs:

```bash
# GPU 0: Run LocBench
cd issue-loc && CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src nohup python src/eval_dense_baseline.py \
  --retriever codebert \
  --dataset loc-bench \
  --dataset_dir /kaggle/input/<your-dataset-name>/datasets \
  --output_dir /kaggle/working/results > /kaggle/working/loc.log 2>&1 &

# GPU 1: Run SWE-Bench Lite
cd issue-loc && CUDA_VISIBLE_DEVICES=1 PYTHONPATH=src nohup python src/eval_dense_baseline.py \
  --retriever codebert \
  --dataset swe-bench-lite \
  --dataset_dir /kaggle/input/<your-dataset-name>/datasets \
  --output_dir /kaggle/working/results > /kaggle/working/swe.log 2>&1 &
```

* **Monitor Progress:** Run `!tail -n 20 /kaggle/working/loc.log` or `swe.log`.
* **Session Timeout Recovery (12h limit):** Re-run the exact same commands; the script automatically parses existing output files and resumes from the last completed instance.

### Step 3: Local Metric Evaluation
Download the `results/` folder from Kaggle into `issue-loc\results\`, then run the repository's evaluation script:

```powershell
# Evaluate LocBench (File: Acc@5, 10 | Module & Function: Acc@10, 15)
python src/refactored_eval_localization.py --dataset loc-bench --results_file results/model=codebert_dataset=loc-bench_results.json

# Evaluate SWE-Bench Lite (File: Acc@1, 3, 5 | Module & Function: Acc@5, 10)
python src/refactored_eval_localization.py --dataset swe-bench-lite --results_file results/model=codebert_dataset=swe-bench-lite_results.json
```

---

## 5. Configuration Notes for Reporting

- **BM25:** Lucene/Elasticsearch variant (`k1=1.5`, `b=0.75`), custom code tokenizer splitting `snake_case` and `camelCase` while preserving original identifiers, indexing both the file path header and function body.
- **CodeBERT (`microsoft/codebert-base`):** Zero-shot evaluation using the original pretrained checkpoint, `mean pooling` over non-padding tokens, L2 normalization with `cosine similarity`, maximum sequence length of `512` tokens, and `fp16` precision.