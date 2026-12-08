# BM25 baseline: retrieval + the repo's own evaluation (refactored_eval_localization.py).
# Run from the repository root, for example:
#   .\script\run_bm25.ps1 -Dataset loc-bench
#   .\script\run_bm25.ps1 -Dataset swe-bench-lite
# Re-running resumes from where it stopped; add -Fresh to start over.

param(
    [ValidateSet("swe-bench-lite", "loc-bench")]
    [string]$Dataset = "swe-bench-lite",
    [string]$DatasetDir = "E:\HUST\SourceCode\swerank_data\swerank-published-eval\datasets",
    [string]$OutputDir = "results",
    [string]$ModelTag = "BM25",
    [int]$NumWorkers = 4,
    [switch]$Fresh
)

$ErrorActionPreference = "Stop"
$env:PYTHONUTF8 = "1"                       # read/write files as UTF-8 on Windows
$env:PYTHONPATH = (Join-Path (Get-Location) "src")

$ResultsFile = Join-Path $OutputDir "model=${ModelTag}_dataset=${Dataset}_split=test_level=function_evalmode=default_results.json"

$bm25Args = @("src/eval_bm25.py", "--dataset_dir", $DatasetDir, "--dataset", $Dataset,
              "--output_dir", $OutputDir, "--model_tag", $ModelTag, "--num_workers", $NumWorkers)
if ($Fresh) { $bm25Args += "--fresh" }

Write-Host "== BM25 retrieval on $Dataset"
python @bm25Args
if ($LASTEXITCODE -ne 0) { throw "BM25 retrieval failed" }

Write-Host "== Evaluation (repo code)"
python src/refactored_eval_localization.py --model $ModelTag --output_dir $OutputDir `
    --dataset_dir $DatasetDir --output_file $ResultsFile --dataset $Dataset
if ($LASTEXITCODE -ne 0) { throw "Evaluation failed" }
