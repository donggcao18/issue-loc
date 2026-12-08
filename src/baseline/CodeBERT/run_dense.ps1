# Dense baseline (zero-shot): retrieval + the repo's own evaluation.
# Run from the repository root, for example:
#   .\script\run_dense.ps1 -Retriever codebert -Dataset loc-bench -Limit 2     # smoke test
#   .\script\run_dense.ps1 -Retriever codebert -Dataset loc-bench
#   .\script\run_dense.ps1 -Retriever codebert -Dataset swe-bench-lite
# Re-running resumes from where it stopped; add -Fresh to start over.

param(
    [ValidateSet("codebert")]
    [string]$Retriever = "codebert",
    [ValidateSet("swe-bench-lite", "loc-bench")]
    [string]$Dataset = "swe-bench-lite",
    [string]$DatasetDir = "E:\HUST\SourceCode\swerank_data\swerank-published-eval\datasets",
    [string]$OutputDir = "results",
    [int]$BatchSize = 16,                 # RTX 2050 (4 GB): 16 at 512 tokens in fp16
    [ValidateSet("fp16", "bf16", "fp32")]
    [string]$Dtype = "fp16",
    [int]$Limit = 0,
    [switch]$NoCache,
    [switch]$Fresh,
    [switch]$SkipEval
)

$ErrorActionPreference = "Stop"
$env:PYTHONUTF8 = "1"
$env:PYTHONPATH = (Join-Path (Get-Location) "src")

$Tags = @{ "codebert" = "CodeBERT" }
$Tag = $Tags[$Retriever]
$ResultsFile = Join-Path $OutputDir "model=${Tag}_dataset=${Dataset}_split=test_level=function_evalmode=default_results.json"

$runArgs = @("src/eval_dense_baseline.py", "--retriever", $Retriever, "--dataset_dir", $DatasetDir,
             "--dataset", $Dataset, "--output_dir", $OutputDir, "--batch_size", $BatchSize, "--dtype", $Dtype)
if ($Limit -gt 0) { $runArgs += @("--limit", $Limit) }
if ($NoCache) { $runArgs += "--no_cache" }
if ($Fresh) { $runArgs += "--fresh" }

Write-Host "== $Tag retrieval on $Dataset"
python @runArgs
if ($LASTEXITCODE -ne 0) { throw "Retrieval failed" }

# A -Limit run covers only some instances, so the repo's evaluation (which expects
# every instance, and asserts this for loc-bench) is skipped for it.
if ($SkipEval -or $Limit -gt 0) { Write-Host "Evaluation skipped."; exit 0 }

Write-Host "== Evaluation (repo code)"
python src/refactored_eval_localization.py --model $Tag --output_dir $OutputDir `
    --dataset_dir $DatasetDir --output_file $ResultsFile --dataset $Dataset
if ($LASTEXITCODE -ne 0) { throw "Evaluation failed" }
