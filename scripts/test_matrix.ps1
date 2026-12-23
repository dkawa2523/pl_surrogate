param(
    [string]$PythonBin = ".venv-torch\\Scripts\\python.exe",
    [string]$PytestBin = ".venv-torch\\Scripts\\pytest.exe"
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

if (-not (Test-Path $PythonBin) -or -not (Test-Path $PytestBin)) {
    Write-Error "Missing virtualenv binaries. Expected $PythonBin and $PytestBin"
}

# Include every marker once, including tests marked both slow and torch_runtime.
& $PythonBin -c "import torch"
if ($LASTEXITCODE) { throw "The full matrix requires torch" }
$output = & $PytestBin tests -o addopts= --import-mode=importlib -q -rs --tb=short 2>&1
$output | Write-Output
if ($LASTEXITCODE) { throw "pytest failed" }
$skips = $output | Where-Object { $_ -match "^SKIPPED" -and $_ -notmatch "optuna missing" }
if ($skips) { throw "Unexpected skipped tests: $skips" }
