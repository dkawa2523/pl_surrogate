param(
    [string]$PythonVersion = "3.10",
    [string]$EnvDir = ".venv-torch",
    [string]$RequirementsFile = "requirements-cuda-cu128-py310.txt"
)

$ErrorActionPreference = "Stop"

if (-not (Test-Path $RequirementsFile)) {
    throw "Requirements file not found: $RequirementsFile"
}

if (-not (Test-Path $EnvDir)) {
    py -$PythonVersion -m venv $EnvDir
    if ($LASTEXITCODE) { throw "Failed to create $EnvDir" }
}

$python = Join-Path $EnvDir "Scripts\python.exe"
if (-not (Test-Path $python)) {
    throw "Virtual environment python was not created: $python"
}

& $python -m pip install --upgrade pip setuptools wheel
if ($LASTEXITCODE) { throw "pip failed" }
& $python -m pip install -r $RequirementsFile
if ($LASTEXITCODE) { throw "pip failed" }
& $python -m pip install -e ".[dev]"
if ($LASTEXITCODE) { throw "pip failed" }

@'
import sys
import torch
print(f"python={sys.version.split()[0]}")
print(f"torch={torch.__version__}")
print(f"torch_cuda={torch.version.cuda}")
print(f"cuda_available={torch.cuda.is_available()}")
if not torch.cuda.is_available():
    sys.exit("CUDA is unavailable. Check the driver and installed torch build.")
print(f"device_name={torch.cuda.get_device_name(0)}")
'@ | & $python -
if ($LASTEXITCODE) { throw "CUDA verification failed" }

Write-Host ""
Write-Host "CUDA environment is ready."
Write-Host "Use:"
Write-Host "  .\$EnvDir\Scripts\plasma-surrogate.exe train --config <config>"
