$ErrorActionPreference = "Stop"

$repoRoot = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot "..\..\..")).Path
$pythonExe = Join-Path $repoRoot ".venv-torch\Scripts\python.exe"
$studyScript = Join-Path $repoRoot "experiments\icp_stage4\uno_causal_response_v48\run_study.py"
$runRoot = Join-Path $repoRoot "runs\icp_uno_causal_response_v48"
$statePath = Join-Path $runRoot "focused_seed1237_state.json"

New-Item -ItemType Directory -Path $runRoot -Force | Out-Null

function Write-RunState {
    param(
        [Parameter(Mandatory = $true)][string]$Status,
        [Parameter(Mandatory = $true)][string]$Variant,
        [int]$ExitCode = 0,
        [string]$Message = ""
    )
    [ordered]@{
        status = $Status
        variant = $Variant
        seed = 1237
        exit_code = $ExitCode
        message = $Message
        updated_at = (Get-Date).ToString("o")
    } | ConvertTo-Json | Set-Content -LiteralPath $statePath -Encoding utf8
}

function Invoke-Variant {
    param([Parameter(Mandatory = $true)][string]$Variant)

    $stdoutPath = Join-Path $runRoot ("focused_{0}_seed1237_stdout.log" -f $Variant)
    $stderrPath = Join-Path $runRoot ("focused_{0}_seed1237_stderr.log" -f $Variant)
    Write-RunState -Status "running" -Variant $Variant

    & $pythonExe $studyScript --stage run --variants $Variant --seeds 1237 1>> $stdoutPath 2>> $stderrPath
    $exitCode = $LASTEXITCODE
    if ($exitCode -ne 0) {
        Write-RunState -Status "failed" -Variant $Variant -ExitCode $exitCode -Message "Training command failed."
        throw "$Variant failed with exit code $exitCode"
    }

    $variantDir = if ($Variant -eq "E1_causal_em") { "E1_causal_em" } else { "E2_causal_em_pair" }
    $leaderboard = Join-Path $runRoot ("final\{0}\seed_1237\leaderboard.csv" -f $variantDir)
    if (-not (Test-Path -LiteralPath $leaderboard)) {
        Write-RunState -Status "failed" -Variant $Variant -ExitCode 2 -Message "Training exited without leaderboard.csv."
        throw "$Variant exited without leaderboard.csv"
    }

    Write-RunState -Status "completed" -Variant $Variant
}

try {
    Invoke-Variant -Variant "E1_causal_em"
    Invoke-Variant -Variant "E2_causal_em_pair"
    Write-RunState -Status "all_completed" -Variant "E1_causal_em,E2_causal_em_pair"
}
catch {
    if (-not (Test-Path -LiteralPath $statePath)) {
        Write-RunState -Status "failed" -Variant "unknown" -ExitCode 1 -Message $_.Exception.Message
    }
    throw
}
