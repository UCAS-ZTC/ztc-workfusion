<#
.SYNOPSIS
    Copy selected CV/PyTorch engineering skills from ~/.claude/skills into an Antigravity skills directory
    (either a target project's .agents/skills or global ~/.gemini/config/skills) so Gemini 4 Neon can use them.
#>
[CmdletBinding()]
param(
    [string]$TargetDir = "$env:USERPROFILE\.gemini\config\skills",
    [string[]]$Skills = @(
        "cv-training",
        "pytorch-training-loop",
        "ml-debugging",
        "experiment-tracking",
        "hyperparameter-tuning",
        "model-evaluation",
        "reproducible-ml",
        "imbalanced-data",
        "data-cleaning",
        "yolo",
        "yolo-datasets",
        "yolo-training",
        "yolo-tuning",
        "yolo-inference",
        "yolo-models",
        "yolo-export",
        "pandas-patterns",
        "exploratory-data-analysis"
    ),
    [switch]$Force,
    [switch]$DryRun
)

$ErrorActionPreference = "Stop"
$SourceRoot = Join-Path $env:USERPROFILE ".claude\skills"

if (-not (Test-Path $SourceRoot)) {
    throw "Source Claude skills directory not found: $SourceRoot"
}

if (-not $DryRun -and -not (Test-Path $TargetDir)) {
    New-Item -ItemType Directory -Path $TargetDir -Force | Out-Null
}

$copied = 0
$skipped = 0
$missing = 0

foreach ($skill in $Skills) {
    $src = Join-Path $SourceRoot $skill
    $dst = Join-Path $TargetDir $skill

    if (-not (Test-Path $src)) {
        Write-Host "[MISSING] $skill (not found in $SourceRoot)" -ForegroundColor DarkYellow
        $missing++
        continue
    }
    if ((Test-Path $dst) -and -not $Force) {
        Write-Host "[SKIP]    $skill (already exists in $TargetDir; pass -Force to overwrite)" -ForegroundColor Yellow
        $skipped++
        continue
    }

    if ($DryRun) {
        Write-Host "[DRYRUN]  Would copy $src -> $dst" -ForegroundColor Cyan
    } else {
        if (Test-Path $dst) {
            Remove-Item -Path $dst -Recurse -Force
        }
        Copy-Item -Path $src -Destination $dst -Recurse -Force
        Write-Host "[COPIED]  $skill -> $dst" -ForegroundColor Green
    }
    $copied++
}

Write-Host "`nSummary: copied=$copied, skipped=$skipped, missing=$missing (target=$TargetDir)" -ForegroundColor Cyan
