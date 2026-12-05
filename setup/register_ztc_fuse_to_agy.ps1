<#
.SYNOPSIS
    Register the standalone ztc-fuse MCP server (Claude Opus 5.5 reviewer) into the Antigravity CLI (agy.exe),
    so the Gemini engineer can request independent reviews itself. Safe to re-run: if ztc-fuse is already
    registered, only its call timeout is (re)set.

.DESCRIPTION
    1. Anti-recursion guard: aborts if ztc-fuse's isolated Claude home registers ztc-workfusion
       (that would allow Claude -> Gemini -> Opus -> Gemini loops).
    2. `agy mcp add --type stdio --env CLAUDE_CONFIG_DIR=<FuseHome> ztc-fuse <node> <launcher.js>`
       (skipped when the entry already exists).
    3. Sets mcpServers.ztc-fuse.timeoutSeconds in agy's mcp_config.json. agy cuts MCP tool calls off after
       180 s by default and `agy mcp add` has no flag for it; an Opus xhigh review takes 5-6 minutes.

.EXAMPLE
    powershell -ExecutionPolicy Bypass -File setup\register_ztc_fuse_to_agy.ps1 -DryRun
    powershell -ExecutionPolicy Bypass -File setup\register_ztc_fuse_to_agy.ps1
#>
[CmdletBinding()]
param(
    [string]$AgyBin = (Join-Path $env:LOCALAPPDATA "agy\bin\agy.exe"),
    [string]$NodeBin = "",
    [string]$FuseLauncher = (Join-Path $env:USERPROFILE ".cursor\ztc-fuse\claude-code\launcher.js"),
    [string]$FuseHome = (Join-Path $env:USERPROFILE ".cursor\ztc-fuse\claude-code\home"),
    [string]$McpConfig = (Join-Path $env:USERPROFILE ".gemini\config\mcp_config.json"),
    [int]$TimeoutSeconds = 960,
    [switch]$DryRun
)

$ErrorActionPreference = "Stop"

if (-not $NodeBin) {
    $cmd = Get-Command node -ErrorAction SilentlyContinue
    if ($cmd) {
        $NodeBin = $cmd.Source
    } else {
        throw "Node.js executable 'node' not found on PATH. Install Node.js or pass -NodeBin <path-to-node.exe>."
    }
}

foreach ($path in @($AgyBin, $NodeBin, $FuseLauncher, $FuseHome)) {
    if (-not $path -or -not (Test-Path $path)) {
        throw "Required path not found: '$path' (pass -AgyBin / -NodeBin / -FuseLauncher / -FuseHome)"
    }
}

# Anti-recursion guard: ztc-fuse's isolated Claude home must NOT register ztc-workfusion.
$FuseClaudeJson = Join-Path $FuseHome ".claude.json"
if (Test-Path $FuseClaudeJson) {
    $raw = Get-Content $FuseClaudeJson -Raw -Encoding UTF8
    if ($raw -match "ztc-workfusion") {
        throw "SAFETY ABORT: 'ztc-workfusion' found in $FuseClaudeJson. Remove it first to prevent recursion."
    }
}

function Read-McpConfig([string]$Path) {
    if (-not (Test-Path $Path)) { return $null }
    $text = Get-Content $Path -Raw -Encoding UTF8
    if (-not $text.Trim()) { return $null }
    return ($text | ConvertFrom-Json)
}

$cfg = Read-McpConfig $McpConfig
$registered = $cfg -and $cfg.mcpServers -and ($cfg.mcpServers.PSObject.Properties.Name -contains "ztc-fuse")

$AddArgs = @(
    "mcp", "add",
    "--type", "stdio",
    "--env", "CLAUDE_CONFIG_DIR=$FuseHome",
    "ztc-fuse",
    $NodeBin,
    $FuseLauncher
)

if ($registered) {
    Write-Host "ztc-fuse is already registered in $McpConfig; only the timeout will be set." -ForegroundColor Cyan
} else {
    Write-Host "Target command:" -ForegroundColor Cyan
    Write-Host "  `"$AgyBin`" $($AddArgs -join ' ')"
}

if ($DryRun) {
    Write-Host "[DryRun] Would set mcpServers.ztc-fuse.timeoutSeconds = $TimeoutSeconds in $McpConfig" -ForegroundColor Yellow
    Write-Host "[DryRun] No changes made." -ForegroundColor Yellow
    exit 0
}

if (-not $registered) {
    & $AgyBin @AddArgs
    if ($LASTEXITCODE -ne 0) {
        throw "agy mcp add exited with code $LASTEXITCODE"
    }
    $cfg = Read-McpConfig $McpConfig
    if (-not $cfg -or -not ($cfg.mcpServers.PSObject.Properties.Name -contains "ztc-fuse")) {
        throw "agy mcp add succeeded but no ztc-fuse entry was found in $McpConfig (pass -McpConfig)."
    }
}

Copy-Item $McpConfig "$McpConfig.bak_register" -Force
$cfg.mcpServers."ztc-fuse" | Add-Member -NotePropertyName timeoutSeconds -NotePropertyValue $TimeoutSeconds -Force
# UTF-8 without BOM, as agy writes it.
[System.IO.File]::WriteAllText($McpConfig, ($cfg | ConvertTo-Json -Depth 10), (New-Object System.Text.UTF8Encoding $false))
Write-Host "Set mcpServers.ztc-fuse.timeoutSeconds = $TimeoutSeconds in $McpConfig (backup: $McpConfig.bak_register)"

Write-Host "`nCurrent agy MCP servers:" -ForegroundColor Green
& $AgyBin mcp list
