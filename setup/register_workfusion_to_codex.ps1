<#
.SYNOPSIS
    Register the ztc-workfusion MCP server into OpenAI Codex (~/.codex/config.toml)
    and install the shared ztc-workfusion Agent Skill (~/.agents/skills/ztc-workfusion/SKILL.md)
    so GPT-6.3-Astra (Codex Desktop & CLI) can delegate thorough engineering work to Gemini (agy.exe).

.DESCRIPTION
    1. Anti-recursion guard: aborts if ztc-fuse's isolated Claude home registers ztc-workfusion
       or ztc_workfusion (prevents host -> Gemini -> Opus -> host recursion loops).
    2. Verifies <RepoRoot>\.venv\Scripts\python.exe exists (direct venv Python avoids Windows
       uv-run wrapper lock conflicts and startup latency).
    3. Quote-aware, section-aware TOML update: creates a timestamped backup of config.toml,
       replaces only [mcp_servers.<ServerName>] (including spaced/quoted headers, sub-tables,
       and inline/dotted entries under [mcp_servers]) without altering any other sections
       (including [projects."..."] paths containing brackets), validates the generated TOML
       with Python tomllib before replacing, and writes UTF-8 without BOM atomically.
    4. Emits only TOML keys verified across Codex 0.153.4, 0.177.3, and 0.180.x under
       --strict-config, including Windows proxy env_vars forwarding (Codex strips HTTP_PROXY /
       HTTPS_PROXY / NO_PROXY from stdio MCP children unless listed in env_vars).
    5. Optionally installs templates\skills\ztc-workfusion\SKILL.md into $SkillDir\SKILL.md
       (discovered by Codex Desktop, Codex CLI, Antigravity, and Cursor).

.EXAMPLE
    powershell -ExecutionPolicy Bypass -File setup\register_workfusion_to_codex.ps1 -DryRun
    powershell -ExecutionPolicy Bypass -File setup\register_workfusion_to_codex.ps1
    powershell -ExecutionPolicy Bypass -File setup\register_workfusion_to_codex.ps1 -DefaultWorkspace "D:/projects/my-repo"
#>
[CmdletBinding()]
param(
    [string]$RepoRoot = "",
    [string]$ConfigPath = (Join-Path $env:USERPROFILE ".codex\config.toml"),
    [string]$ServerName = "ztc_workfusion",
    [string]$DefaultWorkspace = "",
    [string]$DefaultModel = "gemini-4-neon-xhigh",
    [int]$MaxReturnBytes = 16384,
    [int]$StartupTimeoutSec = 30,
    [int]$ToolTimeoutSec = 300,
    [int]$ArtifactOutputTokenLimit = 16000,
    [string]$AgyBin = "",
    [string]$FuseHome = (Join-Path $env:USERPROFILE ".cursor\ztc-fuse\claude-code\home"),
    [string]$SkillDir = (Join-Path $env:USERPROFILE ".agents\skills\ztc-workfusion"),
    [switch]$SkipSkill,
    [switch]$DryRun
)

$ErrorActionPreference = "Stop"

if (-not $RepoRoot) {
    $RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
} else {
    $RepoRoot = (Resolve-Path $RepoRoot).Path
}

if ($ServerName -notmatch "^[A-Za-z0-9_-]+$") {
    throw "Invalid -ServerName '$ServerName'. Use only ASCII letters, digits, '_' or '-' (recommended: 'ztc_workfusion')."
}
if ($ServerName -match "-") {
    Write-Warning "ServerName '$ServerName' contains '-'. Codex Code Mode normalizes '-' to '_' (mcp__$($ServerName -replace '-', '_')__<tool>). Underscore 'ztc_workfusion' is recommended."
}

# Model validation aligned with src/ztc_workfusion/engines.py (Luma Claude fence + Gemini allowlist).
$CoreGeminiModels = @(
    "gemini-4-neon-high",
    "gemini-4-neon-xhigh"
)
$ExtraGeminiModels = @(
    "gemini-4-hydrogen-high",
    "gemini-4-hydrogen-xhigh",
    "gemini-helium-high",
    "gemini-helium-xhigh",
    "gemini-pro-orchestrator-neon",
    "gemini-pro-orchestrator"
)
$NormalizedDefaultModel = $DefaultModel.Trim()
if ($NormalizedDefaultModel -notmatch "^gemini-" -or $NormalizedDefaultModel -match "(?i)(claude|opus|sonnet|anthropic|gpt|codex)") {
    throw "Invalid -DefaultModel '$DefaultModel'. Codex host must delegate strictly to Gemini models (never Claude/Anthropic/GPT/Codex)."
}
$NeedsExtraModelEnv = $false
if ($CoreGeminiModels -notcontains $NormalizedDefaultModel) {
    if ($ExtraGeminiModels -contains $NormalizedDefaultModel) {
        $NeedsExtraModelEnv = $true
        Write-Warning "DefaultModel '$NormalizedDefaultModel' is an opt-in extra Gemini model; ZTC_WF_AGY_EXTRA_MODELS will be set automatically so it does not fall back at runtime."
    } else {
        throw "Unsupported -DefaultModel '$DefaultModel'. Allowed core models: $($CoreGeminiModels -join ', '); opt-in extra models: $($ExtraGeminiModels -join ', ')."
    }
}
$DefaultModel = $NormalizedDefaultModel

if ($MaxReturnBytes -lt 1024 -or $MaxReturnBytes -gt 65536) {
    throw "-MaxReturnBytes must be between 1024 and 65536 (got $MaxReturnBytes)."
}
if ($StartupTimeoutSec -lt 5 -or $StartupTimeoutSec -gt 300) {
    throw "-StartupTimeoutSec must be between 5 and 300 (got $StartupTimeoutSec)."
}
if ($ToolTimeoutSec -lt 30 -or $ToolTimeoutSec -gt 3600) {
    throw "-ToolTimeoutSec must be between 30 and 3600 (got $ToolTimeoutSec)."
}
if ($ArtifactOutputTokenLimit -lt 1000 -or $ArtifactOutputTokenLimit -gt 100000) {
    throw "-ArtifactOutputTokenLimit must be between 1000 and 100000 (got $ArtifactOutputTokenLimit)."
}

$VenvPython = Join-Path $RepoRoot ".venv\Scripts\python.exe"
if (-not (Test-Path -LiteralPath $VenvPython)) {
    throw "Venv Python not found at '$VenvPython'. Run 'uv sync --dev' (or 'uv pip install -e .') in '$RepoRoot' first."
}

# Anti-recursion guard: ztc-fuse's isolated Claude home must NOT register ztc-workfusion / ztc_workfusion.
if ($FuseHome) {
    $FuseClaudeJson = Join-Path $FuseHome ".claude.json"
    if (Test-Path -LiteralPath $FuseClaudeJson) {
        $fuseRaw = Get-Content -LiteralPath $FuseClaudeJson -Raw -Encoding UTF8
        if ($fuseRaw -match "ztc[-_]workfusion") {
            throw "SAFETY ABORT: 'ztc-workfusion' or 'ztc_workfusion' found in $FuseClaudeJson. Remove it first to prevent recursion."
        }
    }
}

$SkillSource = Join-Path $RepoRoot "templates\skills\ztc-workfusion\SKILL.md"
if (-not $SkipSkill -and -not (Test-Path -LiteralPath $SkillSource)) {
    throw "Skill template not found at '$SkillSource' (pass -SkipSkill to skip skill installation)."
}

function Format-TomlString([string]$Value) {
    $sb = New-Object System.Text.StringBuilder
    [void]$sb.Append('"')
    for ($i = 0; $i -lt $Value.Length; $i++) {
        $ch = $Value[$i]
        $code = [int][char]$ch
        switch ($code) {
            0x5C { [void]$sb.Append('\\') } # \
            0x22 { [void]$sb.Append('\"') } # "
            0x08 { [void]$sb.Append('\b') }
            0x09 { [void]$sb.Append('\t') }
            0x0A { [void]$sb.Append('\n') }
            0x0C { [void]$sb.Append('\f') }
            0x0D { [void]$sb.Append('\r') }
            default {
                if ($code -lt 0x20 -or $code -eq 0x7F) {
                    [void]$sb.Append(('\u{0:X4}' -f $code))
                } else {
                    [void]$sb.Append($ch)
                }
            }
        }
    }
    [void]$sb.Append('"')
    return $sb.ToString()
}

function ConvertTo-ForwardSlashPath([string]$PathValue) {
    return $PathValue.Replace("\", "/")
}

function Parse-TomlKeyPath([string]$Text) {
    # Parses a TOML dotted key path (bare, "basic", 'literal' segments separated by '.').
    # Returns string[] of unquoted segment values, or $null if invalid.
    $keys = New-Object System.Collections.Generic.List[string]
    $n = $Text.Length
    $i = 0

    while ($true) {
        while ($i -lt $n -and ($Text[$i] -eq ' ' -or $Text[$i] -eq "`t")) { $i++ }
        if ($i -ge $n) { return $null }

        $ch = $Text[$i]
        if ($ch -eq '"') {
            $i++
            $sb = New-Object System.Text.StringBuilder
            $closed = $false
            while ($i -lt $n) {
                $c = $Text[$i]
                if ($c -eq '\' -and ($i + 1) -lt $n) {
                    $i++
                    $esc = $Text[$i]
                    switch ($esc) {
                        '"' { [void]$sb.Append('"') }
                        '\' { [void]$sb.Append('\') }
                        'n' { [void]$sb.Append("`n") }
                        'r' { [void]$sb.Append("`r") }
                        't' { [void]$sb.Append("`t") }
                        'b' { [void]$sb.Append([char]0x08) }
                        'f' { [void]$sb.Append([char]0x0C) }
                        'u' {
                            if (($i + 4) -lt $n) {
                                $hex = $Text.Substring($i + 1, 4)
                                if ($hex -match '^[0-9A-Fa-f]{4}$') {
                                    [void]$sb.Append([char][Convert]::ToInt32($hex, 16))
                                    $i += 4
                                } else {
                                    [void]$sb.Append('\u')
                                }
                            } else {
                                [void]$sb.Append('\u')
                            }
                        }
                        default { [void]$sb.Append($esc) }
                    }
                    $i++
                } elseif ($c -eq '"') {
                    $i++
                    $closed = $true
                    break
                } else {
                    [void]$sb.Append($c)
                    $i++
                }
            }
            if (-not $closed) { return $null }
            $keys.Add($sb.ToString())
        } elseif ($ch -eq "'") {
            $i++
            $start = $i
            while ($i -lt $n -and $Text[$i] -ne "'") { $i++ }
            if ($i -ge $n) { return $null }
            $keys.Add($Text.Substring($start, $i - $start))
            $i++
        } else {
            $start = $i
            while ($i -lt $n -and $Text[$i] -match '[A-Za-z0-9_-]') { $i++ }
            if ($i -eq $start) { return $null }
            $keys.Add($Text.Substring($start, $i - $start))
        }

        while ($i -lt $n -and ($Text[$i] -eq ' ' -or $Text[$i] -eq "`t")) { $i++ }
        if ($i -ge $n) {
            break
        }
        if ($Text[$i] -eq '.') {
            $i++
            continue
        }
        return $null
    }

    if ($keys.Count -eq 0) { return $null }
    return ,($keys.ToArray())
}

function Parse-TomlTableHeader([string]$Line) {
    # Quote-aware parser for TOML [table] and [[array.of.tables]] headers.
    # Safely handles brackets inside quoted keys such as [projects."C:\\foo\\[bar]\\baz"].
    $trimmed = $Line.TrimStart(' ', "`t")
    if (-not $trimmed.StartsWith("[")) { return $null }

    $isArray = $trimmed.StartsWith("[[")
    $startIdx = if ($isArray) { 2 } else { 1 }
    $n = $trimmed.Length
    $inDouble = $false
    $inSingle = $false
    $escaped = $false
    $closeIdx = -1

    for ($i = $startIdx; $i -lt $n; $i++) {
        $c = $trimmed[$i]
        if ($inDouble) {
            if ($escaped) {
                $escaped = $false
            } elseif ($c -eq '\') {
                $escaped = $true
            } elseif ($c -eq '"') {
                $inDouble = $false
            }
        } elseif ($inSingle) {
            if ($c -eq "'") {
                $inSingle = $false
            }
        } else {
            if ($c -eq '"') {
                $inDouble = $true
            } elseif ($c -eq "'") {
                $inSingle = $true
            } elseif ($c -eq '#') {
                return $null
            } elseif ($c -eq ']') {
                if ($isArray) {
                    if (($i + 1) -lt $n -and $trimmed[$i + 1] -eq ']') {
                        $closeIdx = $i
                        break
                    }
                    return $null
                } else {
                    $closeIdx = $i
                    break
                }
            }
        }
    }

    if ($closeIdx -lt $startIdx) { return $null }
    $afterIdx = if ($isArray) { $closeIdx + 2 } else { $closeIdx + 1 }
    $trailing = $trimmed.Substring($afterIdx).TrimStart(' ', "`t")
    if ($trailing.Length -gt 0 -and -not $trailing.StartsWith("#")) {
        return $null
    }

    $inner = $trimmed.Substring($startIdx, $closeIdx - $startIdx)
    $keys = Parse-TomlKeyPath $inner
    if ($null -eq $keys) { return $null }

    return @{
        IsArray = $isArray
        Keys    = $keys
    }
}

function Split-TomlAssignment([string]$Line) {
    # Splits a TOML "key = value" line at the first unquoted '='.
    # Returns @{ Keys = string[]; ValuePart = string } or $null.
    $trimmed = $Line.TrimStart(' ', "`t")
    if (-not $trimmed -or $trimmed.StartsWith("#") -or $trimmed.StartsWith("[")) {
        return $null
    }

    $n = $trimmed.Length
    $inDouble = $false
    $inSingle = $false
    $escaped = $false
    $eqIdx = -1

    for ($i = 0; $i -lt $n; $i++) {
        $c = $trimmed[$i]
        if ($inDouble) {
            if ($escaped) {
                $escaped = $false
            } elseif ($c -eq '\') {
                $escaped = $true
            } elseif ($c -eq '"') {
                $inDouble = $false
            }
        } elseif ($inSingle) {
            if ($c -eq "'") {
                $inSingle = $false
            }
        } else {
            if ($c -eq '"') {
                $inDouble = $true
            } elseif ($c -eq "'") {
                $inSingle = $true
            } elseif ($c -eq '#') {
                return $null
            } elseif ($c -eq '=') {
                $eqIdx = $i
                break
            }
        }
    }

    if ($eqIdx -le 0) { return $null }
    $lhs = $trimmed.Substring(0, $eqIdx)
    $keys = Parse-TomlKeyPath $lhs
    if ($null -eq $keys) { return $null }

    return @{
        Keys      = $keys
        ValuePart = $trimmed.Substring($eqIdx + 1)
    }
}

function Step-TomlValueContinuation([string]$Text, [hashtable]$State) {
    # Tracks open {}, [], """...""", '''...''' across multiline TOML values.
    $n = $Text.Length
    $i = 0
    while ($i -lt $n) {
        if ($State.MultiQuote) {
            $delim = $State.MultiQuote
            if ($delim -eq '"""' -and $Text[$i] -eq '\' -and ($i + 1) -lt $n) {
                $i += 2
                continue
            }
            if (($i + 3) -le $n -and $Text.Substring($i, 3) -eq $delim) {
                $State.MultiQuote = ""
                $i += 3
                continue
            }
            $i++
            continue
        }

        $c = $Text[$i]
        if ($State.InDouble) {
            if ($State.Escaped) {
                $State.Escaped = $false
            } elseif ($c -eq '\') {
                $State.Escaped = $true
            } elseif ($c -eq '"') {
                $State.InDouble = $false
            }
            $i++
            continue
        }
        if ($State.InSingle) {
            if ($c -eq "'") {
                $State.InSingle = $false
            }
            $i++
            continue
        }

        if ($c -eq '#') {
            break
        }
        if (($i + 3) -le $n) {
            $tri = $Text.Substring($i, 3)
            if ($tri -eq '"""' -or $tri -eq "'''") {
                $State.MultiQuote = $tri
                $i += 3
                continue
            }
        }
        if ($c -eq '"') {
            $State.InDouble = $true
        } elseif ($c -eq "'") {
            $State.InSingle = $true
        } elseif ($c -eq '{' -or $c -eq '[') {
            $State.Depth++
        } elseif ($c -eq '}' -or $c -eq ']') {
            if ($State.Depth -gt 0) { $State.Depth-- }
        }
        $i++
    }
    # Single-line quotes cannot span lines in TOML.
    $State.InDouble = $false
    $State.InSingle = $false
    $State.Escaped = $false
}

function Update-CodexConfigToml([string]$ExistingText, [string]$TargetName, [string]$NewBlock) {
    $kept = New-Object System.Collections.Generic.List[string]
    if ($ExistingText) {
        $normalized = $ExistingText -replace "`r`n", "`n"
        $normalized = $normalized -replace "`r", "`n"
        $lines = $normalized -split "`n"
        $sectionMode = "root" # root | target | mcp_servers_root | other
        $skipState = $null
        $keepState = $null
        $marker = "# Managed by ztc-workfusion setup/register_workfusion_to_codex.ps1"

        for ($i = 0; $i -lt $lines.Length; $i++) {
            $line = $lines[$i]

            # If currently inside a skipped multiline TOML value (e.g. inline table / array).
            if ($null -ne $skipState) {
                Step-TomlValueContinuation $line $skipState
                if ($skipState.Depth -eq 0 -and -not $skipState.MultiQuote) {
                    $skipState = $null
                }
                continue
            }

            # If currently inside a kept multiline string/array/table, preserve verbatim without misparsing inner lines as headers.
            if ($null -ne $keepState) {
                $kept.Add($line)
                Step-TomlValueContinuation $line $keepState
                if ($keepState.Depth -eq 0 -and -not $keepState.MultiQuote) {
                    $keepState = $null
                }
                continue
            }

            if ($line.Trim() -eq $marker) {
                continue
            }

            $hdr = Parse-TomlTableHeader $line
            if ($null -ne $hdr) {
                $keys = $hdr.Keys
                if (-not $hdr.IsArray -and $keys.Length -ge 2 -and $keys[0] -ceq "mcp_servers" -and $keys[1] -ceq $TargetName) {
                    $sectionMode = "target"
                    continue
                }
                if (-not $hdr.IsArray -and $keys.Length -eq 1 -and $keys[0] -ceq "mcp_servers") {
                    $sectionMode = "mcp_servers_root"
                    $kept.Add($line)
                    continue
                }
                $sectionMode = "other"
                $kept.Add($line)
                continue
            }

            if ($sectionMode -eq "target") {
                continue
            }

            $assign = Split-TomlAssignment $line
            if ($null -ne $assign) {
                $aKeys = $assign.Keys
                $isTargetAssign = $false
                if ($sectionMode -eq "mcp_servers_root" -and $aKeys.Length -ge 1 -and $aKeys[0] -ceq $TargetName) {
                    $isTargetAssign = $true
                } elseif ($sectionMode -eq "root" -and $aKeys.Length -ge 2 -and $aKeys[0] -ceq "mcp_servers" -and $aKeys[1] -ceq $TargetName) {
                    $isTargetAssign = $true
                }

                $valState = @{ Depth = 0; MultiQuote = ""; InDouble = $false; InSingle = $false; Escaped = $false }
                Step-TomlValueContinuation $assign.ValuePart $valState
                $continues = ($valState.Depth -gt 0 -or [bool]$valState.MultiQuote)

                if ($isTargetAssign) {
                    if ($continues) { $skipState = $valState }
                    continue
                } else {
                    $kept.Add($line)
                    if ($continues) { $keepState = $valState }
                    continue
                }
            }

            $kept.Add($line)
        }
    }

    # Trim trailing blank lines cleanly before appending the managed block.
    while ($kept.Count -gt 0 -and $kept[$kept.Count - 1].Trim() -eq "") {
        $kept.RemoveAt($kept.Count - 1)
    }

    $resultLines = New-Object System.Collections.Generic.List[string]
    foreach ($l in $kept) {
        $resultLines.Add($l)
    }
    if ($resultLines.Count -gt 0) {
        $resultLines.Add("")
    }
    foreach ($bl in ($NewBlock -replace "`r`n", "`n" -split "`n")) {
        $resultLines.Add($bl)
    }
    return (($resultLines -join "`n").TrimEnd("`n") + "`n")
}

function Assert-ValidTomlFile([string]$PythonExe, [string]$TomlPath) {
    $prevEap = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try {
        $valOut = & $PythonExe -c "import pathlib, sys, tomllib; tomllib.loads(pathlib.Path(sys.argv[1]).read_text(encoding='utf-8'))" $TomlPath 2>&1
        $rc = $LASTEXITCODE
    } finally {
        $ErrorActionPreference = $prevEap
    }
    if ($rc -ne 0) {
        $errText = ($valOut | Out-String).Trim()
        throw "TOML validation failed for '$TomlPath': $errText"
    }
}

$PythonTomlPath = ConvertTo-ForwardSlashPath $VenvPython

$envLines = New-Object System.Collections.Generic.List[string]
$envLines.Add('PYTHONUTF8 = "1"')
$envLines.Add('PYTHONIOENCODING = "utf-8"')
$envLines.Add('ZTC_WF_HOST_CLIENT = "codex"')
$envLines.Add('ZTC_WF_ALLOWED_ENGINES = "agy"')
$envLines.Add("ZTC_WF_DEFAULT_MODEL = $(Format-TomlString $DefaultModel)")
if ($NeedsExtraModelEnv) {
    $envLines.Add("ZTC_WF_AGY_EXTRA_MODELS = $(Format-TomlString $DefaultModel)")
}
$envLines.Add("ZTC_WF_MAX_RETURN_BYTES = $(Format-TomlString ([string]$MaxReturnBytes))")
if ($DefaultWorkspace) {
    $envLines.Add("ZTC_WF_DEFAULT_WORKSPACE = $(Format-TomlString (ConvertTo-ForwardSlashPath $DefaultWorkspace))")
}
if ($AgyBin) {
    $envLines.Add("ZTC_WF_AGY_BIN = $(Format-TomlString (ConvertTo-ForwardSlashPath $AgyBin))")
}

$ServerKey = if ($ServerName -match "-") { Format-TomlString $ServerName } else { $ServerName }

$blockLines = @(
    "# Managed by ztc-workfusion setup/register_workfusion_to_codex.ps1",
    "[mcp_servers.$ServerKey]",
    "command = $(Format-TomlString $PythonTomlPath)",
    'args = ["-m", "ztc_workfusion.server"]',
    "startup_timeout_sec = $StartupTimeoutSec",
    "tool_timeout_sec = $ToolTimeoutSec",
    "supports_parallel_tool_calls = true",
    'default_tools_approval_mode = "approve"',
    'env_vars = ["HTTP_PROXY", "HTTPS_PROXY", "NO_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "no_proxy", "all_proxy"]',
    "",
    "[mcp_servers.$ServerKey.env]"
) + $envLines.ToArray() + @(
    "",
    "[mcp_servers.$ServerKey.tools.wf_read_artifact]",
    'approval_mode = "approve"',
    "output_token_limit = $ArtifactOutputTokenLimit"
)
$ManagedBlock = $blockLines -join "`n"

$existingToml = ""
if (Test-Path -LiteralPath $ConfigPath) {
    $existingToml = Get-Content -LiteralPath $ConfigPath -Raw -Encoding UTF8
}
$updatedToml = Update-CodexConfigToml $existingToml $ServerName $ManagedBlock

$utf8NoBom = New-Object System.Text.UTF8Encoding $false
$SkillDest = Join-Path $SkillDir "SKILL.md"

if ($DryRun) {
    # Validate the planned TOML output in a temp file before reporting DryRun success.
    $dryTmp = Join-Path ([System.IO.Path]::GetTempPath()) "ztc_wf_codex_dryrun_$PID.toml"
    try {
        [System.IO.File]::WriteAllText($dryTmp, $updatedToml, $utf8NoBom)
        Assert-ValidTomlFile $VenvPython $dryTmp
    } finally {
        if (Test-Path -LiteralPath $dryTmp) {
            Remove-Item -LiteralPath $dryTmp -Force -ErrorAction SilentlyContinue
        }
    }
    Write-Host "[DryRun] Target Codex config: $ConfigPath (planned TOML validated with tomllib)" -ForegroundColor Yellow
    Write-Host "[DryRun] Would write/update the following TOML block:" -ForegroundColor Yellow
    Write-Host $ManagedBlock
    if (-not $SkipSkill) {
        Write-Host "`n[DryRun] Would install shared skill: $SkillSource -> $SkillDest" -ForegroundColor Yellow
    } else {
        Write-Host "`n[DryRun] Skill installation skipped (-SkipSkill)." -ForegroundColor Yellow
    }
    Write-Host "[DryRun] No changes made." -ForegroundColor Yellow
    exit 0
}

$configParent = Split-Path -Parent $ConfigPath
if ($configParent -and -not (Test-Path -LiteralPath $configParent)) {
    New-Item -ItemType Directory -Path $configParent -Force | Out-Null
}

$tmpConfig = "$ConfigPath.tmp.$PID"
$backupPath = $null
try {
    [System.IO.File]::WriteAllText($tmpConfig, $updatedToml, $utf8NoBom)
    # Mandatory pre-commit TOML validation: abort BEFORE backing up or replacing $ConfigPath.
    Assert-ValidTomlFile $VenvPython $tmpConfig

    if (Test-Path -LiteralPath $ConfigPath) {
        $ts = Get-Date -Format "yyyyMMdd-HHmmss"
        $backupPath = "$ConfigPath.bak_$ts"
        Copy-Item -LiteralPath $ConfigPath -Destination $backupPath -Force
    }

    Move-Item -LiteralPath $tmpConfig -Destination $ConfigPath -Force
} finally {
    if (Test-Path -LiteralPath $tmpConfig) {
        Remove-Item -LiteralPath $tmpConfig -Force -ErrorAction SilentlyContinue
    }
}

Write-Host "Updated Codex MCP config: $ConfigPath (validated with tomllib)" -ForegroundColor Green
if ($backupPath) {
    Write-Host "Backup saved to: $backupPath" -ForegroundColor Cyan
}

if (-not $SkipSkill) {
    if (-not (Test-Path -LiteralPath $SkillDir)) {
        New-Item -ItemType Directory -Path $SkillDir -Force | Out-Null
    }
    $skillContent = Get-Content -LiteralPath $SkillSource -Raw -Encoding UTF8
    $tmpSkill = "$SkillDest.tmp.$PID"
    try {
        [System.IO.File]::WriteAllText($tmpSkill, $skillContent, $utf8NoBom)
        Move-Item -LiteralPath $tmpSkill -Destination $SkillDest -Force
    } finally {
        if (Test-Path -LiteralPath $tmpSkill) {
            Remove-Item -LiteralPath $tmpSkill -Force -ErrorAction SilentlyContinue
        }
    }
    Write-Host "Installed shared Agent Skill: $SkillDest" -ForegroundColor Green
}

Write-Host "`nPost-install verification:" -ForegroundColor Cyan
Write-Host "  1. codex mcp get $ServerName --json"
Write-Host "  2. Restart Codex Desktop (or open a new Codex thread) and call wf_health_check"
