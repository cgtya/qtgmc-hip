<#
.SYNOPSIS
    qtgmc_hip VapourSynth plugin validation suite (VS-3) - Windows runner.

.DESCRIPTION
    PowerShell counterpart of tests/vs/run_vs_tests.sh: runs tests\vs\test_vs_plugin.py against a
    plugin DLL and the CLI in a temporary scratch directory that is always removed afterwards.

      powershell -ExecutionPolicy Bypass -File tests\vs\run_vs_tests.ps1 [-Plugin <qtgmc_hip.dll>] [-Cli <qtgmc-hip.exe>] [test_vs_plugin.py options]

    -Plugin  default: build\qtgmc_hip.dll, else build\Release\qtgmc_hip.dll
    -Cli     default: build\qtgmc-hip.exe, else build\Release\qtgmc-hip.exe
    Every other argument is passed through, e.g.  --bench  --only G1,G5  --clip <video>
    --weights <nnedi3_weights.bin>  --jobs <N>  --vspipe <vspipe.exe>  --altsearchpath

    Needs: python (3.10+) with numpy + vapoursynth (pip install vapoursynth numpy), vspipe on PATH (or
    --vspipe); ffmpeg is optional. The canonical cross-platform entry point stays
    `python tests\vs\test_vs_plugin.py`; this wrapper only adds artifact discovery and logging.
#>
[CmdletBinding(PositionalBinding = $false)]
param(
    [string]$Plugin,
    [string]$Cli,
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$Rest = @()
)

Set-StrictMode -Version Latest
# Errors are handled explicitly: with 'Stop', Windows PowerShell 5.1 turns any stderr line of a native
# command (python, vspipe) into a terminating error.
$ErrorActionPreference = 'Continue'

$repo = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path

function Find-Artifact([string]$Name) {
    foreach ($dir in @('build', 'build\Release')) {
        $candidate = Join-Path (Join-Path $repo $dir) $Name
        if (Test-Path -LiteralPath $candidate -PathType Leaf) { return $candidate }
    }
    return (Join-Path (Join-Path $repo 'build') $Name)
}

function Fail([string]$Message) {
    [Console]::Error.WriteLine("[FAIL] $Message")
    exit 1
}

if (-not $Plugin) { $Plugin = Find-Artifact 'qtgmc_hip.dll' }
if (-not $Cli)    { $Cli    = Find-Artifact 'qtgmc-hip.exe' }
if ($Rest.Count -gt 0 -and $Rest[0] -eq '--') { $Rest = @($Rest | Select-Object -Skip 1) }

if (-not (Test-Path -LiteralPath $Plugin -PathType Leaf)) {
    Fail "plugin not found: $Plugin (build it or pass -Plugin <path>)"
}
if (-not (Test-Path -LiteralPath $Cli -PathType Leaf)) {
    Fail "CLI not found: $Cli (pass -Cli <path>)"
}
$python = Get-Command python -ErrorAction SilentlyContinue
if (-not $python) { Fail 'python not found on PATH' }
& $python.Source -c 'import numpy, vapoursynth' 2>&1 | Out-Null
if ($LASTEXITCODE -ne 0) { Fail 'python modules numpy and vapoursynth are required (pip install vapoursynth numpy)' }
if (-not (Get-Command vspipe -ErrorAction SilentlyContinue) -and -not ($Rest | Where-Object { $_ -eq '--vspipe' -or $_ -like '--vspipe=*' })) {
    Fail 'vspipe not found on PATH (pass --vspipe <path>)'
}

$Plugin = (Resolve-Path -LiteralPath $Plugin).Path
$Cli = (Resolve-Path -LiteralPath $Cli).Path
$tempRoot = if ($env:TEMP) { $env:TEMP } else { [System.IO.Path]::GetTempPath() }
$work = Join-Path $tempRoot ('qtgmc_vs_tests.' + [guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Path $work -ErrorAction Stop | Out-Null
$timer = [System.Diagnostics.Stopwatch]::StartNew()
$rc = 1
try {
    Write-Host "=== qtgmc_hip VapourSynth tests: plugin $Plugin | CLI $Cli ==="
    # -B: no __pycache__ inside the source tree
    & $python.Source -B (Join-Path $PSScriptRoot 'test_vs_plugin.py') --plugin $Plugin --cli $Cli --workdir $work @Rest
    $rc = $LASTEXITCODE
    $secs = [int]$timer.Elapsed.TotalSeconds
    if ($rc -eq 0) {
        Write-Host "=== ALL VS TESTS PASSED ($secs s) ==="
    } else {
        [Console]::Error.WriteLine("=== VS TESTS FAILED (rc=$rc, $secs s) ===")
    }
}
finally {
    Remove-Item -LiteralPath $work -Recurse -Force -ErrorAction SilentlyContinue
}
exit $rc
