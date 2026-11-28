#requires -Version 5.1
<#
.SYNOPSIS
    Project-local runner for nn_robot.

.DESCRIPTION
    Redirects TEMP/TMP and all caches into the project, adds src to PYTHONPATH,
    runs the given Python script/module, and tees console output into logs/console.
    Everything stays inside d:\Projects\nn_robot.

.EXAMPLE
    .\scripts\run.ps1 scripts\check_env.py
    .\scripts\run.ps1 -m nn_robot.cli --help
#>
[CmdletBinding()]
param(
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$CommandArgs
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

$ProjectRoot = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $ProjectRoot
$PythonPath = $env:NN_ROBOT_PYTHON

if (-not $CommandArgs -or $CommandArgs.Count -eq 0) {
    Write-Host 'Usage: .\scripts\run.ps1 <script.py| -m module> [args...]'
    exit 2
}

# --- project-local directories ------------------------------------------------
$TmpDir = Join-Path $ProjectRoot '.tmp'
$CacheDir = Join-Path $ProjectRoot '.cache'
$LogDir = Join-Path $ProjectRoot 'logs\console'
foreach ($dir in @($TmpDir, $CacheDir, $LogDir,
        (Join-Path $CacheDir 'hf'),
        (Join-Path $CacheDir 'torch'),
        (Join-Path $CacheDir 'matplotlib'),
        (Join-Path $CacheDir 'pip'))) {
    if (-not (Test-Path -LiteralPath $dir)) {
        New-Item -ItemType Directory -Path $dir -Force | Out-Null
    }
}

# --- environment: keep everything inside the project -------------------------
$env:TEMP = $TmpDir
$env:TMP = $TmpDir
$env:TMPDIR = $TmpDir
$env:HF_HOME = Join-Path $CacheDir 'hf'
$env:TORCH_HOME = Join-Path $CacheDir 'torch'
$env:XDG_CACHE_HOME = $CacheDir
$env:MPLCONFIGDIR = Join-Path $CacheDir 'matplotlib'
$env:PIP_CACHE_DIR = Join-Path $CacheDir 'pip'
$env:NUMBA_CACHE_DIR = Join-Path $CacheDir 'numba'
$env:TRITON_CACHE_DIR = Join-Path $CacheDir 'triton'
$env:PYTHONUTF8 = '1'
$CaBundle = Join-Path $ProjectRoot 'configs\certs\ca_bundle.pem'
if (Test-Path -LiteralPath $CaBundle) {
    $env:SSL_CERT_FILE = $CaBundle
    $env:REQUESTS_CA_BUNDLE = $CaBundle
}
# expandable_segments is not supported on Windows; enable only where supported.
if ([System.Environment]::OSVersion.Platform -ne [System.PlatformID]::Win32NT) {
    $env:PYTORCH_CUDA_ALLOC_CONF = 'expandable_segments:True'
}

$srcPath = Join-Path $ProjectRoot 'src'
if ($env:PYTHONPATH) {
    $env:PYTHONPATH = $srcPath + [IO.Path]::PathSeparator + $env:PYTHONPATH
} else {
    $env:PYTHONPATH = $srcPath
}

# --- interpreter --------------------------------------------------------------
$VenvPython = Join-Path $ProjectRoot '.venv\Scripts\python.exe'
if ($PythonPath) {
    $Python = $PythonPath
    Write-Warning "Diagnostic override: using NN_ROBOT_PYTHON='$Python'. Production runs must use .venv."
} elseif (Test-Path -LiteralPath $VenvPython) {
    $Python = $VenvPython
} else {
    Write-Error "Project .venv not found at $VenvPython. Run Phase 0 bootstrap: py -3.14 -m venv .venv"
    exit 2
}

# --- run + log ----------------------------------------------------------------
$stamp = Get-Date -Format 'yyyyMMdd_HHmmss'
$first = $CommandArgs[0]
$safe = ($first -replace '[^A-Za-z0-9_.-]', '_')
$logPath = Join-Path $LogDir ("{0}_{1}.log" -f $stamp, $safe)

Write-Host "project : $ProjectRoot"
Write-Host "python  : $Python"
Write-Host "temp    : $env:TEMP"
Write-Host "log     : $logPath"
Write-Host ('-' * 72)

$oldErrorAction = $ErrorActionPreference
$ErrorActionPreference = 'Continue'
& $Python @CommandArgs 2>&1 | Tee-Object -FilePath $logPath
$code = $LASTEXITCODE
$ErrorActionPreference = $oldErrorAction
if ($null -eq $code) { $code = 0 }
Write-Host ('-' * 72)
Write-Host "exit code: $code"
exit $code
