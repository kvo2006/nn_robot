#requires -Version 5.1
<#
.SYNOPSIS
    Phase 0 bootstrap: create a project-local .venv and install CUDA PyTorch.

.DESCRIPTION
    All caches and temp files stay inside the project. Torch is installed from
    the official CUDA wheel index (default cu132, matching the current driver),
    then the rest of requirements.in. A lock file is written into the project.

.EXAMPLE
    .\scripts\bootstrap.ps1
    .\scripts\bootstrap.ps1 -TorchIndex cu128
#>
[CmdletBinding()]
param(
    [string]$Python = '',
    [string]$TorchIndex = 'cu132'
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

$ProjectRoot = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $ProjectRoot

$TmpDir = Join-Path $ProjectRoot '.tmp'
$CacheDir = Join-Path $ProjectRoot '.cache'
foreach ($dir in @($TmpDir, $CacheDir,
        (Join-Path $CacheDir 'pip'),
        (Join-Path $CacheDir 'hf'),
        (Join-Path $CacheDir 'torch'))) {
    if (-not (Test-Path -LiteralPath $dir)) {
        New-Item -ItemType Directory -Path $dir -Force | Out-Null
    }
}
$env:TEMP = $TmpDir
$env:TMP = $TmpDir
$env:TMPDIR = $TmpDir
$env:PIP_CACHE_DIR = Join-Path $CacheDir 'pip'
$env:HF_HOME = Join-Path $CacheDir 'hf'
$env:TORCH_HOME = Join-Path $CacheDir 'torch'
$env:PYTHONUTF8 = '1'

if (-not $Python) {
    $candidates = @('py -3.14', 'py -3.13', 'py -3.12', 'python')
    foreach ($candidate in $candidates) {
        try {
            $parts = $candidate.Split(' ')
            $exe = $parts[0]
            $pre = @()
            if ($parts.Count -gt 1) { $pre = @($parts[1]) }
            & $exe @pre -c "import sys; assert sys.version_info >= (3, 11)" 2>$null
            if ($LASTEXITCODE -eq 0) { $Python = $candidate; break }
        } catch {
            continue
        }
    }
}
if (-not $Python) {
    throw 'Python >= 3.11 not found. Install Python or pass -Python <path>.'
}

$VenvDir = Join-Path $ProjectRoot '.venv'
if (-not (Test-Path -LiteralPath $VenvDir)) {
    Write-Host "Creating $VenvDir with $Python"
    $parts = $Python.Split(' ')
    $exe = $parts[0]
    $pre = @()
    if ($parts.Count -gt 1) { $pre = @($parts[1]) }
    & $exe @pre -m venv $VenvDir
    if ($LASTEXITCODE -ne 0) { throw 'venv creation failed' }
}

$VenvPython = Join-Path $VenvDir 'Scripts\python.exe'
if (-not (Test-Path -LiteralPath $VenvPython)) {
    throw "Missing $VenvPython"
}

Write-Host 'Upgrading pip ...'
& $VenvPython -m pip install --upgrade pip
if ($LASTEXITCODE -ne 0) { throw 'pip upgrade failed' }

Write-Host "Installing CUDA PyTorch from $TorchIndex ..."
& $VenvPython -m pip install --index-url "https://download.pytorch.org/whl/$TorchIndex" torch
if ($LASTEXITCODE -ne 0) {
    Write-Warning "CUDA wheel index '$TorchIndex' failed; try -TorchIndex cu128 or another index."
    throw 'torch installation failed'
}

Write-Host 'Installing remaining requirements ...'
& $VenvPython -m pip install -r (Join-Path $ProjectRoot 'requirements.in')
if ($LASTEXITCODE -ne 0) { throw 'requirements installation failed' }

Write-Host 'Writing requirements.lock.txt ...'
& $VenvPython -m pip freeze | Set-Content -LiteralPath (Join-Path $ProjectRoot 'requirements.lock.txt') -Encoding UTF8

Write-Host 'Running environment doctor ...'
& $VenvPython (Join-Path $ProjectRoot 'scripts\check_env.py') --strict
$code = $LASTEXITCODE
if ($code -eq 2) {
    Write-Error "Environment doctor found blocking errors (exit $code)."
    exit 2
}
# Exit 1 means warnings (e.g. MOEX TLS root, optional package); bootstrap itself succeeded.
Write-Host "bootstrap finished; environment warnings: $code"
exit 0
