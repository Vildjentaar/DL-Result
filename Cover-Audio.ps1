<#
.SYNOPSIS
    Stage 1 only: Audio -> <stem>_metal_cover.mid + <stem>_vocals.wav (CUDA + auto CPU fallback).
.EXAMPLE
    .\Cover-Audio.ps1 "song.mp3"
.EXAMPLE
    powershell -ExecutionPolicy Bypass -File .\Cover-Audio.ps1 "song.mp3"
#>
param(
    [Parameter(Mandatory, Position = 0)][string]$AudioFile,
    [ValidateSet('metal', 'rock')][string]$Style = 'metal',
    [double]$Bpm = 0,
    [double]$Downbeat = -1,
    [int]$Bars = 0,
    [switch]$Cpu
)

$ErrorActionPreference = 'Stop'
$root   = $PSScriptRoot
$runner = Join-Path $root 'app\run_portable.py'

$embeddedPy = Join-Path $root 'python\python.exe'
$venvPy     = Join-Path $root '.venv\Scripts\python.exe'
if (Test-Path -LiteralPath $embeddedPy) {
    $py = $embeddedPy
    $env:PYTHONPATH       = ''
    $env:PYTHONHOME       = ''
    $env:PYTHONNOUSERSITE = '1'
} elseif (Test-Path -LiteralPath $venvPy) {
    $py = $venvPy
    $env:PYTHONPATH = Join-Path $root 'app\src'
} else {
    $sysPy = Get-Command python -ErrorAction SilentlyContinue
    if (-not $sysPy) { throw "No Python runtime found (checked python\python.exe, .venv\Scripts\python.exe, and PATH)." }
    $py = $sysPy.Source
    $env:PYTHONPATH = Join-Path $root 'app\src'
}

if (-not (Test-Path -LiteralPath $AudioFile)) { throw "Input audio not found: $AudioFile" }
$resolvedAudio = (Resolve-Path -LiteralPath $AudioFile).Path

if ($Cpu) {
    $env:CUDA_VISIBLE_DEVICES = '-1'
} else {
    $oldErr = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    & $py -c "import torch; assert torch.cuda.is_available(); t = torch.zeros(4, device='cuda') + 1.0; assert float(t.sum().item()) == 4.0" 2>$null
    $cudaOk = ($LASTEXITCODE -eq 0)
    $ErrorActionPreference = $oldErr
    if (-not $cudaOk) {
        $env:CUDA_VISIBLE_DEVICES = '-1'
    }
}

$argsList = @($runner, $resolvedAudio, '--style', $Style)
if ($Bpm -gt 0)      { $argsList += @('--bpm', "$Bpm") }
if ($Downbeat -ge 0) { $argsList += @('--downbeat', "$Downbeat") }
if ($Bars -gt 0)     { $argsList += @('--bars', "$Bars") }

& $py @argsList
if ($LASTEXITCODE -ne 0) {
    exit $LASTEXITCODE
}
