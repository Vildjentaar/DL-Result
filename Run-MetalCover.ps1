<#
.SYNOPSIS
    End-to-end offline Metal Cover generator: Input Audio -> ONLY Output Audio (.wav or .mp3).
.EXAMPLE
    .\Run-MetalCover.ps1 "song.mp3" "cover.wav"
.EXAMPLE
    .\Run-MetalCover.ps1 "song.mp3" "cover.mp3" -Style rock
.EXAMPLE
    powershell -ExecutionPolicy Bypass -File .\Run-MetalCover.ps1 "song.mp3" "cover.wav" -Cpu
#>
param(
    [Parameter(Mandatory, Position = 0)][string]$InputAudio,
    [Parameter(Mandatory, Position = 1)][string]$OutputAudio,
    [ValidateSet('metal', 'rock')][string]$Style = 'metal',
    [double]$Bpm = 0,
    [double]$Downbeat = -1,
    [int]$Bars = 0,
    [string]$Mp3Bitrate = '320k',
    [switch]$Cpu
)

$ErrorActionPreference = 'Stop'
$root   = $PSScriptRoot
$runner = Join-Path $root 'app\run_pipeline.py'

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

if (-not (Test-Path -LiteralPath $runner))     { throw "Pipeline script not found: $runner" }
if (-not (Test-Path -LiteralPath $InputAudio)) { throw "Input audio not found: $InputAudio" }

$resolvedInput = (Resolve-Path -LiteralPath $InputAudio).Path
if ([System.IO.Path]::IsPathRooted($OutputAudio)) {
    $resolvedOutput = [System.IO.Path]::GetFullPath($OutputAudio)
} else {
    $resolvedOutput = [System.IO.Path]::GetFullPath((Join-Path (Get-Location).ProviderPath $OutputAudio))
}

# Auto-detect working CUDA; fall back cleanly to CPU if unavailable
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

$argsList = @($runner, $resolvedInput, $resolvedOutput, '--style', $Style, '--mp3-bitrate', $Mp3Bitrate)
if ($Bpm -gt 0)      { $argsList += @('--bpm', "$Bpm") }
if ($Downbeat -ge 0) { $argsList += @('--downbeat', "$Downbeat") }
if ($Bars -gt 0)     { $argsList += @('--bars', "$Bars") }
if ($Cpu)            { $argsList += '--cpu' }

& $py @argsList
if ($LASTEXITCODE -ne 0) {
    exit $LASTEXITCODE
}
