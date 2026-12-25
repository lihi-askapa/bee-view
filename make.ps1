<#
Bee View: builds the film from nothing but the code in src\.
  powershell -ExecutionPolicy Bypass -File .\make.ps1                    # everything
  powershell -ExecutionPolicy Bypass -File .\make.ps1 -Stage render -First 120 -Last 130
Stages: film, render, post, audio, mux, qc (or all). -Quick = fast preview of the whole film in build\quick. Rendering is resumable: finished frames in build\frames are kept.
#>
param(
    [ValidateSet('all', 'film', 'render', 'post', 'audio', 'mux', 'qc')][string]$Stage = 'all',
    [ValidateRange(0, 179)][int]$First = 0,
    [ValidateRange(0, 179)][int]$Last = 179,
    [int]$Spp = 0,                                # 0 = 64 (16 with -Quick)
    [ValidateRange(1, 100)][int]$ResPct = 100,
    [string]$Py = $(if (Test-Path (Join-Path $PSScriptRoot '.venv\Scripts\python.exe')) { Join-Path $PSScriptRoot '.venv\Scripts\python.exe' } else { 'python' }),   # default: <repo>\.venv if it exists, else python from PATH
    [string]$Blender = '',
    [switch]$Quick,                              # whole film at 25% / 16 spp into build\quick, bee_view_quick.mp4
    [switch]$Lite                                # lighter meadow (BEE_FAST=1): about a third faster per frame
)
if ($Lite) { $env:BEE_FAST = '1' } else { Remove-Item Env:BEE_FAST -ErrorAction SilentlyContinue }
Remove-Item Env:BEE_TRACK, Env:BEE_SEG -ErrorAction SilentlyContinue   # left over from make-long / make-hive run in the same window
$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$Src = Join-Path $Root 'src'; $B = Join-Path $Root 'build'
if (-not $Blender) { $Blender = (Get-ChildItem 'C:\Program Files\Blender Foundation\*\blender.exe' | Sort-Object FullName -Descending | Select-Object -First 1).FullName }
. (Join-Path $Root 'tools\preflight.ps1')
function Invoke-Step { param([string]$Exe, [string[]]$Arguments)
    Write-Host ">> $Exe $($Arguments -join ' ')"
    & $Exe @Arguments
    if ($LASTEXITCODE -ne 0) { throw "step failed ($LASTEXITCODE): $Exe $($Arguments -join ' ')" } }
function Test-Stage { param([string]$Name) return ($Stage -eq 'all' -or $Stage -eq $Name) }
if ($Quick) { $ResPct = 25; if ($Spp -le 0) { $Spp = 16 }; $First = 0; $Last = 179; $W = Join-Path $B 'quick'; $Mp4 = Join-Path $Root 'bee_view_quick.mp4' } else { if ($Spp -le 0) { $Spp = 64 }; $W = $B; $Mp4 = Join-Path $Root 'bee_view.mp4' }
$FR = Join-Path $W 'frames'; $PO = Join-Path $W 'post'
New-Item -ItemType Directory -Force $FR, $PO | Out-Null
Push-Location $Src
try {
    $t0 = Get-Date
    # 1. the bee's 6 seconds: path, gaze, focus, antennae, wings
    # build\track_old.npz = the frozen 6 s track whose 180 rendered frames the long film reuses: never rebake it
    if (Test-Stage 'film') { if (Test-Path (Join-Path $B 'track_old.npz')) { Write-Host '>> film: skipped, track is frozen (build\track_old.npz)' } else { Invoke-Step $Py @('film.py', $B) } }
    # 2. picture: Blender Cycles on the CPU (long; can be stopped and resumed)
    if (Test-Stage 'render') { Invoke-Step $Blender @('-b', '--factory-startup', '-P', 'render.py', '--', $FR, "$First", "$Last", "$Spp", "$ResPct") }
    # 3. finish: glare, fringe, vignette, fade, grain
    if (Test-Stage 'post') { Invoke-Step $Py @('post.py', $FR, $PO) }
    # 4. sound, synthesised from the same track
    if (Test-Stage 'audio') { Invoke-Step $Py @('audio.py', (Join-Path $B 'audio.wav')) }
    # 5. film
    if (Test-Stage 'mux') {
        $n = $Last - $First + 1; $ss = '{0:0.000}' -f ($First / 30.0)
        Invoke-Step 'ffmpeg' @('-y', '-framerate', '30', '-start_number', "$First", '-i', (Join-Path $PO 'p%04d.png'), '-ss', $ss, '-i', (Join-Path $B 'audio.wav'),
            '-frames:v', "$n", '-t', ('{0:0.000}' -f ($n / 30.0)), '-vf', 'pad=ceil(iw/2)*2:ceil(ih/2)*2,scale=out_color_matrix=bt709:out_range=tv,format=yuv420p,setsar=1',
            '-c:v', 'libx264', '-preset', 'slow', '-crf', '17', '-profile:v', 'high', '-c:a', 'aac', '-b:a', '256k', '-movflags', '+faststart', $Mp4)
    }
    # 6. quality control: counts, black/frozen/flicker, PSNR vs post PNGs, loudness, spectrogram, contact sheet -> build\qc\report.txt
    if (Test-Stage 'qc') { $qa = @('qc.py', $Mp4, $PO); if ($Quick) { $qa += '--quick' }; Invoke-Step $Py $qa }
    Write-Host ("done in {0:0.0} min" -f ((Get-Date) - $t0).TotalMinutes)
} finally { Pop-Location }


