<#
Bee View, the long film "The way home" (16 s = 480 frames; frames 0-179 are the reused 6 s render, 180-479 are new). make.ps1 stays as it is for the 6 s film.
  powershell -ExecutionPolicy Bypass -File .\make-long.ps1                      # everything: track, render 180..479, post, audio, mux, qc
  powershell -ExecutionPolicy Bypass -File .\make-long.ps1 -Stage render -First 300 -Last 305     # a few frames (render preview)
  powershell -ExecutionPolicy Bypass -File .\make-long.ps1 -Quick               # whole film at 25% / 16 spp in build\quick (reuses its r0000-r0179) -> bee_view_long_quick.mp4
Stages: track, render, post, audio, mux, qc (or all). Rendering is resumable (render.py skips finished frames, so 0-179 are never rendered again).
-First/-Last apply to the render stage only (default 180..479); mux and qc always use the whole film and stop with a message if frames are missing.
Sets BEE_FAST=1, BEE_TRACK=build\track_long.npz, BEE_SEG=new. Output: bee_view_long.mp4, build\audio_long.wav, QC report in build\qc_long (build\qc_long_quick with -Quick).
#>
param(
    [ValidateSet('all', 'track', 'render', 'post', 'audio', 'mux', 'qc')][string]$Stage = 'all',
    [ValidateRange(0, 479)][int]$First = 179,    # 179 is redone: its motion blur (shutter .25, centred) reaches toward frame 180, which the 6 s scene did not have (A/B 2026-12-23: 0-178 match, 179 does not)
    [ValidateRange(0, 479)][int]$Last = 479,
    [int]$Spp = 0,                                # 0 = 64 (16 with -Quick)
    [ValidateRange(1, 100)][int]$ResPct = 100,
    [string]$Py = $(if (Test-Path (Join-Path $PSScriptRoot '.venv\Scripts\python.exe')) { Join-Path $PSScriptRoot '.venv\Scripts\python.exe' } else { 'python' }),   # default: <repo>\.venv if it exists, else python from PATH
    [string]$Blender = '',
    [switch]$Quick,                              # whole film at 25% / 16 spp into build\quick, bee_view_long_quick.mp4
    [switch]$AllowOld,                           # permit rendering frames below 180 (normally never: they are the reused render)
    [switch]$NoForce                             # post without --force (only to resume an interrupted post run)
)
$ErrorActionPreference = 'Stop'
$NL = 480
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$Src = Join-Path $Root 'src'; $B = Join-Path $Root 'build'
$TrackLong = Join-Path $B 'track_long.npz'
$env:BEE_FAST = '1'; $env:BEE_TRACK = $TrackLong; $env:BEE_SEG = 'new'
if (-not $Blender) { $Blender = (Get-ChildItem 'C:\Program Files\Blender Foundation\*\blender.exe' | Sort-Object FullName -Descending | Select-Object -First 1).FullName }
. (Join-Path $Root 'tools\preflight.ps1')
if (-not (Test-Path (Join-Path $B 'track_old.npz'))) { throw 'missing build\track_old.npz: run setup.ps1 first (README section 2)' }
function Invoke-Step { param([string]$Exe, [string[]]$Arguments)
    Write-Host ">> $Exe $($Arguments -join ' ')"
    & $Exe @Arguments
    if ($LASTEXITCODE -ne 0) { throw "step failed ($LASTEXITCODE): $Exe $($Arguments -join ' ')" } }
function Test-Stage { param([string]$Name) return ($Stage -eq 'all' -or $Stage -eq $Name) }
if ($Quick) { $ResPct = 25; if ($Spp -le 0) { $Spp = 16 }; $W = Join-Path $B 'quick'; $Mp4 = Join-Path $Root 'bee_view_long_quick.mp4'; $QcDir = Join-Path $B 'qc_long_quick' }
else { if ($Spp -le 0) { $Spp = 64 }; $W = $B; $Mp4 = Join-Path $Root 'bee_view_long.mp4'; $QcDir = Join-Path $B 'qc_long' }
if ($First -gt $Last) { throw "-First $First is after -Last $Last" }
if ($First -lt 179 -and -not $AllowOld) { throw 'frames 0-178 are the reused 6 s render; pass -AllowOld only if you really mean to render them with the new scene' }
# the 6 s render's own r0179 (backed up in build\frames_old6) must not be skipped: set it aside once so render.py makes the long-scene one
$Old179 = Join-Path $W 'frames\r0179.png'; $Aside = Join-Path $W 'frames_r0179_6s.png'
if ($First -le 179 -and (Test-Stage 'render') -and (Test-Path $Old179) -and -not (Test-Path $Aside)) { Move-Item $Old179 $Aside; Write-Host ">> r0179: the 6 s version set aside as $Aside, rendering it again with the long scene" }
$FR = Join-Path $W 'frames'; $PO = Join-Path $W 'post'; $Wav = Join-Path $B 'audio_long.wav'
New-Item -ItemType Directory -Force $FR, $PO | Out-Null
function Get-Missing { param([string]$Dir, [string]$Prefix) $m = @(); for ($i = 0; $i -lt $NL; $i++) { if (-not (Test-Path (Join-Path $Dir ('{0}{1:0000}.png' -f $Prefix, $i)))) { $m += $i } }; return $m }
Push-Location $Src
try {
    $t0 = Get-Date
    # stop now, not after hours of rendering, if the reused frames of the 6 s film are not there
    if ($Stage -eq 'all') {
        $old = @(Get-Missing $FR 'r' | Where-Object { $_ -lt [Math]::Min($First, 179) })
        if ($old.Count -gt 0) { throw "$($old.Count) reused frames of the 6 s film are missing in $FR. Run  make.ps1 $(if ($Quick) { '-Quick ' })-Lite  first (README section 3), or use -Stage render to render only the new frames now." }
    }
    # 1. the long track: frozen old rows 0-179 + new rows (film_long.py); in 'all' only when missing, -Stage track always rebuilds it
    if ($Stage -eq 'track' -or ($Stage -eq 'all' -and -not (Test-Path $TrackLong))) { Invoke-Step $Py @('film_long.py', $B) } elseif (Test-Stage 'track') { Write-Host '>> track: exists (build\track_long.npz); -Stage track rebuilds it' }
    if (-not (Test-Path $TrackLong)) { throw "missing $TrackLong (run -Stage track)" }
    # 2. picture: only the new frames; render.py skips every r####.png that exists, so finished frames are never redone
    if (Test-Stage 'render') {
        if ($First -lt 179) { Write-Host 'WARNING: -AllowOld, rendering below frame 179' }
        Invoke-Step $Blender @('-b', '--factory-startup', '-P', 'render.py', '--', $FR, "$First", "$Last", "$Spp", "$ResPct")
    }
    # 3. finish every frame again (--force: the old p0168-p0179 carry the 6 s film's fade-out)
    if (Test-Stage 'post') { $pa = @('post.py', $FR, $PO); if (-not $NoForce) { $pa += '--force' }; Invoke-Step $Py $pa }
    # 4. sound for the whole length
    if (Test-Stage 'audio') { Invoke-Step $Py @('audio.py', $Wav) }
    # 5. film: all 480 frames from 0
    if (Test-Stage 'mux') {
        $miss = @(Get-Missing $PO 'p'); if ($miss.Count -gt 0) { throw "mux needs p0000-p0479 in $PO; missing $($miss.Count) (first: $($miss[0]))" }
        if (-not (Test-Path $Wav)) { throw "missing $Wav (run -Stage audio)" }
        Invoke-Step 'ffmpeg' @('-y', '-framerate', '30', '-start_number', '0', '-i', (Join-Path $PO 'p%04d.png'), '-i', $Wav,
            '-frames:v', "$NL", '-t', '16.000', '-vf', 'pad=ceil(iw/2)*2:ceil(ih/2)*2,scale=out_color_matrix=bt709:out_range=tv,format=yuv420p,setsar=1',
            '-c:v', 'libx264', '-preset', 'slow', '-crf', '17', '-profile:v', 'high', '-c:a', 'aac', '-b:a', '256k', '-movflags', '+faststart', $Mp4)
    }
    # 6. quality control: counts, black/frozen/flicker, the join at 175-185, PSNR, loudness, spectrogram, contact sheet -> $QcDir\report.txt
    if (Test-Stage 'qc') { $qa = @('qc.py', $Mp4, $PO, '--out', $QcDir); if ($Quick) { $qa += '--quick' }; Invoke-Step $Py $qa }
    Write-Host ("done in {0:0.0} min" -f ((Get-Date) - $t0).TotalMinutes)
} finally { Pop-Location }
