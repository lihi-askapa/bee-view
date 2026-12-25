<#
Bee View part 3, "Into the hive" (25 s = 750 frames; frames 0-478 are the reused render of the 6 s / long film, 479-749 are new: touchdown on the landing board, the walk, the guard, through the slot, in under the combs, fade out). make.ps1 / make-long.ps1 stay as they are.
  powershell -ExecutionPolicy Bypass -File .\make-hive.ps1                      # everything: track, render 479..749, post, audio, mux, qc
  powershell -ExecutionPolicy Bypass -File .\make-hive.ps1 -Stage render -First 540 -Last 545     # a few frames (render preview)
  powershell -ExecutionPolicy Bypass -File .\make-hive.ps1 -Quick               # whole film at 25% / 16 spp in build\quick (reuses its r0000-r0478) -> bee_view_hive_quick.mp4
  powershell -ExecutionPolicy Bypass -File .\make-hive.ps1 -Stage audio         # sound only -> build\audio_hive.wav
Stages: track, render, post, audio, mux, qc (or all). Rendering is resumable (render.py skips finished frames, so 0-478 are never rendered again).
-First/-Last apply to the render stage only (default 479..749); mux and qc always use the whole film and stop with a message if frames are missing.
Sets BEE_FAST=1, BEE_TRACK=build\track_hive.npz, BEE_SEG=hive. Output: bee_view_hive.mp4, build\audio_hive.wav, finished frames in build\post_hive (build\quick\post_hive with -Quick; the long film's build\post is left alone), QC report in build\qc_hive (build\qc_hive_quick with -Quick).
Finish: post.py --crisp --up 2 makes the 1920x1080 picture from the 960x540 render (480x270 with -Quick); -Jobs = its worker processes, -LiftInside = exposure lift in stops inside the hive, -Crf = x264 quality.
Env BEE_THREADS limits the render threads (render.py reads it). The track comes from src\film_hive.py <build> (WP-A): built when missing, or always with -Stage track.
#>
param(
    [ValidateSet('all', 'track', 'render', 'post', 'audio', 'mux', 'qc')][string]$Stage = 'all',
    [ValidateRange(0, 749)][int]$First = 479,    # 479 is redone: its motion blur (shutter .25, centred) reaches toward frame 480, which the long scene did not have (same as r0179 in make-long)
    [ValidateRange(0, 749)][int]$Last = 749,
    [int]$Spp = 0,                                # 0 = 64 (16 with -Quick)
    [ValidateRange(1, 100)][int]$ResPct = 100,
    [string]$Py = $(if (Test-Path (Join-Path $PSScriptRoot '.venv\Scripts\python.exe')) { Join-Path $PSScriptRoot '.venv\Scripts\python.exe' } else { 'python' }),   # default: <repo>\.venv if it exists, else python from PATH
    [string]$Blender = '',
    [switch]$Quick,                              # whole film at 25% / 16 spp into build\quick, bee_view_hive_quick.mp4
    [switch]$AllowOld,                           # permit rendering frames below 479 (normally never: they are the reused render)
    [switch]$NoForce,                            # post without --force (only to resume an interrupted post run)
    [ValidateRange(1, 16)][int]$Jobs = 4,        # post: worker processes
    [ValidateRange(0.0, 2.0)][double]$LiftInside = 0.7,   # post: exposure lift in stops inside the hive after frame ~656 (CRISP lift_inside in post.py); 0.7 = the published film
    [ValidateRange(0, 40)][int]$Crf = 20         # mux: x264 quality, lower = better and bigger (the 25 s film at 1080p: 18 = ~70 MB, 20 = ~57 MB, 21 = ~50 MB)
)
$ErrorActionPreference = 'Stop'
$NL = 750
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$Src = Join-Path $Root 'src'; $B = Join-Path $Root 'build'
$TrackHive = Join-Path $B 'track_hive.npz'
$env:BEE_FAST = '1'; $env:BEE_TRACK = $TrackHive; $env:BEE_SEG = 'hive'
$env:BEE_BLK_MAX = '0.05'; $env:BEE_MEAN_MIN = '0.004'   # render.py's soundness check: the slot and the inside are dark on purpose (in the slot, before the eye adapts, the interior ahead is below one 8-bit step: up to ~1.6 % exactly-black pixels; linear mean ~0.01 inside)
if (-not $Blender) { $Blender = (Get-ChildItem 'C:\Program Files\Blender Foundation\*\blender.exe' | Sort-Object FullName -Descending | Select-Object -First 1).FullName }
. (Join-Path $Root 'tools\preflight.ps1')
foreach ($t in 'track_old.npz', 'track_long.npz', 'track_hive_v1.npz') { if (-not (Test-Path (Join-Path $B $t))) { throw "missing build\${t}: run setup.ps1 first (README section 2)" } }
function Invoke-Step { param([string]$Exe, [string[]]$Arguments)
    Write-Host ">> $Exe $($Arguments -join ' ')"
    & $Exe @Arguments
    if ($LASTEXITCODE -ne 0) { throw "step failed ($LASTEXITCODE): $Exe $($Arguments -join ' ')" } }
function Test-Stage { param([string]$Name) return ($Stage -eq 'all' -or $Stage -eq $Name) }
if ($Quick) { $ResPct = 25; if ($Spp -le 0) { $Spp = 16 }; $W = Join-Path $B 'quick'; $Mp4 = Join-Path $Root 'bee_view_hive_quick.mp4'; $QcDir = Join-Path $B 'qc_hive_quick' }
else { if ($Spp -le 0) { $Spp = 64 }; $W = $B; $Mp4 = Join-Path $Root 'bee_view_hive.mp4'; $QcDir = Join-Path $B 'qc_hive' }
if ($First -gt $Last) { throw "-First $First is after -Last $Last" }
if ($First -lt 479 -and -not $AllowOld) { throw 'frames 0-478 are the reused render of the 6 s / long film; pass -AllowOld only if you really mean to render them with the new scene' }
# the long film's own r0479 must not be skipped: set it aside once (in both frame folders) so render.py makes the part 3 one
if ($First -le 479 -and (Test-Stage 'render')) {
    foreach ($d in @($B, (Join-Path $B 'quick'))) {
        $Old = Join-Path $d 'frames\r0479.png'; $Aside = Join-Path $d 'frames_r0479_long.png'
        if ((Test-Path $Old) -and -not (Test-Path $Aside)) { Move-Item $Old $Aside; Write-Host ">> r0479 in ${d}: the long film's version set aside as $Aside, rendering it again with the new scene" }
    }
}
$FR = Join-Path $W 'frames'; $PO = Join-Path $W 'post_hive'; $Wav = Join-Path $B 'audio_hive.wav'
New-Item -ItemType Directory -Force $FR, $PO | Out-Null
function Get-Missing { param([string]$Dir, [string]$Prefix) $m = @(); for ($i = 0; $i -lt $NL; $i++) { if (-not (Test-Path (Join-Path $Dir ('{0}{1:0000}.png' -f $Prefix, $i)))) { $m += $i } }; return $m }
Push-Location $Src
try {
    $t0 = Get-Date
    # stop now, not after hours of rendering, if the reused frames of the earlier films are not there
    if ($Stage -eq 'all') {
        $old = @(Get-Missing $FR 'r' | Where-Object { $_ -lt [Math]::Min($First, 479) })
        if ($old.Count -gt 0) { $q = if ($Quick) { '-Quick ' }; throw "$($old.Count) reused frames of the earlier films are missing in $FR. Run  make.ps1 $q-Lite  and  make-long.ps1 $q first (README section 3), or use -Stage render to render only the new frames now." }
    }
    # 1. the track: rows 0-479 equal track_long, 480-749 are new (film_hive.py); in 'all' only when missing, -Stage track always rebuilds it
    if ($Stage -eq 'track' -or ($Stage -eq 'all' -and -not (Test-Path $TrackHive))) {
        $V2 = Join-Path $B 'track_hive_v2.npz'; Remove-Item -LiteralPath $V2 -ErrorAction SilentlyContinue
        Invoke-Step $Py @('film_hive.py', $B)          # writes the first ending (v1) into track_hive.npz ...
        Invoke-Step $Py @('film_hive.py', '--v2')      # ... and this builds the final ending, which replaces it
        if (-not (Test-Path $V2)) { Remove-Item -LiteralPath $TrackHive; throw 'film_hive.py --v2 did not write build\track_hive_v2.npz (see its checks above); run setup.ps1 to restore the shipped track' }
        Copy-Item $V2 $TrackHive -Force
    } elseif (Test-Stage 'track') { Write-Host '>> track: exists (build\track_hive.npz); -Stage track rebuilds it' }
    if (-not (Test-Path $TrackHive)) { throw "missing $TrackHive (run -Stage track)" }
    # 2. picture: only the new frames; render.py skips every r####.png that exists, so finished frames are never redone
    if (Test-Stage 'render') {
        if ($First -lt 479) { Write-Host 'WARNING: -AllowOld, rendering below frame 479' }
        Invoke-Step $Blender @('-b', '--factory-startup', '-P', 'render.py', '--', $FR, "$First", "$Last", "$Spp", "$ResPct")
    }
    # 3. finish every frame again (--force: the old frames carry the older films' fades)
    #    the crisp finish at twice the render size (960x540 -> 1920x1080); without these options post.py gives the older films' look
    if (Test-Stage 'post') { $pa = @('-I', 'post.py', $FR, $PO, '--crisp', '--up', '2', '--jobs', "$Jobs", '--set', ('lift_inside=' + $LiftInside.ToString([cultureinfo]::InvariantCulture))); if (-not $NoForce) { $pa += '--force' }; Invoke-Step $Py $pa }
    # 4. sound for the whole length (25 s)
    if (Test-Stage 'audio') { Invoke-Step $Py @('audio.py', $Wav) }
    # 5. film: all 750 frames from 0
    if (Test-Stage 'mux') {
        $miss = @(Get-Missing $PO 'p'); if ($miss.Count -gt 0) { throw "mux needs p0000-p0749 in $PO; missing $($miss.Count) (first: $($miss[0]))" }
        if (-not (Test-Path $Wav)) { throw "missing $Wav (run -Stage audio)" }
        Invoke-Step 'ffmpeg' @('-y', '-framerate', '30', '-start_number', '0', '-i', (Join-Path $PO 'p%04d.png'), '-i', $Wav,
            '-frames:v', "$NL", '-t', '25.000', '-vf', 'pad=ceil(iw/2)*2:ceil(ih/2)*2,scale=out_color_matrix=bt709:out_range=tv,format=yuv420p,setsar=1',
            '-c:v', 'libx264', '-preset', 'slow', '-crf', "$Crf", '-refs', '4', '-profile:v', 'high', '-c:a', 'aac', '-b:a', '256k', '-movflags', '+faststart', $Mp4)
    }
    # 6. quality control: counts, black/frozen/flicker, the joins at 175-185 and 475-485, the dark passage, PSNR, loudness, spectrogram, contact sheet -> $QcDir\report.txt
    if (Test-Stage 'qc') { $qa = @('qc.py', $Mp4, $PO, '--out', $QcDir); if ($Quick) { $qa += '--quick' }; Invoke-Step $Py $qa }
    Write-Host ("done in {0:0.0} min" -f ((Get-Date) - $t0).TotalMinutes)
} finally { Pop-Location }
