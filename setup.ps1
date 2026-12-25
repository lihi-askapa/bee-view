<#
Bee View, one-time setup: puts the frozen input tracks where the make scripts expect them.
  powershell -ExecutionPolicy Bypass -File .\setup.ps1          # copies tracks\*.npz into build\ (never overwrites a different existing file without -Force)
  powershell -ExecutionPolicy Bypass -File .\setup.ps1 -Force   # overwrite
build\track_old.npz        the frozen 6 s track (make.ps1 reads it as build\track.npz, make-long.ps1 / make-hive.ps1 read it as build\track_old.npz)
build\track.npz            identical copy of track_old.npz
build\track_long.npz       the frozen 16 s track
build\track_hive_v1.npz    the 25 s track, first version (hive_inside.py freezes the placement of the combs / bees on it)
build\track_hive.npz       the 25 s track, final version (v2 ending)
Also checks that Blender, ffmpeg and the Python packages are found, and prints what is missing.
#>
param([switch]$Force)
$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$B = Join-Path $Root 'build'; $T = Join-Path $Root 'tracks'
New-Item -ItemType Directory -Force $B | Out-Null
$map = [ordered]@{ 'track_old.npz' = @('track_old.npz', 'track.npz'); 'track_long.npz' = @('track_long.npz'); 'track_hive_v1.npz' = @('track_hive_v1.npz'); 'track_hive.npz' = @('track_hive.npz') }
foreach ($src in $map.Keys) {
    foreach ($dst in $map[$src]) {
        $s = Join-Path $T $src; $d = Join-Path $B $dst
        if (-not (Test-Path $s)) { throw "missing $s (is the download complete?)" }
        if ((Test-Path $d) -and -not $Force) {
            if ((Get-FileHash $s).Hash -eq (Get-FileHash $d).Hash) { Write-Host "ok      build\$dst (already there)" } else { Write-Host "SKIPPED build\$dst exists and differs (use -Force to overwrite)" }
        } else { Copy-Item $s $d -Force; Write-Host "copied  build\$dst" }
    }
}
Write-Host ''
$bl = Get-ChildItem 'C:\Program Files\Blender Foundation\*\blender.exe' -ErrorAction SilentlyContinue | Sort-Object FullName -Descending | Select-Object -First 1
if ($bl) { Write-Host "Blender: $($bl.FullName)" } else { Write-Host 'Blender: NOT FOUND in C:\Program Files\Blender Foundation (install it, or pass -Blender <path to blender.exe> to the make scripts)' }
if (Get-Command ffmpeg -ErrorAction SilentlyContinue) { Write-Host 'ffmpeg:  found' } else { Write-Host 'ffmpeg:  NOT FOUND on PATH (needed for the audio, mux and qc stages; open a new terminal after installing)' }
$py = Join-Path $Root '.venv\Scripts\python.exe'; if (-not (Test-Path $py)) { $c = Get-Command python -ErrorAction SilentlyContinue; $py = if ($c) { $c.Source } else { $null } }
if ($py) {
    Write-Host "Python:  $py"
    & $py -c "import numpy, scipy, cv2, PIL; print('packages: numpy', numpy.__version__, '| scipy', scipy.__version__, '| opencv', cv2.__version__, '| pillow', PIL.__version__)"
    if ($LASTEXITCODE -ne 0) { Write-Host 'Python packages NOT FOUND: run  python -m venv .venv  and then  .\.venv\Scripts\python.exe -m pip install -r requirements.txt' }
} else { Write-Host 'Python:  NOT FOUND (install it, then open a new terminal: README section 1)' }
Write-Host "`nSetup done. Fix anything marked NOT FOUND above, then see README.md, 'Quick start'."