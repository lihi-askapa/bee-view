# Checks shared by make.ps1 / make-long.ps1 / make-hive.ps1: stop before any work, with a message that says what to do.
# Dot-sourced. Reads $Root and $Stage; turns $Blender and $Py into full paths (the stages run from src\).
if ($Root -match '[\[\]%]') { throw "The folder path contains [ ] or %, which the scripts cannot handle. Move the project to another folder: $Root" }
if ($Stage -in 'all', 'render') {
    $c = if ($Blender) { Get-Command $Blender -CommandType Application -ErrorAction SilentlyContinue }
    if (-not $c) { throw "Blender not found $(if ($Blender) { "at '$Blender'" } else { 'in C:\Program Files\Blender Foundation' }). Install Blender 5.3 (README section 1), or pass -Blender <full path to blender.exe>." }
    $Blender = @($c)[0].Source
}
if ($Stage -ne 'render') {
    $c = Get-Command $Py -CommandType Application -ErrorAction SilentlyContinue
    if (-not $c) { throw "Python not found ('$Py'). Create .venv and install the packages (README section 2), or pass -Py <full path to python.exe>." }
    $Py = @($c)[0].Source
    & $Py -I -c "import numpy, scipy, cv2, PIL"
    if ($LASTEXITCODE -ne 0) { throw "Python packages are missing in '$Py'. Create .venv and run  .\.venv\Scripts\python.exe -m pip install -r requirements.txt  (README section 2), or pass -Py." }
}
if ($Stage -in 'all', 'audio', 'mux', 'qc') {
    foreach ($t in 'ffmpeg', 'ffprobe') {
        if (-not (Get-Command $t -CommandType Application -ErrorAction SilentlyContinue)) { throw "$t not found on PATH. Install ffmpeg (winget install --id Gyan.FFmpeg -e), then open a NEW PowerShell window." }
    }
}
