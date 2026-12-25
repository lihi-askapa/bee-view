# Bee View: a honeybee's eye view, rendered entirely from code

**[עברית: README.he.md](README.he.md)** (the same guide in simple Hebrew)

[![Preview of the film: over the meadow, onto a daisy, home to the hive and in under the combs](docs/preview.webp)](https://github.com/lihi-askapa/bee-view/releases/tag/film-1.0)

**[Watch the finished film](https://github.com/lihi-askapa/bee-view/releases/tag/film-1.0)** (25 seconds, 1920x1080, with sound). The preview above is small, shortened and silent.

Bee View is a short film seen through the eyes of a honeybee: low flight over a sunlit meadow, a landing on a daisy,
the flight home, and a walk in through the slot of a beehive. **Everything is made by the code in `src/`**: no photos,
no scans, no downloaded 3D models, no stock sounds, and no AI image or video models. The meadow, the bee's own
legs and antennae, the hive, the combs, the sky and the sound track are all built by Python scripts (NumPy / SciPy for
the geometry and the sound, Blender 5.3 Cycles for the picture), then finished with Python post-processing, muxed with
ffmpeg and checked by an automated quality-control script.
The film was made with Claude Opus 5.5 and refined with Claude Opus 5.6.

There are three films. Each one is built on top of the previous one's frames, so the frames are only rendered once:

| Film | Script | Length | Frames | What happens |
|---|---|---|---|---|
| Part 1, the 6 s film | `make.ps1` | 6 s | 0-179 | Low flight, two daisies pass, the bee turns, brakes, lands on a daisy, drinks, takes off |
| Part 2, "The way home" | `make-long.ps1` | 16 s | 0-479 | Part 1, then the bee brakes, turns back, looks back at the daisy and flies home to the hive |
| Part 3, "Into the hive" | `make-hive.ps1` | 25 s | 0-749 | Part 2, then touchdown on the landing board, the walk, the guard bee, in through the slot, in under the combs, fade out |

The frames are rendered at 960x540. Parts 1 and 2 are also 960x540; part 3 (the 25 s film) is 1920x1080, an enlargement of the
960x540 render made by the finishing step, not a 1080p render. All are 30 fps, H.264 video with a 256 kbit/s AAC stereo sound track.

---

## 1. What you need

Windows 10 or 11 (64-bit). The scripts are PowerShell; everything was developed and tested on Windows 11 with
Windows PowerShell 5.1.

| Tool | Version | Install (in PowerShell) | Check |
|---|---|---|---|
| Git (only to clone) | any | `winget install --id Git.Git -e` | `git --version` |
| Python | 3.10 - 3.13 | `winget install --id Python.Python.3.12 -e` | `python --version` |
| Blender | **5.3** (tested with 5.3.1) | `winget install --id BlenderFoundation.Blender -e` (see the note below) | `& "C:\Program Files\Blender Foundation\Blender 5.3\blender.exe" --version` |
| ffmpeg | any recent | `winget install --id Gyan.FFmpeg -e` | `ffmpeg -version` |

Notes:

* **Close and re-open PowerShell** after installing, so the new programs are on the PATH.
* Blender: the scripts look for `C:\Program Files\Blender Foundation\*\blender.exe` and take the newest one. The
  pictures were made with 5.3.x; a different major version may render slightly different pictures or fail. If winget gives you another version,
  list versions with `winget show --id BlenderFoundation.Blender --versions`, or download 5.3 from blender.org. If Blender lives somewhere else, give the path with `-Blender`
  (see "Parameters").
* Python: if `python` opens the Microsoft Store, install Python with winget as above (or from python.org) and tick "Add to PATH".
* **No graphics card is needed.** Rendering uses Cycles on the CPU. Any modern multi-core CPU works; more cores = faster.
* **RAM:** 16 GB is a sensible minimum (the meadow has tens of thousands of plants); more is better.
* **Disk:** about **5 GB free** for the full 25 s film at full quality (about 750 16-bit PNG frames plus 750 finished
  frames plus audio and the mp4); about 1 GB for the quick version.
* Internet is only needed to install the programs and the Python packages. The code itself downloads nothing.

### How long does rendering take?

Time is the real cost of this project. On a 16-thread laptop CPU (no GPU), one **full-quality frame**
(960x540, 64 samples per pixel, OpenImageDenoise) took **about 85-160 seconds**. The three films together need about
750 frames to render, so a **full-quality run is roughly a day of continuous rendering** (the pieces: part 1 = 180 frames,
part 2 = 301 more, part 3 = 271 more). The finishing step of the 25 s film takes about 25 minutes (750 frames, 4 workers);
the track building, audio, ffmpeg, QC and the finishing of parts 1 and 2 take a few minutes each.

**Try it first in `-Quick` mode** (25 % size = 240x135, 16 samples): about **2-3 seconds per frame**, so a whole quick film takes
well under an hour. It looks small and noisy but shows the same film and runs all stages, so you find problems early.

Rendering is **resumable**: stop it any time (Ctrl+C or close the window) and start the same command again; finished frames are skipped.

---

## 2. Setup, step by step

Open **PowerShell** (not cmd).

```powershell
# 1. get the code
git clone https://github.com/lihi-askapa/bee-view.git bee-view     # or download the ZIP from GitHub and unzip it
cd bee-view                                                          # after a ZIP the folder is called bee-view-main

# 2. a private Python environment with the packages (numpy, scipy, opencv-python, pillow)
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# 3. put the frozen input tracks where the scripts expect them (creates build\)
powershell -ExecutionPolicy Bypass -File .\setup.ps1
```

`setup.ps1` copies the files from `tracks\` into `build\` and then reports whether it found Blender, ffmpeg and the
Python packages. Read its last lines: anything that says `NOT FOUND` must be fixed before you continue.
The folder path may contain spaces and non-English letters, but not `[`, `]` or `%`.

**PowerShell execution policy.** Windows normally blocks `.ps1` scripts ("running scripts is disabled on this
system"). That is why every command in this guide starts with `powershell -ExecutionPolicy Bypass -File ...`: it
allows the script for that one run only and changes no setting. (If you downloaded a ZIP, you may also need
`Get-ChildItem -Recurse | Unblock-File` once in the folder.)

The make scripts use `.venv\Scripts\python.exe` automatically when it exists, otherwise `python` from your PATH.
You can force one with `-Py <path to python.exe>`.

---

## 3. Quick start

All commands are run from the repository folder. `$ps` is only a shortcut to keep the lines short; type the long form
if you prefer.

### 3a. A first, quick film (about half an hour of rendering)

The films build on each other, so run them in order. `-Lite` is **required** for the quick/full part 1 because parts 2 and 3
were made on top of part 1 rendered with the lighter meadow (`BEE_FAST=1`); the make-long and make-hive scripts set that themselves.
If you skip a step, the next script stops at once and tells you which one to run first.

```powershell
# Part 1: 6 s, 240x135 (about 10 minutes). -> bee_view_quick.mp4
powershell -ExecutionPolicy Bypass -File .\make.ps1 -Quick -Lite

# Part 2: 16 s, reuses part 1's frames, renders 301 more. -> bee_view_long_quick.mp4
powershell -ExecutionPolicy Bypass -File .\make-long.ps1 -Quick

# Part 3: 25 s, reuses parts 1+2, renders 271 more. -> bee_view_hive_quick.mp4
powershell -ExecutionPolicy Bypass -File .\make-hive.ps1 -Quick
```

Each script prints every command it runs (`>> ...`) and ends with `done in N min`. The mp4 appears in the repository folder, the QC
report in `build\qc*\report.txt`. If you only want part 1, stop after the first command.

### 3b. The full-quality films (about a day)

Same order, without `-Quick`. All three scripts render with 64 samples per pixel by default (as the published film did);
`-Spp 64` below just makes that visible:

```powershell
powershell -ExecutionPolicy Bypass -File .\make.ps1 -Lite -Spp 64        # 180 frames, ~4-5 h  -> bee_view.mp4
powershell -ExecutionPolicy Bypass -File .\make-long.ps1                 # 301 frames          -> bee_view_long.mp4
powershell -ExecutionPolicy Bypass -File .\make-hive.ps1                 # 271 frames          -> bee_view_hive.mp4
```

To leave the PC alone while it works, you can run only the long stage first and finish the cheap stages later, for example
`make.ps1 -Lite -Spp 64 -Stage render`, and later `make.ps1 -Stage post`, `-Stage audio`, `-Stage mux`, `-Stage qc`.
If you only want the final 25 s film, `-Stage render` of part 1 and part 2 plus the complete `make-hive.ps1` is enough (the earlier mp4s are optional).

### 3c. Render just a few preview frames

Be careful: the render stage writes into `build\frames`, and **a frame that already exists is never rendered again**.
If you render a low-quality preview there, the full-quality run would later skip it. So for previews use the one-frame
"still" mode, which writes to a file of your choice. It needs the environment variables the make script would set:

```powershell
# a still of frame 560 of the 25 s film, 25 % size, 16 samples  -> build\preview\hive560.png
$env:BEE_FAST = '1'; $env:BEE_SEG = 'hive'; $env:BEE_TRACK = "$PWD\build\track_hive.npz"
$env:BEE_BLK_MAX = '0.05'; $env:BEE_MEAN_MIN = '0.004'
cd src
& "C:\Program Files\Blender Foundation\Blender 5.3\blender.exe" -b --factory-startup -P render.py -- still 560 build\preview\hive560.png 16 25
cd ..
Remove-Item Env:BEE_*                       # clean up the variables afterwards
```

For the 6 s film use `BEE_SEG` unset, `BEE_FAST` unset (or `1` for the lite meadow) and the default track; for the 16 s film use `BEE_SEG=new`
and `BEE_TRACK=...\build\track_long.npz`. (Output paths that are not absolute are relative to the repository folder.)
Arguments after `still`: frame number, output file, samples, size in percent.

Alternatively render a short range into the normal folder with the make script and delete the preview PNGs afterwards:
`make-hive.ps1 -Stage render -First 540 -Last 545 -Spp 16 -ResPct 25`, then remove `build\frames\r0540.png` ... `r0545.png`.

---

## 4. The pipeline and every parameter

Every make script runs the same stages, in this order:

| Stage | What it does | Needs |
|---|---|---|
| **track** (`film` in `make.ps1`) | Builds the "track": a `.npz` file with one row per frame: eye position, gaze, focus, exposure, antennae, wings, legs, fade. | Python |
| **render** | Blender Cycles renders `r####.png` (16-bit PNG, AgX tone mapping) into `build\frames`. Resumable. | Blender |
| **post** | Glare, colour fringe, vignette, fade and grain -> 8-bit `p####.png`. In `make-hive.ps1` it is the crisp finish, which also enlarges to 1920x1080 (see below). | Python |
| **audio** | Synthesises the sound track from the same track (wing buzz, wind, meadow, hive hum, footsteps, guard bee ...). | Python |
| **mux** | ffmpeg joins the frames and the sound into the mp4 (H.264 CRF 17, in `make-hive.ps1` CRF 20 by default; AAC 256k). | ffmpeg |
| **qc** | Automated checks of the finished mp4 and frames, writes `report.txt`. | Python, ffmpeg |

### Parameters (PowerShell switches of the make scripts)

| Parameter | In | Meaning |
|---|---|---|
| `-Stage <name>` | all three | `all` (default) or one of `track` (`film` in `make.ps1`), `render`, `post`, `audio`, `mux`, `qc`. |
| `-First <n>` / `-Last <n>` | all three | First and last frame to **render** (render stage only; mux and qc always use the whole film). Defaults: make.ps1 0-179; make-long.ps1 179-479; make-hive.ps1 479-749. In make.ps1 they also set the part of the film that is muxed. |
| `-Spp <n>` | all three | Maximum samples per pixel (adaptive sampling stops earlier where the picture is clean). `0` (default) = 64 (16 with `-Quick`). |
| `-ResPct <1-100>` | all three | Render resolution as a percentage of 960x540 (100 = full). `make-hive.ps1` then doubles it in the post stage. |
| `-Quick` | all three | Whole film at 25 % size and 16 samples, in `build\quick\...` (separate from the full-quality frames), output `bee_view_quick.mp4`, `bee_view_long_quick.mp4`, `bee_view_hive_quick.mp4`. QC runs with `--quick` (it expects the small frame size). The quick part 3 film is 480x270. |
| `-Lite` | `make.ps1` only | Lighter meadow (sets `BEE_FAST=1`): about a third faster. Parts 2 and 3 always use it, so part 1 must be rendered with `-Lite` if you want the three films to join seamlessly. |
| `-Py <path>` | all three | Python to use. Default: `.venv\Scripts\python.exe` in the repository if it exists, else `python` from PATH. |
| `-Blender <path>` | all three | Path to `blender.exe`. Default: the newest `C:\Program Files\Blender Foundation\*\blender.exe`. If Blender is elsewhere you **must** pass this. |
| `-AllowOld` | `make-long.ps1`, `make-hive.ps1` | Permit rendering frames below 179 (long) / 479 (hive). Normally refused, because those frames are the reused render of the earlier film. |
| `-NoForce` | `make-long.ps1`, `make-hive.ps1` | Post-process without `--force`: only frames not done yet. Only for resuming an interrupted post run. Normally all frames are finished again, because older frames carry the earlier film's fade-out. |
| `-Jobs <1-16>` | `make-hive.ps1` | Number of worker processes of the post stage. Default 4. |
| `-LiftInside <0-2>` | `make-hive.ps1` | How much the post stage brightens the inside of the hive, in exposure stops. Default 0.7, as in the published film. |
| `-Crf <0-40>` | `make-hive.ps1` | Video quality of the mp4 (x264 CRF): lower = better and a bigger file. Default 20. |

Examples:

```powershell
.\make-hive.ps1 -Stage render -First 600 -Last 700 -Spp 32 -ResPct 50      # part of the film, half size (see the warning in 3c: delete these frames afterwards)
.\make-hive.ps1 -Stage post                                                # only finish the frames again
.\make-hive.ps1 -Stage audio                                               # only the sound -> build\audio_hive.wav
.\make-hive.ps1 -Stage mux ; .\make-hive.ps1 -Stage qc
.\make-long.ps1 -Stage track                                               # rebuild build\track_long.npz
.\make.ps1 -Blender "D:\Apps\Blender 5.3\blender.exe" -Py C:\Python312\python.exe -Quick -Lite
```
(Prefix each with `powershell -ExecutionPolicy Bypass -File ` and the script path, as shown earlier.)

### The crisp finish of the 25 s film

`make-hive.ps1` finishes its frames with `post.py --crisp --up 2`: every 960x540 render is enlarged to 1920x1080 (it is
**not** rendered at 1080p, so no new detail appears), with less softening, gentle sharpening and local contrast, a weaker
colour fringe, less grain, and an exposure lift around the guard bee, the slot and the inside of the hive. All 750 frames
take about 25 minutes with 4 workers. `make.ps1` and `make-long.ps1` use the older, softer finish at 960x540.

The options of `post.py` (`make-hive.ps1` sets them for you):

| Option | Meaning |
|---|---|
| `--crisp` | The sharper finish. Without it `post.py` works as for parts 1 and 2. |
| `--up <n>` | Enlarge n times before finishing (2: 960x540 -> 1920x1080). Needs `--crisp`. |
| `--set name=value,...` | Change values of the finish, e.g. `lift_inside`, `grain`, `fringe` (the full list is `CRISP` in `post.py`). Needs `--crisp`. |
| `--jobs <n>` | Number of worker processes. |
| `--frames A-B` | Only these frames. |
| `--force` | Finish frames again even if they are already done. |

To try other values on a short range without touching the film's frames (after the frames were rendered):

```powershell
$env:BEE_TRACK = "$PWD\build\track_hive.npz"     # without it post.py reads the 6 s track
.\.venv\Scripts\python.exe -I src\post.py build\frames build\post_try --crisp --up 2 --jobs 4 --set lift_inside=0.7,grain=0.4 --frames 656-694
Remove-Item Env:BEE_TRACK
```

### Environment variables

Most are set by the make scripts. You set them yourself for single stills or to tune a render.

| Variable | Used by | Meaning |
|---|---|---|
| `BEE_THREADS` | render.py | Number of CPU threads Blender uses (default: all). Set e.g. `$env:BEE_THREADS = '12'` to keep the PC usable while rendering. |
| `BEE_FAST` | bee_scene.py | `1` = the "lite" (thinner) meadow outside the flight path. The make-long and make-hive scripts set it; `make.ps1 -Lite` sets it. |
| `BEE_SEG` | bee_scene.py | `old` (or unset) = the 6 s film's scene; `new` = the long film's extras (hive, entrance bees ...); `hive` = also part 3. Set by the make scripts. |
| `BEE_TRACK` | bee_scene, post, audio, qc | Track file to use. Default `build\track.npz`; make-long uses `build\track_long.npz`, make-hive `build\track_hive.npz`. Its length decides the film's length. |
| `BEE_BLK_MAX`, `BEE_MEAN_MIN` | render.py | Thresholds of the "is this frame sound?" check (fraction of exactly-black pixels, minimum mean brightness). make-hive.ps1 loosens them to `0.05` and `0.004` because the slot and the hive inside are dark on purpose. Defaults `2e-4` and `0.02`. |
| `BEE_LOT` | render.py | Maximum number of frames per Blender process (0 = all). With a limit the process exits with status 3 while frames remain, which a loop can use to restart Blender regularly. |
| `BEE_LOOK` | render.py | AgX look (default `Medium High Contrast`). Do not change it if you want frames to match the reused ones. |
| `BEE_PERSIST` | render.py | `1` (default) keeps scene data between frames (faster); `0` to rebuild each frame. |

---

## 5. What each source file does

| File | What it does |
|---|---|
| `src\world.py` | Shared layout and constants (units, sun, fisheye camera model, frame rate). Imported by every script. NumPy only. |
| `src\world_long.py` | Numbers shared by the 16 s film's scene, track and audio (hive position, track length 480). |
| `src\world_hive.py` | The same for part 3 (hive geometry, 750 rows, the walk, the slot). |
| `src\film.py` | Builds the 6 s track `track.npz` (path, gaze, focus, antennae, wings, landing). Frozen as `tracks\track_old.npz`. |
| `src\film_long.py` | Builds the 16 s track `track_long.npz` (copies the 180 old rows, adds the way home). |
| `src\film_hive.py` | Builds the 25 s track (`track_hive.npz` is its first version, `--v2` makes the final ending) and checks it. |
| `src\walk.py` | The walking rig's numbers and geometry (legs, antennae) shared by `film_hive.py` and the scene. |
| `src\geo.py` | Procedural meshes in NumPy: grass, daisies, clover, bees, hive parts. |
| `src\mats.py` | All shaders (procedural only: noise, voronoi, mesh attributes). |
| `src\bl.py` | Thin layer between NumPy meshes and Blender (mesh creation, node helpers, geometry-nodes instancer with wind, f-curves). |
| `src\bee_scene.py` | The Blender scene: meadow, sky, sun, the bee's own body parts seen from inside, hive, extras. Reads the track. |
| `src\hive_close.py` | Part 3: the hive entrance close-up and the opened lower box. |
| `src\hive_inside.py` | Part 3: the inside of the hive (combs, cells, bees on the combs). |
| `src\hive_guard.py` | Part 3: the hero guard bee that meets her on the landing board. |
| `src\render.py` | Runs inside Blender: Cycles settings, renders frames, checks each one, skips finished ones. |
| `src\post.py` | Glare, colour fringe, vignette, fade, grain: 16-bit renders -> 8-bit finished frames. With `--crisp` (the 25 s film): sharper, and optionally enlarged. |
| `src\audio.py` | Synthesises the whole sound track with NumPy (no samples) from the track. |
| `src\qc.py` | Quality control of the finished film (counts, black/frozen frames, flicker, loudness, spectrogram ...). |
| `tools\check_invisible.py` | Proof that everything added by the long film is invisible in the 180 reused frames (needs `build\long-test\extras_manifest.npz`, which a `BEE_SEG=new` scene build writes). |
| `make.ps1`, `make-long.ps1`, `make-hive.ps1` | The pipelines of the three films. |
| `tools\preflight.ps1` | Used by the make scripts: checks Blender, Python, the packages and ffmpeg before any work starts. |
| `setup.ps1` | Copies the frozen tracks into `build\` and checks the tools. |
| `tracks\*.npz` | The frozen input tracks (see section 7). |
| `docs\` | Design notes: STORYBOARD (part 1 shot by shot), STYLE, CONTRACT, PLAN-long (how part 2 reuses part 1), REUSE-audit. Some notes mention files of the author's working folder that are not in this repository. |

---

## 6. Outputs: where things go and how to read QC

Everything generated is under `build\` (ignored by git) or in the repository folder (the mp4 files).

| What | Where |
|---|---|
| Rendered frames (16-bit) | `build\frames\r0000.png` ... (quick: `build\quick\frames\`) |
| Finished frames (8-bit) | part 1 and 2: `build\post\p####.png`; part 3: `build\post_hive\p####.png` (quick: `build\quick\post\`, `build\quick\post_hive\`) |
| Sound | `build\audio.wav` (6 s), `build\audio_long.wav` (16 s), `build\audio_hive.wav` (25 s) |
| Films | `bee_view.mp4`, `bee_view_long.mp4`, `bee_view_hive.mp4` (quick: `..._quick.mp4`) in the repository folder |
| QC reports | `build\qc\`, `build\qc_long\`, `build\qc_hive\` (quick: `build\qc_long_quick\`, `build\qc_hive_quick\`): `report.txt`, `contact.png` (a sheet of sample frames), `spectrogram.png` |
| Tracks | `build\track*.npz` |

**Reading the QC report.** Each line starts with a verdict, and the last line is a summary such as `14 PASS, 3 WARN, 0 FAIL`:

* **PASS**: the check is fine (frame count and duration, no black or frozen frames, files readable, loudness near -16 LUFS, true peak below -1 dBTP, smooth joins at the points where the films were glued, ...).
* **WARN**: something to look at but not necessarily wrong. Typical and harmless: brightness jumps or block-change spikes where the camera makes a fast saccade or the picture goes into the dark; PSNR between mp4 and PNG slightly below 32 dB on very noisy frames (the encoder smooths grain). Open `contact.png` and the mp4 to judge.
* **FAIL**: a real problem (wrong frame count, black frames, a frozen section, broken audio, a bad join). `qc.py` then exits with code 1. Fix the cause (usually missing or damaged frames: re-render them), then run `-Stage post`, `mux`, `qc` again.

---

## 7. Why the tracks are frozen, and how to change things safely

A **track** is a table with one row per frame (eye position, gaze direction, focus distance, aperture, exposure, antenna and wing
state, fade, ...). The scene, the audio and the post-processing all read it, so it is the single source of truth for the motion.

Part 2 and 3 **reuse the already rendered frames** of the earlier film instead of rendering them again, because rendering is the expensive part.
For that to be legitimate, the earlier rows must stay **exactly** the same, and everything new that is added to the scene must be invisible to the old cameras.
That is why:

* `tracks\track_old.npz` (6 s), `track_long.npz` (16 s) and `track_hive.npz` (25 s) are shipped as **frozen** files. Do not "improve" them;
  `make.ps1` skips its `film` stage when `build\track_old.npz` exists, and the long and hive stages copy old rows from the earlier tracks.
* `tracks\track_hive_v1.npz` is the first 25 s version. The comb and bee placement inside the hive (`hive_inside.py`) is frozen on it, and the
  final track `track_hive.npz` (the "v2 ending", where she climbs up onto a comb) copies rows 0-689 from it.
  Note: running `film_hive.py` alone writes the *v1* content to `build\track_hive.npz`; the final one comes from `film_hive.py --v2` (written as `build\track_hive_v2.npz`, identical to `tracks\track_hive.npz`). `make-hive.ps1 -Stage track` runs both and keeps the final one.
* The track builders are deterministic: in a test, `film.py`, `film_long.py`, `film_hive.py` and `film_hive.py --v2` reproduced the shipped `.npz` files value-for-value (identical bytes).
  So the shipped files are there for safety and speed, not because they cannot be regenerated.
* `docs\PLAN-long.md` and `docs\REUSE-audit.md` explain the design and the checks in detail.

**To change something safely:**

1. Rendering is resumable and **never overwrites**: to redo a frame, delete its `build\frames\r####.png` (and the matching `p####.png`), then run the render stage again. To redo everything of one part, delete those frames.
2. **The motion blur is centred on the frame** (shutter .25): a change that affects frame N also changes how frames N-1 and N+1 look. Re-render the **edges**, one frame on each side of the changed range. That is also why `make-long.ps1` redoes frame 179 and `make-hive.ps1` redoes frame 479 (the scene there differs slightly from the previous film's, so the earlier frame is set aside and re-rendered).
3. A change to the **scene** (`bee_scene.py`, `geo.py`, `mats.py`, `world*.py`) that is visible in frames 0-178 breaks the reuse: those frames would no longer match a fresh render of the new scene. Check with `tools\check_invisible.py` and render a few old frames again to compare. A change that only touches the new part (frames 479+ in `hive_*.py`, `film_hive.py`) is safe if you re-render those frames.
4. Always use the same Blender version, the same `-Spp`, the same size and the same `BEE_FAST` for frames that will be shown together; otherwise the noise and the meadow differ and you will see jumps at the joins. The QC "join" lines check exactly that.
5. After changing frames, run `-Stage post` (it redoes all frames), `-Stage audio` if the track changed, then `-Stage mux` and `-Stage qc`.

**Reproducing the three films from nothing.** Frames 0-478 of the 25 s film are the reused renders of part 1 and part 2, which are not stored in the repository
(they are large; the same code regenerates them). A fresh clone therefore needs the chain: part 1's frames 0-179 (`make.ps1 -Lite -Spp 64`), then part 2's
frames 179-479 (`make-long.ps1`), then part 3's (`make-hive.ps1`), exactly as in section 3. Because Cycles noise can depend on the CPU, the Blender build
and the thread count, your pixels may not be bit-identical to the published film, but the scene, the motion and the look are the same.

---

## 8. Troubleshooting

* **"running scripts is disabled on this system"**: use `powershell -ExecutionPolicy Bypass -File .\script.ps1`, as in this guide.
* **`Blender not found ...`**: Blender is not where the scripts look. Install it, or pass `-Blender "D:\...\blender.exe"`.
* **`ffmpeg not found on PATH`**: install it (`winget install --id Gyan.FFmpeg -e`), then open a **new** PowerShell window. The audio, mux and qc stages need it.
* **`N reused frames ... are missing`**: the films are built on each other. Run the earlier scripts first (section 3).
* **`ModuleNotFoundError: No module named 'scipy'` (or cv2, PIL)**: the packages are not in the Python the script used. Run `.\.venv\Scripts\python.exe -m pip install -r requirements.txt` and make sure `.venv` exists, or pass `-Py`.
* **`missing ...\build\track_long.npz` / `track_hive.npz`**: run `setup.ps1` (it copies the tracks into `build\`).
* **`frames 0-178 are the reused 6 s render; pass -AllowOld ...`**: you asked to render below the allowed range. Render part 1 with `make.ps1` first; use `-AllowOld` only if you really want those frames re-rendered with the new scene.
* **`mux needs p0000-p0479 ...; missing N`**: some frames are not rendered or not finished yet. Run the earlier part's render stage, then `-Stage render`, `-Stage post` of this part.
* **The render check keeps deleting frames ("unsound: black holes" / "near-black frame")**: `render.py` checks every frame and renders an unsound one again (twice at most, then exits with status 4). Dark scenes can trip it legitimately: raise the limits, e.g. `$env:BEE_BLK_MAX = '0.05'; $env:BEE_MEAN_MIN = '0.004'` (make-hive.ps1 does this for you). Other reasons: out of memory (close other programs, lower `BEE_THREADS`), or "only N/M samples" after a crash.
* **The PC crashed or the window was closed during a render**: just run the same command again. Finished frames are kept; a half-written frame is only ever a `.part` file and is ignored.
* **The PC is unusable while rendering**: limit threads: `$env:BEE_THREADS = '10'` before starting. Fewer threads = longer render.
* **Very slow first frame**: normal. Blender builds the whole meadow (about half a minute) before the first picture, then keeps it for the next frames.
* **`blender` stops with "exit 3"**: only when you set `BEE_LOT`; it means frames remain, start it again.
* **Pictures look different from the published film**: check the Blender version (5.3.x), `-Spp`, `-ResPct`, and that part 1 was rendered with `-Lite`.

---

## 9. Licence

MIT. See [LICENSE](LICENSE). Copyright (c) 2026 Zambrini ([Squirrel View](https://github.com/Zambrini/squirrel-view-opus-5-6), on which this project is based) and (c) 2026 bee-view contributors.
