# REUSE-audit: can the 180 rendered frames (0-179) be reused in a longer film?

Read-only audit of `src\*.py` and `make.ps1`. Nothing was rendered or modified. Line numbers refer to the files as they are now.

## VERDICT: reuse is feasible — YES, but only with the changes below

Every old frame stays valid if all of the following hold:

1. The old frames keep their scene-frame index `i` (0-179). The index sets the Cycles seed, the wind phase and the sway/antenna sine phases.
2. The old track rows 0-179 are frozen byte-for-byte (copy `build\track.npz` to `build\track_old.npz` NOW) and the longer track is built by concatenation.
3. The scene build keeps the legacy random streams and the old clearing mask, and everything new is added with its own RNG and only for new frames.
4. `post.py` is re-run on the old frames with the new fade (the raw `r####.png` carry no fade).

Without change 3 the whole meadow would silently re-randomise, even if only one plant were removed (see 2.1).

---

## 1. How the frame number enters the picture

| Item | Evidence | Depends on frame? |
|---|---|---|
| Cycles seed | `bee_scene.py:439` `sc.cycles.seed = i * 7 + 1`. `use_animated_seed` is never set, so it stays at its default (False). | Yes, on the frame index `i`. Same `i` gives the same noise pattern. |
| Wind on meadow and grass | `bl.py:98` GN node `GeometryNodeInputSceneTime` ("Seconds") = scene frame / FPS. `sc.frame_set(i)` at `bee_scene.py:438`. Phase per instance `ph` at `bl.py:121`. | Yes, on absolute scene time `i/30`. |
| Hand-placed flower sway | `bee_scene.py:338` `tau = fr/FPS`. Per-root RNG `default_rng(100+j)` at `:341` (j = order in `s.roots`). | Yes, on `i/30`. Seeds follow the root order (hero, FLYBY, NEAR_HERO). |
| Antenna wobble | `bee_scene.py:143` `t = arange(NF)/FPS`. The sines at `:154-155` use absolute `t`. Touch weights come from `TR['touch']` times (`:147-151`). | Yes, on row index = time. |
| Wings | There is no wing geometry in the render. `TR['wing']` is used only by `audio.py` (`:50`). | No. |
| Tongue | `bee_scene.py:61` `DIPS` = absolute frames (136-153). | Yes, hard-coded absolute frames. |
| Legs | `body_frame` (`:208`) takes `i0,i1` = first and last frame with `land>.5` (130..154 now). Swing-in/out windows are in frames (`:247`). | Yes. A second landing in the new frames would change `i0/i1` and the mean thorax attitude, so every old leg pose would change. |
| Motion blur | Shutter .25, CENTER (`:92`), so it samples +-0.125 frame. F-curves are linear (`bl.py:147` interp=1) with CONSTANT extrapolation (`:153`). | Interior frames: the same, because linear keys between neighbouring frames give the same blur. Frames 0 and 179 differ slightly in blur, because the key beyond them is currently held constant. GN objects have motion blur off (`:90-91`). |
| Frame to track mapping | `bee_scene.py:116, 438` — every per-frame value is `TR[...][i]`, with `i` = scene frame = row. `NF = len(TR['eye'])` (`:9`). No offset exists. | One-to-one. `r####.png` name = `i`. |

### What changes if the old segment becomes frames 150-329

- The seed changes (`i*7+1`).
- The wind and sway phases change, because they use `i/30`.
- The antenna sines change.
- `DIPS` and the landing window no longer match the track.
- Every frame would be different, so the old render would be lost.

### Numbering that keeps the old frames valid

- **Post-roll (new content after).** New frames take indices 180... The old frames keep 0-179. Order in the film is simply 0..N.
- **Pre-roll (new content before).** Keep the scene frame numbers of the old frames. Give the new frames NEGATIVE scene frames -P..-1. Blender and the GN scene time handle negative frames, so the wind stays continuous across the join.
  - Add one constant `F0 = -P`. Row `k` has scene frame `F0 + k`.
  - Use it in `drive`/`animate` frame lists, in `t` at `:143`/`:338`, in `set(i)`, and in `render.py` (file name).
  - The file name needs a prefix, for example `n0001.png` for negative frames. `render.py:78,81`, `post.py:26`, `qc.py:43` and the mux pattern `make.ps1:45` all hard-code `r%04d` / `p%04d`.
  - `DIPS`, `i0/i1` and the legs must then be expressed in scene frames, not rows.
- **Cheaper alternative.** New frames after the old ones can get scene frames >= 180 and be cut into the film in any order with an explicit concat list. The cost is a wind jump at a cut where wind time is not continuous. Wind amplitude is small (2-3 deg), so this is mild.
- **Seed for negative frames.** `i*7+1` is negative. Use `abs(i)*7+1`, or `i*7+1+100000`, for the new frames only. Old frames must keep the exact old formula.

---

## 2. Scene build randomness

### 2.1 The meadow stream is fragile. One `g`, draws that depend on the keep count.

`bee_scene.py:351` `g = default_rng(W.SEED)`. One generator feeds ground, tall, sward, thatch, stalks, daisies, clover, redclover and buttercups in this fixed order.

Inside `put()` (`:367-371`):

- `ix = g.integers(0, n)` is drawn with the full length.
- The mask `keep = clear(...) & clear_hero(...)` is applied.
- The remaining draws use the FILTERED length: `g.normal(0, tilt, len(x))` twice, `euler_z(Zn, g)` (`:144`), `g.uniform(.7, 1.3, len(x))`.
- **If the keep mask changes by even one plant, every later draw in the whole build shifts.** All tilts, twists and wind amplitudes after that point change, and every later `jgrid` (positions), `flowers()` and `put()` as well. The meadow in the old frames would be a different meadow.

Two more things also change with the instance count:

- `bl.py:121` `ph = default_rng(n).uniform(...)` — the wind phase of a scatter object depends on its point count `n`.
- The `Object Info > Random` shader value (`mats.py:10,26,46,76,147`) depends on the instance index. Removing or reordering points re-randomises colours.

### 2.2 `clear()` depends on the track

`bee_scene.py:36-43`. `path_pts()` returns `TR['path']` (`:10, :33`). A longer or different track changes `keep`, so the stream shifts as above. In the current track `path` is 680 points, from t=-0.2 to 6.6.

### 2.3 Other things that would shift the stream

- Adding to `W.FLYBY` / `W.NEAR_HERO` (`world.py:20-22`).
  - These feed `hand_d` (`:69-72`), which is used in `lower()` (`:375`), in the stalks mask (`:380`) and in `flowers()` (`:391`). Counts change, so the stream shifts.
  - Seeds `20+j`, `40+j` (`:84-85`) are per index, which is fine.
  - Sway seeds `100+j` depend on the order of `s.roots`, so append new roots only at the END of the list.
- Changing `W.MEADOW` (`world.py:32`). It changes the grid, `n` at `:380`, `flowers()` n and the far masks (`:404,407`).
- `far()` uses its own `g = default_rng(SEED+1)` (`:400`). It draws in sequence, so adding code in the middle of `far()` shifts trees and hedges. Add new code AFTER it, with its own RNG.
- Everything else (`geo` templates, flowers, antennae) uses explicit seeds (`3, 11, 17, 20+j, 40+j, 100-950`) and is independent.

### 2.4 How to add the new objects without disturbing the old ones

Add them via a separate builder that runs after `s.far()` (`:88`). It must not touch the shared streams `g` (`:351`) or `default_rng(SEED+1)` (`:400`).

- **Second flower (1-3 m behind the start) and the hive (20-40 m).**
  - Put them in a NEW list, not in `W.FLYBY`. Build them with `s.flower(...)` appended at the end of `s.roots`.
  - Use a fresh seed range (e.g. 60+j) and sway seeds 200+j. Do not add them to `hand_d`.
  - The hive is a new mesh object with its own RNG.
  - Meadow plants may intersect the new flower. Remove or scale-to-zero the overlapping plants post-hoc, only in new-frame scenes.
- **More meadow.** Do not change `MEADOW`. Add a separate scatter patch (e.g. `default_rng(SEED+1000+k)`), for new frames only.
  - Note `core` is x -5..3.5, y -3..3.5. Behind the start (x < -5) the grass is the sparser outer field (spacing .17/.21 against .13/.16 in the core).
  - Fade the patch density out, to avoid a visible pop at the join.
- **Clearing the new path.**
  - Keep `clear()` on the frozen OLD path (store `path` as `path_old` in the track) so the legacy stream is bit-identical.
  - Then, for new-frame scenes only, remove plants near the new path AFTER all draws. Do it by setting their scale to 0 (keep the point array size and order), not by deleting. This keeps `n`, the `ph` seed and the Object-Info random values.
  - Env switch: `BEE_SEG=old` builds the legacy scene with no extras. `BEE_SEG=new` adds the extras.
  - Render the old frames with the same build as before. The new objects are behind the camera, but GI bounce could still change pixels slightly.

---

## 3. Non-determinism between runs

| Item | Evidence | Verdict |
|---|---|---|
| Seed | Fixed per frame (`:439`). Not animated. | Deterministic. |
| Adaptive sampling | `render.py:19` threshold .03, min samples 0. | Deterministic per pixel for a fixed seed and sample count. |
| OIDN denoise | `render.py:20` HIGH, prefilter ACCURATE, CPU. | Not bit-exact across CPUs and thread counts. Differences are tiny. Same machine, same threads: usually identical. |
| Threads | `:25` `FIXED`, = `BEE_THREADS` or all cores (x16 in the logs). | Cycles CPU is deterministic per pixel regardless of threads. OIDN can vary. Keep the same value. |
| Persistent data | `:24` `use_persistent_data = True`. | Frame order and process restarts (`BEE_LOT`, resume) should not matter. Verify with the control re-render in section 6. |
| `BEE_FAST=1` | `bee_scene.py:372, 374, 380, 404`: `sp=1.5`, thinner outer meadow, 20000 instead of 45000 far grass. | Different MEADOW, not random. The mode must be identical for old and new. The logs show `meadow instances: 29557` for both `quick-run.log` and `full-run.log`, so quick and full use the same mode. This is a free fingerprint to compare. |
| Quick vs full | 16 spp / 25% vs 64 spp / 100% | Different noise, same scene. Compare only like with like. |

Drift risks: a different Blender build or CPU, a different `BEE_LOOK` (`render.py:26`), or different `spp`/`pct` produce different pixels. Pin those.

---

## 4. post.py

- **Per frame.** It reads only `src` (frame `i`), the file `build\track.npz` (hard-coded at `post.py:5`, ignores `BEE_TRACK`) and `FADE[min(max(i,0), len(FADE)-1)]` (`:18`). The grain seed is `1000+i` (`:20`).
- **Neighbouring frames.** None.
- **Raw frames carry no fade.** No `fade` appears in `render.py`, `bee_scene.py` or `mats.py`. `set()` only applies `film_exposure = 2**ev` (`:439`). Check on `build\quick\frames`: mean r0000 = .53, r0005 = .53, r0030 = .47, r0179 = .62. Frame 0 is not dark.
- **Where the fade lives.** In `film.py:85` `fade = ss(0,.4,T)*(1-ss(5.6,6.0,T))`, applied only in post.
- **Changes needed for a longer track.**
  1. A new `fade` array of the new length (fade-in at film start, fade-out at film end only). Old frames 0-12 and ~160-179 are currently faded in their `p####.png`.
  2. `post.py:28` skips a frame if `p` is newer than `r` (mtime). The old `p####.png` would NOT be regenerated. Delete them, or add a `--force`.
  3. Support the pre-roll naming (`r[0-9]{4}` at `:26`) and `BEE_TRACK`.
  4. The index clip at `:18` is harmless.

---

## 5. Everything that assumes 180 frames / 6 s

**make.ps1**
- `:9-10` `ValidateRange(0,179)` for `$First` and `$Last`, and `$Last = 179` default.
- `:28` Quick forces `First=0; Last=179`.
- `:44-46` `$n = Last-First+1`, `-start_number First`, audio `-ss First/30`, `-frames:v n`, `-t n/30`, `-framerate 30`. `p%04d` needs a contiguous numbered sequence, so a reorder or negative frames need a concat list or renaming.
- `:41` always writes the single `build\audio.wav`.
- `:35` `film.py` regenerates `track.npz` (it overwrites the frozen rows unless changed).
- `:50` qc uses `$Mp4`/`$PO`.

**world.py**
- `:4` `FPS, NF = 30, 180`. `NF` is used only by `film.py`.
- `:26-28` `PATH_KEYS` up to t=6.5.

**film.py**
- `:10` `END = NF/FPS`, `T = arange(-.2, END+.6, 1/480)`.
- Keys up to 6.8 at `:34-37, 83-84, 88-89`.
- `:55-57, 60-62, 73-82` event times (landing, saccades, focus).
- `:85` `fade`.
- `:100` `tf = arange(NF)/FPS`. `:103` `path` sampled to END+.6.
- **Trap:** Pchip and the Gaussian smoothings (`.012-.12 s`) are non-local. Appending keys changes values near 5.7-6.0 (frames ~165-179) and beyond. That is why the old rows must be frozen.

**bee_scene.py**
- `:9` `NF = len(TR['eye'])` (OK).
- `:61` `DIPS`.
- `:208-209` `i0/i1` from `land`.
- `:312` prints for 180 (cosmetic).
- `:338` sway frames (OK).

**audio.py**
- `:8` `DUR = 6.0`, `NF = 180`, `N = SR*DUR`. `:47` `CubicSpline(FR, TR['eye'])` fails if the track is longer than `NF`.
- `:15-18` stand-in uses `NF`.
- `:52` `FADE = ss(0,.4,t)*(1-ss(5.6,6.0,t))`.
- `:112-120` `meadow()`: events at fixed times (`i = int(1.2*30)`, `ss(2.3,2.6,t)` for the passing bee, hopper `at0+2.9`).
- `:128-144` `flower()`: drinking at `(4.50,4.74),(4.77,5.0)`, `clip(...,1,NF-2)`.
- `:166` `core = (t>.5)&(t<5.5)` (loudness window).
- Sound is re-synthesised for the whole film. It does not need to be reused. Cheap.

**qc.py**
- `:6` `NFR, FPS = 180, 30`.
- `:29,31` frame count and duration = 6.000 s.
- `:38` `bad = ... not (float(s)<.25 or float(t)>=5.7)` (fade windows).
- `:54` `not (i<8 or i>171)`.
- `:98` spectrogram labels 0..6 s.
- `:85` contact sheet every 6th frame (fine).

---

## 6. Cheap verification recipe (run later, NOT now)

Pick old frames that exercise all parts: 0, 45, 100, 131, 150, 170, 179. Use the same `BEE_FAST` as `build\quick` (the logs show both quick and full use the same mode, count 29557). Point `BEE_TRACK` at the new longer track.

```powershell
cd <repo root>
# BEE_FAST must be the same as for build\quick (the quick log shows meadow instances: 29557)
# $env:BEE_FAST='1'
$env:BEE_TRACK = "$PWD\build\track_new.npz"
$bl = (Get-ChildItem 'C:\Program Files\Blender Foundation\*\blender.exe' | Sort-Object FullName -Descending | Select -First 1).FullName
& $bl -b --factory-startup -P src\render.py -- build\verify\frames 0,45,100,131,150,170,179 0 16 25
# (args: OUTDIR, FIRST-list, LAST placeholder, SPP=16, RESPCT=25; threads as before)
```

Control run (measures the noise floor): render frame 100 twice with the UNCHANGED scene and compare the two. This shows whether the build is bit-exact between runs.

```python
# .venv\Scripts\python.exe verify_cmp.py
import cv2, numpy as np, sys
OLD = r'build\quick\frames\r%04d.png'
NEW = r'build\verify\frames\r%04d.png'
for i in (0, 45, 100, 131, 150, 170, 179):
    a = cv2.imread(OLD % i, -1).astype(np.float64) / 65535
    b = cv2.imread(NEW % i, -1).astype(np.float64) / 65535
    d = np.abs(a - b); mse = (d ** 2).mean()
    psnr = 99.0 if mse < 1e-12 else 10 * np.log10(1 / mse)
    print(f'{i:3d}  max {d.max():.5f} ({d.max()*255:.2f}/255)  mean {d.mean():.2e}  '
          f'px>1/255 {100*(d.max(2) > 1/255).mean():.3f}%  PSNR {psnr:.1f} dB')
```

**What "identical" means**

- **Bit-exact** (max diff 0): the ideal. Expected on the same machine, threads and settings.
- **Practically identical:** PSNR >= 60 dB AND max abs diff <= 1/255 (0.0039).
- **Investigate:** PSNR between 45 and 60 dB, or a few pixels above 1/255 in one localised blob. This is typically a plant removed or added near the view, or an object seen in a GI bounce.
- **Different:** PSNR < 45 dB, or a global shift. This means the RNG stream moved (section 2.1) or the frame number mapping changed. The old frames cannot be reused.
- **Expected small differences at frames 0 and 179:** motion blur at the track ends (section 1). If the control run shows OIDN jitter, use the control result as the threshold.
- **Cheap fingerprint before any render:** the build log lines `@@   grass: N`, `sward`, `thatch`, `stalks`, `daisies`, `clover`, `redclover`, `buttercups`, and `@@ meadow instances: 29557 (0 removed within 15 cm ...)` must be the same in the `BEE_SEG=old` build as in `build\quick-run.log` (the same counts on lines 18-19 of `build\quick-run.log`).

---

## Required changes (checklist)

1. Copy `build\track.npz` to `build\track_old.npz` now. Build the new track by concatenating the frozen old rows 0-179 with new rows (new `fade`, `path_old`). Do not re-run `film.py` over the old rows.
2. Keep scene-frame numbers of the old frames. Post-roll = indices 180+. Pre-roll = negative scene frames via `F0`, a new filename scheme, and absolute scene-frame handling in `bee_scene.py`.
3. Keep `land>.5` only in the old frames. A new landing changes `i0/i1`.
4. `bee_scene.py:36-43` and `put()`: keep `clear()` on the old path. Apply the extra clearing for new frames after all draws, by scale = 0 (keep `n` and the order).
5. New flowers, hive and meadow patch: separate lists and RNGs, appended after `far()`. Do not touch `W.FLYBY`, `W.NEAR_HERO`, `W.MEADOW`, `W.SEED`. Add `BEE_SEG` to switch them off for old frames.
6. `post.py`: new fade, track from `BEE_TRACK`, force regeneration of the old `p####.png`, new file naming.
7. `make.ps1`: ranges, mux (concat list), audio length. `audio.py` and `qc.py`: all constants in section 5.
8. Verify with section 6 before committing to new renders. Check the meadow fingerprint first.
