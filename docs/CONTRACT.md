# Bee View — shared contract

A 6-second test film (180 frames, 30 fps, 960×540) of a meadow seen through the eyes of a honeybee, made only from code (no photos, scans, downloaded models, stock sounds or AI image/video), in the style of Squirrel View by Zambrini (MIT).

## Story
| t (s) | |
|---|---|
| 0.0–2.4 | Flying low over a sunlit meadow, weaving, scanning; two daisies flash past close by |
| 2.4–3.05 | Spots the hero daisy, turns and slows |
| 3.05–3.85 | Zig-zag hover in front of it, inspecting |
| 3.85–4.30 | Final approach and touchdown on the yellow disc |
| 4.30–5.15 | On the flower: antennae tap the florets, head dips twice to drink |
| 5.15–6.0 | Take-off, rises and turns out over the meadow toward the low sun; fade out |

## Folders
- `src/` code, `build/` everything generated (`build/track.npz`, `build/frames/r%04d.png`, `build/post/p%04d.png`, `build/audio.wav`), `bee_view.mp4` final.
- Venv Python: `.venv\Scripts\python.exe` in the repo (see README) (numpy scipy numba opencv OpenEXR scikit-image).
- Blender: Blender 5.3 (`C:\Program Files\Blender Foundation\Blender 5.3\blender.exe` by default; 5.3.1, CPU only: 16 threads, no usable GPU).

## `src/world.py`
Layout constants shared by all scripts (hero flower, hand-placed flowers, coarse path, sun, camera). numpy only.

## `build/track.npz` (written by `src/film.py`; all float64; i = frame, t = i / 30)
| key | shape | meaning |
|---|---|---|
| eye | (180,3) | camera (bee eye) world position |
| quat | (180,4) | camera world rotation, w-first; Blender camera convention (looks along local −Z, +Y up) |
| fwd, up | (180,3) | the same as unit vectors |
| foc | (180,) | focus distance, m |
| fst | (180,) | f-stop (starting value; the scene may scale it, see render.py) |
| ev | (180,) | exposure in stops: `scene.cycles.film_exposure = 2**ev` |
| antL, antR | (180,2) | antenna angles, rad: [0] lift (angle above the camera forward axis, toward camera +Y), [1] spread (angle out sideways, away from the centre line) |
| wing | (180,) | wing power 0..1 (1 flying, 0 wings folded) |
| speed | (180,) | eye speed, m/s |
| land | (180,) | 1 while standing on the flower |
| fade | (180,) | picture multiplier 0..1 (applied in post) |
| touch | (k,) | times (s) when an antenna tip touches the disc |
| path | (m,3) | dense eye path (every 10 ms), for keeping plants out of the way |
