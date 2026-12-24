# Bee View — style guide for every agent

Read this, `CONTRACT.md` and `STORYBOARD.md` before touching the film. Numbers below are taken from the code (Dec 23, 2026); if you change one, update this page.

## Look
- **Photoreal macro, honeybee POV.** Nothing stylised: real daisies, grass, clover, haze. No visible bee body except antennae, front legs (landed) and proboscis (drinking).
- **Lens:** equisolid fisheye, 130° horizontal (`world.FISHEYE_FOV`), ≈152° diagonal, no black corners (`bee_scene.FISH_LENS` = 18 / (2 sin 32.5°) mm). Clip start 0.3 mm (`world.CLIP_START`).
- **Light:** late-afternoon sun at azimuth 150°, elevation 17° (`world.SUN_AZ/SUN_EL`), warm; Blender sky matched to it (`SKY_ROT = 90° − az`). The hero disc faces the bee (`HERO_N` ≈ (−0.40, 0.05, 0.92)) and must read warm and golden, never grey.
- **Tone:** AgX, look "Medium High Contrast" (`BEE_LOOK`), `EXPOSURE` 0, per-frame `film_exposure = 2**ev` (ev 0 in flight → −0.45 landed, so white petals never clip).
- **Palette:** fresh greens; white petals with a hint of warm; disc yellow-orange with greener closed buds in the centre; distant tree line blue-grey in haze; sky pale.
- **Depth of field:** aperture = `fst × FST_SCALE` (6). Flight f/5.6 → real ≈ 0.25 mm aperture; landed f/16 → ≈ 0.09 mm. Focus always lands on what the gaze meets: on the flower it is ray-cast to the florets (2.6–7.7 mm).
- **Motion blur:** `motion_blur_shutter = 0.25` (lowered from 0.5 after review: landing/take-off zoom blur was too strong). Fast moves stay readable; never smear the whole frame.
- **Post (`post.py`):** softening σ = 0.55 px × (width/960) → glare above 0.55 linear (radii 3/12/40 px, gains .30/.18/.10, warm tint) → lateral CA ±0.15 % × r² × 2.5 → vignette 28 % → fade^1.6 → grain 1.8 % mid-tone + 0.4 % floor. This is the finish of the 6 s and 16 s films (960×540, CRF 17).
- **Crisp finish (`post.py --crisp --up 2`, the 25 s film, `make-hive.ps1`):** softening σ 0.50 px in flight → 0.20 from the hive on (ramp over frames 490–560; source pixels at width 960) → 2× Lanczos enlargement to 1920×1080 → exposure lift (guard +1.0 stop, slot +2.4, inside the hive +0.7 as set by `make-hive.ps1`; `post.py` alone +0.4) → local contrast .12 → luminance unsharp mask .40 → .65 (radius 1.5 px, limited to ±.09) → the same glare and vignette, fade^1.6, fringe at 40 % and grain at 50 % of the amounts above. CRF 20.

## Realism rules (lessons from "Bee Documentary")
1. **Antennae** never look like hoses: sharp scape–flagellum elbow, ~10 annulated segments, fine sensory hairs, glossy dark cuticle; left ≠ right in pose and phase. In flight they are drawn `ANT_K` = 3× larger/farther so DOF doesn't erase them.
2. **No plush look:** sparse hair on legs/antennae, yellow-brown, not creamy.
3. **Feet on florets:** tarsi only on the disc's outer florets; eye height follows the footholds (eye 2.0–3.5 mm above floret tops while landed).
4. **Check joints in numbers,** not only by eye: print knee/tibia positions per frame; a jump > 0.5 mm between frames = IK flip = bug.
5. **Clearance:** no random plant within `CLEAR_R` = 5 cm of the eye path, nothing but hand-placed flowers within ~15 cm of the hero head.
6. **Short shutter for fast motion;** wings are never seen (POV), only heard.

## Sound rules (`audio.py`)
- Wing buzz ≈ 230 Hz fundamental, pitch rises with speed/turns, stops with a clack at touchdown (wing → 0 at 4.22–4.32 s), spins up from ≈120 Hz at take-off (5.08–5.16 s).
- All sources placed in the world and panned from the camera frame; distance lowpass.
- −16 LUFS integrated, true peak ≤ −2.6 dBTP before AAC (AAC adds ≈1 dB). Fades match the picture: in 0–0.4 s, out 5.6–6.0 s.

## Code rules
- **Code-only assets:** numpy meshes, Blender node shaders, synthesised sound. No downloads, HDRIs, photos, scans, add-ons, AI images.
- Layout constants live only in `src/world.py`; motion only in `build/track.npz` from `src/film.py` (format in `CONTRACT.md`). Ask the film owner before changing either.
- Python for non-Blender scripts: the repo's `.venv\Scripts\python.exe`. Blender 5.3.1, CPU only, 16 threads.
- **`build\frames` is for the final render only** (the progress bar counts `r####.png` there). Previews go to `build\preview\<name>\`, quick passes to `build\quick\`.
- Windows PowerShell 5.1: no `&&`, no ternary; pass Python snippets as files, not `-c` strings with quotes.
- Rendering must stay resumable (skip finished frames, write `.part` then rename) and must re-render bad frames (NaN, black, short samples).

## QC gates (`qc.py`, `make.ps1 -Stage qc`)
1. Previews of frames 45, 125, 150, 170 approved by the user before the final render.
2. Quick pass (`make.ps1 -Quick`, 25 %, 16 spp) watched end to end before the final render.
3. Final: 180 frames, 6.000 s; no black/frozen frames except the intended fades (frames 0–11 fade in, 168–179 fade out); no flicker spikes; MP4 vs PNG PSNR ≥ 32 dB; −16 LUFS, ≤ −1.0 dBTP after AAC; contact sheet and spectrogram looked at.
