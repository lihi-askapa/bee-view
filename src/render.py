"""Render the bee's eye view.
  blender -b -P render.py -- OUTDIR FIRST LAST [SPP] [RESPCT]      -> OUTDIR/r%04d.png (16-bit PNG, AgX), finished frames are skipped (resumable);
                                                                     FIRST may be a list like 45,125,170 (LAST then ignored). OUTDIR: any folder,
                                                                     absolute or relative to the project (build\\quick). Each frame is checked
                                                                     (size, NaN/inf, black holes, near-black, samples, time); an unsound one is
                                                                     deleted and rendered again; exit 4 if one stays unsound.
  blender -b -P render.py -- still FRAME OUT.png [SPP] [RESPCT]    -> one preview still
SPP = max samples (adaptive sampling, default 96). RESPCT = resolution percentage (default 100 = 960x540).
Env: BEE_TRACK (track file, default build/track.npz), BEE_THREADS (default all), BEE_LOT (max frames per process, 0 = all; exit status 3 when more remain),
BEE_FAST=1 (lighter meadow for quick looks), BEE_LOOK (AgX look, default 'Medium High Contrast')."""
import sys, os, time, re
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bee_scene import *

def cycles(sc, spp=96, pct=100):
    r = sc.render; r.engine = 'CYCLES'; c = sc.cycles; c.device = 'CPU'
    try: bpy.context.preferences.addons['cycles'].preferences.compute_device_type = 'NONE'
    except Exception: pass
    c.samples = spp; c.use_adaptive_sampling = True; c.adaptive_threshold = .03; c.adaptive_min_samples = 0
    c.use_denoising = True; c.denoiser = 'OPENIMAGEDENOISE'; c.denoising_quality = 'HIGH'; c.denoising_prefilter = 'ACCURATE'; c.denoising_input_passes = 'RGB_ALBEDO_NORMAL'; c.denoising_use_gpu = False
    c.use_light_tree = False; c.max_bounces = 8; c.diffuse_bounces = 3; c.glossy_bounces = 2; c.transmission_bounces = 4; c.transparent_max_bounces = 16; c.volume_bounces = 0
    c.caustics_reflective = False; c.caustics_refractive = False; c.sample_clamp_indirect = 5.; c.blur_glossy = 1.
    sc.cycles_curves.shape = 'RIBBONS'
    r.resolution_x, r.resolution_y, r.resolution_percentage = W.W, W.H, max(1, min(100, int(pct))); r.use_persistent_data = os.environ.get('BEE_PERSIST', '1') == '1'; r.film_transparent = False
    th = int(os.environ.get('BEE_THREADS', '0') or 0); r.threads_mode = 'FIXED'; r.threads = th if th > 0 else (os.cpu_count() or 1)
    v = sc.view_settings; v.view_transform = 'AgX'; want = os.environ.get('BEE_LOOK', 'Medium High Contrast')
    for nm in ('AgX - ' + want, want):
        try: v.look = nm; break
        except TypeError: pass
    v.exposure = EXPOSURE; v.gamma = 1.
    f = r.image_settings
    if hasattr(f, 'media_type'): f.media_type = 'IMAGE'
    f.file_format = 'PNG'; f.color_mode = 'RGB'; f.color_depth = '16'; f.compression = 15; r.use_file_extension = False
    print(f'@@ cycles CPU x{r.threads}, max {spp} spp adaptive .03, {pct}% -> {W.W * pct // 100}x{W.H * pct // 100}, view {v.view_transform} / {v.look}', flush=True)

STATS = []
def _stats(*a):
    if a and isinstance(a[0], str): STATS.append(a[0])
bpy.app.handlers.render_stats.append(_stats)

def shot(B, i, path):
    B.set(i); tmp = path + '.part'; B.sc.render.filepath = tmp; STATS.clear(); t = time.time(); bpy.ops.render.render(write_still=True); dt = time.time() - t
    smp = [tuple(map(int, m.groups())) for m in (re.search(r'Sample (\d+)/(\d+)', x) for x in STATS) if m]
    return tmp, dt, (smp[-1] if smp else None)

def check(tmp, spp, pct, dt, smp, times):
    """Why a finished frame is unsound, or '' (after Squirrel View's hole() check): wrong size, NaN/inf, black holes, a near-black frame,
    far too few samples, or a render far quicker than the frames before it."""
    want = (W.W * pct // 100, W.H * pct // 100)
    try: im = bpy.data.images.load(tmp, check_existing=False)
    except Exception as e: return f'cannot read ({e})'
    try:
        if tuple(im.size) != want: return f'size {tuple(im.size)} != {want}'
        px = np.empty(im.size[0] * im.size[1] * im.channels, np.float32); im.pixels.foreach_get(px); rgb = px.reshape(-1, im.channels)[:, :3]
    finally: bpy.data.images.remove(im)
    if not np.isfinite(rgb).all(): return 'NaN/inf pixels'
    blk = float((rgb.max(1) <= 0).mean()); mean = float(rgb.mean())
    blk_max, mean_min = float(os.environ.get('BEE_BLK_MAX', '2e-4')), float(os.environ.get('BEE_MEAN_MIN', '.02'))   # make-hive.ps1 loosens both: the slot and the hive are dark on purpose
    if blk > blk_max: return f'black holes ({blk:.2%} of pixels exactly black)'
    if mean < mean_min: return f'near-black frame (mean {mean:.3f})'
    if smp and smp[0] < max(4, smp[1] // 4): return f'only {smp[0]}/{smp[1]} samples'
    if len(times) >= 3 and dt < .2 * float(np.median(times)): return f'too quick ({dt:.1f}s vs median {np.median(times):.1f}s)'
    return ''

def outdir(p):
    """OUTDIR may be absolute or relative to the project folder (e.g. build\\quick)."""
    return os.path.abspath(p if os.path.isabs(p) else os.path.join(ROOT, p))

if __name__ == '__main__':
    a = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []
    if not a: print(__doc__); sys.exit(1)
    still = a[0] == 'still'; fast = os.environ.get('BEE_FAST', '0') == '1'
    spp = int(a[3]) if len(a) > 3 else 96; pct = int(a[4]) if len(a) > 4 else 100
    B = Bee(fast); cycles(B.sc, spp, pct)
    if still:
        i = int(a[1]); out = outdir(a[2]); os.makedirs(os.path.dirname(out), exist_ok=True); tmp, dt, smp = shot(B, i, out); os.replace(tmp, out); print(f'@@ still {i} -> {out}  {dt:.1f}s', flush=True); sys.exit(0)
    out = outdir(a[0]); os.makedirs(out, exist_ok=True); lot = int(os.environ.get('BEE_LOT', '0') or 0)
    seq = [int(v) for v in a[1].split(',')] if ',' in a[1] else list(range(int(a[1]), int(a[2]) + 1))          # FIRST may be a list (LAST is then ignored but must be given)
    todo = [i for i in seq if not os.path.exists(f'{out}/r{i:04d}.png')]; run = todo[:lot] if lot > 0 else todo; t0 = time.time(); times, bad = [], []
    print(f'@@ out {out}: {len(seq) - len(todo)} done, {len(run)} to render now', flush=True)
    for n, i in enumerate(run, 1):
        path = f'{out}/r{i:04d}.png'
        for attempt in range(3):                                                    # an unsound frame is deleted and rendered again (twice at most)
            tmp, dt, smp = shot(B, i, path); why = check(tmp, spp, pct, dt, smp, times)
            if not why: os.replace(tmp, path); times.append(dt); break
            os.remove(tmp); print(f'@@ frame {i} unsound: {why} -> deleted' + (', rendering again' if attempt < 2 else ', giving up'), flush=True)
        else: bad.append(i)
        print(f'@@ frame {i} {dt:.1f}s {"" if smp is None else f"{smp[0]}/{smp[1]} spp "} {n}/{len(run)}  eta {(time.time() - t0) / n * (len(run) - n) / 60:.0f} min', flush=True)
    if bad: print(f'@@ frames still unsound (not written): {bad}', flush=True); sys.exit(4)
    sys.exit(3 if len(todo) > len(run) else 0)
