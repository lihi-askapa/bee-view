"""python post.py INDIR OUTDIR [--force] [--frames A-B] [--jobs N] [--crisp [--up N] [--set name=value,name=value]]
Rendered 16-bit PNGs (already AgX tone-mapped by Blender) -> finished 8-bit frames: a very light softening, glare around highlights, a little colour fringe toward the edge
of the fisheye, vignette, the fade from the track, and fine grain that changes every frame.
Track: env BEE_TRACK (default ../build/track.npz); the frame count is the track's length (6 s film: 180, long film: 480).
--force: regenerate every p####.png even when it is newer than its r####.png (needed once for the long film: the old p0168-p0179 carry the old fade-out).
--crisp: the sharper finish of the 25 s film (crisp() and its values CRISP below): less softening, luminance sharpening, light local contrast, a weaker fringe, less grain, and an
exposure lift over the guard, the slot and the inside of the hive. Without --crisp the output is byte for byte what it always was (make.ps1 and make-long.ps1 rely on that).
--up N: with --crisp, enlarge N times before finishing (2: 960x540 -> 1920x1080). --set: override values of CRISP, e.g. --set lift_inside=0.8,grain=0.4
--frames A-B: only these frames. --jobs N: N worker processes, one thread each."""
import sys, os, glob, subprocess, numpy as np, cv2
HERE = os.path.dirname(os.path.abspath(__file__)); TRACK = os.environ.get('BEE_TRACK') or HERE + '/../build/track.npz'
TR = dict(np.load(TRACK)); FADE = TR['fade']; NFR = len(FADE)
OLD_N = 479                                                                          # part 3 (track of 750 rows): frames 479.. are the new scene
EV = np.asarray(TR['ev'], np.float32) if NFR >= 750 and 'ev' in TR else None         # its eye adaptation raises 'ev' by ~5 stops inside the hive; the 6 s and long films are untouched (EV None)

def imread(p, flags): return cv2.imdecode(np.fromfile(p, np.uint8), flags)          # cv2.imread / imwrite cannot open non-ASCII paths on Windows
def imwrite(p, a): cv2.imencode('.png', a)[1].tofile(p)

def frame(src, dst, i):
    a = imread(src, cv2.IMREAD_UNCHANGED)[..., :3][..., ::-1].astype(np.float32) / 65535.; h, w = a.shape[:2]
    a = cv2.GaussianBlur(a, (0, 0), .55 * max(w, h) / 960.)                    # very light softening to take the CG edge off
    lin = a ** 2.2                                                                    # back to roughly linear light for the glare
    hi = np.clip(lin - .55, 0, None); s = max(w, h) / 960.
    glare = sum(cv2.GaussianBlur(hi, (0, 0), r * s) * g for r, g in ((3, .30), (12, .18), (40, .10)))
    lin = lin + glare * np.array([1.0, .93, .80], np.float32)
    y, x = np.mgrid[0:h, 0:w].astype(np.float32); cx, cy = (w - 1) / 2, (h - 1) / 2; rx, ry = (x - cx) / (w / 2), (y - cy) / (w / 2); r2 = rx * rx + ry * ry
    for c, k in ((0, 1.0015), (2, .9985)):                                           # lateral chromatic aberration: red out, blue in
        mx = cx + (x - cx) * (1 + (k - 1) * r2 * 2.5); my = cy + (y - cy) * (1 + (k - 1) * r2 * 2.5); lin[..., c] = cv2.remap(np.ascontiguousarray(lin[..., c]), mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    lin *= (1 - .28 * np.clip(r2 / 1.1, 0, 1) ** 1.3)[..., None]                     # vignette
    lin *= float(FADE[min(max(i, 0), len(FADE) - 1)]) ** 1.6
    o = np.clip(lin, 0, 1) ** (1 / 2.2)
    g = np.random.default_rng(1000 + i); n = cv2.GaussianBlur(g.normal(0, 1, (h, w)).astype(np.float32), (0, 0), .7 * s)
    if EV is None or i < OLD_N: o = o + n[..., None] * (.018 * (1 - o) * np.sqrt(np.clip(o, 0, 1)) + .004)        # grain, strongest in the mid-tones
    else:                                                                              # part 3 inside the hive: the picture is brightened by up to ~5 stops and already carries more noise; the grain eases off with the ev (-35 % at +5 stops) so it does not read as snow
        gk = 1 - .35 * float(np.clip((EV[min(i, len(EV) - 1)] - EV[OLD_N - 1]) / 5., 0, 1)); o = o + n[..., None] * (.018 * (1 - o) * np.sqrt(np.clip(o, 0, 1)) + .004) * gk
    imwrite(dst, (np.clip(o, 0, 1) * 255 + .5).astype(np.uint8)[..., ::-1])

# ---------------------------------------------------------------- the crisp finish (--crisp)
CRISP = dict(
    soft_fly=.50, soft_hive=.20,       # softening in source pixels (was .55): the finest scale of the grass is what shimmers, so a little stays in the meadow and flight; from the hive on almost none
    sharp_fly=.40, sharp_hive=.65,       # unsharp mask on luminance: meadow and flight / from the hive on; both pairs ramp over SHARP_RAMP
    radius=1.5,                          # its radius, px at 960: wider than the scale that shimmers
    local=.12,                         # local contrast on luminance, radius 22 px at 960
    fringe=.40, grain=.50,               # share of the old colour fringe / of the old grain (same look at every --up)
    lift_pale=.30,                       # per stop of lift: how much colour the highlights lose where the lift compresses them
    lift_guard=1.00,                     # exposure lift in stops: landing board and guard
    lift_slot=2.40,                    # ... the darkest part, going through the slot (~618-628)
    lift_inside=.70)                     # ... inside the hive after ~656 (needs the dark antennae of hive_inside.py: the older pale ones look worse above .4)
SHARP_RAMP = (490, 560)                  # frames: the last grass leaves the picture around 530
def lift_keys(P): return ((528, 0.), (574, P['lift_guard']), (598, P['lift_guard']), (618, P['lift_slot']), (628, P['lift_slot']), (656, P['lift_inside']), (694, P['lift_inside']), (716, 0.))   # (frame, stops); smoothstep in between
def ss(a, b, x): t = min(max((x - a) / (b - a), 0.), 1.); return t * t * (3 - 2 * t)
def lift(i, P):
    """Exposure lift in stops at frame i; 0 for the shorter films (their tracks have no hive interior)."""
    K = lift_keys(P)
    if NFR < 750 or i <= K[0][0] or i >= K[-1][0]: return 0.
    k = max(j for j in range(len(K)) if K[j][0] <= i); (a, v), (b, w) = K[k], K[k + 1]; return v + (w - v) * ss(a, b, i)

LUM = np.array([.2126, .7152, .0722], np.float32)
def crisp(src, dst, i, P, up=1):
    """frame() with less softening, on an (optionally enlarged) frame, plus lift, local contrast and sharpening. All radii scale with the width."""
    a = imread(src, cv2.IMREAD_UNCHANGED)[..., :3][..., ::-1].astype(np.float32) / 65535.; r = ss(*SHARP_RAMP, i); mix = lambda n: P[n + '_fly'] + (P[n + '_hive'] - P[n + '_fly']) * r
    if mix('soft') > 0: a = cv2.GaussianBlur(a, (0, 0), mix('soft') * max(a.shape[:2]) / 960.)
    if up > 1: a = np.clip(cv2.resize(a, None, fx=up, fy=up, interpolation=cv2.INTER_LANCZOS4), 0, 1)
    h, w = a.shape[:2]; s = max(w, h) / 960.; e = lift(i, P)
    if e > 0:                                                                        # gain g with a shoulder that keeps white at white and is exactly the identity at g = 1, so the lift starts and ends without a step
        g = 2. ** e; l = a ** 2.2; y0 = l @ LUM; l = g * l / (1 + (g - 1) * l); y = l @ LUM
        f = min(P['lift_pale'] * e, 1.) * (1 - y / np.maximum(g * y0, 1e-6))[..., None]; a = np.clip(l + f * (y[..., None] - l), 0, 1) ** (1 / 2.2)     # what the shoulder holds back also loses colour, or the pollen crumbs turn neon yellow
    y = a @ LUM; b = cv2.GaussianBlur(y, (0, 0), 22 * s); a = np.clip(a * ((y + P['local'] * (y - b) * 4 * y * (1 - y)) / np.maximum(y, 1e-3))[..., None], 0, 1)
    y = a @ LUM; d = y - cv2.GaussianBlur(y, (0, 0), P['radius'] * s); a = a + (.09 * np.tanh(mix('sharp') * d / .09))[..., None]                                 # limited to +-.09 so hard edges get no halo
    lin = np.clip(a, 0, 1) ** 2.2; hi = np.clip(lin - .55, 0, None)
    lin = lin + sum(cv2.GaussianBlur(hi, (0, 0), r * s) * v for r, v in ((3, .30), (12, .18), (40, .10))) * np.array([1.0, .93, .80], np.float32)
    y, x = np.mgrid[0:h, 0:w].astype(np.float32); cx, cy = (w - 1) / 2, (h - 1) / 2; rx, ry = (x - cx) / (w / 2), (y - cy) / (w / 2); r2 = rx * rx + ry * ry
    for c, k in ((0, .0015 * P['fringe']), (2, -.0015 * P['fringe'])):
        q = 1 + k * r2 * 2.5; lin[..., c] = cv2.remap(np.ascontiguousarray(lin[..., c]), cx + (x - cx) * q, cy + (y - cy) * q, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)
    lin = np.clip(lin, 0, None) * (1 - .28 * np.clip(r2 / 1.1, 0, 1) ** 1.3)[..., None] * float(FADE[min(max(i, 0), len(FADE) - 1)]) ** 1.6
    o = np.clip(lin, 0, 1) ** (1 / 2.2)
    n = cv2.GaussianBlur(np.random.default_rng(1000 + i).normal(0, 1, (h, w)).astype(np.float32), (0, 0), .7 * s) * up      # a wider blur flattens the noise by about the same factor: * up keeps the look
    gk = P['grain'] * (1. if EV is None or i < OLD_N else 1 - .35 * float(np.clip((EV[min(i, len(EV) - 1)] - EV[OLD_N - 1]) / 5., 0, 1)))
    o = o + n[..., None] * (.018 * (1 - o) * np.sqrt(np.clip(o, 0, 1)) + .004) * gk
    imwrite(dst, (np.clip(o, 0, 1) * 255 + .5).astype(np.uint8)[..., ::-1])

def one(job):
    p, q, i, P, up = job; tmp = q[:-4] + '.part.png'                                  # written aside, then renamed: a stopped run leaves no half-written p####.png
    if P is None: frame(p, tmp, i)
    else: crisp(p, tmp, i, P, up)
    os.replace(tmp, q); return i

def opt(name, default):
    a = sys.argv
    if name not in a: return default
    if a.index(name) + 1 >= len(a): sys.exit(f'{name} needs a value')
    return a[a.index(name) + 1]

if __name__ == '__main__':
    VAL = ('--frames', '--jobs', '--up', '--set', '--shard'); shard = opt('--shard', ''); force = '--force' in sys.argv; pos = [x for k, x in enumerate(sys.argv[1:], 1) if not x.startswith('--') and sys.argv[k - 1] not in VAL]
    bad = [x for x in sys.argv[1:] if x.startswith('--') and x not in VAL + ('--force', '--crisp')]
    if bad: sys.exit(f'unknown option {bad}')
    src, dst = pos[0], pos[1]; os.makedirs(dst, exist_ok=True); jobs, up = int(opt('--jobs', 1)), int(opt('--up', 1)); P = dict(CRISP) if '--crisp' in sys.argv else None
    if P is None and ('--up' in sys.argv or '--set' in sys.argv): sys.exit('--up and --set need --crisp')
    for kv in filter(None, opt('--set', '').split(',')):
        k, _, v = kv.partition('=')
        if k not in P: sys.exit(f'--set: no value named {k}; there are {list(P)}')
        P[k] = float(v)
    lo, hi = (int(v) for v in opt('--frames', '0-9999').split('-'))
    ps = [p for p in sorted(glob.glob(src + '/r[0-9][0-9][0-9][0-9].png')) if lo <= int(os.path.basename(p)[1:5]) <= hi]
    if not shard: print('@@ post: track %s has %d frames, %d rendered frames found%s' % (os.path.basename(TRACK), NFR, len(ps), ', --force' if force else ''), flush=True)
    if P and not shard: print('@@ post: crisp finish x%d, %d job(s), %s' % (up, jobs, ' '.join(f'{k}={v:g}' for k, v in P.items())), flush=True)
    todo = []
    for p in ps:
        i = int(os.path.basename(p)[1:5]); q = f'{dst}/p{i:04d}.png'
        if i >= NFR and not shard: print('@@ warning: frame', i, 'is beyond the track (%d rows); it gets the last fade value' % NFR, flush=True)
        if force or not os.path.exists(q) or os.path.getmtime(q) < os.path.getmtime(p): todo.append((p, q, i, P, up))
    if jobs > 1:                                                                      # N copies of this script through the same python.exe (the venv's), each doing every N-th frame with one thread
        k = sys.argv.index('--jobs'); args = sys.argv[1:k] + sys.argv[k + 2:]
        ch = [subprocess.Popen([sys.executable, '-I', os.path.abspath(__file__)] + args + ['--shard', f'{n}/{jobs}']) for n in range(jobs)]; code = [c.wait() for c in ch]
        sys.exit(f'post: {sum(c != 0 for c in code)} of {jobs} jobs failed' if any(code) else 0)
    if shard: n, m = (int(v) for v in shard.split('/')); todo = [j for j in todo if j[2] % m == n]; cv2.setNumThreads(1)
    for j in todo: print('post', one(j), flush=True)
