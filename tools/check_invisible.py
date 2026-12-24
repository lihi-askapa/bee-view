"""H.4: is everything the long film adds (or cuts) invisible in the 180 reused frames of the 6 s film?

Reads build/long-test/extras_manifest.npz, which a BEE_SEG=new scene build writes (src/bee_scene.py, save_manifest), and the 180 old cameras of
build/track_old.npz (read only). Projects into every old camera, with the camera model of world.py (equisolid fisheye, 36 x 20.25 mm sensor,
FISHEYE_FOV = 130 deg across) and the frame enlarged by 5 % (MARGIN), with no occlusion (so it errs on the safe side):
  - every new object's box (hive parts, soil patch, floor tiles of the density patch): points on its surface every 3 cm, and the same points swept along
    the sun's rays down to the ground every 5 cm (its shadow, up to 3.3 x its height toward az -30 deg);
  - every entrance bee at every frame it is shown (and its shadow);
  - every new plant (lawn, density patch) and every cut meadow plant (scale 0): first a conservative test with bounding spheres round the plant and its
    shadow; any plant that fails it is tested again on dense points (cylinder surface + shadow rays every 5 cm), and only that decides.
Zero hits are required. Exit 0 = no hits, 1 = hits, 2 = no manifest.
Run with the venv Python:  tools\\check_invisible.py [MANIFEST] [--margin 1.05] [--only bees,lawn]   (--only: a quick look at some elements; never a pass)"""
import sys, os, math, time
sys.dont_write_bytecode = True
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.join(ROOT, 'src'))
import world as W

def opt(name, default=None):
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default
args = [a for i, a in enumerate(sys.argv[1:], 1) if not a.startswith('--') and sys.argv[i - 1] not in ('--margin', '--only')]
MARGIN = float(opt('--margin', 1.05))
ONLY = [w for w in (opt('--only', '') or '').split(',') if w]               # e.g. --only bees,lawn: test just the elements whose name contains one of these (a quick look; a pass needs all)
def wanted(name): return not ONLY or any(w in name for w in ONLY)
MAN = args[0] if args else os.path.join(ROOT, 'build', 'long-test', 'extras_manifest.npz')
if not os.path.exists(MAN): print(f'no manifest {MAN}: build the scene once with BEE_SEG=new first'); sys.exit(2)
M = dict(np.load(MAN, allow_pickle=False)); T = np.load(os.path.join(ROOT, 'build', 'track_old.npz'))
e, f, u = (np.asarray(T[k][:180], float) for k in ('eye', 'fwd', 'up')); assert len(e) == 180
u = u - f * (f * u).sum(1, keepdims=True); u /= np.linalg.norm(u, axis=1, keepdims=True); r = np.cross(f, u)
FL = 18. / (2 * math.sin(W.FISHEYE_FOV / 4)); HW, HH = 18. * MARGIN, 18. * W.H / W.W * MARGIN
SH = -W.sun_vec(); SH_STEP = .05                                         # direction sunlight travels; shadow sampling step (m)

def project(P, rad=None, chunk=2500):
    """-> (hit (m,) bool, closeness (m,): smallest max(|x|/HW, |y|/HH) over the cameras (< 1 = inside the enlarged frame), frame of it)."""
    P = np.asarray(P, float).reshape(-1, 3); m = len(P); hit = np.zeros(m, bool); best = np.full(m, np.inf); bf = np.zeros(m, int)
    ra = np.zeros(m) if rad is None else np.broadcast_to(np.asarray(rad, float), (m,))
    for a in range(0, m, chunk):
        p = P[a:a + chunk]; d = p[None] - e[:, None]; n = np.maximum(np.linalg.norm(d, axis=-1), 1e-9)
        x = (d * r[:, None]).sum(-1); y = (d * u[:, None]).sum(-1); z = (d * f[:, None]).sum(-1)
        th = np.arccos(np.clip(z / n, -1, 1)); rr = 2 * FL * np.sin(th / 2); ph = np.arctan2(y, x)
        al = np.arcsin(np.clip(ra[a:a + chunk][None] / n, 0, 1)); gr = 1.6 * FL * al
        cx = (np.abs(rr * np.cos(ph)) - gr) / HW; cy = (np.abs(rr * np.sin(ph)) - gr) / HH; c = np.maximum(cx, cy); c = np.where(th < np.pi / 2 + al, c, np.inf)
        hit[a:a + chunk] = (c <= 1).any(0); i = c.argmin(0); best[a:a + chunk] = c[i, np.arange(len(p))]; bf[a:a + chunk] = i
    return hit, best, bf

def sweep(P, zmin=-.05):
    """Points P and their sun rays down to z = zmin, every SH_STEP."""
    P = np.asarray(P, float).reshape(-1, 3); out = [P]; L = np.maximum(P[:, 2] - zmin, 0) / -SH[2]; k = 1
    while True:
        t = k * SH_STEP; m = t <= L
        if not m.any(): break
        out.append(P[m] + SH * t); k += 1
    return np.concatenate(out)

def box_points(lo, hi, step=.03):
    lo, hi = np.asarray(lo, float), np.asarray(hi, float); ax = [np.linspace(lo[i], hi[i], max(2, int(math.ceil((hi[i] - lo[i]) / step)) + 1)) for i in range(3)]; P = []
    for i in range(3):
        j, k = [q for q in range(3) if q != i]; A, B = np.meshgrid(ax[j], ax[k], indexing='ij')
        for v in (lo[i], hi[i]): Q = np.zeros(A.shape + (3,)); Q[..., i] = v; Q[..., j] = A; Q[..., k] = B; P.append(Q.reshape(-1, 3))
    return np.unique(np.concatenate(P), axis=0)

def plant_points(x, y, z0, h, rad):
    """Dense points: a cylinder (rad, given extra for lean and wind) at three heights x five, and the sun rays from its mid and top points."""
    rad = rad * 1.1 + .12 * h + .01; off = np.array([[0, 0], [1, 0], [-1, 0], [0, 1], [0, -1], [.7, .7], [-.7, .7], [.7, -.7], [-.7, -.7]]); P = []
    for fz in (0., .5, 1.):
        for o in off: P.append(np.stack([x + o[0] * rad, y + o[1] * rad, z0 + fz * h], 1))
    P = np.concatenate(P); return sweep(P, float(np.min(z0)) - .03)

def plant_spheres(x, y, z0, h, rad, K=8):
    """Same cover as src/bee_scene.py plant_spheres (re-implemented here, so the checker does not trust the builder's code)."""
    r_ = rad * 1.1 + .12 * h + .01; base = np.stack([x, y, z0], 1); up = np.array([0, 0, 1.]); C = [base + up * (h / 4)[:, None], base + up * (3 * h / 4)[:, None]]; R = [np.hypot(r_, h / 4) * 1.05] * 2
    tm = h / math.sin(float(W.SUN_EL)); Mid = base + up * (h / 2)[:, None]; Rs = np.hypot(r_, h / 2) * 1.05 + tm / K / 2
    for k in range(1, K + 1): C.append(Mid + SH * (tm * k / K)[:, None]); R.append(Rs)
    return np.stack(C, 1), np.stack(R, 1)

t0 = time.time(); total_hits = 0; rows = []
print(f'manifest {MAN}\n  scene track {M.get("track")}, flight path from {M.get("path_src")}, BEE_FAST {M.get("fast")}')
print(f'old cameras: 180 rows of build/track_old.npz; equisolid fisheye {math.degrees(W.FISHEYE_FOV):.0f} deg, 36 x {36 * W.H / W.W:.2f} mm sensor, frame enlarged {100 * (MARGIN - 1):.0f} %, no occlusion\n')
# 1. boxes
groups = {}
for i, l in enumerate(M['box_lab']): groups.setdefault(str(l), []).append(i)
for g_, idx in sorted(groups.items()):
    if not wanted(f'box: {g_}'): continue
    P = np.concatenate([box_points(M['box_lo'][i], M['box_hi'][i], .03 if np.max(M['box_hi'][i] - M['box_lo'][i]) < 1.5 else .06) for i in idx]); Ps = sweep(P)
    hit, best, bf = project(Ps); total_hits += int(hit.sum()); rows.append((f'box: {g_}', len(idx), len(Ps), int(hit.sum()), float(best.min()), int(bf[best.argmin()])))
# 2. entrance bees (every frame they are shown) and their shadows
B = np.asarray(M['bees'], float)
if B.size and wanted('entrance bees'):
    P = B.reshape(-1, 3); P = P[np.isfinite(P).all(1)]; Ps = sweep(P); hit, best, bf = project(Ps, .012); total_hits += int(hit.sum())
    rows.append(('entrance bees (all frames)', B.shape[0], len(Ps), int(hit.sum()), float(best.min()), int(bf[best.argmin()])))
# 3. plants: new and cut
for key, name in (('plants_new', 'new plants'), ('plants_zero', 'cut meadow plants (scale 0)')):
    A = np.asarray(M[key], float).reshape(-1, 5); labs = np.asarray(M[key + '_lab']) if len(A) else np.zeros(0)
    if not len(A): rows.append((name, 0, 0, 0, np.inf, -1)); continue
    for l in sorted(set(labs.tolist())):
        if not wanted(f'{name}: {l}'): continue
        S = A[labs == l]; C, R = plant_spheres(*S.T); hs, bs, bfs = project(C.reshape(-1, 3), R.reshape(-1)); hs = hs.reshape(len(S), -1).any(1)
        n_dense = int(hs.sum()); hits = 0; best = float(bs.min()); bfr = int(bfs[bs.argmin()])
        if n_dense:                                                              # the spheres are only a bound: decide on dense points
            Pd = plant_points(*S[hs].T); hd, bd, bfd = project(Pd); hits = int(hd.sum()); best = float(bd.min()); bfr = int(bfd[bd.argmin()])
        total_hits += hits; rows.append((f'{name}: {l}' + (f' ({n_dense} needed the dense test)' if n_dense else ''), len(S), len(S) * C.shape[1], hits, best, bfr))
print(f'{"element":58s} {"count":>7s} {"points":>9s} {"hits":>5s}  closest (1 = frame edge +{100 * (MARGIN - 1):.0f} %), frame')
for nm, n, npt, h, b, fr in rows: print(f'{nm:58s} {n:7d} {npt:9d} {h:5d}  {b:6.2f}  f{fr}')
verdict = ('FAIL' if total_hits else 'no hits in the elements tested (--only: not a full pass)') if ONLY else ('PASS: nothing new is in any of the 180 old frames' if total_hits == 0 else 'FAIL')
print(f'\nTOTAL HITS: {total_hits}  ({time.time() - t0:.0f} s)  ->  {verdict}')
sys.exit(0 if total_hits == 0 else 1)
