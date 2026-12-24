"""Bee View set: hero ox-eye daisy, hand-placed daisies, meadow, far field, sky and sun, the bee's eye camera with its antennae, wind.
Everything is built from code; the eye follows build/track.npz (or the file named by env BEE_TRACK)."""
import bpy, numpy as np, math, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bl import *
import geo as G, mats as MT, world as W

TRACK = os.environ.get('BEE_TRACK') or os.path.join(ROOT, 'build', 'track.npz')
TR = dict(np.load(TRACK)); NF = len(TR['eye']); FPS = W.FPS
PATH = TR['path'] if 'path' in TR else None
SEG = (os.environ.get('BEE_SEG') or 'old').strip().lower()                # BEE_SEG=new: the long film's extras (hive, entrance bees, mown ring, density patch; PLAN-long.md F, G)
assert SEG in ('old', 'new', 'hive'), f'BEE_SEG must be old, new or hive, not {SEG!r}'   # unset / old: the 6 s film's scene, byte for byte (its 180 frames are reused)
NEW = SEG in ('new', 'hive')                                               # hive = new + part 3 "Into the hive" (world_hive.py; build/track_hive.npz, frames 479..749)
HIVE = SEG == 'hive'
HIVE_ROW0 = 480                                                            # part 3: first row of build/track_hive.npz that is not the long film's (WP-A branches below)
HIVE_V2ROW = 690                                                           # part 3, track_hive_v2.npz (has key 'fn'): first row of the new ending (up onto the comb face)
FISH_LENS = 18. / (2 * math.sin(W.FISHEYE_FOV / 4))   # mm: the 36 mm sensor width spans FISHEYE_FOV (equisolid r = 2 f sin(theta / 2)); diagonal ~152 deg, nothing cut
FST_SCALE = 6.0                                        # aperture radius = FISH_LENS / (2 fst FST_SCALE): ~0.09 mm landed (f 16), ~0.25 mm in flight (f 5.6)
ANT_K = 3.0                                            # in flight the antennae are drawn ANT_K times larger and farther (same picture, about the eye): they stay readable under DOF
SUN_E, SUN_COL, SKY_E = 4.4, (1.0, .84, .66), .55
EXPOSURE = 0.0                                         # view-transform exposure on top of film_exposure = 2 ** ev
C, N, T_, S_ = W.HERO_C, W.HERO_N, W.HERO_T, W.HERO_S
ANT_ROOT = np.array([.00034, .00050, -.00030])         # camera space (x right, y up, -z forward); the left antenna mirrors x
LS, LF = .00112, .00330                               # scape, pedicel + flagellum (a worker's antenna, a touch long)

def ss(a, b, x): t = np.clip((np.asarray(x, float) - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)
def nz2(x, y, s, seed=0):
    g = np.random.default_rng(seed); z = 0
    for k in range(7): a, f, p = g.uniform(0, 6.28), s * g.uniform(.6, 1.7), g.uniform(0, 6.28); z = z + np.sin((x * np.cos(a) + y * np.sin(a)) * f + p + 1.3 * np.sin((y * np.cos(a) - x * np.sin(a)) * f * .6 + p * 2))
    return np.clip(.5 + z / 9, 0, 1)
def gz(x, y):
    """Meadow floor height: gentle undulation, flat around the hero."""
    r = np.hypot(x, y); return .045 * (nz2(x, y, .9, 5) - .5) * ss(1.2, 5., r)
def hills(x, y):
    r = np.hypot(x, y); a = np.arctan2(y, x); return ss(40, 900, r) * (6 + 22 * (.5 + .5 * np.sin(3 * a + 1) * np.sin(5 * a + .3))) * nz2(x / 300, y / 300, 1., 9) + ss(120, 2500, r) * 25 * (nz2(x / 900, y / 900, 1., 3) - .3)
def zf(x, y): return gz(x, y) + hills(x, y)

def path_pts():
    if PATH is not None: return PATH
    k = np.array([p for _, p in W.PATH_KEYS]); t = np.array([q for q, _ in W.PATH_KEYS]); tt = np.arange(t[0], t[-1], .01); return np.stack([np.interp(tt, t, k[:, j]) for j in range(3)], 1)

def clear(x, y, h, rad, clr=W.CLEAR_R):
    """Keep mask: a plant (vertical cylinder of radius rad and height h standing at x, y) stays clr from the eye path."""
    P = path_pts(); keep = np.ones(len(x), bool); lo, hi = P[:, :2].min(0) - .8, P[:, :2].max(0) + .8
    cand = np.nonzero((x > lo[0]) & (x < hi[0]) & (y > lo[1]) & (y < hi[1]))[0]
    for s in range(0, len(cand), 3000):
        j = cand[s:s + 3000]; dr = np.maximum(np.hypot(x[j, None] - P[None, :, 0], y[j, None] - P[None, :, 1]) - rad[j, None], 0); dz = np.maximum(P[None, :, 2] - (gz(x[j], y[j]) + h[j])[:, None], 0)
        keep[j] = np.hypot(dr, dz).min(1) > clr
    return keep

def ext(m):
    """Horizontal radius and height of a template mesh."""
    v = m['v']; return float(np.hypot(v[:, 0], v[:, 1]).max()), float(v[:, 2].max())

def jgrid(g, x0, x1, y0, y1, sp, jit=.5):
    q = np.arange(x0, x1, sp); r = np.arange(y0, y1, sp); X, Y = np.meshgrid(q, r); X = X + g.uniform(-jit, jit, X.shape) * sp; Y = Y + g.uniform(-jit, jit, X.shape) * sp; return X.ravel(), Y.ravel()

def bristles(g, L, r0, r1, n, lo, hi, rb=.0000055):
    """n short hairs on a part lying along +x (radius r0 -> r1), leaning toward its distal end (k = 2 for the shader)."""
    out = []; ax = np.array([1., 0, 0])
    for j in range(n):
        x = g.uniform(.04, .97) * L; th = g.uniform(0, 2 * np.pi); rr = r0 + (r1 - r0) * x / L; rad = np.array([0, math.cos(th), math.sin(th)])
        phi = g.uniform(.45, .9); d = math.cos(phi) * ax + math.sin(phi) * rad; ln = g.uniform(lo, hi); P0 = ax * x + rad * rr * .9
        out.append(G.tube(np.stack([P0, P0 + d * ln * .5 + ax * ln * .06, P0 + d * ln + ax * ln * .22]), np.array([rb, rb * .7, rb * .27]), 4, k=2., h=x / L, c=.5))
    return out

DIPS = ((136., 139., 141.5, 144.), (146., 148.5, 151., 153.5))   # tongue out (frames: start, fully out, start back, in) at the track's two drinking dips
def drinking(i): return any(a1 <= i <= b0 for _, a1, b0, _ in DIPS)                        # feet stay put while the bee drinks
CLEAR_HERO = .15                                       # nothing but the hero plant (and the hand-placed flowers) within this of the hero head: nothing cuts across the landed view
def clear_hero(x, y, h, rad):
    """Keep mask: a plant (vertical cylinder rad x h at x, y) stays CLEAR_HERO from the hero head."""
    dr = np.maximum(np.hypot(x - C[0], y - C[1]) - rad, 0); dz = np.maximum(C[2] - (gz(x, y) + h), 0); return np.hypot(dr, dz) > CLEAR_HERO

def hero_d(x, y): return np.hypot(x - C[0], y - C[1])
def hand_d(x, y):
    d = hero_d(x, y)
    for c, _ in W.FLYBY + W.NEAR_HERO: d = np.minimum(d, np.hypot(x - c[0], y - c[1]))
    return d

class Bee:
    def __init__(s, fast=False):
        t0 = time.time()
        for o in list(bpy.data.objects): bpy.data.objects.remove(o, do_unlink=True)
        s.sc = sc = bpy.context.scene; sc.render.fps = FPS; sc.frame_start = 0; sc.frame_end = NF - 1; sc.render.resolution_x, sc.render.resolution_y = W.W, W.H
        s.fast = fast; s.light(); s.camera(); s.antennae(); s.legs(); print(f'@@ eye ready {time.time() - t0:.1f}s', flush=True)
        s.mF = MT.floret(True); s.mFr = MT.floret(False); s.mP = MT.pollen(); s.mB = MT.daisy_body(); s.mG = MT.daisy_green()
        s.T_flo = [G.floret_bud(0, 1), G.floret_bud(0, 2)] + [G.floret_open(st, 0, 10 + 2 * st + v) for st in range(3) for v in range(2)]
        s.me_flo = [mesh(f'floret{i}', m, s.mF) for i, m in enumerate(s.T_flo)]; s.me_pol = mesh('pollen', G.pollen_grain(), s.mP)
        s.roots = []; s.hero = s.flower('hero', C, N, 7, 0, T=T_, base=W.STEM_BASE, amp=math.radians(.9))
        for j, (c, n) in enumerate(W.FLYBY): s.flower(f'flyby{j}', np.array(c), G.unit(n), 20 + j, 0, N=420, amp=math.radians(1.6))
        for j, (c, n) in enumerate(W.NEAR_HERO): s.flower(f'near{j}', np.array(c), G.unit(n), 40 + j, 0, N=420, amp=math.radians(1.2))
        s.tongue(); print(f'@@ flowers {time.time() - t0:.1f}s', flush=True)
        s.meadow(); print(f'@@ meadow {time.time() - t0:.1f}s', flush=True)
        s.far(); print(f'@@ far {time.time() - t0:.1f}s', flush=True)
        if NEW: s.extras(); print(f'@@ new: extras {time.time() - t0:.1f}s', flush=True)
        if HIVE:                                                                # part 3: each module is owned by one work package (world_hive.py)
            import hive_close, hive_inside
            hive_close.build(s); print(f'@@ hive: close {time.time() - t0:.1f}s', flush=True)
            hive_inside.build(s); print(f'@@ hive: inside {time.time() - t0:.1f}s', flush=True)
        MT.haze(W.sun_vec(), sky=s.sky_set, sky_e=SKY_E); s.sway()
        for o in bpy.data.objects:
            if o.modifiers: o.cycles.use_motion_blur = False
        r = sc.render; r.use_motion_blur = True; r.motion_blur_shutter = .25; r.motion_blur_position = 'CENTER'
        s.report(); print(f'@@ scene built in {time.time() - t0:.1f}s, {len(bpy.data.objects)} objects', flush=True)

    # ------------------------------------------------------------------ light
    def sky_node(s, t):
        k = t.n('ShaderNodeTexSky'); k.sky_type = 'MULTIPLE_SCATTERING'; k.sun_disc = False; k.sun_elevation = float(W.SUN_EL); k.sun_rotation = float(SKY_ROT); k.altitude = 60.; k.air_density = 1.0; k.aerosol_density = 1.6; k.ozone_density = 1.0
        return k
    def light(s):
        sv = W.sun_vec(); L = bpy.data.lights.new('sun', 'SUN'); L.energy = SUN_E; L.angle = math.radians(.53); L.color = SUN_COL; o = obj(L, 'sun'); o.rotation_mode = 'QUATERNION'; o.rotation_quaternion = Vector(sv).to_track_quat('Z', 'Y')
        w = bpy.data.worlds.new('sky'); s.sc.world = w
        try: w.use_nodes = True
        except Exception: pass
        t = NT(w.node_tree); sk = s.sky_node(t); s.sky_set = dict(sky_type=sk.sky_type, sun_elevation=sk.sun_elevation, sun_rotation=sk.sun_rotation, altitude=sk.altitude, air_density=sk.air_density, aerosol_density=sk.aerosol_density, ozone_density=sk.ozone_density)
        bg = t.n('ShaderNodeBackground', {0: sk, 1: SKY_E})
        d = t.v('DISTANCE', t.n('ShaderNodeNewGeometry').outputs['Incoming'], tuple(-sv), 'Value'); rr = .00465                        # the sun's own disc, seen by the camera only
        k = t.m('MULTIPLY', t.rng(d, rr * 1.08, rr * .92, 0, 900., True), t.n('ShaderNodeLightPath').outputs['Is Camera Ray'])
        t.n('ShaderNodeOutputWorld', {0: t.n('ShaderNodeAddShader', {0: bg, 1: t.n('ShaderNodeBackground', {0: (1., .90, .74, 1), 1: k})})})
        w.cycles.sampling_method = 'MANUAL'; w.cycles.sample_map_resolution = 1024

    # ------------------------------------------------------------------ the eye
    def camera(s):
        c = bpy.data.cameras.new('eye'); c.type = 'PANO'; c.panorama_type = 'FISHEYE_EQUISOLID'; c.fisheye_lens = FISH_LENS; c.fisheye_fov = math.pi; c.lens = FISH_LENS
        c.sensor_fit = 'HORIZONTAL'; c.sensor_width = 36.; c.sensor_height = 36. * W.H / W.W; c.clip_start = float(W.CLIP_START); c.clip_end = 6000.
        c.dof.use_dof = True; c.dof.aperture_fstop = 8.; c.dof.focus_distance = 1.
        o = obj(c, 'eye'); s.sc.camera = o; s.cam = o; fr = np.arange(NF); drive(o, fr, TR['eye'], TR['quat']); o.cycles.use_motion_blur = True
        s.Rcam = np.array([np.array(Quaternion(q).to_matrix()) for q in TR['quat']])

    def antennae(s):
        """Two elbowed honeybee antennae, parented to the eye: scape + flagellum, posed every frame from antL / antR; the tips are brought onto the florets at the touch times."""
        ma = MT.antenna(); g = np.random.default_rng(3)
        x = np.linspace(0, LS, 30); r = .000062 + .000020 * ss(0, LS, x) - .000018 * np.exp(-(x / .00008) ** 2) + .000012 * np.exp(-((x - .00004) / .00005) ** 2) + .000010 * np.exp(-((x - LS) / .00006) ** 2)
        scape = G.tube(np.stack([x, 0 * x, .00004 * np.sin(x / LS * np.pi)], 1), r, 14, cap0=True, cap1=True, k=0., h=x[:, None] / LS * np.ones((1, 14)), c=0.)
        # pedicel + 10 flagellomeres: barrel-shaped segments with clear constrictions between them (annulated, not a smooth hose)
        segs = [.00018] + [.00030] + [.00026] * 8 + [.00031]; xs = np.concatenate([[0], np.cumsum(segs)]); xs *= LF / xs[-1]; xf_ = np.linspace(0, LF, 360)
        ph = np.interp(xf_, xs, np.arange(len(xs))); fr = ph % 1
        rf = .000072 * (1 - .24 * np.exp(-(fr / .07) ** 2) - .24 * np.exp(-((fr - 1.) / .07) ** 2) + .05 * np.sin(np.pi * fr)) * (1 - .1 * ss(.8 * LF, LF, xf_)) * np.where(ph < 1, .8, 1.)
        rf = rf * np.sqrt(np.clip((LF - xf_) / .00006, 0, 1)) + .000004
        fl = G.tube(np.stack([xf_, 0 * xf_, 0 * xf_], 1), rf, 14, cap0=True, k=1., h=xf_[:, None] / LF * np.ones((1, 14)), c=ph[:, None] * np.ones((1, 14)))
        s.ant = {}
        for side, nm in ((-1, 'L'), (1, 'R')):
            sc_ = mesh('scape' + nm, scape, ma); fl_ = mesh('flag' + nm, fl, ma); a = obj(sc_, 'scape' + nm, parent=s.cam); b = obj(fl_, 'flag' + nm, parent=s.cam)
            for o in (a, b): o.cycles.use_motion_blur = True; o.visible_shadow = True
            s.ant[nm] = (a, b, side)
        s.pose_antennae()

    def surf_h(s, p):
        """Height (m) of world points above the florets of the hero disc (petals beyond the rim)."""
        d = p - C; z = d @ N; rho = np.linalg.norm(d - z[..., None] * N, axis=-1); top = np.where(rho < W.DISC_R, G.dome_z(rho, W.DISC_R, W.DISC_DOME), -W.DISC_DOME - .0005 - (rho - W.DISC_R) * .15)
        return z - top

    def pose_antennae(s):
        t = np.arange(NF) / FPS; land = ss(.0, 1., TR['land']); near = 1 - ss(.02, .05, np.linalg.norm(TR['eye'] - C, axis=1)); Y = np.array([0, 1., 0])
        tch = TR.get('touch', np.zeros(0)); s.tipw = {}
        own = {k: [] for k in 'LR'}
        for tk in tch:
            i = int(np.clip(round(tk * FPS), 0, NF - 1)); own['L' if TR['antL'][i, 0] <= TR['antR'][i, 0] else 'R'].append(tk)
        s.ant_check = {}
        for nm, (a, b, side) in s.ant.items():
            A = TR['ant' + nm].copy(); w = np.zeros(NF)
            for tk in own[nm]: w = np.maximum(w, np.exp(-((t - tk) / .045) ** 2))
            w *= near
            # the two antennae never mirror each other: own elbow angle, own bending plane, own small searching motion (other frequencies and phases)
            k_ = 0 if nm == 'L' else 1; f1, f2, p1, p2 = ((1.7, 3.1, .3, 2.2), (1.25, 2.6, 1.9, .7))[k_]; calm = 1 - .8 * ss(.0, .5, w)
            if HIVE and 'walk' in TR: calm = calm * np.where(np.arange(NF) >= HIVE_ROW0, 1 - TR['walk'], 1.)   # part 3 (film_hive.py): on walking rows the keys are the exact pose
            A[:, 0] += calm * (.035 * np.sin(2 * np.pi * f1 * t + p1) + .015 * np.sin(2 * np.pi * f2 * t + p2)); A[:, 1] += calm * .025 * np.sin(2 * np.pi * f1 * .8 * t + p2)
            al = .80 + .10 * land + (.05, -.04)[k_] + .03 * np.sin(2 * np.pi * .9 * t + p1); psi = (.20, -.12)[k_]      # elbow ~65-75 deg between scape and flagellum
            loc_s, q_s, loc_f, q_f = [], [], [], []
            root = ANT_ROOT * np.array([side, 1, 1])
            def geom(i, lift, spread):
                D = np.cos(lift) * (np.cos(spread) * np.array([0, 0, -1.]) + np.sin(spread) * np.array([side, 0, 0.])) + np.sin(lift) * Y; E0 = G.unit(Y - D * (D @ Y)); E = math.cos(psi) * E0 + math.sin(psi) * np.cross(D, E0)
                be = math.asin(min(.99, LS * math.sin(al[i]) / LF)); ds = math.cos(al[i]) * D + math.sin(al[i]) * E; df = math.cos(be) * D - math.sin(be) * E
                return ds, df, E, root + ds * LS + df * LF
            for i in range(NF):
                lift, spread = A[i]; dl = 0.
                if near[i] > 0:
                    hh = lambda x: float(s.surf_h(TR['eye'][i] + s.Rcam[i] @ geom(i, lift + x, spread)[3]))
                    h0 = hh(0.); tgt = (1 - w[i]) * max(h0, .00030) + w[i] * .00010
                    if abs(h0 - tgt) > 1e-6:
                        lo, hi = -.75, .9
                        if hh(hi) < tgt: dl = hi
                        elif hh(lo) > tgt: dl = lo
                        else:
                            for _ in range(40):
                                mid = (lo + hi) / 2
                                if hh(mid) > tgt: hi = mid
                                else: lo = mid
                            dl = (lo + hi) / 2
                ds, df, E, tip = geom(i, lift + dl, spread)
                def q(X, up): Z = G.unit(up - X * (X @ up)); return quat_of(np.stack([X, np.cross(Z, X), Z], 1))
                loc_s.append(root); q_s.append(q(ds, E)); loc_f.append(root + ds * LS); q_f.append(q(df, E)); s.ant_pts = getattr(s, 'ant_pts', {}); s.ant_pts.setdefault(nm, []).append((root, root + ds * LS, tip))
                if near[i] > 0: s.ant_check.setdefault(nm, []).append((i, w[i], float(s.surf_h(TR['eye'][i] + s.Rcam[i] @ tip)), math.degrees(math.acos(float(np.clip(ds @ df, -1, 1))))))
            kk = 1 + (ANT_K - 1) * ss(.03, .12, np.linalg.norm(TR['eye'] - C, axis=1)) * (1 - land); fr = np.arange(NF)
            if HIVE and 'antk' in TR: kk = np.where(fr >= HIVE_ROW0, TR['antk'], kk); s.hive_ant_kk = kk   # part 3: true size near the board (the daisy rule, for the board)
            drive(a, fr, np.array(loc_s) * kk[:, None], np.array(q_s)); drive(b, fr, np.array(loc_f) * kk[:, None], np.array(q_f)); animate(a, 'scale', fr, np.repeat(kk[:, None], 3, 1)); animate(b, 'scale', fr, np.repeat(kk[:, None], 3, 1)); s.tipw[nm] = w

    # ------------------------------------------------------------------ legs and tongue
    def ray_surf(s, o, d, tmax=.015):
        """First point where the ray o + t d meets the floret surface of the hero disc (bisection on surf_h), or None."""
        o = np.asarray(o, float)
        if s.surf_h(o) <= 0: return o.copy()
        if s.surf_h(o + d * tmax) > 0: return None
        lo, hi = 0., tmax
        for _ in range(40):
            mid = (lo + hi) / 2
            if s.surf_h(o + d * mid) > 0: lo = mid
            else: hi = mid
        return o + d * hi

    def on_disc(s, p, rmax, lift=.00004):
        """p moved onto the floret surface (along N), at most rmax from the disc centre."""
        q = p - C; r = q - (q @ N) * N; rho = float(np.linalg.norm(r))
        if rho > rmax: r = r * rmax / rho; rho = rmax
        return C + r + N * (float(G.dome_z(rho, W.DISC_R, W.DISC_DOME)) + lift)

    def body_frame(s):
        """Thorax frame and smoothed eye. In flight the head is the body; on the flower the thorax keeps a mean attitude and does not nod with the head
        (blended in over the 6 frames before touchdown and out over the 6 after take-off, so nothing jumps)."""
        if hasattr(s, 'Rl'): return s.Rl, s.eb
        fr = np.arange(NF); on = TR['land'] > .5; i0, i1 = np.nonzero(on)[0][[0, -1]]; s.i0, s.i1 = int(i0), int(i1)
        u_, _, vt = np.linalg.svd(s.Rcam[on].mean(0)); qb = Matrix((u_ @ vt).tolist()).to_quaternion(); wb = ss(i0 - 6, i0, fr) * (1 - ss(i1, i1 + 6, fr))
        s.Rl = np.array([np.array(Quaternion(TR['quat'][i]).slerp(qb, float(wb[i])).to_matrix()) for i in range(NF)])
        k15 = np.ones(15) / 15; sm = np.stack([np.convolve(np.pad(TR['eye'][:, j], 7, mode='edge'), k15, 'valid') for j in range(3)], 1); ws = ss(i0, i0 + 4, fr) * (1 - ss(i1 - 4, i1, fr))   # the thorax does not dip with the head when it drinks
        s.eb = TR['eye'] + (sm - TR['eye']) * ws[:, None]
        if HIVE and 'bq' in TR:                                                  # part 3 (film_hive.py): the walking thorax frame on rows >= 480 (= the camera in flight)
            for i in range(HIVE_ROW0, NF): s.Rl[i] = np.array(Quaternion(TR['bq'][i]).to_matrix()); s.eb[i] = TR['beye'][i]
        return s.Rl, s.eb

    def legs(s):
        """The two front legs: femur, tibia, five-part tarsus with claws, moderate bristles. Two-bone IK (hip-knee-ankle, pole fixed in the body frame), the
        tarsus lying on the florets. They swing up into view from below the frame before touchdown and back down out of it after take-off (never scaled);
        on the flower the feet stay planted on the disc's florets (never beyond its rim) and step when the body has moved on."""
        ml = MT.leg(); Lfe, Lti, Lta = .0019, .0019, .0021; g = np.random.default_rng(11)
        def seg(L, r0, r1, nseg=1, claw=False, m=10, nb=0):
            x = np.linspace(0, L, 14 * nseg + 1); ph = x / L * nseg; fr_ = ph % 1; fr_[-1] = 1.; r = (r0 + (r1 - r0) * x / L) * (1 - (.18 * np.exp(-(fr_ / .1) ** 2) if nseg > 1 else 0))
            parts = [G.tube(np.stack([x, 0 * x, 0 * x], 1), r, m, cap0=True, cap1=True, k=0., h=x[:, None] / L * np.ones((1, m)), c=fr_[:, None] * np.ones((1, m)))]
            if claw:
                for sg in (-1, 1): c = np.linspace(0, 1, 6); parts.append(G.tube(np.stack([L + c * .00024, sg * (.00003 + c * .00009), -(c ** 2) * .00018], 1), np.linspace(.000028, .000008, 6), 5, cap1=True, k=1., h=1.))
            return G.merge(parts + bristles(g, L, r0, r1, nb, .00010, .00022))
        me = [mesh('femur', seg(Lfe, .00017, .00014, nb=40), ml), mesh('tibia', seg(Lti, .00012, .00016, nb=55), ml), mesh('tarsus', seg(Lta, .00011, .00006, 5, True, nb=60), ml)]
        Rl, eb = s.body_frame(); fr = np.arange(NF); i0, i1 = s.i0, s.i1; Rmax = W.DISC_R - .0009
        s.leg_check = {}; s.steps_L = []
        for side, nm in ((-1, 'L'), (1, 'R')):
            ob = [obj(m_, m_.name + nm) for m_ in me]
            hip_c = np.array([side * .0006, -.0012, .0006]); dir_c = G.unit(np.array([side * .75, -.32, -1.]))               # camera space; feet toward the lower corners of the view
            tuck_c = np.array([side * .0010, -.0033, .0012]); hang_c = G.unit(np.array([0, .6, .8]))                          # folded under and behind the head (out of view); ankle -> foot hangs down-forward
            def back_of(F, hip): return G.unit((hip - F) - N * ((hip - F) @ N))                                              # tarsus direction on the florets: toward the body
            want = {}
            for i in range(i0, i1 + 1):                                             # where the foot would go now, on the florets of the disc
                d_ = Rl[i] @ dir_c; hit = s.ray_surf(eb[i], d_); want[i] = s.on_disc(hit if hit is not None else eb[i] + d_ * .004, Rmax)
            hipw = np.array([eb[i] + Rl[i] @ hip_c for i in range(NF)])
            foot = np.zeros((NF, 3)); bdir = np.zeros((NF, 3)); hold = want[i0].copy(); bh = back_of(hold, hipw[i0]); old, bo = hold.copy(), bh.copy(); step = -99; SD = 5; steps = []
            for i in range(i0, i1 + 1):                                             # planted feet (and tarsi) stay put; a short step when the body has moved on
                if np.linalg.norm(want[i] - hold) > .0006 and i - step > SD + 1 + (side > 0) * 2 and i + SD <= i1 and not any(abs(i - k) < 3 for k in s.steps_L if side > 0): step = i; steps.append(i); old, bo = hold.copy(), bh.copy(); j = min(i + 2, i1); hold = want[j].copy(); bh = back_of(hold, hipw[j])
                u = (i - step + 1) / SD
                if 0 < u < 1: uu = ss(0, 1, u); foot[i] = s.on_disc(old + (hold - old) * uu, Rmax, .00004 + .00035 * math.sin(math.pi * u)); bdir[i] = G.unit(bo + (bh - bo) * uu)
                else: foot[i] = hold; bdir[i] = bh
            Aoff = np.zeros((NF, 3))                                                # ankle - foot
            for i in range(i0, i1 + 1): Aoff[i] = Lta * (math.cos(.38) * bdir[i] + math.sin(.38) * N)
            v0, v1 = Rl[i0].T @ (foot[i0] - eb[i0]), Rl[i1].T @ (foot[i1] - eb[i1]); a0, a1 = Rl[i0].T @ Aoff[i0], Rl[i1].T @ Aoff[i1]; bulge = np.array([side * .0005, -.0003, -.0004])
            for i in list(range(0, i0)) + list(range(i1 + 1, NF)):                 # swing in from below the frame before touchdown, and back out after take-off (body frame)
                u = ss(i0 - 8.5, i0 - 1.5, i) if i < i0 else 1 - ss(i1 + 1.5, i1 + 7, i); v, av = (v0, a0) if i < i0 else (v1, a1)
                foot[i] = eb[i] + Rl[i] @ (tuck_c + (v - tuck_c) * u + bulge * math.sin(math.pi * u)); Aoff[i] = Rl[i] @ (G.unit(hang_c * Lta * (1 - u) + av * u) * Lta)
            if HIVE and 'foot' + nm in TR:                                      # part 3 (film_hive.py): the feet come forward before touchdown, then walk on the floor plane
                import walk as WK
                TF, LU = TR['foot' + nm], TR['legu']; jt = int(np.argmax(LU >= 1.)) if (LU >= 1.).any() else -1
                for i in range(HIVE_ROW0, NF):
                    if np.isfinite(TF[i]).all(): foot[i] = TF[i]
                av_t = Rl[jt].T @ WK.tarsus_off(foot[jt], hipw[jt]) if jt >= HIVE_ROW0 else hang_c * Lta
                FN = TR['fn'] if 'fn' in TR else None; on_ = np.nonzero(LU >= 1.)[0]                                 # track_hive_v2: plane of the planted feet per row (floor, then comb 5's face)
                for i in range(HIVE_ROW0, NF):
                    if FN is not None and i >= HIVE_V2ROW:                                                         # rows >= 690 (v2 ending): the hop, then walking up the comb face
                        if LU[i] >= 1.: Aoff[i] = WK.tarsus_off(foot[i], hipw[i], FN[i])
                        else:
                            jp = on_[on_ < i].max(); jn = on_[on_ > i]; jn = int(jn.min()) if len(jn) else jp; j_ = jp if i - jp <= jn - i else jn   # the nearer planted row (legu is 0 in between)
                            av = Rl[j_].T @ WK.tarsus_off(foot[j_], hipw[j_], FN[j_]); u = float(LU[i]); Aoff[i] = Rl[i] @ (G.unit(hang_c * Lta * (1 - u) + av * u) * Lta)
                    elif LU[i] >= 1.: Aoff[i] = WK.tarsus_off(foot[i], hipw[i])                                      # claws on the floor, tarsus toward the hip
                    else: u = float(LU[i]); Aoff[i] = Rl[i] @ (G.unit(hang_c * Lta * (1 - u) + av_t * u) * Lta)       # swinging in (u = 0: the tuck, as the long film)
            L_, Q_, rec = [[], [], []], [[], [], []], []
            for i in range(NF):
                hip = hipw[i]; F = foot[i]; A = F + Aoff[i]
                dv = A - hip; d0 = float(np.linalg.norm(dv)); d = min(d0, (Lfe + Lti) * .995); u_ = G.unit(dv); A = hip + u_ * d
                pole = Rl[i] @ np.array([side * .7, 1., .25]); pang = math.degrees(math.acos(min(1., abs(float(u_ @ G.unit(pole)))))); pole = G.unit(pole - u_ * (pole @ u_)); a = math.acos(np.clip((Lfe ** 2 + d * d - Lti ** 2) / (2 * Lfe * d), -1, 1)); K = hip + Lfe * (math.cos(a) * u_ + math.sin(a) * pole)
                up_i = Rl[i][:, 1]
                for j, (p0, p1) in enumerate(((hip, K), (K, A), (A, F))):
                    X = G.unit(p1 - p0); Z = G.unit(up_i - X * (X @ up_i)); L_[j].append(p0); Q_[j].append(quat_of(np.stack([X, np.cross(Z, X), Z], 1)))
                q_ = F - C; rec.append((i, K, Rl[i].T @ (K - hip), d0 / (Lfe + Lti), float(np.linalg.norm(q_ - (q_ @ N) * N)), float(s.surf_h(F)), float(np.linalg.norm(A - F)) - Lta, pole.copy(), pang))
            for j, o in enumerate(ob): drive(o, fr, np.array(L_[j]), np.array(Q_[j])); o.cycles.use_motion_blur = True
            s.leg_check[nm] = rec; s.leg_pts = getattr(s, 'leg_pts', {}); s.leg_pts[nm] = (hipw, np.array([r[1] for r in rec]), foot + Aoff, foot)
            if side < 0: s.steps_L = steps
            s.leg_steps = getattr(s, 'leg_steps', {}); s.leg_steps[nm] = steps

    def tongue(s):
        """Proboscis for the two drinking dips: galea (dark sheath) + glossa (amber, annulated, a little hairy), a two-segment IK from the mouth to the throat
        of an open floret ahead (bottom centre of the view). It extends into view and retracts; the folding is faked by shortening (object x scale)."""
        mp = MT.proboscis(); g = np.random.default_rng(17); fr = np.arange(NF); root_c = np.array([0, -.0014, -.0005])
        fl = s.hero_flo; top = fl['pos'] + fl['Z'] * (fl['zmax'] * fl['scl'] * .92)[:, None]; op = np.nonzero(fl['idx'] >= 2)[0]
        e = np.zeros(NF); tgt = np.zeros((NF, 3)); s.tongue_check = []
        for a0, a1, b0, b1 in DIPS:
            ed = ss(a0, a1, fr) * (1 - ss(b0, b1, fr)); im = int(round((a1 + b0) / 2))
            v = (top[op] - TR['eye'][im]) @ s.Rcam[im]; hz, vt = np.degrees(np.arctan2(v[:, 0], -v[:, 2])), np.degrees(np.arctan2(v[:, 1], -v[:, 2]))   # open florets as the eye sees them
            T = top[op[np.argmin(np.hypot(.6 * hz, vt + 17.) + 1e3 * ((v[:, 2] > 0) | (vt < -27.) | (vt > -8.)))]]; m_ = ed > e; tgt[m_] = T; e = np.maximum(e, ed)                      # the one nearest the bottom centre of the view
            Ds = [float(np.linalg.norm(T - (TR['eye'][i] + s.Rcam[i] @ root_c))) for i in range(int(a1), int(b0) + 1)]; s.tongue_check.append((im, T, min(Ds), max(Ds)))
        Lt = max(c[3] for c in s.tongue_check) * 1.06; L1, L2 = .42 * Lt, .58 * Lt      # long enough to reach the floret all through each dip
        x = np.linspace(0, L1, 40); gal = G.tube(np.stack([x, 0 * x, 0 * x], 1), .000130 - .00004 * x / L1, 12, cap0=True, cap1=True, rmod=lambda th: 1 - .35 * np.sin(th) ** 2, k=0., h=x[:, None] / L1 * np.ones((1, 12)), c=0.)
        x = np.linspace(0, L2, 200); r = .000062 - .000018 * x / L2 + .000018 * np.exp(-((x - L2 * .975) / (L2 * .025)) ** 2)
        glo = G.merge([G.tube(np.stack([x, 0 * x, 0 * x], 1), r, 12, cap0=True, cap1=True, k=1., h=x[:, None] / L2 * np.ones((1, 12)), c=(x / .000028)[:, None] * np.ones((1, 12)))] + bristles(g, L2 * .97, .000062, .000046, 240, .00004, .00008, .0000035))
        o1, o2 = obj(mesh('galea', gal, mp), 'galea'), obj(mesh('glossa', glo, mp), 'glossa')
        L_, Q_, S = [[], []], [[], []], []
        for i in range(NF):
            R = TR['eye'][i] + s.Rcam[i] @ root_c; ei = max(float(e[i]), 1e-3); l1, l2 = L1 * ei, L2 * ei
            T = tgt[i] if e[i] > 0 else R + s.Rcam[i] @ np.array([0, -.001, -.001]); dv = T - R; D = float(np.linalg.norm(dv)); u_ = G.unit(dv)
            pole = s.Rcam[i] @ np.array([0, .3, -1.]); pole = G.unit(pole - u_ * (pole @ u_))
            if D >= (l1 + l2) * .999: J = R + u_ * l1; T2 = R + u_ * (l1 + l2)
            else: a = math.acos(np.clip((l1 * l1 + D * D - l2 * l2) / (2 * l1 * D), -1, 1)); J = R + l1 * (math.cos(a) * u_ + math.sin(a) * pole); T2 = T
            up_i = s.Rcam[i][:, 1]
            for j, (p0, p1) in enumerate(((R, J), (J, T2))): X = G.unit(p1 - p0); Z = G.unit(up_i - X * (X @ up_i)); L_[j].append(p0); Q_[j].append(quat_of(np.stack([X, np.cross(Z, X), Z], 1)))
            S.append(ei)
        for j, o in enumerate((o1, o2)): drive(o, fr, np.array(L_[j]), np.array(Q_[j])); animate(o, 'scale', fr, np.stack([np.array(S), np.ones(NF), np.ones(NF)], 1)); o.cycles.use_motion_blur = True
        s.tongue_len = (L1, L2)

    def where(s, i):
        """Debug: image position (pixels at 100%) of the rig's joints in frame i."""
        def px(pw=None, pc=None):
            v = s.Rcam[i].T @ (pw - TR['eye'][i]) if pc is None else pc; th = math.acos(float(np.clip(-v[2] / np.linalg.norm(v), -1, 1))); r = 2 * FISH_LENS * math.sin(th / 2) / 36. * W.W; ph = math.atan2(v[1], v[0])
            return f'({W.W / 2 + r * math.cos(ph):4.0f},{W.H / 2 - r * math.sin(ph):4.0f}){"" if th < math.radians(80) else "!"}'
        for nm in 'LR':
            h, k, a, f = (x[i] for x in s.leg_pts[nm]); r0, e0, t0 = s.ant_pts[nm][i]
            print(f'@@ where f{i} leg {nm}: hip {px(h)} knee {px(k)} ankle {px(a)} foot {px(f)} | antenna {nm}: root {px(pc=r0)} elbow {px(pc=e0)} tip {px(pc=t0)}', flush=True)
    def report(s):
        """Numbers to check the rig: antenna tips at the touches, the legs' IK (knee jumps = flips), feet on the disc, the tongue's reach."""
        for nm, rec in s.ant_check.items():
            tch = [r for r in rec if r[1] > .5]; el = [r[3] for r in rec]
            print(f'@@ antenna {nm}: tip over florets at touches {min(r[2] for r in tch) * 1e3:.2f}..{max(r[2] for r in tch) * 1e3:.2f} mm, elsewhere >= {min(r[2] for r in rec if r[1] < .1) * 1e3:.2f} mm; elbow {min(el):.0f}..{max(el):.0f} deg' if tch else f'@@ antenna {nm}: no touch', flush=True)
        for nm, rec in s.leg_check.items():
            K = np.array([r[1] for r in rec]); Kb = np.array([r[2] for r in rec]); jmp = np.r_[0, np.linalg.norm(np.diff(K, axis=0), axis=1)] * 1e3; jb = np.r_[0, np.linalg.norm(np.diff(Kb, axis=0), axis=1)] * 1e3
            Bd = np.array([r[7] for r in rec]); bend = np.r_[0, np.degrees(np.arccos(np.clip((Bd[1:] * Bd[:-1]).sum(1), -1, 1)))]; pang = np.array([r[8] for r in rec])
            for i in range(s.i0 - 10, s.i1 + 9):
                _, k_, kb, ext_, rho, hf, te = rec[i][:7]
                print(f'@@ ik {nm} f{i:3d} knee ({k_[0] * 1e3:8.3f},{k_[1] * 1e3:8.3f},{k_[2] * 1e3:8.3f}) mm  jump {jmp[i]:.3f}  in body {jb[i]:.3f}  bend-plane turn {bend[i]:5.1f} deg  reach {ext_:.2f}  foot rho {rho * 1e3:5.2f} h {hf * 1e3:6.3f}  tarsus err {te * 1e3:.3f}', flush=True)
            rg, ld = np.arange(s.i0 - 10, s.i1 + 9), np.arange(s.i0, s.i1 + 1)
            print(f'@@ ik {nm} FLIP CHECK frames {rg[0]}-{rg[-1]}: knee bend plane turns at most {bend[rg].max():.1f} deg/frame (a flip turns it ~180), hip-ankle line stays >= {pang[rg].min():.0f} deg from the pole; steps at {s.leg_steps[nm]}', flush=True)
            print(f'@@ ik {nm} SUMMARY frames {rg[0]}-{rg[-1]}: max knee jump {jmp[rg].max():.3f} mm (in body frame {jb[rg].max():.3f}); landed {s.i0}-{s.i1}: max jump {jmp[ld].max():.3f} / {jb[ld].max():.3f} mm, '
                  f'max reach {max(rec[i][3] for i in ld):.2f} of femur+tibia, feet rho {min(rec[i][4] for i in ld) * 1e3:.2f}..{max(rec[i][4] for i in ld) * 1e3:.2f} mm (disc R {W.DISC_R * 1e3:.0f}), '
                  f'foot height {min(rec[i][5] for i in ld) * 1e3:.3f}..{max(rec[i][5] for i in ld) * 1e3:.3f} mm, max tarsus error {max(abs(rec[i][6]) for i in ld) * 1e3:.3f} mm', flush=True)
        for im, T, d0, d1 in s.tongue_check:
            v = s.Rcam[im].T @ (T - TR['eye'][im]); ang = lambda v: (math.degrees(math.atan2(v[0], -v[2])), math.degrees(math.atan2(v[1], -v[2])))
            print(f'@@ tongue dip at f{im}: target seen at {ang(v)[0]:.0f} deg right, {ang(v)[1]:.0f} deg up, {np.linalg.norm(v) * 1e3:.2f} mm from the eye, {float(s.surf_h(T)) * 1e3:.2f} mm over the floret surface; mouth-to-floret {d0 * 1e3:.2f}..{d1 * 1e3:.2f} mm, tongue {sum(s.tongue_len) * 1e3:.2f} mm (galea {s.tongue_len[0] * 1e3:.2f} + glossa {s.tongue_len[1] * 1e3:.2f})', flush=True)
        if HIVE and 'footL' in TR: s.hive_report()

    def hive_report(s):
        """Part 3 (WP-A, BEE_SEG=hive only): the walking rig on rows >= 480: the legs' IK, planted feet, antenna tips against film_hive.py's prediction."""
        import world_hive as WH
        r = range(HIVE_ROW0, NF)
        for nm, rec in s.leg_check.items():
            K = np.array([rec[i][2] for i in r]); jmp = np.linalg.norm(np.diff(K, axis=0), axis=1) * 1e3                     # knee in the body frame (in flight the body moves 25 mm a frame)
            Bd = np.array([rec[i][7] for i in r]); bend = np.degrees(np.arccos(np.clip((Bd[1:] * Bd[:-1]).sum(1), -1, 1))); reach = np.array([rec[i][3] for i in r])
            F = s.leg_pts[nm][3][HIVE_ROW0:]; c = TR['fc' + nm][HIVE_ROW0:] > .5; both = c[1:] & c[:-1]; sl = np.linalg.norm(np.diff(F, axis=0), axis=1)[both]
            hf = (np.einsum('ij,ij->i', F, TR['fn'][HIVE_ROW0:]) - TR['fpl'][HIVE_ROW0:]) if 'fn' in TR else F[:, 2] - WH.FLOOR_Z; te = np.array([rec[i][6] for i in r])   # v2: off their plane
            print(f'@@ hive: leg {nm} rows {HIVE_ROW0}-{NF - 1}: reach {reach.min():.2f}..{reach.max():.2f} of femur+tibia, knee jump max {jmp.max():.3f} mm, bend-plane turn max {bend.max():.1f} deg/frame '
                  f'(a flip ~180); planted {int(c.sum())} rows, sliding max {(sl.max() if len(sl) else 0.) * 1e3:.4f} mm, claws over the floor {hf[c].min() * 1e3:.3f}..{hf[c].max() * 1e3:.3f} mm; tarsus error max {abs(te).max() * 1e3:.3f} mm', flush=True)
        for nm in 'LR':
            P = s.ant_pts[nm]; kk = s.hive_ant_kk; tip = np.array([TR['eye'][i] + s.Rcam[i] @ (P[i][2] * kk[i]) for i in r]); want = TR['tip' + nm][HIVE_ROW0:]
            err = np.linalg.norm(tip - want, axis=1); wk = TR['walk'][HIVE_ROW0:] > .5; hz = tip[:, 2] - WH.FLOOR_Z
            print(f'@@ hive: antenna {nm} rows {HIVE_ROW0}-{NF - 1}: tip vs film_hive.py max {err.max() * 1e3:.4f} mm; walking rows: tip over the floor plane {hz[wk].min() * 1e3:.3f}..{hz[wk].max() * 1e3:.2f} mm', flush=True)

    # ------------------------------------------------------------------ flowers
    def flower(s, name, hc, hn, seed, lod, N=None, T=None, base=None, amp=.02):
        hc = np.asarray(hc, float); hn = G.unit(hn)
        if base is None: base = np.array([hc[0] - .30 * hc[2] * hn[0], hc[1] - .30 * hc[2] * hn[1], 0.]); base[2] = float(gz(base[0], base[1])) - .005
        head, (Fh, hcl), plant = G.daisy_plant(seed, hc, hn, lod, T, base, N=N)
        root = empty(name, base); s.roots.append((root, amp, name))
        obj(mesh(name + '_plant', plant, s.mG), name + '_plant', parent=root)
        body = head['body']; obj(mesh(name + '_head', dict(body, v=hcl + body['v'] @ Fh.T), s.mB), name + '_head', parent=root)
        f = head['florets']; g = np.random.default_rng(seed); Zw = f['Z'] @ Fh.T
        scatter(name + '_flo', s.me_flo, hcl + f['pos'] @ Fh.T, euler_z(Zw, g), f['scl'], f['idx'], dict(ring=f['ring']), parent=root)
        if name == 'hero': s.hero_flo = dict(pos=base + hcl + f['pos'] @ Fh.T, Z=Zw, scl=np.asarray(f['scl'], float).reshape(len(f['pos']), -1)[:, -1], idx=np.asarray(f['idx']),
                                             zmax=np.array([m['v'][:, 2].max() for m in s.T_flo])[np.asarray(f['idx'])])
        p = head['pollen']
        if len(p['pos']): scatter(name + '_pol', [s.me_pol], hcl + p['pos'] @ Fh.T, g.uniform(0, 6.28, (len(p['pos']), 3)), p['scl'][:, None] * g.uniform(.85, 1.15, (len(p['pos']), 3)), np.zeros(len(p['pos']), int), parent=root)
        return root

    def sway(s):
        """Hand-placed flowers rock about their stem base; still while the eye is close (it would shake the macro view)."""
        fr = np.arange(-1, NF + 1); tau = fr / FPS; eye = np.concatenate([TR['eye'][:1], TR['eye'], TR['eye'][-1:]])
        wd = np.array([math.cos(WIND_AZ), math.sin(WIND_AZ), 0])
        for j, (o, amp, nm) in enumerate(s.roots):
            g = np.random.default_rng(100 + j); hp = np.array(o.location); head = (C if nm == 'hero' else hp + np.array([0, 0, .5]))
            d = np.linalg.norm(eye - (C if nm == 'hero' else eye * 0 + hp + [0, 0, .45]), axis=1); k = ss(.035, .5, d) if nm == 'hero' else ss(.02, .25, d)
            ph = -hp @ wd * 1.3; a = amp * k * (.5 * np.sin(2 * np.pi * .42 * tau + ph + g.uniform(0, 6)) + .3 * np.sin(2 * np.pi * .97 * tau + ph * 2.4 + g.uniform(0, 6)) + .2 * np.sin(2 * np.pi * 2.1 * tau + g.uniform(0, 6)) + .3)
            b = amp * k * .5 * np.sin(2 * np.pi * 1.4 * tau + g.uniform(0, 6))
            ax = np.array([-wd[1], wd[0], 0]); q = [quat_of(G.rot(ax, a[i]) @ G.rot(wd, b[i])) for i in range(len(fr))]
            drive(o, fr, None, np.array(q)); o.cycles.use_motion_blur = True
            for ch in o.children: ch.cycles.use_motion_blur = True

    # ------------------------------------------------------------------ meadow
    def meadow(s):
        g = np.random.default_rng(W.SEED); MG = MT.grass(); sc = 'fast' if s.fast else ''
        # ground
        q = np.arange(-W.MEADOW - .5, W.MEADOW + .5001, .1); X, Y = np.meshgrid(q, q); Z = gz(X, Y)
        gm = G.sheet(np.stack([X, Y, Z], -1), np.stack([X, Y], -1) * .1); obj(mesh('ground', gm, MT.ground()), 'ground')
        # templates: tall tussocks, a low sward that closes the floor, dead thatch, separate flowering stems (so the path clearance can be tight)
        tall = [G.grass_clump(100 + i, n=int(g.integers(45, 70)), H=.42, spread=.05, rows=12) for i in range(10)]
        sward = [G.grass_clump(200 + i, n=150, H=.15, spread=.14, rows=6, lean=(.15, .8), droop=(.3, 1.2), width=(.002, .0045), dead=.18) for i in range(6)]
        thatch = [G.grass_clump(300 + i, n=24, H=.20, spread=.06, rows=6, lean=(1.15, 1.45), droop=(.1, .3), dead=.9, width=(.002, .004)) for i in range(3)]
        heads = []
        for i in range(10):
            hg = np.random.default_rng(400 + i); heads.append(G.seed_head(hg, .42 * hg.uniform(1.15, 1.8), 'spike' if i % 3 == 0 else 'panicle'))
        me_t = [mesh(f'grass{i}', m, MG) for i, m in enumerate(tall)]; et = np.array([ext(m) for m in tall])
        me_s = [mesh(f'sward{i}', m, MG) for i, m in enumerate(sward)]; es = np.array([ext(m) for m in sward])
        me_h = [mesh(f'thatch{i}', m, MG) for i, m in enumerate(thatch)]; eh = np.array([ext(m) for m in thatch])
        me_k = [mesh(f'stalk{i}', m, MG) for i, m in enumerate(heads)]; ek = np.array([ext(m) for m in heads])
        core = lambda x, y: (x > -5) & (x < 3.5) & (y > -3) & (y < 3.5)
        def put(name, meshes, E, x, y, scl, wa, tilt=.08, sink=.01, extra=None):
            ix = g.integers(0, len(meshes), len(x)); keep = clear(x, y, E[ix, 1] * scl, E[ix, 0] * scl) & clear_hero(x, y, E[ix, 1] * scl, E[ix, 0] * scl)
            s.cleared += int((~clear_hero(x, y, E[ix, 1] * scl, E[ix, 0] * scl)).sum()); x, y, scl, ix = x[keep], y[keep], scl[keep], ix[keep]
            if NEW: scl = scl * s.mow(name, x, y, E[ix, 1] * scl, E[ix, 0] * scl)          # long film: scale 0 = cut (no random draw; point count and order stay)
            Zn =np.stack([g.normal(0, tilt, len(x)), g.normal(0, tilt, len(x)), np.ones(len(x))], 1); pos = np.stack([x, y, gz(x, y) - sink], 1)
            o = scatter(name, meshes, pos, euler_z(Zn, g), scl, ix, extra, wind=wa * g.uniform(.7, 1.3, len(x))); print(f'@@   {name}: {len(x)}', flush=True); s.count += len(x); return o
        sp = 1.5 if s.fast else 1.; s.count = 0; s.cleared = 0                    # BEE_FAST (lite): the outer meadow, seen at grazing angles, is thinned; the core around the flight path stays (nearly) full
        def field(spm, spc, kc=1.):
            x, y = jgrid(g, -W.MEADOW, W.MEADOW, -W.MEADOW, W.MEADOW, spm * sp); m = ~core(x, y); x, y = x[m], y[m]; x2, y2 = jgrid(g, -5, 3.5, -3, 3.5, spc * (kc if s.fast else 1.)); return np.concatenate([x, x2]), np.concatenate([y, y2])
        def lower(x, y, hs): return hs * (.55 + .45 * ss(.08, .5, hand_d(x, y))) * (.7 + .3 * ss(.15, .6, hero_d(x, y)))
        x, y = field(.17, .13, 1.12); dens = nz2(x, y, 1.3, 11); keep = g.random(len(x)) < .5 + .6 * dens; x, y = x[keep], y[keep]
        put('grass', me_t, et, x, y, lower(x, y, (.62 + .55 * nz2(x, y, .8, 12)) * g.uniform(.85, 1.15, len(x))), math.radians(2.6))
        x, y = field(.21, .16); put('sward', me_s, es, x, y, g.uniform(.75, 1.3, len(x)), math.radians(2.))
        x, y = jgrid(g, -5, 3.5, -3, 3.5, .22); put('thatch', me_h, eh, x, y, g.uniform(.8, 1.3, len(x)), math.radians(.5), sink=.0)
        n = int(7. * (2 * W.MEADOW) ** 2 / (1.25 if s.fast else 1.) ** 2); x = g.uniform(-W.MEADOW, W.MEADOW, n); y = g.uniform(-W.MEADOW, W.MEADOW, n); m = (g.random(n) < .45 + .55 * nz2(x, y, 1., 13)) & (hand_d(x, y) > .1); x, y = x[m], y[m]
        put('stalks', me_k, ek, x, y, lower(x, y, g.uniform(.8, 1.15, len(x))), math.radians(3.2), tilt=.05)        # flowers in the grass
        dz = [G.daisy_plant(500 + i, (g.normal(0, .02), g.normal(0, .02), g.uniform(.34, .55)), (g.normal(0, .25), g.normal(0, .25), 1.), 1, N=260) for i in range(8)]
        me_d = []
        for i, (hd_, (Fh, hcl), pl) in enumerate(dz):
            b = hd_['body']; fm = G.florets_mesh(hd_, 1, 600 + i); me_d.append(mesh_parts(f'daisy{i}', [(pl, s.mG), (dict(b, v=hcl + b['v'] @ Fh.T), s.mB), (dict(fm, v=hcl + fm['v'] @ Fh.T), s.mFr)]))
        ed = np.array([(.06, hcl[2] + .01) for _, (_, hcl), _ in dz])
        mc = MT.clover(); cl = [G.clover_plant(700 + i) for i in range(6)]; me_c = [mesh(f'clover{i}', m, mc) for i, m in enumerate(cl)]; ec = np.array([ext(m) for m in cl])
        mr = MT.red_clover(); rc = [G.clover_plant(720 + i, True) for i in range(4)]; me_r = [mesh(f'redclover{i}', m, mr) for i, m in enumerate(rc)]; er = np.array([ext(m) for m in rc])
        mb = MT.buttercup(); bc = [G.buttercup_plant(740 + i) for i in range(6)]; me_b = [mesh(f'buttercup{i}', m, mb) for i, m in enumerate(bc)]; eb = np.array([ext(m) for m in bc])
        def flowers(n, mask_seed, thr, core_boost):
            x = g.uniform(-W.MEADOW, W.MEADOW, n); y = g.uniform(-W.MEADOW, W.MEADOW, n); w = nz2(x, y, 1.1, mask_seed); k = (w > thr) | (core(x, y) & (g.random(n) < core_boost)); k &= hand_d(x, y) > .12; return x[k], y[k]
        x, y = flowers(9000, 21, .62, .10); put('daisies', me_d, ed, x, y, g.uniform(.85, 1.15, len(x)), math.radians(2.2), tilt=.06)
        x, y = flowers(26000, 22, .66, .0); put('clover', me_c, ec, x, y, g.uniform(.8, 1.3, len(x)), math.radians(1.5), tilt=.05)
        x, y = flowers(3000, 23, .70, .05); put('redclover', me_r, er, x, y, g.uniform(.85, 1.2, len(x)), math.radians(2.), tilt=.06)
        x, y = flowers(5000, 24, .66, .06); put('buttercups', me_b, eb, x, y, g.uniform(.85, 1.2, len(x)), math.radians(2.6), tilt=.06)
        s.me_far = dict(grass=me_t, daisy=me_d); s.tpl = dict(tall=(me_t, et), sward=(me_s, es), thatch=(me_h, eh), stalk=(me_k, ek), daisy=(me_d, ed), clover=(me_c, ec), red=(me_r, er), butter=(me_b, eb)); print(f'@@ meadow instances: {s.count} ({s.cleared} removed within {CLEAR_HERO * 100:.0f} cm of the hero head)', flush=True)

    # ------------------------------------------------------------------ beyond the meadow
    def far(s):
        g = np.random.default_rng(W.SEED + 1); mf = MT.far_ground()
        r = np.concatenate([np.linspace(11, 60, 50), np.geomspace(61, 5000, 70)]); a = np.linspace(0, 2 * np.pi, 257)[:-1]; R, A = np.meshgrid(r, a, indexing='ij'); X, Y = R * np.cos(A), R * np.sin(A)
        Z = zf(X, Y) - .03 * (1 - ss(17.5, 20, R)); obj(mesh('far_ground', G.ringsheet(np.stack([X, Y, Z], -1)[::-1] * np.array([1, 1, 1])[None, None], uv=None), mf), 'far_ground')
        # sparser sward out to 55 m
        n = 45000 if not s.fast else 20000; rr = np.sqrt(g.uniform(12.2 ** 2, 55 ** 2, n)); aa = g.uniform(0, 2 * np.pi, n); x, y = rr * np.cos(aa), rr * np.sin(aa); m = (np.abs(x) > W.MEADOW) | (np.abs(y) > W.MEADOW); x, y = x[m], y[m]
        hs = (.8 + .5 * nz2(x, y, .5, 31)) * g.uniform(.85, 1.2, len(x)); pos = np.stack([x, y, zf(x, y) - .01], 1); Zn = np.stack([g.normal(0, .08, len(x)), g.normal(0, .08, len(x)), np.ones(len(x))], 1)
        scatter('far_grass', s.me_far['grass'], pos, euler_z(Zn, g), hs, g.integers(0, len(s.me_far['grass']), len(x)), wind=math.radians(2.) * np.ones(len(x)))
        n = 4000; rr = np.sqrt(g.uniform(12.5 ** 2, 40 ** 2, n)); aa = g.uniform(0, 2 * np.pi, n); x, y = rr * np.cos(aa), rr * np.sin(aa); m = ((np.abs(x) > W.MEADOW) | (np.abs(y) > W.MEADOW)) & (nz2(x, y, .6, 33) > .5); x, y = x[m], y[m]
        scatter('far_daisies', s.me_far['daisy'], np.stack([x, y, zf(x, y)], 1), euler_z(np.tile([0, 0, 1.], (len(x), 1)), g), g.uniform(.9, 1.2, len(x)), g.integers(0, len(s.me_far['daisy']), len(x)))
        # woodland edge: a belt of many smaller crowns 250-420 m out (2-4 degrees tall), several rows deep, with gaps that show hazy hills beyond;
        # nearer only low hedgerows (90-230 m) and a few lone field trees. Haze and the tree shader turn it blue-grey and soft with distance.
        mt = MT.tree(); kinds = [0, 0, 0, 0, 0, 0, 0, 2, 2, 2, 1, 1]; trees = []
        for i, kd in enumerate(kinds):
            H_ = g.uniform(18, 22) if kd == 1 else g.uniform(11, 17); Wd_ = g.uniform(6.5, 8.) if kd == 1 else H_ * g.uniform(.7, 1.)
            trees.append(mesh(f'tree{i}', G.far_tree(900 + i, H_, Wd_, kd), mt))
        pk = np.array([1. if k != 1 else .12 for k in kinds]); pk /= pk.sum()                # the odd taller tree above the canopy line
        hedges = [mesh(f'hedge{i}', G.hedge(950 + i, 30., 3.0, 2.6), mt) for i in range(3)]
        P, E, S, I = [], [], [], []; s.under = []
        def tree_at(x, y, sc_, sink=.8): P.append((x, y, zf(x, y) - sink)); E.append((g.normal(0, .03), g.normal(0, .03), g.uniform(0, 6.28))); S.append(sc_); I.append(g.choice(len(trees), p=pk))
        for az in np.arange(0, 2 * np.pi, .011):
            gp = nz2(np.array(np.cos(az) * 6), np.array(np.sin(az) * 6), 1.2, 41)
            if gp < .30: continue                                                   # gaps in the belt
            rad = 250 + 150 * nz2(np.array(np.cos(az) * 3.), np.array(np.sin(az) * 3.), 1., 42); thin = .75 + .4 * ss(.30, .55, gp)     # lower and sparser toward a gap
            for j in range(g.integers(1, 4)): r_ = rad + abs(g.normal(0, 16)); a_ = az + g.normal(0, .005); tree_at(r_ * np.cos(a_), r_ * np.sin(a_), g.uniform(.7, 1.2) * thin)
            if g.random() < .5: r_ = rad - 5 + g.normal(0, 2); s.under.append((r_ * np.cos(az), r_ * np.sin(az), az + np.pi / 2))      # scrub along the woodland edge
        for k in range(6):                                                          # lone field trees
            rad = g.uniform(150, 230); az = g.uniform(0, 2 * np.pi); tree_at(rad * np.cos(az), rad * np.sin(az), g.uniform(.85, 1.1), 2.5)
        scatter('trees', trees, np.array(P), np.array(E), np.array(S), np.array(I)); print(f'@@   trees: {len(P)}', flush=True)
        P, E, I = [], [], []
        for k in range(8):                                                          # hedgerows: lines of 30 m pieces
            rad = g.uniform(90, 200); az = g.uniform(0, 2 * np.pi); c = np.array([rad * np.cos(az), rad * np.sin(az)]); dirn = az + np.pi / 2 + g.normal(0, .5); L = g.uniform(80, 220)
            for u in np.arange(-L / 2, L / 2, 27):
                p = c + u * np.array([np.cos(dirn), np.sin(dirn)])
                if np.hypot(*p) > 85: P.append((p[0], p[1], zf(p[0], p[1]) - .2)); E.append((0, 0, dirn + g.normal(0, .05))); I.append(g.integers(0, 3))
        for x, y, a_ in s.under: P.append((x, y, zf(x, y) - .3)); E.append((0, 0, a_ + g.normal(0, .1))); I.append(g.integers(0, 3))
        scatter('hedges', hedges, np.array(P), np.array(E), np.stack([g.uniform(.85, 1.25, len(P))] * 2 + [g.uniform(.8, 1.25, len(P))], 1), np.array(I)); print(f'@@   hedge pieces: {len(P)}', flush=True)
    # ------------------------------------------------------------------ long film extras (BEE_SEG=new only; PLAN-long.md F, G). Every extra has its own
    # default_rng(9000 + k); nothing here draws from the meadow's or far()'s generators, and W.FLYBY / W.NEAR_HERO / hand_d / W.MEADOW / W.SEED stay as they are.
    def mow(s, name, x, y, h, rad):
        """Factor 1 or 0 per meadow plant (called from put(), after its keep mask, with no random draw): 0 = cut, i.e. inside the mown ring round the hive
        or within MOW_CLR of the new flight path. A plant is cut only if neither it nor its sun shadow is ever in one of the 180 reused frames; any other is kept
        and counted as a conflict (then the path must change, not the plant)."""
        L = _long(); f = np.ones(len(x))
        if not hasattr(s, 'zeroed'): s.zeroed, s.zeroed_lab, s.conflicts = [], [], []
        r, th = hive_polar(x, y); ring = r - rad < L['ring'](th); near = near_path(L['plow'], x, y, h, rad, MOW_CLR); j = np.nonzero(ring | near)[0]
        z0 = gz(x[j], y[j]) - .01; free = ~seen_plants(L['view'], x[j], y[j], z0, h[j], rad[j]) if len(j) else np.zeros(0, bool)
        cut = j[free]; f[cut] = 0.; s.zeroed.append(np.stack([x[cut], y[cut], z0[free], h[cut], rad[cut]], 1)); s.zeroed_lab += [name] * len(cut)
        bad = j[~free]; s.conflicts += [(name, float(x[q]), float(y[q]), float(h[q]), bool(ring[q])) for q in bad]
        print(f'@@ new:   {name}: {len(cut)} cut to scale 0 (mown ring {int(ring.sum())}, within {MOW_CLR * 100:.0f} cm of the new path {int(near.sum())}); '
              f'left standing because they or their shadow are seen in an old frame: {len(bad)}', flush=True)
        return f

    def extras(s):
        L = _long(); s.man = dict(box_lo=[], box_hi=[], box_lab=[], plants=[], plant_lab=[], bees=None)
        th = np.radians(np.arange(0, 360, 30) - 180)
        print(f'@@ new: flight path from {L["src"]} ({len(L["path"])} points, {len(L["plow"])} below {CANOPY + .05:.2f} m away from the old path); '
              f'mown ring radius {L["ring"](th).min():.2f}..{L["ring"](th).max():.2f} m', flush=True)
        if getattr(s, 'conflicts', None): print(f'@@ new: WARNING {len(s.conflicts)} meadow plants could not be cut (seen in an old frame); first {s.conflicts[:5]}', flush=True)
        s.hive(); s.entrance_bees(); s.lawn(); s.patch(); s.save_manifest()

    def _box(s, lab, V): V = np.asarray(V, float).reshape(-1, 3); s.man['box_lo'].append(V.min(0)); s.man['box_hi'].append(V.max(0)); s.man['box_lab'].append(lab)
    def _plants(s, lab, x, y, z0, h, rad): s.man['plants'].append(np.stack([x, y, z0, h, rad], 1)); s.man['plant_lab'] += [lab] * len(x)

    def hive(s):
        """A Langstroth hive on a wooden stand (G.1), built to world_long: two concrete pads, legs and rails; bottom board with landing board, rails and an
        entrance reducer (slot 90 x 10 mm, dark inside); two deep boxes and a shallow super (cream, pale blue, pale yellow) with hand-holds, each a few mm off;
        a telescoping roof with a galvanised top and a brick on it. Hive-local frame: x out of the entrance, z up, origin on the ground under the centre."""
        L = _long(); WL = L['WL']; g = np.random.default_rng(9000); Rh, C0 = L['Rh'], L['C0']
        def gl(u, v): p = C0 + Rh @ np.array([u, v, 0.]); return float(gz(p[0], p[1]))
        YX = G.rot_z(math.pi / 2); XZ = G.rot((0, 1, 0), -math.pi / 2)                       # a board along local y / standing up
        parts = {k: [] for k in ('paint', 'wood', 'conc', 'metal', 'cav', 'brick')}
        def box(kind, lab, size, ctr, R=None, yaw=0., **kw):
            m = G.bevel_box(size, c=float(g.random()), **kw); RR = G.rot_z(yaw) @ (np.eye(3) if R is None else R)
            m = G.xf_x(m, RR, ctr); parts[kind].append(m); s._box('hive ' + lab, m['v'] @ Rh.T + C0)
        ST, D, Wd, LB = WL.HIVE_STAND, WL.HIVE_DEPTH, WL.HIVE_WIDTH, WL.LANDING_BOARD; hd, hw = D / 2, Wd / 2
        legs = [(su * .24, sv * .1775) for su in (-1, 1) for sv in (-1, 1)]; g0 = float(np.mean([gl(u, v) for u, v in legs] + [gl(0, 0)]))
        for su in (-1, 1): box('conc', 'pad', (.17, .50, .05), (su * .24, g.normal(0, .01), g0 - .012), yaw=g.normal(0, .04), b=.006)
        top = g0 + .013; zr = ST - .095
        for u, v in legs: Lg = zr - top + .002; box('wood', 'leg', (Lg, .07, .07), (u + g.normal(0, .003), v, top + Lg / 2), XZ, yaw=g.normal(0, .02), b=.003)
        for sv in (-1, 1): box('wood', 'rail', (.67, .045, .095), (.035, sv * .19, ST - .0475), b=.003)
        for su in (-1, 1): box('wood', 'cross rail', (.335, .045, .095), (su * .24, 0, ST - .0475), YX, b=.003)
        fl, rh, sw, sh = .02, .022, .09, .01; zf = ST + fl                                     # floor, rail height, slot width and height
        box('wood', 'floor + landing board', (D + LB, Wd, fl), (LB / 2, 0, ST + fl / 2), b=.002)
        for sv in (-1, 1): box('wood', 'bottom rail', (D, .02, rh), (0, sv * (hw - .01), zf + rh / 2), b=.002)
        box('wood', 'back rail', (Wd - .04, .02, rh), (-hd + .01, 0, zf + rh / 2), YX, b=.002)
        wq = hw - .02 - sw / 2
        for sv in (-1, 1): box('wood', 'entrance reducer', (wq, .02, rh), (hd - .01, sv * (sw / 2 + wq / 2), zf + rh / 2), YX, b=.002)
        box('wood', 'reducer top', (sw + .004, .02, rh - sh), (hd - .01, 0, zf + sh + (rh - sh) / 2), YX, b=.0015)
        box('cav', 'cavity', (hd - .02 + .20, Wd - .04, rh - .0008), ((-hd + .02 + .20) / 2, 0, zf + rh / 2), b=.001)
        z = zf + rh
        for i, (H, kk) in enumerate(((.24, 0.), (.24, 1.), (.17, 2.))):                       # deep, deep, shallow super
            cz = H / 2 - (.06 if H > .2 else .05); pk = [(0, 1, 0., cz, .10, .025, .014), (0, -1, 0., cz, .10, .025, .014), (1, 1, 0., cz, .13, .025, .014), (1, -1, 0., cz, .13, .025, .014)]
            box('paint', f'box {i}', (D, Wd, H), (g.normal(0, .0015), g.normal(0, .0015), z + H / 2), yaw=g.normal(0, .004), b=.003, k=kk, pockets=pk); z += H
        zr = z - .05; ro = (g.normal(0, .002), g.normal(0, .002)); ry = g.normal(0, .006)           # telescoping roof: its skirt hangs 5 cm over the super
        box('paint', 'roof', (.56, .46, .08), (ro[0], ro[1], zr + .04), yaw=ry, b=.003, k=3.)
        box('metal', 'roof sheet', (.566, .466, .026), (ro[0], ro[1], zr + .069), yaw=ry, b=.0015)
        box('brick', 'brick', (.215, .1025, .065), (-.05, .04, zr + .082 + .0325), yaw=.35 + g.normal(0, .05), b=.004)
        mats = dict(paint=MT.hive_paint(), wood=MT.hive_wood(), conc=MT.concrete(), metal=MT.hive_metal(), cav=MT.hive_cavity(), brick=MT.brick())
        Mw = np.eye(4); Mw[:3, :3] = Rh; Mw[:3, 3] = C0
        for kk, lst in parts.items(): obj(mesh('hive_' + kk, G.merge_x(lst), mats[kk], attrs=G.XATTR), 'hive_' + kk, M=Mw)
        s.hive_top = zr + .147; print(f'@@ new:   hive: {sum(len(v) for v in parts.values())} parts, {s.hive_top:.2f} m tall, entrance at {np.round(WL.ENTRANCE, 3)}', flush=True)

    def entrance_bees(s, n=26):
        """Young bees on orientation flights in front of the entrance (G.2), facing the hive on looping paths 0.2-1.0 m out, and 3 foragers flying in and out.
        Positions are functions of scene time (frame / 30), keyed every frame; they swerve round the camera (never within ~0.3 m of the eye)."""
        L = _long(); WL = L['WL']; g = np.random.default_rng(9001); Rh, C0 = L['Rh'], L['C0']; E = np.array([WL.HIVE_DEPTH / 2, 0., WL.HIVE_STAND + .025])
        body, wing = G.small_bee(9200); mb, mw = mesh('entrance_bee', body, MT.bee_body()), mesh('entrance_bee_wings', wing, MT.wing_blur())
        t = np.arange(NF) / FPS; fr = np.arange(NF); eye = (TR['eye'] - C0) @ Rh; up = np.array([0, 0, 1.]); allP = []
        for j in range(n):
            vis = np.ones(NF); wing_on = np.ones(NF)
            if j < n - 3:                                                                       # hovering in arcs, facing the hive
                c = np.array([E[0] + g.uniform(.28, .80), g.uniform(-.42, .42), g.uniform(.45, .95)]); A = np.array([g.uniform(.03, .10), g.uniform(.08, .24), g.uniform(.03, .10)])
                fv = g.uniform(.35, .85); f = np.array([fv * g.uniform(.55, 1.6), fv, g.uniform(.2, .6)]); ph = g.uniform(0, 6.283, 3)
                P = c + A * np.sin(2 * np.pi * f * t[:, None] + ph) + np.array([.03, .10, .05]) * np.sin(2 * np.pi * g.uniform(.04, .09) * t[:, None] + g.uniform(0, 6.283, 3))
                P = P + .004 * np.sin(2 * np.pi * g.uniform(4, 7, 3) * t[:, None] + g.uniform(0, 6.283, 3))
            else:                                                                               # a forager: flies in, lands on the board, walks in; later walks out and flies off
                Tc = g.uniform(4.2, 6.); t0 = g.uniform(0, Tc); s_ = (t + t0) % Tc; vb = g.uniform(-.025, .025)
                a1, a2 = g.uniform(-.7, .7), g.uniform(-.7, .7); S1 = E + 1.8 * np.array([np.cos(a1), np.sin(a1), .25]); S2 = E + 1.8 * np.array([np.cos(a2), np.sin(a2), .35])
                B = np.array([E[0] + .035, vb, E[2] - .005 + .0022]); In = np.array([E[0] - .035, vb * .3, E[2] - .005 + .0022]); P = np.zeros((NF, 3))
                for i, q in enumerate(s_):
                    if q < 1.4: u = q / 1.4; P[i] = S1 + (B - S1) * (1 - (1 - u) ** 2) + np.array([0, .12, .05]) * np.sin(np.pi * u) * np.sign(a1 + 1e-3)
                    elif q < 2.0: u = ss(1.4, 2.0, q); P[i] = B + (In - B) * u; wing_on[i] = 0
                    elif q < 2.6: P[i] = In; vis[i] = 0; wing_on[i] = 0
                    elif q < 3.0: u = ss(2.6, 3.0, q); P[i] = In + (B - In) * u; wing_on[i] = 0
                    elif q < 4.2: u = (q - 3.0) / 1.2; P[i] = B + (S2 - B) * u * u
                    else: P[i] = S2; vis[i] = 0
                vis = np.minimum(vis, 1 - ss(1.5, 1.8, np.linalg.norm(P - E, axis=1)))             # gone (scale 0) at the far ends, where it jumps back
            d = P - eye; dn = np.linalg.norm(d, axis=1); Rd = .30; P = eye + d * ((dn + Rd * np.exp(-(dn / Rd) ** 2)) / np.maximum(dn, 1e-6))[:, None]   # swerve round the camera
            P[:, 0] = np.maximum(P[:, 0], E[0] + .03 * (wing_on > 0))
            look = np.array([E[0], 0., E[2] + .12]) - P; look[:, 2] *= .25; F = G.unit(look)
            if j >= n - 3:                                                                      # a forager faces where it goes (in on the way in, out on the way out)
                vel = np.gradient(P, axis=0); vel[:, 2] *= .3; sp_ = np.linalg.norm(vel, axis=1)
                for i in range(NF):
                    if sp_[i] > 2e-4: F[i] = vel[i] / sp_[i]
                    elif i: F[i] = F[i - 1]
            yw = .2 * np.sin(2 * np.pi * g.uniform(.5, 1.2) * t + g.uniform(0, 6.283)); cy, sy = np.cos(yw), np.sin(yw)
            F = np.stack([F[:, 0] * cy - F[:, 1] * sy, F[:, 0] * sy + F[:, 1] * cy, F[:, 2]], 1)
            X = G.unit(F + up * np.where(wing_on > 0, .35, 0.)[:, None]); Z = G.unit(up - X * (X @ up)[:, None]); Y = np.cross(Z, X)
            Rw = np.einsum('ij,njk->nik', Rh, np.stack([X, Y, Z], 2)); Pw = C0 + P @ Rh.T; sc_ = g.uniform(.94, 1.06)
            o = obj(mb, f'entrance_bee{j}'); drive(o, fr, Pw, np.array([quat_of(R_) for R_ in Rw])); animate(o, 'scale', fr, np.repeat((vis * sc_)[:, None], 3, 1)); o.cycles.use_motion_blur = True
            w = obj(mw, f'entrance_bee{j}_wings', parent=o); animate(w, 'scale', fr, np.repeat(wing_on[:, None], 3, 1)); w.cycles.use_motion_blur = True; w.visible_shadow = False
            allP.append(np.where(vis[:, None] > 0, Pw, np.nan))
        s.man['bees'] = np.array(allP); dmin = np.nanmin(np.linalg.norm(np.array(allP) - TR['eye'][None], axis=2))
        print(f'@@ new:   entrance bees: {n} ({n - 3} hovering 0.3-1.0 m out, 3 flying in and out), nearest to the eye {dmin:.2f} m', flush=True)

    def lawn(s):
        """The mown ring round the hive (G.3): its meadow plants are cut by mow(); here a short lawn sward (cut blades 4-8 cm) with low clover, longer tufts
        round the stand legs the mower missed, and bare trodden soil under the stand and in front of the entrance."""
        L = _long(); Rh, C0 = L['Rh'], L['C0']; MG = MT.grass(); view = L['view']
        th = np.linspace(0, 2 * np.pi, 72, endpoint=False); Rs = .50 + .07 * np.sin(3 * th + .5) + .05 * np.sin(5 * th + 2.) + .14 * np.exp(-(((th + np.pi) % (2 * np.pi) - np.pi) / .55) ** 2)
        so = np.array([.05, 0.]); dm = G.disc_sheet(Rs, 10); v = dm['v'][:, :2] + so; Vw = C0[:2] + v @ Rh[:2, :2].T
        z = gz(Vw[:, 0], Vw[:, 1]) + .0025 + .002 * (nz2(Vw[:, 0], Vw[:, 1], 9., 977) - .5); sm = dict(dm, v=np.c_[Vw, z]); obj(mesh('hive_soil', sm, MT.soil()), 'hive_soil'); s._box('soil', sm['v'])
        def soil_r(x, y):
            q = ((np.stack([x, y], 1) - C0[:2]) @ Rh[:2, :2]) - so; return np.hypot(q[:, 0], q[:, 1]), np.interp(np.arctan2(q[:, 1], q[:, 0]) % (2 * np.pi), np.r_[th, 2 * np.pi], np.r_[Rs, Rs[0]])
        tpl = [G.lawn_clump(9100 + i, n=70 + 8 * i, H=.068, spread=.055) for i in range(6)]; me = [mesh(f'lawn{i}', m, MG) for i, m in enumerate(tpl)]; Et = np.array([ext(m) for m in tpl])
        g = np.random.default_rng(9002); Rmax = float(L['ring'](np.linspace(-np.pi, np.pi, 361)).max()) + .15
        x, y = jgrid(g, C0[0] - Rmax, C0[0] + Rmax, C0[1] - Rmax, C0[1] + Rmax, .058)                                 # dense enough to close over the floor (test still: 8.5 cm read as dots)
        n = len(x); sc = g.uniform(.75, 1.2, n); ix = g.integers(0, len(tpl), n); Zt = g.normal(0, .10, (n, 2)); tw = g.normal(0, 1, (n, 3)); wa = g.uniform(.7, 1.3, n)
        r, thh = hive_polar(x, y); Rr = L['ring'](thh); rs, Rsi = soil_r(x, y); m = (r < Rr + .10) & (rs > Rsi - .05)
        sc = sc * (1 + .5 * ss(Rr - .3, Rr + .05, r)) * (.6 + .4 * ss(Rsi - .05, Rsi + .25, rs))       # a little longer at the mower's edge, thin at the soil
        s._scatter_new('lawn', me, Et, x, y, sc, ix, Zt, tw, wa, math.radians(1.3), m, .006)
        g = np.random.default_rng(9003); me_c, ec = s.tpl['clover']; A = (2 * Rmax) ** 2; n = int(A * 40); x = g.uniform(C0[0] - Rmax, C0[0] + Rmax, n); y = g.uniform(C0[1] - Rmax, C0[1] + Rmax, n)
        sc = g.uniform(.38, .58, n); ix = g.integers(0, len(me_c), n); Zt = g.normal(0, .05, (n, 2)); tw = g.normal(0, 1, (n, 3)); wa = g.uniform(.7, 1.3, n)
        r, thh = hive_polar(x, y); rs, Rsi = soil_r(x, y); m = (r < L['ring'](thh) - .05) & (rs > Rsi + .05) & (nz2(x, y, 2.2, 931) > .52)
        s._scatter_new('lawn_clover', me_c, ec, x, y, sc, ix, Zt, tw, wa, math.radians(1.0), m, .01)
        g = np.random.default_rng(9012); me_s, es = s.tpl['sward']; P_ = []
        for su in (-1, 1):
            for sv in (-1, 1):
                for k in range(3): P_.append((su * .24 + g.normal(0, .06), sv * .1775 + g.normal(0, .07)))
        P_ = np.array(P_) @ Rh[:2, :2].T + C0[:2]; n = len(P_); sc = g.uniform(.45, .75, n); ix = g.integers(0, len(me_s), n); Zt = g.normal(0, .08, (n, 2)); tw = g.normal(0, 1, (n, 3)); wa = g.uniform(.7, 1.3, n)
        s._scatter_new('stand_tufts', me_s, es, P_[:, 0], P_[:, 1], sc, ix, Zt, tw, wa, math.radians(1.6), np.ones(n, bool), .01)

    def _scatter_new(s, name, meshes, E, x, y, sc, ix, Zt, tw, wa, amp, m, sink, z0=None):
        """Scatter the masked candidates (random values drawn beforehand for all of them), dropping any whose plant or shadow would be in an old frame."""
        z = (gz(x, y) if z0 is None else z0) - sink; h, rad = E[ix, 1] * sc, E[ix, 0] * sc; j = np.nonzero(m)[0]
        ok = ~seen_plants(_long()['view'], x[j], y[j], z[j], h[j], rad[j]) if len(j) else np.zeros(0, bool); dropped = int((~ok).sum()); j = j[ok]
        if not len(j): print(f'@@ new:   {name}: 0', flush=True); return None
        Zn = np.c_[Zt[j], np.ones(len(j))]; Zn /= np.linalg.norm(Zn, axis=1, keepdims=True); X = np.cross(Zn, tw[j])
        o = scatter(name, meshes, np.c_[x[j], y[j], z[j]], euler_from(X, Zn), sc[j], ix[j], wind=amp * wa[j]); s._plants(name, x[j], y[j], z[j], h[j], rad[j])
        print(f'@@ new:   {name}: {len(j)}' + (f' ({dropped} dropped: seen in an old frame)' if dropped else ''), flush=True); return o

    def patch(s):
        """More meadow along the way home (G.3, A.4): the outer field is about 3x sparser than the core, which shows from 1-2 m up. Where neither a plant nor
        its shadow is ever in an old frame, add the meadow's own templates (own RNGs) up to core density: within ~7 m of the new path, also beyond the meadow
        square behind the hive (with flowers there and a floor sheet that sinks under the far field at its rim). Density ramps in over ~1 m at every edge."""
        L = _long(); view, HC = L['view'], L['WL'].HIVE_C; X0, X1, Y0, Y1 = -18.6, -3.0, -17.0, 2.5; t1 = time.time()
        cs = .25; gx = np.arange(X0, X1 + 1e-9, cs); gy = np.arange(Y0, Y1 + 1e-9, cs); GX, GY = np.meshgrid(gx, gy); cx, cy = GX.ravel(), GY.ravel()
        sn = seen_plants(view, cx, cy, gz(cx, cy), np.full(len(cx), .6), np.full(len(cx), .08)); dnf = np.full(len(cx), 99.); q = np.c_[cx[sn], cy[sn]]
        if len(q):
            for a in range(0, len(cx), 2000): dnf[a:a + 2000] = np.sqrt(((np.c_[cx[a:a + 2000], cy[a:a + 2000]][:, None] - q[None]) ** 2).sum(-1)).min(1)
        Pp = L['path'][::5, :2]
        def dist_path(x, y):
            out = np.empty(len(x))
            for a in range(0, len(x), 4000): out[a:a + 4000] = np.sqrt(((np.c_[x[a:a + 4000], y[a:a + 4000]][:, None] - Pp[None]) ** 2).sum(-1)).min(1)
            return out
        def weight(x, y):
            i = np.clip(np.round((x - X0) / cs).astype(int), 0, len(gx) - 1); k = np.clip(np.round((y - Y0) / cs).astype(int), 0, len(gy) - 1)
            outside = (np.abs(x) > 12.) | (np.abs(y) > 12.); w = ss(8., 6.5, dist_path(x, y)) * ss(.3, 1.3, dnf[k * len(gx) + i]) * np.where(outside, ss(9., 7., np.hypot(x - HC[0], y - HC[1])), 1.)
            r, th = hive_polar(x, y); return w * (r > L['ring'](th) + .03), outside
        def zground(x, y, w=None):
            inside = (np.abs(x) <= W.MEADOW + .5) & (np.abs(y) <= W.MEADOW + .5); w = weight(x, y)[0] if w is None else w; R = np.hypot(x, y)
            return np.where(inside, gz(x, y), np.maximum(gz(x, y) - .045 * (1 - ss(.1, .6, w)), zf(x, y) - .03 * (1 - ss(17.5, 20, R))))
        core = lambda x, y: (x > -5) & (x < 3.5) & (y > -3) & (y < 3.5)
        fs = 1.5 if s.fast else 1.; tp = s.tpl; counts = {}
        def layer(name, key, seed, spc, outer_sp, amp, scl_fn, keep_fn=None, tilt=.08, flowers_only=False, dens=None):
            g = np.random.default_rng(seed); me, E = tp[key]
            if dens is None: x, y = jgrid(g, X0, X1, Y0, Y1, spc)
            else: n = int(dens * (X1 - X0) * (Y1 - Y0)); x = g.uniform(X0, X1, n); y = g.uniform(Y0, Y1, n)
            n = len(x); u1 = g.random(n); u2 = g.random(n); hs = g.uniform(.85, 1.15, n); ix = g.integers(0, len(me), n); Zt = g.normal(0, tilt, (n, 2)); tw = g.normal(0, 1, (n, 3)); wa = g.uniform(.7, 1.3, n)
            w, outside = weight(x, y); Ex = np.where(core(x, y), 1., np.where(outside, 0., (spc / outer_sp) ** 2 if outer_sp else 0.))
            m = (u1 < w * (1 - Ex)) & (outside if flowers_only else True)
            if keep_fn is not None: m &= keep_fn(x, y, u2)
            o = s._scatter_new(name, me, E, x, y, scl_fn(x, y, hs), ix, Zt, tw, wa, amp, m, .01, zground(x, y, w)); counts[name] = 0 if o is None else len(o.data.vertices)
        layer('patch_grass', 'tall', 9004, .13 * (1.12 if s.fast else 1.), .17 * fs, math.radians(2.6), lambda x, y, hs: (.62 + .55 * nz2(x, y, .8, 12)) * hs, lambda x, y, u: u < .5 + .6 * nz2(x, y, 1.3, 11))
        layer('patch_sward', 'sward', 9005, .16, .21 * fs, math.radians(2.), lambda x, y, hs: .75 + .55 * (hs - .85) / .3)
        layer('patch_thatch', 'thatch', 9006, .22, 0, math.radians(.5), lambda x, y, hs: .8 + .5 * (hs - .85) / .3)
        A = (2 * W.MEADOW) ** 2; nst = 7. * A / (1.25 if s.fast else 1.) ** 2
        layer('patch_stalks', 'stalk', 9007, 0, 0, math.radians(3.2), lambda x, y, hs: .8 + .35 * (hs - .85) / .3, lambda x, y, u: u < .45 + .55 * nz2(x, y, 1., 13), .05, True, nst / A)
        for name, key, seed, n_, ms, thr, amp, lo, hi in (('patch_daisies', 'daisy', 9008, 9000, 21, .62, 2.2, .85, 1.15), ('patch_clover', 'clover', 9009, 26000, 22, .66, 1.5, .8, 1.3),
                                                            ('patch_redclover', 'red', 9010, 3000, 23, .70, 2., .85, 1.2), ('patch_buttercups', 'butter', 9011, 5000, 24, .66, 2.6, .85, 1.2)):
            layer(name, key, seed, 0, 0, math.radians(amp), lambda x, y, hs, lo=lo, hi=hi: lo + (hi - lo) * (hs - .85) / .3, lambda x, y, u, ms=ms, thr=thr: nz2(x, y, 1.1, ms) > thr, .06, True, n_ / A)
        # floor sheet beyond the meadow square (meadow ground material), only where free; it sinks under the far field where the patch thins out
        q = np.arange(-18.6, 2.5001, .1); X, Y = np.meshgrid(q[q <= -12.4], np.arange(-17., 2.5001, .1)); X2, Y2 = np.meshgrid(np.arange(-12.4, -2.9999, .1), np.arange(-17., -12.3999, .1))
        for Xa, Ya in ((X, Y), (X2, Y2)):
            xv, yv = Xa.ravel(), Ya.ravel(); w, _ = weight(xv, yv); inside = (np.abs(xv) <= W.MEADOW + .5) & (np.abs(yv) <= W.MEADOW + .5)
            zv = np.where(inside, gz(xv, yv) - .002, zground(xv, yv, w)); ok = ~view.seen(np.c_[xv, yv, zv], .08) & (w > -1)
            nr, nc = Xa.shape; i, k = np.meshgrid(np.arange(nr - 1), np.arange(nc - 1), indexing='ij'); a0 = (i * nc + k).ravel(); qd = np.stack([a0, a0 + 1, a0 + nc + 1, a0 + nc], 1)
            keepq = ok[qd].all(1) & (w[qd].max(1) > .02)
            if not keepq.any(): continue
            qd = qd[keepq]; used = np.unique(qd); remap = -np.ones(len(xv), int); remap[used] = np.arange(len(used)); P3 = np.c_[xv, yv, zv][used]
            gm = dict(v=P3, f4=remap[qd], f3=np.zeros((0, 3), int), uv=P3[:, :2] * .1, c=np.zeros(len(P3)), h=np.zeros(len(P3)), k=np.zeros(len(P3)))
            obj(mesh('patch_floor', gm, MT.ground()), 'patch_floor')
            tile = np.floor(P3[remap[qd][:, 0], :2] / .5).astype(int); _, ti = np.unique(tile, axis=0, return_inverse=True); ti = ti.reshape(-1)
            for tt in range(ti.max() + 1): s._box('patch floor tile', P3[remap[qd][ti == tt].ravel()])
        print(f'@@ new:   density patch: {sum(counts.values())} plants in {time.time() - t1:.1f}s', flush=True)

    def save_manifest(s):
        """build/long-test/extras_manifest.npz: what tools/check_invisible.py projects into the 180 old cameras (every new object's box, every new or cut plant)."""
        d = os.path.join(ROOT, 'build', 'long-test'); os.makedirs(d, exist_ok=True); m = s.man; L = _long()
        zp = np.concatenate(s.zeroed) if getattr(s, 'zeroed', None) else np.zeros((0, 5)); npl = np.concatenate(m['plants']) if m['plants'] else np.zeros((0, 5))
        out = dict(box_lo=np.array(m['box_lo']), box_hi=np.array(m['box_hi']), box_lab=np.array(m['box_lab']), plants_new=npl, plants_new_lab=np.array(m['plant_lab']),
                   plants_zero=zp, plants_zero_lab=np.array(getattr(s, 'zeroed_lab', [])), bees=m['bees'] if m['bees'] is not None else np.zeros((0, NF, 3)),
                   track=np.array(TRACK), path_src=np.array(L['src']), fast=np.array(s.fast))
        nm = 'extras_manifest_hive.npz' if HIVE else 'extras_manifest.npz'                    # BEE_SEG=hive (750 rows) must not overwrite the long film's manifest
        tmp = os.path.join(d, 'extras_manifest.part.npz'); np.savez(tmp, **out); os.replace(tmp, os.path.join(d, nm))
        print(f'@@ new: manifest {len(out["box_lo"])} boxes, {len(npl)} new plants, {len(zp)} cut plants, {len(out["bees"])} bees -> build/long-test/extras_manifest.npz', flush=True)

    # ------------------------------------------------------------------ per frame
    def set(s, i):
        sc = s.sc; sc.frame_set(i); d = s.cam.data.dof; d.focus_distance = float(TR['foc'][i]); d.aperture_fstop = float(TR['fst'][i]) * FST_SCALE
        sc.cycles.film_exposure = 2 ** float(TR['ev'][i]); sc.cycles.seed = i * 7 + 1

SKY_ROT = (math.pi / 2 - float(W.SUN_AZ)) % (2 * math.pi)              # Blender's sky puts the sun at azimuth 90 deg - sun_rotation (from +x, counter-clockwise; measured)

# ====================================================================== long film (BEE_SEG=new) helpers; never called for the 6 s film's scene
MOW_CLR = .08                         # meadow plants within this of the new flight path are cut (if free, see mow())
CANOPY = .87                          # tallest meadow plant (m)
BUILD_MARGIN = 1.08                   # frame enlargement for the build-time test (the checker uses the plan's 1.05 on denser points)
B1_KEYS = [(179 / 30, (.435, .346, .780)), (6.25, (.62, .48, .86)), (6.60, (.60, .44, .93)), (6.80, (.50, .36, .95)), (7.20, (.42, .56, 1.02)), (7.60, (.64, .20, 1.12)),
           (8.00, (.62, .62, 1.22)), (8.40, (.85, .55, 1.32)), (9.20, (1.05, .80, 1.65)), (10.2, (.90, .65, 1.80)), (11.2, (-.6, -.7, 1.75)), (12.4, (-3.0, -2.9, 1.6)),
           (13.6, (-6.0, -5.6, 1.4)), (14.6, (-8.0, -7.3, 1.0)), (15.3, (-8.7, -8.1, .75)), (16.0, (-9.0, -8.4, .62))]   # PLAN-long.md B.1, used only if no path_new exists

def wrap(a): return (np.asarray(a, float) + np.pi) % (2 * np.pi) - np.pi

class OldView:
    """The 180 cameras of the reused 6 s film (build/track_old.npz, read only). seen(P, rad): could a sphere (centre P, radius rad) appear in any of those
    frames? Equisolid fisheye as world.py (36 x 20.25 mm sensor, FISHEYE_FOV wide), the frame enlarged by `margin`; no occlusion, so it errs on the safe side."""
    def __init__(s, margin):
        T = np.load(os.path.join(ROOT, 'build', 'track_old.npz')); e, f, u = (np.asarray(T[k][:180], float) for k in ('eye', 'fwd', 'up'))
        u = u - f * (f * u).sum(1, keepdims=True); u /= np.linalg.norm(u, axis=1, keepdims=True)
        s.e, s.f, s.u, s.r = e, f, u, np.cross(f, u); s.FL = 18. / (2 * math.sin(W.FISHEYE_FOV / 4)); s.HW, s.HH = 18. * margin, 18. * W.H / W.W * margin
        s.A = np.stack([s.r, s.u, s.f], 1); s.b = np.einsum('cij,cj->ci', s.A, e); s.ee = (e * e).sum(1)
    def seen(s, P, rad=0.):
        P = np.asarray(P, float).reshape(-1, 3); rad = np.broadcast_to(np.asarray(rad, float), (len(P),)); out = np.zeros(len(P), bool)
        for a in range(0, len(P), 4000):
            p, ra = P[a:a + 4000], rad[a:a + 4000][:, None]
            x = p @ s.r.T - s.b[:, 0]; y = p @ s.u.T - s.b[:, 1]; z = p @ s.f.T - s.b[:, 2]                 # camera coordinates (points x cameras)
            n = np.sqrt(np.maximum(x * x + y * y + z * z, 1e-18)); q = np.sqrt(np.maximum(x * x + y * y, 1e-18))
            rr = s.FL * np.sqrt(np.maximum(2 * (1 - z / n), 0))                                           # equisolid: r = 2 FL sin(theta / 2)
            gr = 1.45 * s.FL * np.arcsin(np.minimum(ra / n, 1.))                                           # image growth of a sphere (|dr| <= FL dth, arcs <= FL dth / cos(th/2))
            out[a:a + 4000] = ((np.abs(rr * x / q) <= s.HW + gr) & (np.abs(rr * y / q) <= s.HH + gr) & (z > -ra)).any(1)
        return out

def plant_spheres(x, y, z0, h, rad, K=8):
    """Spheres covering plants (vertical cylinders rad x h standing at x, y, z0, given a little extra for lean and wind) and their sun shadows down to the
    ground: two along the stem, K along the shadow line from mid-height (any shadow point lies within hypot(rad, h/2) of it). -> centres (n, K+2, 3), radii (n, K+2)."""
    x, y, z0, h, rad = (np.asarray(v, float) for v in (x, y, z0, h, rad)); n = len(x); r_ = rad * 1.1 + .12 * h + .01
    base = np.stack([x, y, z0], 1); up = np.array([0, 0, 1.]); sh = -W.sun_vec()                  # the direction sunlight travels
    C = [base + up * (h / 4)[:, None], base + up * (3 * h / 4)[:, None]]; R = [np.hypot(r_, h / 4) * 1.05] * 2
    tm = h / math.sin(float(W.SUN_EL)); M = base + up * (h / 2)[:, None]; Rs = np.hypot(r_, h / 2) * 1.05 + tm / K / 2
    for k in range(1, K + 1): C.append(M + sh * (tm * k / K)[:, None]); R.append(Rs)
    return np.stack(C, 1), np.stack(R, 1)

def plant_points(x, y, z0, h, rad, step=.06):
    """Dense points on the same plants (cylinder: 3 heights x 9) and on the sun rays from its mid and top points down to the ground, every `step`."""
    r_ = rad * 1.1 + .12 * h + .01; off = np.array([[0, 0], [1, 0], [-1, 0], [0, 1], [0, -1], [.7, .7], [-.7, .7], [.7, -.7], [-.7, -.7]]); P, own = [], []
    for fz in (0., .5, 1.):
        for o in off: P.append(np.stack([x + o[0] * r_, y + o[1] * r_, z0 + fz * h], 1)); own.append(np.arange(len(x)))
    P = np.concatenate(P); own = np.concatenate(own); sh = -W.sun_vec(); L = np.maximum(P[:, 2] - (z0[own] - .03), 0) / -sh[2]; out, oo = [P], [own]; k = 1
    while True:
        t = k * step; m = t <= L
        if not m.any(): break
        out.append(P[m] + sh * t); oo.append(own[m]); k += 1
    return np.concatenate(out), np.concatenate(oo)

def seen_plants(view, x, y, z0, h, rad):
    """Could a plant or its shadow appear in an old frame? Bounding spheres first; a plant they cannot clear is decided on dense points."""
    if not len(x): return np.zeros(0, bool)
    x, y, z0, h, rad = (np.asarray(v, float) for v in (x, y, z0, h, rad))
    C, R = plant_spheres(x, y, z0, h, rad); s_ = view.seen(C.reshape(-1, 3), R.reshape(-1)).reshape(len(x), -1).any(1); j = np.nonzero(s_)[0]
    if len(j):
        P, own = plant_points(x[j], y[j], z0[j], h[j], rad[j]); hit = view.seen(P); s_[j] = np.bincount(own[hit], minlength=len(j)) > 0
    return s_

def near_path(P, x, y, h, rad, clr):
    """Plants (cylinders rad x h at x, y on the meadow floor) that come within clr of the points P (like clear(), for another path)."""
    out = np.zeros(len(x), bool)
    if not len(P) or not len(x): return out
    lo, hi = P[:, :2].min(0) - .8, P[:, :2].max(0) + .8; cand = np.nonzero((x > lo[0]) & (x < hi[0]) & (y > lo[1]) & (y < hi[1]))[0]
    for a in range(0, len(cand), 2000):
        j = cand[a:a + 2000]; dr = np.maximum(np.hypot(x[j, None] - P[None, :, 0], y[j, None] - P[None, :, 1]) - rad[j, None], 0); dz = np.maximum(P[None, :, 2] - (gz(x[j], y[j]) + h[j])[:, None], 0)
        out[j] = np.hypot(dr, dz).min(1) <= clr
    return out

_LONG = {}
def _long():
    """world_long, the old cameras, the new flight path and the mown ring (built once)."""
    if _LONG: return _LONG
    import world_long as WL
    if 'path_new' in TR: P, src = np.asarray(TR['path_new'], float), 'this track (path_new)'
    else:
        f = os.path.join(ROOT, 'build', WL.TRACK_LONG); P = None
        if os.path.exists(f):
            with np.load(f) as z_:
                if 'path_new' in z_: P, src = np.asarray(z_['path_new'], float), 'build/' + WL.TRACK_LONG + ' (path_new)'
        if P is None:
            k = np.array([p for _, p in B1_KEYS]); t = np.array([q for q, _ in B1_KEYS]); tt = np.arange(t[0], t[-1], .01); P = np.stack([np.interp(tt, t, k[:, j]) for j in range(3)], 1); src = 'PLAN-long.md B.1 eye keys'
    low = P[P[:, 2] < CANOPY + .05]
    if len(low) and PATH is not None:                                                         # points still on the old path were cleared by clear() already
        dmin = np.array([np.linalg.norm(PATH - q, axis=1).min() for q in low]); low = low[dmin > .03]
    Rh = G.rot_z(math.radians(WL.HIVE_AZ)); C0 = np.array([WL.HIVE_C[0], WL.HIVE_C[1], 0.])
    _LONG.update(WL=WL, path=P, src=src, plow=low, Rh=Rh, C0=C0, view=OldView(BUILD_MARGIN))
    r_p, th_p = hive_polar(low[:, 0], low[:, 1]) if len(low) else (np.zeros(0), np.zeros(0)); m = r_p < 3.2; r_p, th_p = r_p[m], th_p[m]
    def base(th): return 1.55 + .09 * np.sin(3 * th + 1.) + .05 * np.sin(7 * th + 2.)
    need = np.maximum(r_p + .30 - base(th_p), 0)
    def ring(th):
        """Radius of the mown ring at hive-relative angle th (0 = out of the entrance): ~1.55 m, ragged like a strimmer edge, and widened to 0.3 m past every
        point where the new path flies below the canopy near the hive."""
        th = np.asarray(th, float); R = np.array(base(th), float)
        if len(need):
            for a in range(0, th.size, 20000):
                tt = th.reshape(-1)[a:a + 20000]; R.reshape(-1)[a:a + 20000] += (need[None] * np.exp(-(wrap(tt[:, None] - th_p[None]) / .45) ** 2)).max(1)
        return R
    _LONG['ring'] = ring; return _LONG

def hive_polar(x, y):
    """Distance from the hive centre and angle from its entrance axis (rad)."""
    import world_long as WL
    dx, dy = np.asarray(x, float) - WL.HIVE_C[0], np.asarray(y, float) - WL.HIVE_C[1]; return np.hypot(dx, dy), wrap(np.arctan2(dy, dx) - math.radians(WL.HIVE_AZ))
