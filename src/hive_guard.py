# =========================================================================== WP-G: the hero guard bee (hive_guard)
"""The hero guard: the worker honeybee (Apis mellifera, Italian colouring) that meets her on the landing board, the closest bee in the film.
Called by hive_inside._guard_hero: build(Mw, fr, P, Rm, win, her) -> collection 'wpc_guard_hero' (see build()).
Rigid parts (thorax, head, abdomen, wings, scapes, flagella, 6 x 6 leg segments), each a mesh plus a child hair-curves object, all keyed per
frame inside win: two-bone IK antennae (elbow up) reaching her tips at the touches, a planted tripod walk (world-fixed footholds, swing arcs,
gait phase from the root's speed and yaw rate), a light-linked warm bounce light that lights only the guard.
Geometry is built in mm (part-local frames) and scaled to metres. Body space: +x forward (head), +y the bee's left, +z up; origin on the board
under the thorax centre. Every name starts hg_ / _hg_; materials 'wpc_guard_hero_*'. Nothing of the shared bee_* code is called."""
import math, time
import numpy as np
import bpy
import geo as G
from bl import material, mesh, obj, animate, drive, quat_of
import world_hive as H

HG_S = 1e-3                                       # internal unit: mm
HG_PFX = 'wpc_guard_hero_'
HG_ZT = 3.05                                      # thorax-centre height over the board, standing (mm)
HG_NECK = np.array([2.05, 0., .38])               # thorax frame: head pivot
HG_HOFF = np.array([.82, 0., -.05])               # head centre from the pivot (head frame)
HG_TILT = 8.                                     # deg: the face looks forward-down (hypognathous)
HG_PET = np.array([-2.05, 0., -.72])              # thorax frame: abdomen pivot (petiole)
HG_WH = np.array([-.30, 1.38, 1.30])              # thorax frame: left forewing hinge
HG_LS, HG_LF = 1.10, 2.98                         # scape; pedicel + 10 flagellomeres (11 segments)
HG_CLAW = np.array([.17, 0., -.12])               # claw tip in the tarsomere frame, from the tarsomere end
HG_DUTY = .55                                     # stance fraction of a step cycle
HG_LEGS = ('L1', 'L2', 'L3', 'R1', 'R2', 'R3')
HG_OFF = {'L1': 0., 'R2': 0., 'L3': 0., 'R1': .5, 'L2': .5, 'R3': .5}       # alternating tripods
# legs (left side, thorax frame mm): coxa attachment, coxa / trochanter directions, knee pole, stance foothold (body frame xy), basitarsus elevation
HG_LEG = {1: dict(A=(1.15, .55, -1.25), dc=(.40, .25, -.88), dt=(.60, .55, -.58), pole=(.75, .30, .60), foot=(3.70, 2.30), eb=-34.),
          2: dict(A=(.10, .85, -1.45), dc=(.05, .42, -.90), dt=(.05, .85, -.52), pole=(.05, .55, .83), foot=(.15, 3.95), eb=-30.),
          3: dict(A=(-.95, .80, -1.35), dc=(-.35, .35, -.87), dt=(-.50, .70, -.50), pole=(-.70, .32, .62), foot=(-5.05, 3.15), eb=-22.)}
# segments: (L, w0, w1, t0, t1, nseg): coxa, trochanter, femur, tibia, basitarsus, tarsomeres 2-5; w = half width along the frame's z, t along y
HG_SEG = {1: [(.55, .26, .22, .24, .21, 1), (.35, .18, .16, .17, .15, 1), (1.78, .26, .19, .22, .16, 1), (1.50, .13, .17, .12, .15, 1), (.92, .12, .10, .09, .08, 1), (.82, .075, .055, .065, .05, 4)],
          2: [(.58, .27, .23, .25, .22, 1), (.35, .18, .16, .17, .15, 1), (2.02, .26, .19, .22, .16, 1), (1.85, .13, .18, .12, .15, 1), (1.02, .13, .11, .09, .08, 1), (.85, .075, .055, .065, .05, 4)],
          3: [(.68, .30, .25, .27, .23, 1), (.40, .20, .17, .18, .16, 1), (2.28, .27, .20, .22, .17, 1), (2.62, .16, .44, .13, .11, 1), (1.45, .31, .27, .09, .08, 1), (.95, .08, .06, .07, .05, 4)]}
_hg_cache = {}

def _hg_ss(a, b, x): return G.ss(a, b, x)
def _hg_c4(c): return (float(c[0]), float(c[1]), float(c[2]), 1.)
def _hg_Rx(a): return G.rot((1, 0, 0), math.radians(a))
def _hg_Ry(a): return G.rot((0, 1, 0), math.radians(a))
def _hg_Rz(a): return G.rot((0, 0, 1), math.radians(a))
def _hg_M(R=None, t=None):
    M = np.eye(4)
    if R is not None: M[:3, :3] = R
    if t is not None: M[:3, 3] = t
    return M
def _hg_frame_x(X, up):
    X = G.unit(X); up = np.asarray(up, float); Z = up - X * (X @ up)
    if np.linalg.norm(Z) < 1e-6: Z = np.array([0, 1., 0]) - X * X[1]
    Z = G.unit(Z); return np.stack([X, np.cross(Z, X), Z], 1)

# --------------------------------------------------------------------------- mesh helpers (after the wpc_bee module, own copies)
def _hg_mirror(m):
    v = m['v'].copy(); v[:, 1] *= -1; return dict(m, v=v, f4=m['f4'][:, ::-1].copy(), f3=m['f3'][:, ::-1].copy())
def _hg_orient(m, out_fn):
    V = m['v']; s = 0.
    for F in (m['f4'], m['f3']):
        if not len(F): continue
        a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]; n = np.cross(b - a, c - a); s += float(np.sum(np.sign(np.einsum('ij,ij->i', n, out_fn(V[F].mean(1))))))
    return m if s >= 0 else dict(m, f4=m['f4'][:, ::-1].copy(), f3=m['f3'][:, ::-1].copy())
def _hg_latlong(F, nu, nv, **a):
    A = np.linspace(0, 1, nu, endpoint=False)[None]; B = np.linspace(0, 1, nv + 2)[1:-1, None]
    P = F(A + 0 * B, B + 0 * A); uv = np.stack(np.broadcast_arrays(A, B), -1)
    return G.ringsheet(P, top=F(np.zeros(1), np.ones(1))[0], bot=F(np.zeros(1), np.zeros(1))[0], uv=uv, **a)
def _hg_fd_normal(F, A, B, ctr_fn, e=1e-4):
    P = F(A, B); n = np.cross(F(A + e, B) - F(A - e, B), F(A, np.clip(B + e, 0, 1)) - F(A, np.clip(B - e, 0, 1))); n = G.unit(n)
    s = np.sign(np.einsum('ij,ij->i', n, P - ctr_fn(P))); s[s == 0] = 1; return P, n * s[:, None]
def _hg_sample(F, n, g, ctr_fn, weight=None, Brange=(0., 1.), Arange=(0., 1.)):
    """~n area-uniform random points (and outward normals) on the parametric surface F, thinned by weight(P, N) in 0..1."""
    if n <= 0: return np.zeros((0, 3)), np.zeros((0, 3))
    m = int(n * 5) + 64; A = g.uniform(*Arange, m); B = g.uniform(*Brange, m); e = 1e-4
    J = np.linalg.norm(np.cross(F(A + e, B) - F(A - e, B), F(A, np.clip(B + e, 0, 1)) - F(A, np.clip(B - e, 0, 1))), axis=1)
    P, N = _hg_fd_normal(F, A, B, ctr_fn); w = J / (J.max() + 1e-12)
    if weight is not None: w = w * weight(P, N)
    keep = g.random(m) < w / max(w.max(), 1e-9); idx = np.nonzero(keep)[0][:n]; return P[idx], N[idx]
def _hg_comb(N, v):
    v = np.broadcast_to(np.asarray(v, float), N.shape); return G.unit(v - N * np.einsum('ij,ij->i', v, N)[:, None] + 1e-9 * np.array([0, 0, 1.]))

# --------------------------------------------------------------------------- hair (curves: P (n, 4, 3), R (n, 4) radius, k kind, c random; mm until made)
def _hg_hair(P, D, L, r0, bdir, bend, kind, g, wav=0.):
    n = len(P)
    if n == 0: return None
    D = G.unit(D); t = np.linspace(0, 1, 4); L = np.asarray(L, float); r0 = np.broadcast_to(np.asarray(r0, float), (n,))
    C = P[:, None] + D[:, None] * (L[:, None, None] * t[None, :, None]) + bdir[:, None] * ((L * np.broadcast_to(bend, (n,)))[:, None, None] * (t ** 2)[None, :, None])
    if wav > 0:
        w = G.unit(np.cross(D, g.normal(0, 1, (n, 3)))); C = C + w[:, None] * (L * wav)[:, None, None] * np.sin(np.pi * t[None] * g.uniform(.7, 1.5, n)[:, None])[:, :, None]
    R = r0[:, None] * (1 - .80 * t[None] ** 1.2)
    return dict(P=C, R=R, k=np.full(n, float(kind)) if np.isscalar(kind) else np.asarray(kind, float), c=g.random(n))
def _hg_hmerge(hs):
    hs = [h for h in hs if h is not None and len(h['P'])]
    if not hs: return None
    return {k: np.concatenate([h[k] for h in hs]) for k in ('P', 'R', 'k', 'c')}
def _hg_hxf(h, R=None, t=None):
    if h is None: return None
    P = h['P']
    if R is not None: P = P @ np.asarray(R).T
    if t is not None: P = P + t
    return dict(h, P=P)
def _hg_hmirror(h):
    if h is None: return None
    P = h['P'].copy(); P[..., 1] *= -1; return dict(h, P=P)
def _hg_nhair(h): return 0 if h is None else len(h['P'])

# --------------------------------------------------------------------------- head (head frame: x face normal, y left, z vertex; mm, centre origin)
def _hg_hw(s, c):
    """Half width of the head capsule: a rounded top, narrowing below to the clypeus (front view: a rounded triangle)."""
    return np.where(s > 0, 1.42 * c ** .7, (1.42 - .82 * _hg_ss(-.05, .80, -s)) * c ** .30)
def _hg_head_F(A, B):
    th = A * 2 * np.pi; ph = (B - .5) * np.pi; s, c = np.sin(ph), np.maximum(np.cos(ph), 0.)
    z = np.where(s > 0, 1.45 * s, 1.90 * s); w = _hg_hw(s, c); ct, st = np.cos(th), np.sin(th)
    x = np.where(ct > 0, .90 * np.abs(ct) ** .8, .70 * ct) * c ** .55
    return np.stack([x, w * st, z], -1)
def _hg_face_AB(y, z):
    y, z = np.asarray(y, float), np.asarray(z, float)
    s = np.clip(np.where(z > 0, z / 1.45, z / 1.90), -.999, .999); c = np.sqrt(1 - s * s); w = _hg_hw(s, c)
    st = np.clip(y / w, -.999, .999); return (np.arcsin(st) / (2 * np.pi)) % 1., np.arcsin(s) / np.pi + .5
def _hg_face(y, z):
    """Point and outward normal on the front of the head capsule at (y, z)."""
    A, B = _hg_face_AB(np.atleast_1d(y), np.atleast_1d(z)); P, N = _hg_fd_normal(_hg_head_F, A, B, lambda P: P * 0); return P, N

HG_EYE_C = np.array([-.02, 1.27, .22]); HG_EYE_R = np.array([.82, .58, 1.32])
HG_EYE_ROT = _hg_Rz(-16.) @ _hg_Rx(-15.)
def _hg_eye_taper(ez): return 1 - .30 * _hg_ss(0., 1., -ez / HG_EYE_R[2])                     # the eye narrows toward its lower end (eyes converge toward the mandibles)
def _hg_eye_F(A, B):
    ph = (B - .5) * np.pi; th = A * 2 * np.pi; a, b, c = np.cos(ph) * np.cos(th), np.cos(ph) * np.sin(th), np.sin(ph)
    ex, ey, ez = a * HG_EYE_R[0], b * HG_EYE_R[1], c * HG_EYE_R[2]
    ex = np.where(ex > 0, ex * (1 - .20 * np.exp(-((ez + .15) / .55) ** 2)), ex)                 # kidney: the inner front margin notched
    ey = ey * _hg_eye_taper(ez)
    return HG_EYE_C + np.stack([ex, ey, ez], -1) @ HG_EYE_ROT.T
def _hg_in_eye(P, grow=1.04):
    out = np.zeros(len(P), bool)
    for sg in (1, -1):
        Q = (P * np.array([1, sg, 1.]) - HG_EYE_C) @ HG_EYE_ROT; Q[:, 1] /= _hg_eye_taper(Q[:, 2]); out |= ((Q / HG_EYE_R) ** 2).sum(1) < grow
    return out

_p, _n = _hg_face(.40, -.10); HG_SOCK = _p[0] - _n[0] * .03; HG_SOCK_N = _n[0]                # left antennal socket (head frame) and the face normal there

def _hg_head():
    if 'head' in _hg_cache: return _hg_cache['head']
    g = G.rng(5101); cut = []
    hd = _hg_latlong(_hg_head_F, 72, 44, k=0., h=0., c=0.); cut.append(_hg_orient(hd, lambda P: P))
    # clypeus: a smooth, slightly raised plate on the lower face
    nu, nv = 15, 11; u = np.linspace(-1, 1, nu)[None]; v = np.linspace(0, 1, nv)[:, None]
    yy = u * (.50 - .13 * v); zz = -.72 - .86 * v + 0 * u; Pc, Nc = _hg_face(yy.ravel(), zz.ravel())
    lift = .008 + .060 * np.sqrt(np.clip(1 - u ** 2, 0, 1)) ** 1.2 * np.sin(np.pi * np.clip(v * 1.04, 0, 1)) ** .8
    Pc = Pc + Nc * (lift + 0 * u).ravel()[:, None]
    cut.append(_hg_orient(G.sheet(Pc.reshape(nv, nu, 3), k=8., h=(v + 0 * u), c=0.), lambda P: P))
    pl, nl = _hg_face(0., -1.64); cut.append(G.ellipsoid(pl[0] - nl[0] * .05, G.rot((0, 1, 0), -.65), np.array([.06, .17, .075]), 2, k=9., h=0., c=0.))   # labrum: small, tucked under the clypeus
    for sg in (1, -1):
        so = HG_SOCK * np.array([1, sg, 1.]); cut.append(G.ellipsoid(so + HG_SOCK_N * np.array([1, sg, 1.]) * .01, G.frame_z(HG_SOCK_N * np.array([1, sg, 1.])), np.array([.13, .13, .04]), 2, k=5., h=0., c=0.))
        b0, _ = _hg_face(.40 * sg, -1.38); b0 = b0[0] - np.array([.14, 0, 0])
        tp = np.array([b0[0] + .30, .06 * sg, -1.96]); P = G.hermite(b0, np.array([.25, -.10 * sg, -.55]), tp, np.array([.40, -.40 * sg, .02]), 11); hm = np.linspace(0, 1, 11)
        cut.append(G.tube(P, .19 - .09 * hm ** 1.3, 8, cap0=True, cap1=True, rmod=lambda th: 1 / np.sqrt(np.cos(th) ** 2 + (np.sin(th) / .72) ** 2), k=7., h=hm[:, None] * np.ones((1, 8)), c=0.))
    P = G.hermite(np.array([.15, 0, -1.80]), np.array([-.6, 0, -.3]), np.array([-1.10, 0, -1.70]), np.array([-.6, 0, .25]), 12)          # folded proboscis
    cut.append(G.tube(P, np.linspace(.13, .08, 12), 8, cap0=True, cap1=True, k=14., h=np.linspace(0, 1, 12)[:, None] * np.ones((1, 8)), c=0.))
    for A, B, r in ((0., .5 + math.asin(.86) / math.pi, .12), (.062, .5 + math.asin(.95) / math.pi, .105), (1 - .062, .5 + math.asin(.95) / math.pi, .105)):   # ocelli
        Po, No = _hg_fd_normal(_hg_head_F, np.array([A]), np.array([B]), lambda P: P * 0)
        cut.append(G.ellipsoid(Po[0] - No[0] * .035, G.frame_z(No[0]), np.array([r, r, r * .85]), 2, k=10., h=0., c=0.))
    eye = []
    for sg in (1, -1):
        e = _hg_latlong(_hg_eye_F, 52, 36, k=0., h=0., c=0.); e = _hg_orient(e, lambda P: P - HG_EYE_C)
        ph = (e['uv'][:, 1] - .5) * np.pi; th = e['uv'][:, 0] * 2 * np.pi; a, c = np.cos(ph) * np.cos(th), np.sin(ph)
        e['uv'] = np.stack([HG_EYE_R[0] * np.arcsin(np.clip(a, -1, 1)), HG_EYE_R[2] * np.arcsin(np.clip(c, -1, 1))], 1) * HG_S   # ~arc length (m): facets
        eye.append(e if sg > 0 else _hg_mirror(e))
    # hair: an erect crest on the vertex, a denser tuft between the antennal sockets, short sparse hair on the lower frons, a nearly bare clypeus,
    # short genal hair; short pale hairs on the eyes
    def regions(P):
        z, y, x = P[:, 2], P[:, 1], P[:, 0]; ay = np.abs(y)
        s = np.clip(np.where(z > 0, z / 1.45, z / 1.90), -.999, .999); rel = ay / np.maximum(_hg_hw(s, np.sqrt(1 - s * s)), 1e-3)
        vert = z > 1.0; tuft = (~vert) & (ay < .34) & (z > -.35) & (z < .60) & (x > .3)
        clyp = (~vert) & (z < -.66) & (ay < .54 - .14 * np.clip((-.72 - z) / .86, 0, 1)) & (x > .2)
        gena = ~(vert | tuft | clyp) & ((rel > .80) | (x < .2)); low = ~(vert | tuft | clyp | gena) & (z < -.35); up = ~(vert | tuft | clyp | gena | low)
        return vert, tuft, clyp, gena, low, up
    def wface(P, N):
        vert, tuft, clyp, gena, low, up = regions(P); z, ay = P[:, 2], np.abs(P[:, 1])
        reg = np.select([vert, tuft, clyp, gena, low, up], [1., 1., .025, np.where(P[:, 0] > -.2, .42, .26), .26, .62], 0.)
        reg = reg * np.where(z < -1.55, .25, 1.) * (1 - .9 * (np.hypot(ay - HG_SOCK[1], z - HG_SOCK[2]) < .16))
        return np.where(_hg_in_eye(P), 0., 1.) * reg
    nh = 3000; P, N = _hg_sample(_hg_head_F, nh, g, lambda P: P * 0, wface); n = len(P)
    vert, tuft, clyp, gena, low, up = regions(P)
    tg = np.where(vert[:, None], _hg_comb(N, (-1., 0, .35)), np.where(gena[:, None], _hg_comb(N, (-.35, 0, -1.)), _hg_comb(N, (.15, 0, -1.))))
    be = np.radians(np.select([vert, tuft, clyp, gena, low], [g.uniform(6, 28, n), g.uniform(18, 40, n), g.uniform(60, 75, n), g.uniform(45, 65, n), g.uniform(45, 64, n)], g.uniform(32, 54, n)))
    D = N * np.cos(be)[:, None] + tg * np.sin(be)[:, None] + g.normal(0, .12, (n, 3))
    L = np.select([vert, tuft, clyp, gena, low], [g.uniform(.24, .38, n), g.uniform(.16, .25, n), g.uniform(.04, .08, n), g.uniform(.13, .23, n), g.uniform(.06, .12, n)], g.uniform(.11, .19, n))
    kind = np.where(gena, 2., 1.); bend = np.where(vert, g.uniform(.05, .20, n), g.uniform(.08, .28, n))
    hr = [_hg_hair(P, D, L, g.uniform(.0030, .0042, n), tg, bend, kind, g, wav=.10)]
    for sg in (1, -1):
        Fe = (lambda A, B: _hg_eye_F(A, B)) if sg > 0 else (lambda A, B: _hg_eye_F(A, B) * np.array([1, -1, 1.]))
        ce = HG_EYE_C * np.array([1, sg, 1.])
        Pe, Ne = _hg_sample(Fe, 650, g, lambda P: P * 0 + ce, lambda P, N: (np.abs(P[:, 1]) > 1.05) * 1.); n = len(Pe)
        hr.append(_hg_hair(Pe, Ne + _hg_comb(Ne, (0, 0, -1.)) * .35 + g.normal(0, .12, (n, 3)), g.uniform(.06, .13, n), .0026, _hg_comb(Ne, (0, 0, -1.)), .15, 3., g))
    out = (G.merge(cut), G.merge(eye), _hg_hmerge(hr)); _hg_cache['head'] = out; return out

# --------------------------------------------------------------------------- thorax (thorax frame, mm, centre origin)
def _hg_thor_F(A, B):
    ph = (B - .5) * np.pi; th = A * 2 * np.pi; dx, dy, dz = np.sin(ph), np.cos(ph) * np.cos(th), np.cos(ph) * np.sin(th)
    sx = np.where(dx > 0, 2.05, 2.20); sz = np.where(dz > 0, 1.85, 1.62)
    return np.stack([dx * sx * (1 - .04 * dz), dy * 1.92 * (1 - .05 * dz * (dz > 0)), dz * sz], -1)
def _hg_thorax():
    if 'thor' in _hg_cache: return _hg_cache['thor']
    g = G.rng(5102); cut = []
    th = _hg_latlong(_hg_thor_F, 56, 36, k=1., h=0., c=0.); cut.append(_hg_orient(th, lambda P: P))
    cut.append(G.ellipsoid(np.array([-1.40, 0, 1.02]), G.rot((0, 1, 0), .45), np.array([.55, .95, .36]), 2, k=1., h=0., c=.5))          # scutellum
    cut.append(G.tube(np.array([[1.6, 0, .30], [2.3, 0, .36], [2.85, 0, .34]]), np.array([.62, .55, .48]), 12, k=1., h=0., c=0.))      # neck
    cut.append(G.tube(np.array([[-1.75, 0, -.55], [-2.05, 0, -.72], [-2.3, 0, -.80]]), np.array([.45, .34, .32]), 10, k=1., h=0., c=0.))  # petiole
    for sg in (1, -1):
        cut.append(G.ellipsoid(np.array([-.05, 1.50 * sg, 1.28]), G.rot((1, 0, 0), -.45 * sg) @ G.rot((0, 1, 0), -.1), np.array([.40, .20, .10]), 2, k=12., h=0., c=0.))
    def wth(P, N): return np.where(N[:, 2] < -.55, .30, 1.) * np.where((P[:, 0] < -1.2) & (N[:, 2] > .3), .6, 1.)
    P, N = _hg_sample(_hg_thor_F, 15500, g, lambda P: P * 0, wth); n = len(P)
    tg = _hg_comb(N, (-1., 0, -.25)); side = np.abs(N[:, 1]); front = P[:, 0] > 1.3; under = N[:, 2] < -.4
    be = np.radians(g.uniform(12, 40, n) + 18 * side); D = N * np.cos(be)[:, None] + tg * np.sin(be)[:, None] + g.normal(0, .18, (n, 3))
    L = g.uniform(.28, .42, n) * (1 + .25 * side) * np.where(front, 1.12, 1.) * np.where(under, 1.05, 1.)
    kind = np.where((side > .72) | under, 4., 0.)
    hr = _hg_hair(P, D, L, g.uniform(.0040, .0056, n), tg, g.uniform(.2, .45, n), kind, g, wav=.10)
    out = (G.merge(cut), hr); _hg_cache['thor'] = out; return out

# --------------------------------------------------------------------------- abdomen (abdomen frame: axis along -x from the petiole, mm)
HG_BANDS = [(0., .25), (.20, .42), (.37, .58), (.53, .73), (.68, .87), (.82, 1.)]
HG_LA = 6.5
def _hg_abd_prof(s):
    f = (.16 + .84 * _hg_ss(-.02, .32, s) ** .8) * (1 - np.clip((s - .40) / .60, 0, 1) ** 1.9) ** .95 + .02     # widest at T2-T3, a pointed tip
    return 2.25 * f, 1.80 * f, -.35 * s ** 2
def _hg_wob(i, th):
    """A tergite's rear margin, slightly irregular: further back on top than on the sides, with a small per-segment wobble."""
    return (.012 * np.sin(th) + .004 * np.sin(2 * th + 1.7 * i) + .003 * np.sin(3 * th + 2.9 * i + 1.)) * (i < 5)
def _hg_band_F(i):
    s0, s1 = HG_BANDS[i]; tuck = .955 if i > 0 else 1.
    def F(A, B):
        th = A * 2 * np.pi; s = s0 + (s1 + _hg_wob(i, th) - s0) * B; sc = tuck + (1.018 - tuck) * _hg_ss(0, 1, B) if i > 0 else 1. + .018 * _hg_ss(.5, 1, B)
        ry, rz, zc = _hg_abd_prof(s); c, sn = np.cos(th), np.sin(th)
        return np.stack([-s * HG_LA, ry * sc * c, zc + rz * sc * sn * np.where(sn < 0, .85, 1.)], -1)
    return F
def _hg_abdomen():
    if 'abd' in _hg_cache: return _hg_cache['abd']
    g = G.rng(5103); La = HG_LA; cut = []; hr = []
    ax = lambda Q: np.stack([Q[:, 0], 0 * Q[:, 0], _hg_abd_prof(np.clip(-Q[:, 0] / La, 0, 1))[2]], 1)
    for i, (s0, s1) in enumerate(HG_BANDS):
        F = _hg_band_F(i); m_ = 56; nr = 14
        A = np.linspace(0, 1, m_, endpoint=False)[None]; B = np.linspace(0, 1, nr + 1)[:, None]; P = F(A + 0 * B, B + 0 * A)
        if i < 5:                                                                     # rolled rear margin: out, then back in under itself
            th = A[0] * 2 * np.pi; c, sn = np.cos(th), np.sin(th); s1e = s1 + _hg_wob(i, th); lip = []
            for ds, fa in ((.004, 1.002), (-.014, .975)):                             # a soft, thin rolled margin (no protruding lip)
                ry, rz, zc = _hg_abd_prof(s1e + ds); lip.append(np.stack([-(s1e + ds) * La, ry * 1.018 * fa * c, zc + rz * 1.018 * fa * sn * np.where(sn < 0, .85, 1.)], -1))
            P = np.concatenate([P, np.stack(lip)], 0)
        nrow = len(P); hq = np.concatenate([B[:, 0], [1., 1.]])[:nrow]
        sn_ = np.sin(np.broadcast_to(A * 2 * np.pi, (nrow, m_))); kk = np.where(sn_ > -.42, 2., 3.)
        bot = np.array([0., 0, 0]) if i == 0 else None
        top = np.array([-La, 0, _hg_abd_prof(np.array([1.]))[2][0]]) if i == 5 else None
        mm_ = G.ringsheet(P, top=top, bot=bot, uv=np.stack(np.broadcast_arrays(np.broadcast_to(A, (nrow, m_)), hq[:, None] + 0 * A), -1), k=kk, h=np.broadcast_to(hq[:, None], (nrow, m_)), c=float(i) / 5)
        cut.append(_hg_orient(mm_, lambda Q: Q - ax(Q)))
        if 1 <= i <= 4:                                                               # pale tomentum at the front of T2-T5's visible part
            P_, N_ = _hg_sample(F, 950, g, ax, lambda P, N: (N[:, 2] > -.40) * 1., Brange=(.24, .50)); n = len(P_)
            tg = _hg_comb(N_, (-1., 0, 0)); be = np.radians(g.uniform(64, 80, n)); D = N_ * np.cos(be)[:, None] + tg * np.sin(be)[:, None] + g.normal(0, .1, (n, 3))
            hr.append(_hg_hair(P_, D, g.uniform(.10, .17, n), .0036, -N_, .15, 5., g))
        nn = 700 if i == 0 else 560 if i < 4 else 750; P_, N_ = _hg_sample(F, nn, g, ax, lambda P, N: np.where(N[:, 2] < -.4, .35, 1.), Brange=(.12, .96) if i else (.2, .92)); n = len(P_)
        tg = _hg_comb(N_, (-1., 0, 0)); be = np.radians(g.uniform(42, 68, n)); D = N_ * np.cos(be)[:, None] + tg * np.sin(be)[:, None] + g.normal(0, .15, (n, 3))
        Lh = g.uniform(.30, .48, n) if i == 0 else g.uniform(.12, .24, n) if i < 4 else g.uniform(.16, .32, n)
        hr.append(_hg_hair(P_, D, Lh, .0040, tg, .22, 0. if i == 0 else 6., g, wav=.05))
    out = (G.merge(cut), _hg_hmerge(hr)); _hg_cache['abd'] = out; return out

# --------------------------------------------------------------------------- wings (wing-local mm: hinge at the origin, lying in xy, extending to -x, leading edge on +y)
def _hg_wing_mm(L, W, veins, kind, rows=36, cols=12):
    def shape(s):
        if kind == 0: ch = W * (.06 + .94 * _hg_ss(.02, .60, s) ** .8) * np.sqrt(np.clip(1 - np.clip((s - .60) / .40, 0, 1) ** 2, 0, 1)) + .02; le = .06 * np.sin(np.pi * s) - .32 * W * _hg_ss(.78, 1., s) ** 1.6
        else: ch = W * (.22 + .78 * _hg_ss(0., .45, s) ** .7) * np.sqrt(np.clip(1 - np.clip((s - .55) / .45, 0, 1) ** 2, 0, 1)) + .02; le = .04 * np.sin(np.pi * s) - .30 * W * _hg_ss(.75, 1., s) ** 1.6
        return ch, le
    def P(s, t):
        ch, le = shape(s); return np.stack(np.broadcast_arrays(-s * L, le - t * ch, .035 * np.sin(np.pi * t) * _hg_ss(0, .3, s) + .006 * np.sin(5.5 * np.pi * t + 7. * s) * _hg_ss(.05, .4, s)), -1)
    s = np.linspace(0, 1, rows + 1)[:, None]; t = np.linspace(0, 1, cols + 1)[None]; Pm = P(s, t)
    parts = [G.sheet(Pm, np.stack(np.broadcast_arrays(s, t), -1)[..., ::-1], flip=True, k=0., h=np.broadcast_to(s, Pm.shape[:2]), c=np.broadcast_to(t, Pm.shape[:2]))]
    for pts, w in veins:
        q = np.asarray(pts, float); u = np.linspace(0, 1, max(4, 3 * len(q)))
        ss_ = np.interp(u, np.linspace(0, 1, len(q)), q[:, 0]); tt_ = np.interp(u, np.linspace(0, 1, len(q)), q[:, 1]); C = P(ss_, tt_) + np.array([0, 0, .004])
        Tg = G.unit(np.gradient(C, axis=0)); Nv = G.unit(np.cross(np.array([0, 0, 1.]), Tg)); ww = w * .72 * (1 - .3 * u)[:, None]
        V = np.stack([C - Nv * ww / 2, C + Nv * ww / 2], 1); parts.append(G.sheet(V, k=1., h=np.broadcast_to(ss_[:, None], V.shape[:2]), c=.5))
    return G.merge(parts)
HG_FORE_VEINS = [
    ([(0., .02), (.3, 0.), (.6, 0.), (.70, .0)], .075), ([(.0, .10), (.25, .08), (.5, .06), (.66, .03)], .055), ([(.62, .02), (.70, .02)], .10),
    ([(.70, 0.), (.85, 0.), (.95, .03)], .035), ([(.67, .05), (.78, .13), (.90, .11), (.95, .03)], .032),
    ([(0., .14), (.15, .22), (.30, .30)], .045), ([(.30, .30), (.45, .32), (.60, .33), (.75, .30), (.84, .20), (.87, .13)], .032),
    ([(.52, .06), (.55, .32)], .03), ([(.65, .04), (.67, .33)], .03), ([(.79, .13), (.77, .30)], .028),
    ([(0., .20), (.2, .40), (.38, .52), (.55, .58), (.70, .55), (.76, .31)], .035), ([(.45, .32), (.47, .55)], .028), ([(.60, .33), (.62, .58)], .028),
    ([(0., .30), (.12, .55), (.25, .75)], .03), ([(.19, .40), (.22, .68)], .026)]
HG_HIND_VEINS = [([(0., .02), (.35, 0.), (.55, .02)], .05), ([(0., .12), (.25, .14), (.45, .16), (.62, .28)], .035), ([(.0, .18), (.25, .32), (.45, .40), (.60, .45)], .032),
                 ([(.36, .05), (.38, .34)], .026), ([(.2, .32), (.45, .62)], .026), ([(0., .35), (.2, .70)], .026)]
def _hg_wing():
    if 'wing' in _hg_cache: return _hg_cache['wing']
    fw = _hg_wing_mm(8.4, 2.85, HG_FORE_VEINS, 0); hw = G.xf(_hg_wing_mm(6.0, 1.8, HG_HIND_VEINS, 1, 28, 9), t=np.array([-.45, -.22, -.05]))
    _hg_cache['wing'] = G.merge([fw, hw]); return _hg_cache['wing']
HG_WING_REST = dict(yaw=9., pitch=8.0, lift=.08, left_up=.08, roll=0., tent=10., clear=.16, drop=.60)
def _hg_wing_tent(m, Rw, hinge):
    """The wing moved into the thorax frame and laid as a low tent: both wings follow one surface, highest along the midline, so where they
    overlap over the abdomen the left lies just on the right instead of crossing it. Behind the hinge the wing bends gently down toward the
    abdomen's back (its rest pose, plus the hair and a margin for the breathing / walking pitch), by at most `drop` mm."""
    wr = HG_WING_REST; v = m['v'] @ np.asarray(Rw).T + hinge; e = .25; S = lambda y: np.sqrt(y * y + e * e) - e
    T = math.tan(math.radians(wr['tent'])) * (S(abs(hinge[1])) - S(v[:, 1])); v[:, 2] += T
    s = np.linspace(0, 1, 81); ry, rz, zc = _hg_abd_prof(s)
    pa = np.stack([-s * HG_LA, 0 * s, zc + rz], 1) @ _hg_Ry(-11.).T + np.asarray(HG_PET, float)          # the abdomen's dorsal line at rest
    zs = pa[:, 2] + np.where(s < .25, .34, .16) + wr['clear']                                           # + hair (taller on T1) + margin
    zt = np.interp(v[:, 0], pa[::-1, 0], zs[::-1]) + T + (wr['left_up'] if hinge[1] > 0 else 0.)
    k = .06; z = v[:, 2]; sm = -k * np.logaddexp(-z / k, -zt / k)                                     # soft min(z, target)
    d = np.maximum(z - sm, 0.); v[:, 2] = z - wr['drop'] * np.tanh(d / wr['drop']); return dict(m, v=v)
def _hg_wing_frames():
    wr = HG_WING_REST; out = {}
    for nm, sg in (('L', 1), ('R', -1)):
        Rw = _hg_Rz(wr['yaw']) @ _hg_Ry(-wr['pitch']) @ _hg_Rx(-wr['roll']); M = np.diag([1, sg, 1.])
        hinge = (HG_WH + np.array([0, 0, wr['lift'] + (wr['left_up'] if sg > 0 else 0.)])) * np.array([1, sg, 1.])
        out[nm] = (M @ Rw @ M, hinge)
    return out

# --------------------------------------------------------------------------- antennae (along +x from their own origin, mm)
def _hg_ant():
    if 'ant' in _hg_cache: return _hg_cache['ant']
    LS = HG_LS; x = np.linspace(0, LS, 26)
    r = .060 + .022 * _hg_ss(0, LS, x) - .018 * np.exp(-(x / .08) ** 2) + .014 * np.exp(-((x - .04) / .05) ** 2) + .010 * np.exp(-((x - LS) / .06) ** 2)
    sc = G.tube(np.stack([x, 0 * x, .035 * np.sin(x / LS * np.pi)], 1), r, 12, cap0=True, cap1=True, k=5., h=x[:, None] / LS * np.ones((1, 12)), c=0.)
    LF = HG_LF; segs = np.array([.20, .30] + [.26] * 8 + [.32]); xs = np.concatenate([[0], np.cumsum(segs)]); xs *= LF / xs[-1]
    f = np.linspace(0, 1, 12, endpoint=False); fr_ = (1 - np.cos(np.pi * f)) / 2; ph = np.concatenate([j + fr_ for j in range(len(segs))] + [[len(segs) - 1e-6]])
    xf_ = np.interp(ph, np.arange(len(xs)), xs); frc = ph % 1
    rf = .070 * (1 - .16 * np.exp(-(frc / .06) ** 2) - .16 * np.exp(-((frc - 1.) / .06) ** 2) + .03 * np.sin(np.pi * frc)) * (1 - .08 * _hg_ss(.8 * LF, LF, xf_)) * np.where(ph < 1, .78, 1.)
    rf = rf * np.sqrt(np.clip((LF - xf_) / .06, 0, 1)) + .004
    fl = G.tube(np.stack([xf_, 0 * xf_, 0 * xf_], 1), rf, 12, cap0=True, k=6., h=xf_[:, None] / LF * np.ones((1, 12)), c=ph[:, None] * np.ones((1, 12)))
    _hg_cache['ant'] = (sc, fl); return sc, fl

# --------------------------------------------------------------------------- legs (segment frames: x along the segment)
def _hg_seg(L, w0, w1, t0, t1, nseg, k, cval, rows=10, m=10, pinch=.2):
    x = np.linspace(0, L, rows * nseg + 1) if nseg == 1 else np.concatenate([np.linspace(j * L / nseg, (j + 1) * L / nseg, 8, endpoint=False) for j in range(nseg)] + [[L]])
    if nseg > 1:                                                                       # tarsomeres 2..5: the last one longest
        q = np.array([0., .30, .52, .70, 1.]) * L; x = np.interp(x / L * nseg, np.arange(5), q)
    ph = np.interp(x, np.array([0., .30, .52, .70, 1.]) * L, np.arange(5)) if nseg > 1 else x / L; fr = ph - np.floor(ph); fr[-1] = 1.
    f = 1 - pinch * (np.exp(-(fr / .1) ** 2) + np.exp(-((1 - fr) / .1) ** 2)) + .05 * np.sin(np.pi * fr)
    w = (w0 + (w1 - w0) * x / L) * f; tt = (t0 + (t1 - t0) * x / L) * f; th = np.linspace(0, 2 * np.pi, m, endpoint=False)
    P = np.stack(np.broadcast_arrays(x[:, None], tt[:, None] * np.cos(th), w[:, None] * np.sin(th)), -1)
    return G.ringsheet(P, top=(L + .45 * tt[-1], 0, 0), bot=(-.45 * tt[0], 0, 0), uv=np.stack(np.broadcast_arrays(th / 6.283 + 0 * x[:, None], x[:, None] + 0 * th), -1),
                       k=k, h=np.broadcast_to((x / L)[:, None], P.shape[:2]), c=cval)
def _hg_seg_hairs(g, L, w0, w1, t0, t1, n, lo, hi, kind, r0=.0042, lean=(48, 72), side=None):
    if n <= 0: return None
    x = g.uniform(.06, .97, n) * L; th = g.uniform(0, 2 * np.pi, n) if side is None else g.normal(side, .9, n); w = w0 + (w1 - w0) * x / L; tt = t0 + (t1 - t0) * x / L
    P = np.stack([x, tt * np.cos(th) * .95, w * np.sin(th) * .95], 1); N = G.unit(np.stack([0 * x, np.cos(th) / tt, np.sin(th) / w], 1))
    be = np.radians(g.uniform(*lean, n)); D = N * np.cos(be)[:, None] + np.array([1., 0, 0]) * np.sin(be)[:, None] + g.normal(0, .12, (n, 3))
    return _hg_hair(P, D, g.uniform(lo, hi, n), r0, np.broadcast_to(np.array([1., 0, 0]), (n, 3)).copy(), .15, kind, g)
def _hg_leg(j):
    """6 segments (mesh, hair) of the LEFT leg j in segment frames (mm)."""
    key = ('leg', j)
    if key in _hg_cache: return _hg_cache[key]
    g = G.rng(5200 + j); out = []; cv = [0., .15, .3, .55, .8, 1.]
    nb = {1: [50, 16, 260, 160, 90, 34], 2: [50, 16, 250, 170, 100, 34], 3: [56, 18, 260, 60, 0, 36]}[j]
    for i, (L, w0, w1, t0, t1, ns) in enumerate(HG_SEG[j]):
        kk = 13. if (j == 3 and i == 3) else 4.
        c_ = [_hg_seg(L, w0, w1, t0, t1, ns, kk, cv[i], rows=6 if i < 2 else 12, m=10 if i < 2 else 12, pinch=.10 if ns == 1 else .22)]
        lo, hi = ((.07, .14) if i == 5 else (.10, .20) if i == 4 else (.16, .32) if i == 3 else (.20, .38) if i == 2 else (.18, .30))
        h_ = [_hg_seg_hairs(g, L, w0, w1, t0, t1, nb[i], lo, hi, 7. if i != 4 else 9.)]
        if i == 2:                                                                     # femur: a fringe of longer tan hair on the hind (posterior / ventral) side
            h_.append(_hg_seg_hairs(g, L, w0, w1, t0, t1, 120, .30, .50, 7., side=-math.pi / 2, lean=(35, 60)))
        if j == 3 and i == 3:                                                          # corbicula: smooth plate, long curved rim hairs along both edges
            for sg in (1, -1):
                n = 46; x = np.linspace(.22, .97, n) * L + g.normal(0, .02, n); w = w0 + (w1 - w0) * x / L
                P = np.stack([x, -.02 + 0 * x, sg * w * .97], 1); D = np.stack([.55 + 0 * x, .25 + 0 * x, sg * (.8 + 0 * x)], 1) + g.normal(0, .08, (n, 3))
                h_.append(_hg_hair(P, D, (.42 + .38 * x / L) * g.uniform(.85, 1.1, n), .0050, np.broadcast_to(np.array([0, 1., 0]), (n, 3)).copy(), .45, 8., g))
            h_.append(_hg_seg_hairs(g, L, w0, w1, t0, t1, 60, .12, .22, 7., side=math.pi, lean=(50, 75)))
        if j == 3 and i == 4:                                                          # pollen comb: rows of stiff bristles on the inner face of the basitarsus
            n = 110; x = g.uniform(.08, .95, n) * L; th = g.normal(math.pi, .45, n); P = np.stack([x, .085 * np.cos(th), .28 * np.sin(th)], 1)
            h_.append(_hg_hair(P, np.stack([.45 + 0 * x, -1. + 0 * x, .25 * np.sin(th)], 1), g.uniform(.10, .18, n), .0040, np.broadcast_to(np.array([1., 0, 0]), (n, 3)).copy(), .1, 9., g))
            h_.append(_hg_seg_hairs(g, L, w0, w1, t0, t1, 40, .08, .15, 7.))
        if i == 5:                                                                     # claws + arolium
            for sg in (-1, 1):
                cc = np.linspace(0, 1, 7); c_.append(G.tube(np.stack([L + cc * HG_CLAW[0], sg * (.03 + cc * .06), (cc ** 1.8) * HG_CLAW[2]], 1), np.linspace(.026, .006, 7), 6, cap1=True, k=11., h=cc[:, None] * np.ones((1, 6)), c=1.))
            c_.append(G.ellipsoid(np.array([L + .05, 0, -.05]), np.eye(3), np.array([.07, .05, .04]), 1, k=14., h=1., c=1.))
        out.append((G.merge(c_), _hg_hmerge(h_)))
    _hg_cache[key] = out; return out

def _hg_leg_solve(j, sg, Th, claw, az, u):
    """Leg j (sg +1 left, -1 right) with its claw tip at `claw` (hive mm), tarsus pointing along azimuth az (hive, rad), swing progress u (0 = stance).
    Th: thorax -> hive (4x4, mm). Returns [(P0, R)] for the 6 segments in the thorax frame, the claw tip by forward kinematics (hive) and the reach used."""
    Lg = HG_LEG[j]; Lc, Lt, Lf, Ltb, Lb, Lts = [s[0] for s in HG_SEG[j]]; m = np.array([1., sg, 1.])
    A = np.array(Lg['A']) * m; dc = G.unit(np.array(Lg['dc']) * m); dt = G.unit(np.array(Lg['dt']) * m); pole = G.unit(np.array(Lg['pole']) * m)
    Hp = A + Lc * dc + Lt * dt; R = Th[:3, :3]; t = Th[:3, 3]
    zH = R.T @ np.array([0, 0, 1.]); hH = R.T @ np.array([math.cos(az), math.sin(az), 0.]); hH = G.unit(hH - zH * (hH @ zH))
    Tt = R.T @ (claw - t); sw = math.sin(math.pi * u) if u > 0 else 0.
    e2 = math.radians(-8. - 38. * sw); ebp = Lg['eb'] - 26. * sw
    d2 = math.cos(e2) * hH + math.sin(e2) * zH; z2 = -math.sin(e2) * hH + math.cos(e2) * zH; K = Tt - (HG_CLAW[0] * d2 + HG_CLAW[2] * z2) - Lts * d2
    lo, hi = abs(Lf - Ltb) + .15, (Lf + Ltb) * .985; best = None
    for de in (0, -6, 6, -12, 12, -18, 18, -26, 26, -36, 36, -48, 48):                   # basitarsus angle: reachable, knee neither folded nor straight
        eb = math.radians(float(np.clip(ebp + de, -84, -2))); d1 = math.cos(eb) * hH + math.sin(eb) * zH; An = K - Lb * d1; dd = float(np.linalg.norm(An - Hp))
        cost = 20 * max(lo - dd, dd - hi, 0.) + abs(dd / (Lf + Ltb) - .60) + abs(de) / 120.
        if best is None or cost < best[0]: best = (cost, An, d1)
    _, An, d1 = best
    v = An - Hp; d = float(np.linalg.norm(v)); dd = float(np.clip(d, lo, hi)); uu = v / max(d, 1e-9)
    pp = G.unit(pole - uu * (pole @ uu)); ca = (Lf * Lf + dd * dd - Ltb * Ltb) / (2 * Lf * dd); a = math.acos(float(np.clip(ca, -1, 1)))
    fd = math.cos(a) * uu + math.sin(a) * pp; Kn = Hp + Lf * fd; Te = Hp + uu * dd; td = G.unit(Te - Kn); Bb = Te + Lb * d1
    fk = Bb + Lts * d2 + HG_CLAW[0] * d2 + HG_CLAW[2] * z2
    segs = [(A, _hg_frame_x(dc, pole)), (A + Lc * dc, _hg_frame_x(dt, pole)), (Hp, _hg_frame_x(fd, pp)), (Kn, _hg_frame_x(td, pp)), (Te, _hg_frame_x(d1, zH)), (Bb, _hg_frame_x(d2, z2))]
    return segs, R @ fk + t, d / (Lf + Ltb)

# --------------------------------------------------------------------------- motion
def _hg_interp_pose(fk, Pm, Rk, tq):
    """Root pose (hive mm) at fractional frame tq."""
    tq = float(np.clip(tq, fk[0], fk[-1])); i = int(min(np.searchsorted(fk, tq, 'right') - 1, len(fk) - 2)); a = tq - fk[i]
    p = Pm[i] * (1 - a) + Pm[i + 1] * a; Rr = Rk[i] * (1 - a) + Rk[i + 1] * a; U, _, Vt = np.linalg.svd(Rr); return p, U @ Vt
def _hg_yaw(R): return math.atan2(R[1, 0], R[0, 0])
def _hg_wrap(a): return (a + math.pi) % (2 * math.pi) - math.pi

def _hg_gait(fk, Pm, Rk):
    """Planted tripod walk. Returns per leg: claw target (n,3) hive mm, tarsus azimuth (n,), swing progress (n,) (0 = stance), and the phase."""
    n = len(fk); FN = {lg: np.array([HG_LEG[int(lg[1])]['foot'][0], HG_LEG[int(lg[1])]['foot'][1] * (1 if lg[0] == 'L' else -1), 0.]) for lg in HG_LEGS}
    AZ = {}
    for lg in HG_LEGS:
        j = int(lg[1]); A = np.array(HG_LEG[j]['A']) * np.array([1, 1 if lg[0] == 'L' else -1, 1.]); d = FN[lg][:2] - A[:2]
        AZ[lg] = math.atan2(d[1], d[0]) + {1: .30, 2: .10, 3: .20}[j] * (1 if lg[0] == 'L' else -1)
    Wn = {lg: Pm + np.einsum('nij,j->ni', Rk, FN[lg]) for lg in HG_LEGS}
    vmax = np.max([np.linalg.norm(np.gradient(Wn[lg], axis=0), axis=1) for lg in HG_LEGS], 0)
    vmax = np.convolve(np.pad(vmax, 2, mode='edge'), np.ones(5) / 5, 'valid')
    stride = np.clip(vmax / .36, 2.4, 5.6); rate = np.minimum(vmax / stride, .42)
    phi = np.zeros(n); phi[0] = .02; rmin = .085; rest = .05
    for i in range(1, n):
        r = rate[i - 1]; p = phi[i - 1]
        if r < rmin and (p % .5) >= rest:                                              # finish the step under way, then rest with all six feet down
            nxt = (math.floor(p / .5) + 1) * .5; r = rmin
            if p + r > nxt + rest - .01: r = max(nxt + .02 - p, 0.)
        phi[i] = p + r
    out = {}
    for lg in HG_LEGS:
        o = HG_OFF[lg]; Ps = phi + o; claw = np.zeros((n, 3)); az = np.zeros(n); uu = np.zeros(n)
        F = Wn[lg][0].copy(); a_ = _hg_yaw(Rk[0]) + AZ[lg]; state = 'st'; cyc = math.floor(Ps[0]); Fl = F; al = a_; T = F; at = a_; td = 0.
        for i in range(n):
            ps = Ps[i]
            if state == 'st' and (ps - math.floor(ps) >= HG_DUTY or math.floor(ps) > cyc):
                state = 'sw'; Fl, al = F.copy(), a_; td = math.floor(ps) + (1. if ps - math.floor(ps) >= HG_DUTY else 0.)
                ms = td + HG_DUTY / 2; tq = float(np.interp(ms, Ps, fk)) if ms <= Ps[-1] else float(fk[-1])
                pr, Rr = _hg_interp_pose(fk, Pm, Rk, tq); T = pr + Rr @ FN[lg]; T[2] = Pm[i, 2]; at = _hg_yaw(Rr) + AZ[lg]
                ln = float(np.linalg.norm((T - Fl)[:2]))
            if state == 'sw':
                if ps >= td: state = 'st'; F = T.copy(); a_ = at; cyc = math.floor(ps)
                else:
                    u = float(np.clip((ps - (td - 1 + HG_DUTY)) / (1 - HG_DUTY), 1e-3, .999)); s = float(_hg_ss(0, 1, u))
                    c = Fl + (T - Fl) * s; c[2] = Pm[i, 2] + float(np.clip(.22 * ln, .22, .70)) * math.sin(math.pi * u)
                    claw[i] = c; az[i] = al + _hg_wrap(at - al) * s; uu[i] = u; continue
            claw[i] = F; az[i] = a_; uu[i] = 0.
        out[lg] = (claw, az, uu)
    return out, phi, vmax

def _hg_noise(t, comps, seed):
    g = G.rng(seed); y = 0. * t
    for f, a in comps: y = y + a * np.sin(2 * np.pi * f * g.uniform(.8, 1.25) * t + g.uniform(0, 6.3))
    return y
def _hg_flicks(fk, seed, every=9., dur=(2.5, 5.)):
    """Quick antenna flicks: (n, 3) yaw / pitch / elbow offsets (deg) of random humps."""
    g = G.rng(seed); out = np.zeros((len(fk), 3)); f = float(fk[0]) + g.uniform(0, every)
    while f < fk[-1] + 3:
        d = g.uniform(*dur); amp = g.normal(0, 1, 3) * np.array([13., 12., 16.]); u = (fk - f) / d
        out += amp[None] * (np.sin(np.pi * np.clip(u, 0, 1)) ** 2)[:, None]; f += g.uniform(.5, 1.5) * every
    return out
def _hg_ant_dirs(yaw, pitch, elbow, sg):
    fwd, side, up = np.array([1., 0, 0]), np.array([0, sg, 0.]), np.array([0, 0, 1.]); y, p, e = map(math.radians, (yaw, pitch, elbow))
    Ds = math.cos(p) * (math.cos(y) * fwd + math.sin(y) * side) + math.sin(p) * up; W = G.unit(np.cross(Ds, up) * sg + 1e-9)
    Df = G.unit(G.rot(W, -e * sg) @ Ds); return Ds, Df
def _hg_ant_ik(Sk, T, pole):
    d = T - Sk; dist = float(np.linalg.norm(d)); dd = float(np.clip(dist, HG_LF - HG_LS + .1, (HG_LS + HG_LF) * .998)); uu = d / max(dist, 1e-9)
    pp = G.unit(pole - uu * (pole @ uu)); ca = (HG_LS ** 2 + dd ** 2 - HG_LF ** 2) / (2 * HG_LS * dd); a = math.acos(float(np.clip(ca, -1, 1)))
    Ds = math.cos(a) * uu + math.sin(a) * pp; E = Sk + HG_LS * Ds; Df = G.unit(Sk + uu * dd - E); return Ds, Df, E

# --------------------------------------------------------------------------- materials
def _hg_mat_cuticle():
    m, t = material(HG_PFX + 'cuticle')
    if not t: return m
    k = t.attr('k'); h = t.attr('h'); c = t.attr('c'); ob = t.coord('Object')
    Ks = [t.m('COMPARE', k, float(i), .5) for i in range(15)]
    def byk(vals, base=0.):
        s = base
        for i, v in enumerate(vals):
            if v: s = t.m('ADD', s, t.m('MULTIPLY', Ks[i], float(v)))
        return s
    n1 = t.noise(ob, 3000., 4, .6); n2 = t.noise(ob, 16000., 2, .5); pits = t.vor(ob, 14000., 'F1', 'Distance')
    band = t.ramp(c, [(0., (.30, .125, .022)), (.2, (.33, .14, .025)), (.4, (.21, .085, .018)), (.6, (.055, .028, .011)), (.8, (.034, .020, .010)), (1., (.028, .017, .009))])
    band = t.mix(t.m('MULTIPLY', t.rng(n1, .3, .7), .3), band, t.hsv(band, .5, 1.1, .75))
    dors = t.rng(t.v('DOT_PRODUCT', ob, (0., 0., 1.), out=1), .0002, .0014, 0, 1, True)     # 0 on the flanks, 1 on top: the dark rear bands are dorsal
    terg = t.mix(t.m('MULTIPLY', t.rng(h, .56, .80, 0, 1, True), t.m('ADD', .30, t.m('MULTIPLY', dors, .70))), band, _hg_c4((.030, .018, .009)))
    terg = t.mix(t.rng(h, .965, 1.0, 0, 1, True), terg, _hg_c4((.055, .032, .015)))
    ster = t.mix(t.rng(c, .2, .7, 0, 1, True), _hg_c4((.10, .05, .018)), _hg_c4((.035, .02, .01)))
    legc = t.mix(t.rng(c, .55, 1., 0, 1), _hg_c4((.021, .015, .010)), _hg_c4((.055, .030, .015)))
    legc = t.mix(t.m('MULTIPLY', t.rng(n1, .35, .7), .4), legc, _hg_c4((.035, .022, .013)))
    ring = t.rng(t.m('ABSOLUTE', t.m('SINE', t.m('MULTIPLY', c, math.pi))), 0, .25, 1, 0)
    flag = t.mix(t.m('MULTIPLY', ring, .5), _hg_c4((.030, .022, .016)), _hg_c4((.065, .048, .032)))
    mand = t.mix(t.rng(h, .45, .95, 0, 1, True), _hg_c4((.024, .014, .008)), _hg_c4((.075, .032, .010)))
    claw = t.mix(t.rng(h, .3, 1., 0, 1), _hg_c4((.08, .04, .014)), _hg_c4((.025, .014, .008)))
    head = t.mix(t.m('MULTIPLY', t.rng(n1, .3, .7), .5), _hg_c4((.016, .012, .010)), _hg_c4((.028, .019, .012)))
    col = head
    for i, cc in ((1, _hg_c4((.016, .013, .010))), (2, terg), (3, ster), (4, legc), (5, _hg_c4((.024, .016, .011))), (6, flag), (7, mand), (8, _hg_c4((.014, .011, .009))),
                  (9, _hg_c4((.024, .013, .007))), (10, _hg_c4((.06, .04, .022))), (11, claw), (12, _hg_c4((.16, .085, .03))), (13, _hg_c4((.024, .016, .010))), (14, _hg_c4((.040, .026, .014)))):
        col = t.mix(Ks[i], col, cc)
    rough = byk([.44, .52, .50, .50, .52, .58, .64, .50, .38, .66, .08, .32, .30, .28, .45])
    rough = t.m('ADD', rough, t.m('MULTIPLY', t.m('SUBTRACT', n2, .5), .10))
    coat = byk([.10, .05, .03, .03, .06, .03, 0., .03, .12, 0., .8, .2, .3, .16, 0.])
    sheen = byk([.15, .1, .35, .2, .3, .2, .65, 0., 0., 0., 0., 0., 0., 0., 0.])
    sss = byk([0., 0., .22, .1, 0., 0., 0., .15, 0., 0., 0., 0., .4, 0., .05])
    hgt = t.m('ADD', t.m('MULTIPLY', n1, .4), t.m('MULTIPLY', t.rng(pits, 0., .35, 0, 1), byk([1., 1., .5, .3, .6, .3, 0., 0., .2, 0., 0., 0., 0., 0., 0.])))
    hgt = t.m('ADD', hgt, t.m('MULTIPLY', t.m('MULTIPLY', ring, Ks[6]), .8))
    b = t.bump(hgt, .000003, .55)
    p = t.n('ShaderNodeBsdfPrincipled', {'Base Color': col, 'Roughness': rough, 'Specular IOR Level': .5, 'Coat Weight': coat, 'Coat Roughness': .22, 'Normal': b,
                                         'Subsurface Weight': sss, 'Subsurface Radius': (1., .45, .15), 'Subsurface Scale': .00015,
                                         'Sheen Weight': sheen, 'Sheen Roughness': .35, 'Sheen Tint': (.85, .70, .50, 1)})
    t.out(p); return m

def _hg_mat_eye():
    m, t = material(HG_PFX + 'eye')
    if not t: return m
    uv = t.uv(); Sf = 1. / .000024; r3 = math.sqrt(3.)
    q = t.v('MULTIPLY', uv, (Sf, Sf, 0.))
    def cell(qq):
        qs = t.v('MULTIPLY', qq, (1., 1. / r3, 0.)); fl = t.v('FLOOR', qs); fr = t.v('SUBTRACT', qs, fl)
        a = t.v('MULTIPLY', t.v('SUBTRACT', fr, (.5, .5, 0.)), (1., r3, 0.)); return a, fl
    A, ia = cell(q); B, ib = cell(t.v('SUBTRACT', q, (.5, r3 / 2, 0.)))
    da = t.v('LENGTH', A, out=1); db = t.v('LENGTH', B, out=1); d = t.m('MINIMUM', da, db); sel = t.m('LESS_THAN', da, db)
    wa = t.n('ShaderNodeTexWhiteNoise', {'Vector': ia}, noise_dimensions='3D').outputs['Value']; wb = t.n('ShaderNodeTexWhiteNoise', {'Vector': t.v('ADD', ib, (517.5, 33.25, 0.))}, noise_dimensions='3D').outputs['Value']
    rnd = t.m('ADD', wb, t.m('MULTIPLY', t.m('SUBTRACT', wa, wb), sel))
    dome = t.m('SUBTRACT', 1., t.m('POWER', t.m('MULTIPLY', d, 2.), 2.), clamp=True); edge = t.rng(d, .40, .53, 0, 1, True)
    big = t.noise(t.coord('Object'), 700., 3, .5)
    col = t.mix(t.m('MULTIPLY', rnd, .5), _hg_c4((.020, .016, .013)), _hg_c4((.036, .027, .019)))
    col = t.mix(t.m('MULTIPLY', t.rng(big, .35, .7), .6), col, _hg_c4((.055, .040, .026)))
    col = t.mix(t.m('MULTIPLY', edge, .6), col, _hg_c4((.014, .011, .009)))
    b = t.bump(dome, .0000022, .5)
    p = t.n('ShaderNodeBsdfPrincipled', {'Base Color': col, 'Roughness': t.m('ADD', .38, t.m('MULTIPLY', edge, .3)), 'Specular IOR Level': .25, 'Coat Weight': .32, 'Coat Roughness': .06,
                                         'Normal': b, 'Coat Normal': b})
    t.out(p); return m

HG_HAIR_COL = [(.36, .21, .075), (.40, .26, .10), (.46, .36, .22), (.38, .32, .25), (.44, .32, .17), (.48, .42, .32), (.30, .18, .07), (.38, .25, .10), (.44, .29, .10), (.46, .31, .11)]
def _hg_mat_hair():
    m, t = material(HG_PFX + 'hair')
    if not t: return m
    k = t.attr('k'); c = t.attr('c'); col = _hg_c4(HG_HAIR_COL[0])
    for i, cc in enumerate(HG_HAIR_COL[1:], 1): col = t.mix(t.m('COMPARE', k, float(i), .5), col, _hg_c4(cc))
    col = t.hsv(col, t.m('ADD', .49, t.m('MULTIPLY', c, .02)), 1., t.m('ADD', .80, t.m('MULTIPLY', c, .40)))
    try: ic = t.n('ShaderNodeHairInfo').outputs['Intercept']; col = t.mix(t.m('MULTIPLY', ic, .45), col, t.hsv(col, .5, .85, 1.30))
    except Exception: pass
    pr = t.n('ShaderNodeBsdfPrincipled', {'Base Color': col, 'Roughness': .55, 'Specular IOR Level': .30, 'Sheen Weight': .35, 'Sheen Roughness': .40, 'Sheen Tint': (.9, .75, .5, 1)})
    t.out(t.n('ShaderNodeMixShader', {0: .30, 1: pr, 2: t.n('ShaderNodeBsdfTranslucent', {0: t.hsv(col, .5, 1.15, 1.1)})})); return m

def _hg_mat_wing():
    m, t = material(HG_PFX + 'wing')
    if not t: return m
    k = t.attr('k'); ob = t.coord('Object'); n = t.noise(ob, 5000., 3, .6)
    fc0 = t.n('ShaderNodeLayerWeight', {'Blend': .5}).outputs['Facing']
    memb = t.m('MULTIPLY', t.m('ADD', .09, t.m('MULTIPLY', n, .03)), t.m('SUBTRACT', 1., t.m('MULTIPLY', t.m('POWER', fc0, 1.5), .92)))   # a faint grey film face-on, clear toward grazing (the sheen carries that)
    av = t.m('MULTIPLY', .80, t.m('SUBTRACT', 1., t.m('MULTIPLY', t.m('POWER', fc0, 1.5), .80)))                   # veins: fine, thinner-looking edge-on
    a = t.m('ADD', t.m('MULTIPLY', memb, t.m('SUBTRACT', 1., k)), t.m('MULTIPLY', k, av), clamp=True)
    tr = t.n('ShaderNodeBsdfTransparent', {0: (.975, .97, .96, 1)})
    body = t.n('ShaderNodeBsdfPrincipled', {'Base Color': t.mix(k, _hg_c4((.42, .415, .40)), _hg_c4((.018, .012, .008))), 'Roughness': t.rng(k, 0, 1, .28, .45), 'Specular IOR Level': .25})
    m1 = t.n('ShaderNodeMixShader', {0: a, 1: tr, 2: body})
    gl = t.n('ShaderNodeBsdfPrincipled', {'Base Color': (0., 0., 0., 1), 'Roughness': .14, 'Specular IOR Level': .45, 'IOR': 1.56, 'Thin Film Thickness': 470., 'Thin Film IOR': 1.45,
                                          'Normal': t.bump(n, .000002, .3)})
    blk = t.n('ShaderNodeEmission', {1: 0.})
    fc = t.n('ShaderNodeLayerWeight', {'Blend': .5}).outputs['Facing']
    g2 = t.n('ShaderNodeMixShader', {0: t.m('MULTIPLY', t.m('MULTIPLY', t.m('SUBTRACT', 1., k), .40), t.m('SUBTRACT', 1., t.m('MULTIPLY', t.m('POWER', fc, 3.), .40))), 1: blk, 2: gl})
    geo = t.n('ShaderNodeNewGeometry'); cosv = t.m('ABSOLUTE', t.v('DOT_PRODUCT', geo.outputs['True Normal'], geo.outputs['Incoming'], out=1))
    vis = t.rng(cosv, .004, .04, 0, 1, True)                                                  # only the exactly edge-on sliver fades
    t.out(t.n('ShaderNodeMixShader', {0: vis, 1: t.n('ShaderNodeBsdfTransparent', {0: (1., 1., 1., 1)}), 2: t.n('ShaderNodeAddShader', {0: m1, 1: g2})})); return m

# --------------------------------------------------------------------------- Blender objects
def _hg_curves(name, hd, mat, coll, parent):
    """One hair-curves object from a hair dict in mm (4 points per hair); falls back to thin mesh tubes if the curves API fails."""
    if hd is None or not len(hd['P']): return None
    n = len(hd['P']); Pm = (hd['P'] * HG_S).astype(np.float32); Rr = (hd['R'] * HG_S).astype(np.float32)
    try:
        cv = bpy.data.hair_curves.new(name); cv.add_curves([4] * n)
        cv.position_data.foreach_set('vector', Pm.ravel())
        ra = cv.attributes.get('radius') or cv.attributes.new('radius', 'FLOAT', 'POINT'); ra.data.foreach_set('value', Rr.ravel())
        for nm in ('k', 'c'):
            a = cv.attributes.new(nm, 'FLOAT', 'CURVE'); a.data.foreach_set('value', np.asarray(hd[nm], np.float32))
        cv.materials.append(mat); return obj(cv, name, coll=coll, parent=parent)
    except Exception as e:
        if 'curves' not in _hg_said: print(f'@@ guard-hero: hair curves unavailable ({e}): mesh tubes', flush=True); _hg_said.add('curves')
        Pc = hd['P']; D = G.unit(Pc[:, 1] - Pc[:, 0]); a = np.where(np.abs(D[:, 2:3]) < .9, np.array([[0, 0, 1.]]), np.array([[1., 0, 0]])); Nn = G.unit(np.cross(D, a)); Bv = np.cross(D, Nn)
        th = np.linspace(0, 2 * np.pi, 3, endpoint=False); V = Pc[:, :, None] + hd['R'][:, :, None, None] * (np.cos(th)[None, None, :, None] * Nn[:, None, None] + np.sin(th)[None, None, :, None] * Bv[:, None, None])
        jj, qq = np.meshgrid(np.arange(3), np.arange(3), indexing='ij'); jj, qq = jj.ravel(), qq.ravel(); a0 = jj * 3 + qq; b0 = jj * 3 + (qq + 1) % 3
        T = np.stack([a0, b0, b0 + 3, a0 + 3], 1); F = (T[None] + (np.arange(n) * 12)[:, None, None]).reshape(-1, 4)
        mm = G.M(V.reshape(-1, 3) * HG_S, f4=F, k=np.repeat(hd['k'], 12), c=np.repeat(hd['c'], 12), h=np.tile(np.repeat(np.linspace(0, 1, 4), 3), n))
        return obj(mesh(name, mm, mat), name, coll=coll, parent=parent)
_hg_said = set()

def _hg_mk(name, m_mm, mat, coll, parent, hair=None, hmat=None):
    o = obj(mesh(name, G.xf(m_mm, s=HG_S), mat), name, coll=coll, parent=parent)
    if hair is not None: _hg_curves(name + '_hair', hair, hmat, coll, o)
    return o

def _hg_key(o, fk, Mw, Ms):
    """Key object o (child of the identity root) with hive-local transforms Ms (n, 4, 4; translation in mm) -> world."""
    Ms = np.asarray(Ms, float).copy(); Ms[:, :3, 3] *= HG_S; Wm = np.einsum('ij,njk->nik', Mw, Ms)
    drive(o, fk, Wm[:, :3, 3], np.array([quat_of(R) for R in Wm[:, :3, :3]]))

# --------------------------------------------------------------------------- build
def build(Mw, fr, P, Rm, win, her):
    """Mw: 4x4 hive-local -> world. fr: frames; P (n,3), Rm (n,3,3): the guard's root per frame (hive-local; origin on the board under the thorax,
    columns x heading, y left, z up). win (f0, f1): the only frames where the hero is shown. her: dict of her eye / antenna tips (hive-local, by absolute
    frame), touch_frames, wmeet (per frame of fr). Returns the collection 'wpc_guard_hero' (every object of the hero is in it)."""
    t0 = time.time()
    coll = bpy.data.collections.new('wpc_guard_hero'); bpy.context.scene.collection.children.link(coll)
    Mw = np.asarray(Mw, float); fr = np.asarray(fr).astype(int); P = np.asarray(P, float); Rm = np.asarray(Rm, float); f0, f1 = int(win[0]), int(win[1])
    ka, kb = max(int(fr[0]), f0 - 16), min(int(fr[-1]), f1 + 3); fk = np.arange(ka, kb + 1); ix = np.searchsorted(fr, fk); n = len(fk)
    Pm = P[ix] * 1e3; Rk = Rm[ix]; tt = fk / 30.; FLOOR = float(np.median(Pm[:, 2]))
    def per(a): return np.asarray(a, float)[ix] if a is not None and len(a) == len(fr) else np.zeros(n)
    wmeet = per(her.get('wmeet')); touch = [int(q) for q in her.get('touch_frames', [])]
    wt2 = np.zeros(n)
    for q in touch: wt2 = np.maximum(wt2, np.exp(-((fk - q) / 1.5) ** 2))
    def hl(key, f):
        a = her.get(key)
        if a is None or f < 0 or f >= len(a) or not np.isfinite(a[f]).all(): return None
        return np.asarray(a[f], float) * 1e3
    # ---- body (thorax frame -> hive mm), without the lean and the gait's bob / roll (for aiming the head and the lean)
    pitch = -1.5 * wmeet + _hg_noise(tt, [(.23, .5)], 12)
    Th0 = np.array([_hg_M(Rk[i], Pm[i]) @ _hg_M(_hg_Ry(pitch[i]), np.array([0, 0, HG_ZT])) for i in range(n)])
    # ---- head: turns toward her eye during the meeting, small free turns otherwise
    yawf = _hg_noise(tt, [(.27, 4.), (.9, 1.5)], 21); pitf = _hg_noise(tt, [(.21, 3.), (.7, 1.)], 22); rolf = _hg_noise(tt, [(.17, 3.)], 23)
    hyaw, hpit = np.zeros(n), np.zeros(n)
    for i, f in enumerate(fk):
        e = hl('eye', int(f))
        if e is not None and wmeet[i] > 0:
            q = np.linalg.inv(Th0[i]) @ np.r_[e, 1.]; v = q[:3] - HG_NECK
            hyaw[i] = float(np.clip(math.degrees(math.atan2(v[1], v[0])), -16, 16)) * wmeet[i]; hpit[i] = float(np.clip(-math.degrees(math.atan2(v[2], v[0])), -10, 6)) * wmeet[i]
    hyaw += yawf; hpit = hpit - 4. * wmeet + pitf
    Rhead = np.array([_hg_Rz(hyaw[i]) @ _hg_Ry(HG_TILT + hpit[i]) @ _hg_Rx(rolf[i]) for i in range(n)])
    Hrel = np.array([_hg_M(None, HG_NECK) @ _hg_M(Rhead[i]) @ _hg_M(None, HG_HOFF) for i in range(n)])        # head -> thorax
    # ---- lean toward her tips so the antennae reach them with a natural bend
    lean = np.zeros((n, 3)); want = 3.25
    for i, f in enumerate(fk):
        tl, tr = hl('tipR', int(f)), hl('tipL', int(f))
        if wmeet[i] <= 0 or tl is None or tr is None: continue
        iT = np.linalg.inv(Th0[i]); d = []
        for sg, tp in ((1, tl), (-1, tr)):
            S = (Hrel[i] @ np.r_[HG_SOCK * np.array([1, sg, 1.]), 1.])[:3]; d.append((iT @ np.r_[tp, 1.])[:3] - S)
        dm = np.mean([np.linalg.norm(x) for x in d]); u_ = G.unit(np.mean(d, 0)); u_[2] = float(np.clip(u_[2], -.35, .35))
        lean[i] = u_ * float(np.clip(dm - want, 0, 1.25)) * wmeet[i]
    for _ in range(2): lean = np.stack([np.convolve(np.pad(lean[:, c], 3, mode='edge'), np.ones(7) / 7, 'valid') for c in range(3)], 1)
    # ---- walk: the feet follow the root shifted by the lean (the guard steps up to her as it leans)
    gait, phi, vmax = _hg_gait(fk, Pm + np.einsum('nij,nj->ni', Rk, lean * np.array([1., 1., 0.])), Rk)
    bob = .045 * np.cos(4 * np.pi * phi) * np.clip(vmax / .5, 0, 1); roll = 1.2 * np.sin(2 * np.pi * phi) * np.clip(vmax / .8, 0, 1) + _hg_noise(tt, [(.31, .6)], 11)
    Th = np.array([_hg_M(Rk[i], Pm[i]) @ _hg_M(_hg_Ry(pitch[i]) @ _hg_Rx(roll[i]), np.array([0, 0, HG_ZT + bob[i]])) @ _hg_M(None, lean[i]) for i in range(n)])
    Hd = np.array([Th[i] @ Hrel[i] for i in range(n)])
    # ---- antennae (head frame): free motion with flicks, reaching to her tips (its L to her R) and tapping them at the touches
    ANT = {}; rep = []
    for nm, sg, her_k, sd in (('L', 1, 'tipR', 31), ('R', -1, 'tipL', 41)):
        fl = _hg_flicks(fk, sd); y0 = 24. + _hg_noise(tt, [(.37, 7.), (1.1, 3.)], sd + 1) + fl[:, 0]; p0 = 58. + _hg_noise(tt, [(.29, 8.), (.9, 4.)], sd + 2) + fl[:, 1]
        e0 = 80. + _hg_noise(tt, [(.33, 8.), (1.3, 4.)], sd + 3) + fl[:, 2]
        so = HG_SOCK * np.array([1, sg, 1.]); pole = G.unit(np.array([.35, .30 * sg, 1.]))
        pa = _hg_noise(tt, [(1.3, .22), (2.1, .12)], sd + 4) + .42; pb = _hg_noise(tt, [(1.1, .35), (1.9, .15)], sd + 5); pz = _hg_noise(tt, [(.9, .25)], sd + 6)
        Dss, Dff, Es, tips = [], [], [], []
        for i, f in enumerate(fk):
            Ds, Df = _hg_ant_dirs(y0[i], p0[i], e0[i], sg); T = so + HG_LS * Ds + HG_LF * Df
            hp = hl(her_k, int(f))
            if hp is not None and wmeet[i] > 0:
                Th_ = (np.linalg.inv(Hd[i]) @ np.r_[hp, 1.])[:3]; back = G.unit(so - Th_); side = G.unit(np.cross(back, np.array([0, 0, 1.])))
                tgt = Th_ + (1 - wt2[i]) * (back * pa[i] + side * pb[i] + np.array([0, 0, 1.]) * pz[i])
                T = T + (tgt - T) * float(_hg_ss(0, 1, wmeet[i]))
            Ds, Df, E = _hg_ant_ik(so, T, pole); Dss.append(Ds); Dff.append(Df); Es.append(E); tips.append(E + HG_LF * Df)
        ANT[nm] = (np.array(Dss), np.array(Dff), np.array(Es), np.array(tips))
        for q in touch:
            if fk[0] <= q <= fk[-1]:
                i = q - fk[0]; hp = hl(her_k, q)
                if hp is not None: tw = (Hd[i] @ np.r_[ANT[nm][3][i], 1.])[:3]; rep.append((q, nm, round(float(np.linalg.norm(tw - hp)), 3), round(float(np.linalg.norm(hp - (Hd[i] @ np.r_[so, 1.])[:3])), 2)))
    # ---- abdomen: pitch + breathing pump (telescoping)
    apit = 11. + 1.5 * np.sin(2 * np.pi * phi) * np.clip(vmax / .8, 0, 1) + _hg_noise(tt, [(.4, 1.5)], 51); pump = .028 * np.sin(2 * np.pi * 1.15 * tt + .7) + .012 * wmeet
    Ab = np.array([Th[i] @ _hg_M(_hg_Ry(-apit[i]), HG_PET) for i in range(n)])
    # ---- legs
    LEGF = {}; slide, hgt, reach, ierr, steps, rwhere = [], [], [], [], [], []
    for lg in HG_LEGS:
        j = int(lg[1]); sg = 1 if lg[0] == 'L' else -1; claw, az, uu = gait[lg]; fs = []; fkc = []
        for i in range(n):
            segs, c, rr = _hg_leg_solve(j, sg, Th[i], claw[i], az[i], uu[i]); fs.append([Th[i] @ _hg_M(R, p0) for p0, R in segs]); fkc.append(c)
            if f0 <= fk[i] <= f1: reach.append(rr); rwhere.append((round(rr, 3), lg, int(fk[i]), round(float(uu[i]), 2)))
        fkc = np.array(fkc); LEGF[lg] = np.array(fs); st = (uu == 0); steps.append(int(np.sum((uu[1:] > 0) & (uu[:-1] == 0) & (fk[1:] >= f0) & (fk[1:] <= f1)))); ierr.append(float(np.max(np.linalg.norm(fkc - claw, axis=1)[st & (fk >= f0) & (fk <= f1)], initial=0.)))
        for i in range(1, n):
            if st[i] and st[i - 1] and f0 <= fk[i] <= f1 and np.allclose(claw[i], claw[i - 1]): slide.append(float(np.linalg.norm(fkc[i] - fkc[i - 1])))
        hgt += list((fkc[st & (fk >= f0) & (fk <= f1), 2] - FLOOR))
    # ---- objects
    mc, me, mh, mwg = _hg_mat_cuticle(), _hg_mat_eye(), _hg_mat_hair(), _hg_mat_wing()
    root = obj(None, HG_PFX + 'root', coll=coll); root.empty_display_size = .004
    animate(root, 'scale', [min(fk[0], f0 - 1), f0 - .5, f1 + .5], [[0, 0, 0], [1, 1, 1], [0, 0, 0]], interp=0)
    keyed = []
    hc, he, hh = _hg_head(); tc, th_ = _hg_thorax(); ac, ah = _hg_abdomen(); sc, fl = _hg_ant(); wg = _hg_wing()
    o_th = _hg_mk(HG_PFX + 'thorax', tc, mc, coll, root, th_, mh); keyed.append((o_th, Th))
    o_hd = _hg_mk(HG_PFX + 'head', hc, mc, coll, root, hh, mh); keyed.append((o_hd, Hd))
    o_eye = obj(mesh(HG_PFX + 'eyes', G.xf(he, s=HG_S), me), HG_PFX + 'eyes', coll=coll, parent=o_hd)
    o_ab = _hg_mk(HG_PFX + 'abdomen', ac, mc, coll, root, ah, mh); keyed.append((o_ab, Ab))
    for nm, (Rw, hg) in _hg_wing_frames().items():
        o = obj(mesh(HG_PFX + 'wing' + nm, G.xf(_hg_wing_tent(wg if nm == 'L' else _hg_mirror(wg), Rw, hg), s=HG_S), mwg), HG_PFX + 'wing' + nm, coll=coll, parent=o_th)
        o.visible_shadow = True                                                               # vertices already in the thorax frame
    for nm, sg in (('L', 1), ('R', -1)):
        Dss, Dff, Es, _ = ANT[nm]; so = HG_SOCK * np.array([1, sg, 1.]); pole = G.unit(np.array([.35, .30 * sg, 1.]))
        a = obj(mesh(HG_PFX + 'scape' + nm, G.xf(sc if sg > 0 else _hg_mirror(sc), s=HG_S), mc), HG_PFX + 'scape' + nm, coll=coll, parent=root)
        b = obj(mesh(HG_PFX + 'flag' + nm, G.xf(fl if sg > 0 else _hg_mirror(fl), s=HG_S), mc), HG_PFX + 'flag' + nm, coll=coll, parent=root)
        keyed.append((a, np.array([Hd[i] @ _hg_M(_hg_frame_x(Dss[i], pole), so) for i in range(n)])))
        keyed.append((b, np.array([Hd[i] @ _hg_M(_hg_frame_x(Dff[i], pole), Es[i]) for i in range(n)])))
    nseg = 0
    for lg in HG_LEGS:
        j = int(lg[1]); tm = _hg_leg(j)
        for s_, (mm_, hh_) in enumerate(tm):
            if lg[0] == 'R': mm_, hh_ = _hg_mirror(mm_), _hg_hmirror(hh_)
            o = _hg_mk(f'{HG_PFX}leg{lg}_{s_}', mm_, mc, coll, root, hh_, mh); keyed.append((o, LEGF[lg][:, s_])); nseg += 1
    kk = (fk >= f0 - 2) & (fk <= f1 + 2); fkk = fk[kk]
    for o, Ms in keyed: _hg_key(o, fkk, Mw, np.asarray(Ms)[kk])
    animate(o_ab, 'scale', fkk, np.stack([1 + pump[kk], np.ones(kk.sum()), np.ones(kk.sum())], 1))
    # ---- light: a big soft warm bounce from the sunlit board in front of the guard, lighting the guard only (light linking)
    Ld = bpy.data.lights.new(HG_PFX + 'bounce', 'AREA'); Ld.shape = 'DISK'; Ld.size = HG_LIGHT['size']; Ld.color = HG_LIGHT['col']; Ld.energy = 0.
    try: Ld.cycles.cast_shadow = True
    except Exception: pass
    lo = obj(Ld, HG_PFX + 'bounce', coll=coll); lo.visible_camera = False
    try: lo.light_linking.receiver_collection = coll; linked = True
    except Exception as e: linked = False; print(f'@@ guard-hero: WARNING light linking unavailable ({e}): bounce light OFF', flush=True)
    # on only while the guard is out on the sunlit board: it fades out as the guard turns back into the slot (its heading swings to -u after
    # the meeting) and is 0 inside the hive
    hx = Rk[:, 0, 0]; im = int(np.argmax(wmeet)) if wmeet.max() > 0 else 0
    cand = np.nonzero((np.arange(n) > im) & (hx < -.7))[0]; fa = float(fk[cand[0]]) if len(cand) else float(f1 - 10)
    wl = 1 - _hg_ss(fa, fa + HG_LIGHT['fade'], fk.astype(float)); E = HG_LIGHT['E'] if linked else 0.
    LP, LQ = [], []; off = np.array(HG_LIGHT['off']) * 1e3
    for i in kk.nonzero()[0]:
        c = Th[i][:3, 3]; hd = Rk[i][:, 0].copy(); hd[2] = 0.; hd = G.unit(hd); hd[0] = abs(hd[0])    # in front of the guard, but always on the outer (sunlit) side
        p = c + hd * off[0] + np.array([-hd[1], hd[0], 0.]) * off[1]; p[2] = FLOOR + off[2]
        aim = c + np.array([0, 0, .3]); Z = G.unit(p - aim); R = G.frame_z(Z)                  # the area light emits along its -Z
        Wm = Mw @ _hg_M(R, p * HG_S); LP.append(Wm[:3, 3]); LQ.append(quat_of(Wm[:3, :3]))
    drive(lo, fkk, np.array(LP), np.array(LQ))
    ef, ev = [min(fk[0], f0 - 1), f0 - .5], [[0.], [E * float(wl[f0 - fk[0]])]]
    for f in range(f0 + 1, f1 + 1):
        e_ = E * float(wl[f - fk[0]])
        if abs(e_ - ev[-1][0]) > 1e-9: ef.append(f - .5); ev.append([e_])
    ef.append(f1 + .5); ev.append([0.])
    animate(Ld, 'energy', ef, ev, interp=0)
    lit = [f for f in range(f0, f1 + 1) if wl[f - fk[0]] > 1e-6]
    INFO['fill'] = (lit[0], lit[-1]) if lit else None
    print(f'@@ guard-hero: warm fill lit {INFO["fill"]}, fading out over {fa:.0f}..{fa + HG_LIGHT["fade"]:.0f} (heading turns into the slot)', flush=True)
    # ---- report
    nh = sum(len(o.data.curves) if o.type == 'CURVES' else 0 for o in coll.objects); nv = sum(len(o.data.vertices) for o in coll.objects if o.type == 'MESH')
    print(f'@@ guard-hero: {len(coll.objects)} objects ({nseg} leg segments), {nv} mesh verts, {nh} hairs; keyed {len(fkk)} frames {fkk[0]}..{fkk[-1]}, shown {f0}..{f1}; light linked {linked}', flush=True)
    gaps = [r[2] for r in rep if r[0] != 567]
    print(f'@@ guard-hero: touches (frame, its antenna, tip gap mm, her tip from its socket mm): {rep}; max gap {max(gaps) if gaps else float("nan"):.3f} mm (567 excluded)', flush=True)
    print(f'@@ guard-hero: feet: max stance claw drift {max(slide, default=0.):.4f} mm/frame over {len(slide)} planted leg-frames, stance claw IK error max {max(ierr):.4f} mm, '
          f'claw height {min(hgt, default=0.):.3f}..{max(hgt, default=0.):.3f} mm, reach {min(reach):.2f}..{max(reach):.2f} of femur+tibia; lean max {np.abs(lean).max():.2f} mm; '
          f'gait rate max {np.max(np.diff(phi)):.3f} cycles/frame, steps per leg in the window {steps}; most folded {sorted(rwhere)[:4]}; {time.time() - t0:.1f}s', flush=True)
    INFO.update(touch=rep, slide=max(slide, default=0.), ierr=max(ierr), hgt=(min(hgt, default=0.), max(hgt, default=0.)), verts=nv, hairs=nh, objects=len(coll.objects))
    return coll

INFO = {}
HG_LIGHT = dict(E=.014, size=.030, col=(1., .70, .42), off=(.022, .003, .0016), fade=10.)   # W, m, rgb, (ahead, left of the thorax, height over the board) m, fade frames
def _hg_mat(M):
    from mathutils import Matrix
    return Matrix(np.asarray(M, float).tolist())
