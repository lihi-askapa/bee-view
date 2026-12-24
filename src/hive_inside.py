"""Part 3 (BEE_SEG=hive), WP-C: the inside of the hive (world_hive.py). Called once from Bee.__init__ after hive_close.build(), before MT.haze().
  1. Ten Langstroth deep frames (wpc_frames: top, end and bottom bars, propolis-stained wood) hanging front-to-back at FRAME_V in box 0.
  2. Drawn comb on both faces: hexagonal worker cells (CELL across flats, ~11.8 mm deep, tilted up 11 deg) instanced on points (wpc_cells, 8
     templates: empty, honey full, honey low, capped honey, capped brood, pollen, larva, short edge cell); brood nest low and central, a pollen ring,
     honey above and at the sides (capped toward the top bar); wax pale in the honey arch, dark brown in the brood comb; a midrib sheet and a rounded
     wax edge along an irregular bottom edge with gaps (wpc_midrib).
  3. A detailed worker bee (the wpc_bee section below: head with compound eyes, ocelli, elbowed antennae, mandibles; hairy thorax; veined wings;
     shingled banded abdomen; six jointed legs; poses). Bees on the comb faces (denser near the front, low down), festoons under the bottom bars,
     a few on the floor; the ones nearest her way in have their own animated antennae and wing flicks; all keyed by scene frame (rng 9300 + k).
  4. The guard (wpc_guard): walks out of the slot (520..566), faces her and antennates with her tips (track keys tipL / tipR at touch_hive),
     turns and runs back in ahead of her. Scale 0 before frame 520.
  5. Interior light: warm area lights inside box 0 only (an uplight strip set just over the floor, one over the top bars, a slot glow behind the
     reducer); energy 0 on every frame <= 480 (so frame 478 / 479 are the long film's), ramped in by 560.
  6. WP2's entrance bees: any that comes within ~6 cm of her eye or near the slot while she is there is scaled to 0 (keys on frames >= 480 only).
Nothing runs unless BEE_SEG=hive."""
import bpy, numpy as np, math, os, time
from bl import *
import geo as G, world_hive as H
# =========================================================================== WP-C: the detailed worker honeybee (wpc_bee)
"""Worker honeybee (Apis mellifera, Italian colouring), 12.5 mm, procedural (numpy geometry + node shaders), for 1-3 cm macro views.
Body space: +x forward (head), +y the bee's left, +z dorsal; origin on the ground under the thorax centre; metres. In 'stand'/'walk' the claw tips touch z = 0.
Parts are built in mm internally (_bee_* templates, cached per seed/hair) and scaled to metres at the end.

params dict (all angles in DEGREES, lengths in metres):
  zt     thorax-centre height above the origin (default BEE_ZT)
  pitch  whole-body pitch about the thorax centre, + = nose down
  head   head pitch about the neck, + = nod down (face toward the ground)
  abd    abdomen pitch about the petiole, + = tip lowered; pump: abdomen telescoping -1..1 (breathing / pumping)
  wing   (left, right) spread angle about the hinge's vertical axis: 0 folded over the abdomen, ~35 a flick out
  ant    {'L': (yaw, pitch, elbow), 'R': (...)}: scape yaw outward from the face normal, scape pitch up from the face normal, elbow = angle between scape and flagellum
  legs   {'L1','L2','L3','R1','R2','R3': (psi, lift, bend, tars, tip)}: 1 front, 2 mid, 3 hind. Each leg lies in a vertical plane (thorax frame) through
         its coxa: psi = coxa swing of that plane (0 straight out sideways, + forward), lift = femur elevation above the horizontal, bend = knee
         (tibia elevation = lift - bend), tars = tibia->basitarsus bend (basitarsus elevation = lift - bend - tars), tip = basitarsus->tarsomeres bend (+ up).
Helpers: bee_ik(feet, ...) turns claw targets into leg angles; bee_claws(params) -> (6,3) claw tips (order L1 L2 L3 R1 R2 R3); bee_head_frame(params)
-> (R, t) head-local (metres) -> body; bee_ant_frames(params) -> per side (root, scape dir, flagellum root, flagellum dir) in body space; bee_wing_frames(params).
"""
import math
import numpy as np
import bpy
import geo as G
from bl import material, NT

_bee_S = 1e-3                                   # internal unit: mm
BEE_ZT = 3.4e-3                                 # thorax-centre height when standing
BEE_LS, BEE_LF = 1.05e-3, 2.85e-3               # scape, pedicel + flagellum
BEE_NECK = np.array([2.05, 0., .30])            # mm, thorax frame: head pivot
BEE_HOFF = np.array([.85, 0., -.10])            # mm, head centre from the pivot (head frame)
BEE_HEAD_TILT = 22.                             # deg: the face looks forward-down (hypognathous)
BEE_PET = np.array([-2.05, 0., -.75])           # mm, thorax frame: abdomen pivot (petiole)
BEE_WH = np.array([-.30, 1.38, 1.30])           # mm, thorax frame: left forewing hinge
BEE_HW_OFF = np.array([-.45, -.22, -.05])       # mm, hindwing hinge relative to the forewing hinge (wing-local; built into bee_wing_parts' hindwing)
BEE_WING_REST = dict(yaw=10., pitch=1.5, lift=.30, left_up=.05)   # folded rest attitude (deg, deg, mm, mm): tips yawed in toward the midline
BEE_STRIDE = 2.0e-3                             # body travel per walk cycle (m): move the bee +x by this per bee_walk phase 0 -> 1
BEE_LEGS = ('L1', 'L2', 'L3', 'R1', 'R2', 'R3')
# coxa attachments (mm, thorax frame, left side) and segment specs: (L, w0, w1, t0, t1, nseg) w = in-plane half width, t = half thickness
BEE_LEG_A = {1: np.array([1.15, .55, -1.25]), 2: np.array([.10, .85, -1.45]), 3: np.array([-.95, .80, -1.35])}
BEE_LEG_SEG = {
    1: [(.55, .26, .22, .24, .21, 1), (.35, .18, .16, .17, .15, 1), (1.85, .23, .18, .20, .16, 1), (1.60, .14, .18, .13, .16, 1), (.90, .12, .11, .10, .09, 1), (.80, .085, .06, .075, .055, 4)],
    2: [(.60, .27, .23, .25, .22, 1), (.35, .18, .16, .17, .15, 1), (2.10, .23, .18, .20, .16, 1), (2.00, .14, .19, .13, .16, 1), (1.05, .14, .13, .10, .09, 1), (.85, .085, .06, .075, .055, 4)],
    3: [(.70, .30, .25, .27, .23, 1), (.40, .20, .17, .18, .16, 1), (2.40, .24, .20, .20, .16, 1), (2.60, .18, .44, .14, .12, 1), (1.40, .31, .28, .10, .09, 1), (1.00, .09, .065, .075, .055, 4)]}
_bee_COXA_E, _bee_TROCH_E = -42., -12.          # fixed elevations (deg) of coxa and trochanter in the leg plane
_bee_CLAW = np.array([.18, 0., -.14])           # claw tip offset in the tarsomere frame (mm)
_bee_cache = {}

def _bee_ss(a, b, x): return G.ss(a, b, x)
def _bee_Ry(a): return G.rot((0, 1, 0), math.radians(a))
def _bee_Rz(a): return G.rot((0, 0, 1), math.radians(a))
def _bee_c4(c): return (float(c[0]), float(c[1]), float(c[2]), 1.)

def _bee_mirror(m):
    v = m['v'].copy(); v[:, 1] *= -1; return dict(m, v=v, f4=m['f4'][:, ::-1].copy(), f3=m['f3'][:, ::-1].copy())

def _bee_orient(m, out_fn):
    """Flip all faces if most face normals point against out_fn(face centres)."""
    V = m['v']; s = 0.
    for F in (m['f4'], m['f3']):
        if not len(F): continue
        a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]; n = np.cross(b - a, c - a); s += float(np.sum(np.sign(np.einsum('ij,ij->i', n, out_fn(V[F].mean(1))))))
    return m if s >= 0 else dict(m, f4=m['f4'][:, ::-1].copy(), f3=m['f3'][:, ::-1].copy())

def _bee_set(m, **a):
    m = dict(m)
    for k, x in a.items(): m[k] = np.broadcast_to(np.asarray(x, float), (len(m['v']),)).copy()
    return m

def _bee_latlong(F, nu, nv, **a):
    """Closed surface from F(A around 0..1, B pole-to-pole 0..1) -> points; poles closed with fans."""
    A = np.linspace(0, 1, nu, endpoint=False)[None]; B = np.linspace(0, 1, nv + 2)[1:-1, None]
    P = F(A + 0 * B, B + 0 * A); uv = np.stack(np.broadcast_arrays(A, B), -1)
    return G.ringsheet(P, top=F(np.zeros(1), np.ones(1))[0], bot=F(np.zeros(1), np.zeros(1))[0], uv=uv, **a)

def _bee_fd_normal(F, A, B, ctr_fn, e=1e-4):
    """Points and unit normals of a parametric surface (finite differences), oriented away from ctr_fn(P)."""
    P = F(A, B); n = np.cross(F(A + e, B) - F(A - e, B), F(A, np.clip(B + e, 0, 1)) - F(A, np.clip(B - e, 0, 1))); n = G.unit(n)
    s = np.sign(np.einsum('ij,ij->i', n, P - ctr_fn(P))); s[s == 0] = 1; return P, n * s[:, None]

def _bee_sample(F, n, g, ctr_fn, weight=None, Brange=(0., 1.), Arange=(0., 1.)):
    """~n area-uniform random points on F (rejection on the Jacobian and an optional weight(P, N) 0..1)."""
    if n <= 0: return np.zeros((0, 3)), np.zeros((0, 3))
    m = int(n * 4) + 64; A = g.uniform(*Arange, m); B = g.uniform(*Brange, m); e = 1e-4
    J = np.linalg.norm(np.cross(F(A + e, B) - F(A - e, B), F(A, np.clip(B + e, 0, 1)) - F(A, np.clip(B - e, 0, 1))), axis=1)
    P, N = _bee_fd_normal(F, A, B, ctr_fn); w = J / (J.max() + 1e-12)
    if weight is not None: w = w * weight(P, N)
    keep = g.random(m) < w / max(w.max(), 1e-9); idx = np.nonzero(keep)[0][:n]; return P[idx], N[idx]

def _bee_hair(P, D, L, r0, bdir, bend, nseg=2, m=3, k=0., g=None):
    """Batched tapered hair tubes: base P (n,3), direction D, length L (n,), base radius r0 (n,), bending toward bdir by bend * L at the tip."""
    n = len(P)
    if n == 0: return G.M(np.zeros((0, 3)))
    D = G.unit(D); t = np.linspace(0, 1, nseg + 1)
    C = P[:, None] + D[:, None] * (L[:, None, None] * t[None, :, None]) + bdir[:, None] * ((L * bend)[:, None, None] * (t ** 2)[None, :, None])
    a = np.where(np.abs(D[:, 2:3]) < .9, np.array([[0, 0, 1.]]), np.array([[1., 0, 0]])); Nn = G.unit(np.cross(D, a)); Bv = np.cross(D, Nn)
    th = np.linspace(0, 2 * np.pi, m, endpoint=False); rr = r0[:, None] * (1 - .88 * t[None] ** 1.2)
    V = C[:, :, None] + rr[:, :, None, None] * (np.cos(th)[None, None, :, None] * Nn[:, None, None] + np.sin(th)[None, None, :, None] * Bv[:, None, None])
    j, q = np.meshgrid(np.arange(nseg), np.arange(m), indexing='ij'); j, q = j.ravel(), q.ravel(); a0 = j * m + q; b0 = j * m + (q + 1) % m
    T = np.stack([a0, b0, b0 + m, a0 + m], 1); F = (T[None] + (np.arange(n) * (nseg + 1) * m)[:, None, None]).reshape(-1, 4)
    hh = np.broadcast_to(t[None, :, None], (n, nseg + 1, m)); cc = np.broadcast_to((g.random(n) if g is not None else np.full(n, .5))[:, None, None], (n, nseg + 1, m))
    return G.M(V.reshape(-1, 3), f4=F, h=hh.ravel(), c=cc.ravel(), k=k)

def _bee_comb(N, v):
    """Unit tangent field: v projected onto the surface with normals N."""
    v = np.broadcast_to(np.asarray(v, float), N.shape); return G.unit(v - N * np.einsum('ij,ij->i', v, N)[:, None] + 1e-9 * np.array([0, 0, 1.]))

# --------------------------------------------------------------------------- head (head frame: x face normal, y left, z vertex; mm)
def _bee_head_dir(d):
    dx, dy, dz = d[..., 0], d[..., 1], d[..., 2]
    wy = 1.80 * (.46 + .54 * _bee_ss(-.92, .25, dz))
    x = np.where(dx > 0, .80 * np.abs(dx) ** .6, .80 * dx)
    z = dz * np.where(dz > 0, 1.58, 1.95) * (1 - .10 * np.exp(-(dy / .40) ** 2) * _bee_ss(.4, .9, dz)) * (1 - .08 * np.clip(dz, 0, 1) ** 4)
    return np.stack([x, dy * wy, z], -1)
def _bee_head_F(A, B):
    ph = (B - .5) * np.pi; th = A * 2 * np.pi
    return _bee_head_dir(np.stack([np.cos(ph) * np.cos(th), np.cos(ph) * np.sin(th), np.sin(ph)], -1))
def _bee_head_at(d): return _bee_head_dir(G.unit(np.asarray(d, float)))

BEE_EYE_C = np.array([.0, 1.50, .20]); BEE_EYE_R = np.array([.67, .58, 1.42])
BEE_EYE_ROT = G.rot((0, 0, 1), -.22) @ G.rot((1, 0, 0), .15)
def _bee_eye_F(A, B):
    ph = (B - .5) * np.pi; th = A * 2 * np.pi; a, b, c = np.cos(ph) * np.cos(th), np.cos(ph) * np.sin(th), np.sin(ph)
    ex, ey, ez = a * BEE_EYE_R[0], b * BEE_EYE_R[1], c * BEE_EYE_R[2]
    ex = np.where(ex > 0, ex * (1 - .30 * np.exp(-((ez + .05) / .50) ** 2)), ex)          # kidney: the front (inner) margin notched at the antenna level
    return BEE_EYE_C + np.stack([ex, ey, ez], -1) @ BEE_EYE_ROT.T
def _bee_in_eye(P, grow=1.12):
    out = np.zeros(len(P), bool)
    for sg in (1, -1):
        Q = (P * np.array([1, sg, 1.]) - BEE_EYE_C) @ BEE_EYE_ROT; out |= ((Q / BEE_EYE_R) ** 2).sum(1) < grow
    return out

BEE_SOCK = _bee_head_at((1., .21, .10)) + np.array([.04, 0, 0])                          # left antennal socket (head frame, mm)
BEE_OCELLI = [_bee_head_at(d) for d in ((.45, 0., 1.), (.12, .30, 1.), (.12, -.30, 1.))]

def _bee_head_tmpl(seed, hair):
    key = ('head', seed, hair)
    if key in _bee_cache: return _bee_cache[key]
    g = G.rng(seed * 7 + 1); cut = []
    hd = _bee_latlong(_bee_head_F, 56, 34, k=0., h=0., c=0.); hd = _bee_orient(hd, lambda P: P); cut.append(hd)
    # clypeus (raised plate on the lower face), labrum, antennal sockets, mandibles, folded proboscis
    pc = _bee_head_at((1., 0., -.52)); cut.append(G.ellipsoid(pc + np.array([-.08, 0, 0]), G.rot((0, 1, 0), -.35), np.array([.14, .62, .48]), 2, k=0., h=0., c=1.))
    pl = _bee_head_at((1., 0., -.92)); cut.append(G.ellipsoid(pl + np.array([-.05, 0, -.08]), G.rot((0, 1, 0), -.5), np.array([.10, .34, .17]), 1, k=7., h=.2, c=0.))
    for sg in (1, -1):
        so = BEE_SOCK * np.array([1, sg, 1.]); cut.append(G.ellipsoid(so - np.array([.03, 0, 0]), G.frame_z(np.array([1., .15 * sg, .1])), np.array([.12, .12, .05]), 1, k=8., h=0., c=0.))
        P = np.array([[.30, .70, -1.58], [.55, .52, -1.82], [.72, .25, -1.95], [.78, .05, -1.98]]) * np.array([1, sg, 1.])
        P = G.hermite(P[0], (P[1] - P[0]) * 2, P[-1], (P[-1] - P[-2]) * 3, 10); hm = np.linspace(0, 1, 10)
        cut.append(G.tube(P, .17 - .08 * hm, 8, cap0=True, cap1=True, rmod=lambda th: 1 / np.sqrt(np.cos(th) ** 2 + (np.sin(th) / .55) ** 2), k=7., h=hm[:, None] * np.ones((1, 8)), c=0.))
    P = G.hermite(np.array([.20, 0, -1.80]), np.array([-.6, 0, -.3]), np.array([-1.15, 0, -1.75]), np.array([-.6, 0, .25]), 12)
    cut.append(G.tube(P, np.linspace(.15, .09, 12), 8, cap0=True, cap1=True, k=8., h=np.linspace(0, 1, 12)[:, None] * np.ones((1, 8)), c=0.))
    eye = []
    for sg in (1, -1):
        e = _bee_latlong(_bee_eye_F, 44, 30, k=0., h=0., c=0.); e = _bee_orient(e, lambda P: P - BEE_EYE_C)
        ph = (e['uv'][:, 1] - .5) * np.pi; th = e['uv'][:, 0] * 2 * np.pi                    # facet uv: ~arc lengths on the eye (metres)
        a, c = np.cos(ph) * np.cos(th), np.sin(ph); e['uv'] = np.stack([BEE_EYE_R[0] * np.arcsin(np.clip(a, -1, 1)), BEE_EYE_R[2] * np.arcsin(np.clip(c, -1, 1))], 1) * _bee_S
        # ring order rebuilt uv for the pole points too (they were means): recompute from positions
        eye.append(e if sg > 0 else _bee_mirror(e))
    for o in BEE_OCELLI: eye.append(G.ellipsoid(o - np.array([0, 0, .05]), np.eye(3), np.array([.13, .13, .11]), 2, k=1., h=0., c=0.))
    # hair: face (frons, clypeus, around the sockets), vertex, genae; sparse short hairs on the eyes
    ctr0 = lambda P: P * 0
    def wface(P, N):
        w = np.where(_bee_in_eye(P), 0., 1.); dz = P[:, 2]
        w = w * np.where(P[:, 0] > .1, 1., .35) * (1 - .55 * _bee_ss(-.9, -1.4, dz)) * (1 - .8 * (np.hypot(np.abs(P[:, 1]) - BEE_SOCK[1], P[:, 2] - BEE_SOCK[2]) < .12))
        return w
    nh = int(2300 * hair); P, N = _bee_sample(_bee_head_F, nh, g, ctr0, wface); n = len(P)
    up = P[:, 2] > 1.15; down = _bee_comb(N, (.3, 0, -1.)); back = _bee_comb(N, (-1., 0, -.1))
    tg = np.where(up[:, None], back, down); be = np.radians(g.uniform(45, 72, n)); D = N * np.cos(be)[:, None] + tg * np.sin(be)[:, None] + g.normal(0, .14, (n, 3))
    L = np.where(up, g.uniform(.20, .36, n), g.uniform(.12, .27, n)) * np.where(P[:, 2] < -1.0, .6, 1.)
    hr = [_bee_hair(P, D, L, g.uniform(.0038, .0052, n), tg, g.uniform(.25, .5, n), 2, 3, 1., g)]
    for sg in (1, -1):
        Fe = (lambda A, B: _bee_eye_F(A, B)) if sg > 0 else (lambda A, B: _bee_eye_F(A, B) * np.array([1, -1, 1.]))
        ce = BEE_EYE_C * np.array([1, sg, 1.]); P, N = _bee_sample(Fe, int(480 * hair), g, lambda P: P * 0 + ce, lambda P, N: (np.abs(P[:, 1]) > 1.62) * 1.); n = len(P)
        hr.append(_bee_hair(P, N + _bee_comb(N, (0, 0, -1.)) * .4 + g.normal(0, .1, (n, 3)), g.uniform(.09, .19, n), np.full(n, .0034), _bee_comb(N, (0, 0, -1.)), np.full(n, .15), 2, 3, 4., g))
    out = (G.merge(cut), G.merge(eye), G.merge(hr)); _bee_cache[key] = out; return out

# --------------------------------------------------------------------------- thorax (thorax frame, mm, centre origin)
def _bee_thor_F(A, B):
    ph = (B - .5) * np.pi; th = A * 2 * np.pi; dx, dy, dz = np.sin(ph), np.cos(ph) * np.cos(th), np.cos(ph) * np.sin(th)
    sx = np.where(dx > 0, 2.05, 2.20); sz = np.where(dz > 0, 1.85, 1.62)
    return np.stack([dx * sx * (1 - .04 * dz), dy * 1.92 * (1 - .05 * dz * (dz > 0)), dz * sz], -1)
def _bee_thor_tmpl(seed, hair):
    key = ('thor', seed, hair)
    if key in _bee_cache: return _bee_cache[key]
    g = G.rng(seed * 7 + 2); cut = []
    th = _bee_latlong(_bee_thor_F, 52, 34, k=1., h=0., c=0.); cut.append(_bee_orient(th, lambda P: P))
    cut.append(G.ellipsoid(np.array([-1.40, 0, 1.02]), G.rot((0, 1, 0), .45), np.array([.55, .95, .36]), 2, k=1., h=0., c=.5))       # scutellum
    cut.append(G.tube(np.array([[1.6, 0, .25], [2.3, 0, .30], [2.9, 0, .25]]), np.array([.62, .55, .5]), 12, k=1., h=0., c=0.))       # neck
    cut.append(G.tube(np.array([[-1.75, 0, -.55], [-2.05, 0, -.72], [-2.3, 0, -.80]]), np.array([.45, .34, .32]), 10, k=1., h=0., c=0.))  # petiole
    for sg in (1, -1):                                                                                                                    # tegulae over the wing bases
        cut.append(G.ellipsoid(np.array([-.05, 1.50 * sg, 1.28]), G.rot((1, 0, 0), -.45 * sg) @ G.rot((0, 1, 0), -.1), np.array([.40, .20, .10]), 2, k=9., h=0., c=0.))
    def wth(P, N): return np.where(N[:, 2] < -.55, .30, 1.)
    n0 = int(4200 * hair); P, N = _bee_sample(_bee_thor_F, n0, g, lambda P: P * 0, wth); n = len(P)
    tg = _bee_comb(N, (-1., 0, -.35)); side = np.abs(N[:, 1]); front = P[:, 0] > 1.4
    be = np.radians(g.uniform(25, 55, n) + 15 * side); D = N * np.cos(be)[:, None] + tg * np.sin(be)[:, None] + g.normal(0, .16, (n, 3))
    L = g.uniform(.30, .46, n) * (1 + .35 * side) * np.where(front, 1.1, 1.) * np.where(N[:, 2] < -.5, 1.1, 1.)
    hr = _bee_hair(P, D, L, g.uniform(.0085, .0115, n), tg, g.uniform(.15, .4, n), 3, 3, 0., g)
    out = (G.merge(cut), hr); _bee_cache[key] = out; return out

# --------------------------------------------------------------------------- abdomen (abdomen frame: axis along -x from the petiole, mm)
BEE_BANDS = [(0., .25), (.20, .42), (.37, .58), (.53, .73), (.68, .87), (.82, 1.)]
def _bee_abd_prof(s, La):
    f = (.16 + .84 * _bee_ss(-.02, .32, s) ** .8) * (1 - np.clip((s - .42) / .58, 0, 1) ** 2.2) ** .6 + .035
    return 2.25 * f, 1.80 * f, -.35 * s ** 2
def _bee_band_F(i, La, pump):
    s0, s1 = BEE_BANDS[i]; tuck = .92 if i > 0 else 1.
    def F(A, B):
        s = s0 + (s1 - s0) * B; s = s * (1 + .0 * pump); q = B
        sc = tuck + (1.03 - tuck) * _bee_ss(0, 1, q) if i > 0 else 1. + .03 * _bee_ss(.5, 1, q)
        ry, rz, zc = _bee_abd_prof(s, La); th = A * 2 * np.pi; c, sn = np.cos(th), np.sin(th)
        return np.stack([-s * La, ry * sc * c, zc + rz * sc * sn * np.where(sn < 0, .85, 1.)], -1)
    return F
def _bee_abd_tmpl(seed, hair, pump):
    key = ('abd', seed, hair, round(float(pump), 3))
    if key in _bee_cache: return _bee_cache[key]
    g = G.rng(seed * 7 + 3); La = 6.5 * (1 + .05 * pump); cut = []; hr = []
    for i, (s0, s1) in enumerate(BEE_BANDS):
        F = _bee_band_F(i, La, pump); m_ = 48; nr = 12
        A = np.linspace(0, 1, m_, endpoint=False)[None]; B = np.linspace(0, 1, nr + 1)[:, None]; P = F(A + 0 * B, B + 0 * A)
        if i < 5:                                                                     # rolled rear margin: out, then back in under itself
            ry, rz, zc = _bee_abd_prof(np.array([s1, s1 - .012]), La); th = A[0] * 2 * np.pi; c, sn = np.cos(th), np.sin(th)
            lip = [np.stack([np.full(m_, -(s1 + .004) * La), ry[0] * 1.015 * c, zc[0] + rz[0] * 1.015 * sn * np.where(sn < 0, .85, 1.)], -1),
                   np.stack([np.full(m_, -(s1 - .012) * La), ry[1] * .955 * c, zc[1] + rz[1] * .955 * sn * np.where(sn < 0, .85, 1.)], -1)]
            P = np.concatenate([P, np.stack(lip)], 0)
        nrow = len(P); hq = np.concatenate([B[:, 0], [1., 1.]])[:nrow]
        sn_ = np.sin(np.broadcast_to(A * 2 * np.pi, (nrow, m_)))
        kk = np.where(sn_ > -.42, 2., 3.)
        bot = F(np.zeros(1), np.zeros(1))[0] * np.array([1, 0, 1.]) if i == 0 else None
        top = F(np.zeros(1), np.ones(1))[0] * np.array([1, 0, 0]) + np.array([0, 0, _bee_abd_prof(np.array([1.]), La)[2][0]]) if i == 5 else None
        if i == 0: bot = np.array([0., 0, 0])
        mm_ = G.ringsheet(P, top=top, bot=bot, uv=np.stack(np.broadcast_arrays(np.broadcast_to(A, (nrow, m_)), hq[:, None] + 0 * A), -1), k=kk, h=np.broadcast_to(hq[:, None], (nrow, m_)), c=float(i) / 5)
        ax = lambda Q: np.stack([Q[:, 0], 0 * Q[:, 0], _bee_abd_prof(np.clip(-Q[:, 0] / La, 0, 1), La)[2]], 1)
        cut.append(_bee_orient(mm_, lambda Q: Q - ax(Q)))
        ctr = lambda Q: ax(Q)
        # pale tomentum at the front of the visible part of T2-T5, short golden hair all over, longer at T1 and the tip
        if 1 <= i <= 4:
            P_, N_ = _bee_sample(F, int(420 * hair), g, ctr, lambda P, N: (N[:, 2] > -.35) * 1., Brange=(.08, .40)); n = len(P_)
            tg = _bee_comb(N_, (-1., 0, 0)); be = np.radians(g.uniform(62, 78, n)); D = N_ * np.cos(be)[:, None] + tg * np.sin(be)[:, None] + g.normal(0, .1, (n, 3))
            hr.append(_bee_hair(P_, D, g.uniform(.11, .19, n), np.full(n, .0048), -N_, np.full(n, .12), 2, 3, 2., g))
        nn = int((300 if i == 0 else 220 if i < 5 else 120) * hair); P_, N_ = _bee_sample(F, nn, g, ctr, None, Brange=(.15, .95) if i else (.2, .9)); n = len(P_)
        tg = _bee_comb(N_, (-1., 0, 0)); be = np.radians(g.uniform(40, 65, n)); D = N_ * np.cos(be)[:, None] + tg * np.sin(be)[:, None] + g.normal(0, .15, (n, 3))
        Lh = (g.uniform(.28, .48, n) if i == 0 else g.uniform(.14, .28, n) if i < 4 else g.uniform(.2, .4, n))
        hr.append(_bee_hair(P_, D, Lh, np.full(n, .0055), tg, np.full(n, .2), 2, 3, 0., g))
    out = (G.merge(cut), G.merge(hr)); _bee_cache[key] = out; return out

# --------------------------------------------------------------------------- legs
def _bee_seg(L, w0, w1, t0, t1, nseg, k, cval, rows=10, m=10, pinch=.2):
    x = np.linspace(0, L, rows * nseg + 1) if nseg == 1 else np.concatenate([np.linspace(j * L / nseg, (j + 1) * L / nseg, 8, endpoint=False) for j in range(nseg)] + [[L]])
    ph = x / L * nseg; fr = ph - np.floor(ph); fr[-1] = 1.
    f = 1 - pinch * (np.exp(-(fr / .1) ** 2) + np.exp(-((1 - fr) / .1) ** 2)) + .05 * np.sin(np.pi * fr)
    w = (w0 + (w1 - w0) * x / L) * f; tt = (t0 + (t1 - t0) * x / L) * f; th = np.linspace(0, 2 * np.pi, m, endpoint=False)
    P = np.stack(np.broadcast_arrays(x[:, None], tt[:, None] * np.cos(th), w[:, None] * np.sin(th)), -1)
    return G.ringsheet(P, top=(L + .45 * tt[-1], 0, 0), bot=(-.45 * tt[0], 0, 0), uv=np.stack(np.broadcast_arrays(th / 6.283 + 0 * x[:, None], x[:, None] + 0 * th), -1),
                       k=k, h=np.broadcast_to((x / L)[:, None], P.shape[:2]), c=cval)
def _bee_seg_hairs(g, L, w0, w1, t0, t1, n, lo, hi, r0=.0045, k=3., lean=(50, 72)):
    if n <= 0: return G.M(np.zeros((0, 3)))
    x = g.uniform(.05, .97, n) * L; th = g.uniform(0, 2 * np.pi, n); w = w0 + (w1 - w0) * x / L; tt = t0 + (t1 - t0) * x / L
    P = np.stack([x, tt * np.cos(th) * .95, w * np.sin(th) * .95], 1); N = G.unit(np.stack([0 * x, np.cos(th) / tt, np.sin(th) / w], 1))
    be = np.radians(g.uniform(*lean, n)); D = N * np.cos(be)[:, None] + np.array([1., 0, 0]) * np.sin(be)[:, None] + g.normal(0, .1, (n, 3))
    return _bee_hair(P, D, g.uniform(lo, hi, n), np.full(n, r0), np.broadcast_to(np.array([1., 0, 0]), (n, 3)).copy(), np.full(n, .12), 2, 3, k, g)
def _bee_leg_tmpl(j, seed, hair):
    key = ('leg', j, seed, hair)
    if key in _bee_cache: return _bee_cache[key]
    g = G.rng(seed * 31 + j); out = []; cv = [0., .15, .3, .55, .8, 1.]
    nb = {1: [14, 6, 90, 90, 55, 30], 2: [14, 6, 90, 100, 70, 30], 3: [16, 6, 110, 70, 110, 34]}[j]
    for i, (L, w0, w1, t0, t1, ns) in enumerate(BEE_LEG_SEG[j]):
        w0, w1, t0, t1 = w0 * 1.12, w1 * 1.12, t0 * 1.12, t1 * 1.12
        c_ = [_bee_seg(L, w0, w1, t0, t1, ns, 4., cv[i], rows=6 if i < 2 else 10, m=8 if i < 2 else 10, pinch=.12 if ns == 1 else .2)]
        h_ = [_bee_seg_hairs(g, L, w0, w1, t0, t1, int(nb[i] * hair), .08 if i >= 4 else .14, .18 if i >= 4 else .34, r0=.0055)]
        if j == 3 and i == 3:                                                          # pollen basket: long curved rim hairs along both edges of the broad tibia
            for sg in (1, -1):
                n = int(34 * max(hair, .3) * (hair > 0)); x = np.linspace(.25, .97, n) * L + g.normal(0, .02, n); w = w0 + (w1 - w0) * x / L
                P = np.stack([x, -.03 + 0 * x, sg * w * .97], 1); D = np.stack([.55 + 0 * x, -.15 + 0 * x, sg * (.8 + 0 * x)], 1) + g.normal(0, .08, (n, 3))
                h_.append(_bee_hair(P, D, (.45 + .35 * x / L) * g.uniform(.85, 1.1, n), np.full(n, .0065), np.broadcast_to(np.array([0, -1., 0]), (n, 3)).copy(), np.full(n, .45), 4, 3, 5., g))
        if j == 3 and i == 4:                                                          # pollen comb: rows of stiff bristles on the inner face of the basitarsus
            n = int(60 * max(hair, .3) * (hair > 0)); x = g.uniform(.1, .95, n) * L; th = g.normal(0, .5, n); P = np.stack([x, .09 * np.cos(th), .29 * np.sin(th)], 1)
            h_.append(_bee_hair(P, np.stack([.5 + 0 * x, 1. + 0 * x, .3 * np.sin(th)], 1), g.uniform(.10, .18, n), np.full(n, .005), np.broadcast_to(np.array([1., 0, 0]), (n, 3)).copy(), np.full(n, .1), 2, 3, 3., g))
        if i == 5:                                                                     # claws + arolium
            for sg in (-1, 1):
                cc = np.linspace(0, 1, 6); c_.append(G.tube(np.stack([L + cc * .20, sg * (.03 + cc * .07), -(cc ** 2) * .16], 1), np.linspace(.028, .007, 6), 6, cap1=True, k=8., h=1., c=1.))
            c_.append(G.ellipsoid(np.array([L + .06, 0, -.05]), np.eye(3), np.array([.07, .05, .04]), 1, k=9., h=1., c=1.))
        out.append((G.merge(c_), G.merge(h_)))
    _bee_cache[key] = out; return out

def _bee_leg_fk(j, ang):
    """Segment frames (thorax frame, left side, mm): list of (P0, R) with R columns X (along), Y (plane normal), Z (in-plane 'dorsal'), and the claw tip."""
    psi, lift, bend, tars, tip = [math.radians(a) for a in ang]
    o = np.array([math.sin(psi), math.cos(psi), 0.]); u = np.array([0, 0, 1.]); Y = np.cross(u, o)
    el = [math.radians(_bee_COXA_E), math.radians(_bee_TROCH_E), lift, lift - bend, lift - bend - tars, lift - bend - tars + tip]
    P = BEE_LEG_A[j].astype(float).copy(); fr = []
    for (L, *_), e in zip(BEE_LEG_SEG[j], el):
        X = math.cos(e) * o + math.sin(e) * u; Z = -math.sin(e) * o + math.cos(e) * u; R = np.stack([X, Y, Z], 1); fr.append((P.copy(), R)); P = P + L * X
    P0, R = fr[-1]; claw = P0 + R @ (np.array([BEE_LEG_SEG[j][5][0], 0, 0]) + _bee_CLAW)
    return fr, claw

def _bee_ik_leg(j, T, eb=-45., tip=25.):
    """Leg angles (deg) putting the claw tip of the left leg j at T (thorax frame, mm)."""
    A = BEE_LEG_A[j]; S = BEE_LEG_SEG[j]; Lc, Ltr, Lf, Lt, Lb, Lts = [s[0] for s in S]
    psi = math.atan2(T[0] - A[0], T[1] - A[1]); o = np.array([math.sin(psi), math.cos(psi), 0.]); u = np.array([0, 0, 1.])
    ec, et_ = math.radians(_bee_COXA_E), math.radians(_bee_TROCH_E)
    P2 = A + Lc * (math.cos(ec) * o + math.sin(ec) * u) + Ltr * (math.cos(et_) * o + math.sin(et_) * u); rel = T - P2; r, z = float(rel @ o), float(rel[2])
    e_b = math.radians(eb); e_t = e_b + math.radians(tip); Xt = np.array([math.cos(e_t), math.sin(e_t)]); Zt = np.array([-math.sin(e_t), math.cos(e_t)])
    end = np.array([r, z]) - _bee_CLAW[0] * Xt - _bee_CLAW[2] * Zt - Lts * Xt; P4 = end - Lb * np.array([math.cos(e_b), math.sin(e_b)])
    d0 = float(np.linalg.norm(P4)); d = float(np.clip(d0, abs(Lf - Lt) * 1.05 + .05, (Lf + Lt) * .995)); P4 = P4 / max(d0, 1e-9) * d
    al = math.atan2(P4[1], P4[0]); bt = math.acos(np.clip((Lf * Lf + d * d - Lt * Lt) / (2 * Lf * d), -1, 1)); lift = al + bt
    K = Lf * np.array([math.cos(lift), math.sin(lift)]); te = math.atan2(P4[1] - K[1], P4[0] - K[0])
    return tuple(round(math.degrees(a), 3) for a in (psi, lift, lift - te, te - e_b)) + (float(tip),)

def bee_ik(feet, zt=BEE_ZT, pitch=0., eb=-45., tip=25.):
    """feet: {leg: claw-tip target (3,) in body space, metres}; eb (basitarsus elevation in the thorax frame, deg) and tip: scalars or {leg: value}.
    Returns {leg: (psi, lift, bend, tars, tip)}. Unreachable targets are approached as far as the leg goes."""
    Rb = _bee_Ry(pitch); C = np.array([0, 0, zt / _bee_S]); out = {}
    for lg, T in feet.items():
        Tt = Rb.T @ (np.asarray(T, float) / _bee_S - C)
        if lg[0] == 'R': Tt = Tt * np.array([1, -1, 1.])
        e = eb[lg] if isinstance(eb, dict) else eb; t_ = tip[lg] if isinstance(tip, dict) else tip
        out[lg] = _bee_ik_leg(int(lg[1]), Tt, e, t_)
    return out

# --------------------------------------------------------------------------- antennae
def _bee_scape_mm():
    LS = BEE_LS / _bee_S; x = np.linspace(0, LS, 24)
    r = .062 + .020 * _bee_ss(0, LS, x) - .018 * np.exp(-(x / .08) ** 2) + .012 * np.exp(-((x - .04) / .05) ** 2) + .010 * np.exp(-((x - LS) / .06) ** 2)
    return G.tube(np.stack([x, 0 * x, .04 * np.sin(x / LS * np.pi)], 1), r, 10, cap0=True, cap1=True, k=5., h=x[:, None] / LS * np.ones((1, 10)), c=0.)
def _bee_flag_mm():
    LF = BEE_LF / _bee_S; segs = np.array([.18, .30] + [.26] * 8 + [.31]); xs = np.concatenate([[0], np.cumsum(segs)]); xs *= LF / xs[-1]
    f = np.linspace(0, 1, 12, endpoint=False); fr_ = (1 - np.cos(np.pi * f)) / 2; ph = np.concatenate([j + fr_ for j in range(len(segs))] + [[len(segs) - 1e-6]])
    xf_ = np.interp(ph, np.arange(len(xs)), xs); fr = ph % 1
    rf = .068 * (1 - .13 * np.exp(-(fr / .06) ** 2) - .13 * np.exp(-((fr - 1.) / .06) ** 2) + .03 * np.sin(np.pi * fr)) * (1 - .1 * _bee_ss(.8 * LF, LF, xf_)) * np.where(ph < 1, .8, 1.)
    rf = rf * np.sqrt(np.clip((LF - xf_) / .06, 0, 1)) + .004
    return G.tube(np.stack([xf_, 0 * xf_, 0 * xf_], 1), rf, 10, cap0=True, k=6., h=xf_[:, None] / LF * np.ones((1, 10)), c=ph[:, None] * np.ones((1, 10)))
def bee_antenna_parts(seed=0):
    """(scape, flagellum) mesh dicts (metres), each along +x from its own origin; k 5 scape / 6 flagellum (cuticle material), c = segment phase."""
    key = ('ant', seed)
    if key not in _bee_cache: _bee_cache[key] = (G.xf(_bee_scape_mm(), s=_bee_S), G.xf(_bee_flag_mm(), s=_bee_S))
    return _bee_cache[key]

def _bee_ant_dirs(yaw, pitch, elbow, sg):
    fwd, side, up = np.array([1., 0, 0]), np.array([0, sg, 0.]), np.array([0, 0, 1.]); y, p, e = map(math.radians, (yaw, pitch, elbow))
    Ds = math.cos(p) * (math.cos(y) * fwd + math.sin(y) * side) + math.sin(p) * up; W = G.unit(np.cross(Ds, up) + 1e-9)
    Df = G.unit(G.rot(W, -e) @ Ds + side * .12); return Ds, Df
def _bee_frame_x(X, up=(0, 0, 1.)):
    X = G.unit(X); up = np.asarray(up, float); Z = up - X * (X @ up)
    if np.linalg.norm(Z) < 1e-6: Z = np.array([0, 1., 0]) - X * X[1]
    Z = G.unit(Z); return np.stack([X, np.cross(Z, X), Z], 1)

# --------------------------------------------------------------------------- wings (wing-local mm: hinge at the origin, lying in xy, extending to -x, leading edge on +y)
def _bee_wing_mm(L, W, veins, kind, rows=34, cols=10):
    def shape(s):
        if kind == 0: ch = W * (.06 + .94 * _bee_ss(.02, .60, s) ** .8) * np.sqrt(np.clip(1 - np.clip((s - .60) / .40, 0, 1) ** 2, 0, 1)) + .02; le = .06 * np.sin(np.pi * s) - .32 * W * _bee_ss(.78, 1., s) ** 1.6
        else: ch = W * (.22 + .78 * _bee_ss(0., .45, s) ** .7) * np.sqrt(np.clip(1 - np.clip((s - .55) / .45, 0, 1) ** 2, 0, 1)) + .02; le = .04 * np.sin(np.pi * s) - .30 * W * _bee_ss(.75, 1., s) ** 1.6
        return ch, le
    def P(s, t):
        ch, le = shape(s); return np.stack(np.broadcast_arrays(-s * L, le - t * ch, .035 * np.sin(np.pi * t) * _bee_ss(0, .3, s) + .006 * np.sin(5.5 * np.pi * t + 7. * s) * _bee_ss(.05, .4, s)), -1)
    s = np.linspace(0, 1, rows + 1)[:, None]; t = np.linspace(0, 1, cols + 1)[None]; Pm = P(s, t)
    parts = [G.sheet(Pm, np.stack(np.broadcast_arrays(s, t), -1)[..., ::-1], flip=True, k=0., h=np.broadcast_to(s, Pm.shape[:2]), c=np.broadcast_to(t, Pm.shape[:2]))]
    for pts, w in veins:
        q = np.asarray(pts, float); u = np.linspace(0, 1, max(4, 3 * len(q)))
        ss_ = np.interp(u, np.linspace(0, 1, len(q)), q[:, 0]); tt_ = np.interp(u, np.linspace(0, 1, len(q)), q[:, 1]); C = P(ss_, tt_) + np.array([0, 0, .004])
        Tg = G.unit(np.gradient(C, axis=0)); Nv = G.unit(np.cross(np.array([0, 0, 1.]), Tg)); ww = w * (1 - .3 * u)[:, None]
        V = np.stack([C - Nv * ww / 2, C + Nv * ww / 2], 1); parts.append(G.sheet(V, k=1., h=np.broadcast_to(ss_[:, None], V.shape[:2]), c=.5))
    return G.merge(parts)
BEE_FORE_VEINS = [
    ([(0., .02), (.3, 0.), (.6, 0.), (.70, .0)], .075), ([(.0, .10), (.25, .08), (.5, .06), (.66, .03)], .055), ([(.62, .02), (.70, .02)], .10),
    ([(.70, 0.), (.85, 0.), (.95, .03)], .035), ([(.67, .05), (.78, .13), (.90, .11), (.95, .03)], .032),
    ([(0., .14), (.15, .22), (.30, .30)], .045), ([(.30, .30), (.45, .32), (.60, .33), (.75, .30), (.84, .20), (.87, .13)], .032),
    ([(.52, .06), (.55, .32)], .03), ([(.65, .04), (.67, .33)], .03), ([(.79, .13), (.77, .30)], .028),
    ([(0., .20), (.2, .40), (.38, .52), (.55, .58), (.70, .55), (.76, .31)], .035), ([(.45, .32), (.47, .55)], .028), ([(.60, .33), (.62, .58)], .028),
    ([(0., .30), (.12, .55), (.25, .75)], .03), ([(.19, .40), (.22, .68)], .026)]
BEE_HIND_VEINS = [([(0., .02), (.35, 0.), (.55, .02)], .05), ([(0., .12), (.25, .14), (.45, .16), (.62, .28)], .035), ([(.0, .18), (.25, .32), (.45, .40), (.60, .45)], .032),
                  ([(.36, .05), (.38, .34)], .026), ([(.2, .32), (.45, .62)], .026), ([(0., .35), (.2, .70)], .026)]
def bee_wing_parts(seed=0):
    """(forewing, hindwing) LEFT wings (metres), lying flat in the xy plane extending toward -x (folded), leading edge on +y, both relative to the
    forewing hinge (the hindwing carries its own hinge offset BEE_HW_OFF and sits 0.05 mm lower). Right wings: mirror y (_bee_mirror flips the faces).
    k 0 membrane, 1 vein; h = position along the span 0..1."""
    key = ('wing', seed)
    if key not in _bee_cache:
        fw = _bee_wing_mm(9.0, 3.0, BEE_FORE_VEINS, 0); hw = _bee_wing_mm(6.4, 1.9, BEE_HIND_VEINS, 1, 28, 8); hw = G.xf(hw, t=BEE_HW_OFF)
        _bee_cache[key] = (G.xf(fw, s=_bee_S), G.xf(hw, s=_bee_S))
    return _bee_cache[key]

# --------------------------------------------------------------------------- poses
def _bee_defaults():
    return dict(zt=BEE_ZT, pitch=0., head=0., abd=10., pump=0., wing=(0., 0.), ant={'L': (24., 52., 84.), 'R': (21., 56., 78.)})
_bee_STAND_FEET = {1: (4.7, 2.5, 0.), 2: (.5, 5.2, 0.), 3: (-5.3, 4.1, 0.)}
def _bee_feet_mm(fd):
    out = {}
    for j, p in fd.items():
        out['L%d' % j] = np.array(p) * _bee_S; out['R%d' % j] = np.array(p) * np.array([1, -1, 1.]) * _bee_S
    return out
def _bee_ground_params(feet, **kw):
    p = _bee_defaults(); p.update(kw); eb = {lg: (-48. if lg[1] == '1' else -56.) for lg in BEE_LEGS}
    p['legs'] = bee_ik(feet, p['zt'], p['pitch'], eb, 34.); return p

def bee_walk(phase):
    """Alternating tripod gait (L1 R2 L3 / R1 L2 R3), phase 0..1 = one stride; stance feet slide back in body space by BEE_STRIDE per cycle."""
    ph = float(phase) % 1.; A = BEE_STRIDE / 2 / _bee_S; H = .55; feet = {}
    for lg in BEE_LEGS:
        j = int(lg[1]); base = np.array(_bee_STAND_FEET[j], float) * np.array([1, 1 if lg[0] == 'L' else -1, 1.])
        lp = (ph + (0. if lg in ('L1', 'R2', 'L3') else .5)) % 1.
        if lp < .5: dx = A * (1 - 4 * lp); dz = 0.
        else: u = (lp - .5) * 2; dx = -A + 2 * A * float(_bee_ss(0, 1, u)); dz = H * math.sin(math.pi * u)
        feet[lg] = (base + np.array([dx, 0, dz])) * _bee_S
    p = _bee_ground_params(feet, zt=BEE_ZT + .00005 * math.cos(4 * math.pi * ph))
    p['ant'] = {'L': (24. + 4 * math.sin(2 * math.pi * ph), 50. + 5 * math.sin(2 * math.pi * ph + 1), 84.), 'R': (21. + 4 * math.sin(2 * math.pi * ph + 2), 55. + 5 * math.sin(2 * math.pi * ph + 3), 78.)}
    p['abd'] = 10. + 1.5 * math.sin(2 * math.pi * ph); return p

def _bee_make_poses():
    P = {}
    P['stand'] = _bee_ground_params(_bee_feet_mm(_bee_STAND_FEET))
    P['walk'] = bee_walk(0.)
    # festooning: hanging from the front legs off a bar ahead of the head (+x = up once the bee is turned head-up); mid and hind legs reaching
    h = _bee_defaults(); h.update(abd=2., head=-8., ant={'L': (30., 20., 70.), 'R': (28., 24., 74.)})
    zt = h['zt'] / _bee_S; ft = {'L1': (6.6, 1.0, zt + .6), 'L2': (-1.2, 4.6, zt - 2.6), 'L3': (-6.2, 3.0, zt - 1.8)}
    ft.update({'R' + k[1]: (v[0], -v[1], v[2]) for k, v in ft.items()}); ft = {k: np.array(v) * _bee_S for k, v in ft.items()}
    h['legs'] = bee_ik(ft, h['zt'], 0., {'L1': 30., 'R1': 30., 'L2': -60., 'R2': -60., 'L3': -40., 'R3': -40.}, {'L1': 10., 'R1': 10., 'L2': 15., 'R2': 15., 'L3': 20., 'R3': 20.})
    P['hang'] = h
    # grooming: front legs raised to the face / antennae, the others standing
    gr = _bee_ground_params(_bee_feet_mm({1: (3.2, 2.5, 0.), 2: (.9, 5.0, 0.), 3: (-3.6, 3.9, 0.)}), head=14., ant={'L': (12., 18., 62.), 'R': (14., 24., 70.)})
    zt = gr['zt'] / _bee_S; ft = {'L1': np.array([4.25, .55, zt + .9]) * _bee_S, 'R1': np.array([4.15, -.75, zt + .5]) * _bee_S}
    gr['legs'].update(bee_ik(ft, gr['zt'], 0., 40., 10.)); P['groom'] = gr
    # head in a cell: forebody pitched down 50 deg into the cell (below z = 0), hind and mid legs on the comb
    zt = 1.9; feet = _bee_feet_mm({2: (-.6, 4.6, 0.), 3: (-5.2, 3.9, 0.)}); feet.update({'L1': np.array([2.0, 1.25, -2.3]) * _bee_S, 'R1': np.array([1.9, -1.3, -2.2]) * _bee_S})
    hi = _bee_ground_params({k: v for k, v in feet.items() if k[1] != '1'}, zt=zt * _bee_S, pitch=50., abd=8., ant={'L': (14., 5., 55.), 'R': (12., 8., 58.)})
    hi['legs'].update(bee_ik({k: v for k, v in feet.items() if k[1] == '1'}, zt * _bee_S, 50., -70., 10.)); P['head_in'] = hi
    return P

# --------------------------------------------------------------------------- frames and assembly
def _bee_frames(p):
    Rb = _bee_Ry(p.get('pitch', 0.)); Cb = np.array([0, 0, p.get('zt', BEE_ZT) / _bee_S]); Rh = _bee_Ry(BEE_HEAD_TILT + p.get('head', 0.)); Ra = _bee_Ry(-p.get('abd', 10.))
    return dict(th=(Rb, Cb), head=(Rb @ Rh, Cb + Rb @ (BEE_NECK + Rh @ BEE_HOFF)), abd=(Rb @ Ra, Cb + Rb @ BEE_PET))
def bee_head_frame(params=None):
    """(R, t): head-local (metres; x face normal, y left, z vertex) -> body space."""
    p = _bee_full(params); R, t = _bee_frames(p)['head']; return R, t * _bee_S
def bee_ant_frames(params=None):
    """{'L'/'R': (socket, scape dir, flagellum root, flagellum dir)} in body space (metres) for the params' antenna angles (pose bee_antenna_parts on these)."""
    p = _bee_full(params); R, t = _bee_frames(p)['head']; out = {}
    for nm, sg in (('L', 1), ('R', -1)):
        Ds, Df = _bee_ant_dirs(*p['ant'][nm], sg); so = BEE_SOCK * np.array([1, sg, 1.]); root = t + R @ so
        out[nm] = (root * _bee_S, R @ Ds, (root + R @ Ds * (BEE_LS / _bee_S)) * _bee_S, R @ Df)
    return out
def bee_claws(params=None):
    """(6, 3) claw tips (metres, body space), order L1 L2 L3 R1 R2 R3."""
    p = _bee_full(params); Rb, Cb = _bee_frames(p)['th']; out = []
    for lg in BEE_LEGS:
        _, c = _bee_leg_fk(int(lg[1]), p['legs'][lg]); c = c * np.array([1, 1 if lg[0] == 'L' else -1, 1.]); out.append((Cb + Rb @ c) * _bee_S)
    return np.array(out)
def bee_wing_frames(params=None):
    """{'L'/'R': (R, hinge)}: the rotation and hinge (body space, metres) that bee_worker applies to bee_wing_parts' left wing (right: mirrored first)."""
    p = _bee_full(params); Rb, Cb = _bee_frames(p)['th']; out = {}; wr = BEE_WING_REST; sp = p.get('wing', (0., 0.)); sp = (sp, sp) if np.isscalar(sp) else sp
    for nm, sg, a in (('L', 1, sp[0]), ('R', -1, sp[1])):
        Rw = _bee_Rz(wr['yaw'] - a) @ _bee_Ry(-wr['pitch'] + .25 * a); M = np.diag([1, sg, 1.])
        hinge = BEE_WH + np.array([0, 0, wr['lift'] + (wr['left_up'] if sg > 0 else 0.)])
        out[nm] = (Rb @ M @ Rw @ M, (Cb + Rb @ (hinge * np.array([1, sg, 1.]))) * _bee_S)
    return out
def _bee_full(params):
    if params is None: params = BEE_POSES['stand']
    if isinstance(params, str): params = BEE_POSES[params]
    p = _bee_defaults(); p.update(params)
    if 'legs' not in p: p['legs'] = BEE_POSES['stand']['legs']
    return p

def bee_worker(params=None, seed=0, antennae=True, wings=True, hair=1.0):
    """One worker bee in body space (metres): {'cuticle', 'eye', 'hair', 'wing'} merged mesh dicts. params: a dict (see the module doc), a pose name or None ('stand')."""
    p = _bee_full(params); hair = round(float(hair), 3); fr = _bee_frames(p); g = G.rng(seed + 991); sf = 1 + g.uniform(-.03, .03)
    cut, eye, hr, wg = [], [], [], []
    hc, he, hh = _bee_head_tmpl(seed, hair); R, t = fr['head']; cut.append(G.xf(hc, R, t)); eye.append(G.xf(he, R, t)); hr.append(G.xf(hh, R, t))
    if antennae:
        sc, fl = bee_antenna_parts(seed)
        for nm, sg in (('L', 1), ('R', -1)):
            Ds, Df = _bee_ant_dirs(*p['ant'][nm], sg); so = BEE_SOCK * np.array([1, sg, 1.]); Fs = _bee_frame_x(Ds); Ff = _bee_frame_x(Df, Ds * -1 + np.array([0, 0, .2]))
            a = G.xf(G.xf(sc, s=1 / _bee_S), Fs, so); b = G.xf(G.xf(fl, s=1 / _bee_S), Ff, so + Ds * (BEE_LS / _bee_S)); cut += [G.xf(a, R, t), G.xf(b, R, t)]
    tc, th_ = _bee_thor_tmpl(seed, hair); R, t = fr['th']; cut.append(G.xf(tc, R, t)); hr.append(G.xf(th_, R, t))
    ac, ah = _bee_abd_tmpl(seed, hair, p.get('pump', 0.)); R, t = fr['abd']; cut.append(G.xf(ac, R, t)); hr.append(G.xf(ah, R, t))
    Rb, Cb = fr['th']
    for lg in BEE_LEGS:
        j = int(lg[1]); segs, _ = _bee_leg_fk(j, p['legs'][lg]); tm = _bee_leg_tmpl(j, seed, hair); lc, lh = [], []
        for (P0, Rs), (mc, mh) in zip(segs, tm): lc.append(G.xf(mc, Rs, P0)); lh.append(G.xf(mh, Rs, P0))
        lc, lh = G.merge(lc), G.merge(lh)
        if lg[0] == 'R': lc, lh = _bee_mirror(lc), _bee_mirror(lh)
        cut.append(G.xf(lc, Rb, Cb)); hr.append(G.xf(lh, Rb, Cb))
    if wings:
        fw, hw = bee_wing_parts(seed); wf = bee_wing_frames(p)
        for nm in ('L', 'R'):
            Rw, hg = wf[nm]
            for w_ in (fw, hw):
                m_ = w_ if nm == 'L' else _bee_mirror(w_); wg.append(G.xf(m_, Rw, hg))
    out = {}
    for nm, L_, mm in (('cuticle', cut, True), ('eye', eye, True), ('hair', hr, True), ('wing', wg, False)):
        m_ = G.merge(L_)
        if mm: m_ = G.xf(m_, s=_bee_S)
        if len(m_['v']): m_ = dict(m_, v=m_['v'] * sf)
        out[nm] = m_
    return out

# --------------------------------------------------------------------------- materials
def _bee_mat_cuticle():
    m, t = material('wpc_bee_cuticle')
    if not t: return m
    k = t.attr('k'); h = t.attr('h'); c = t.attr('c'); ob = t.coord('Object')
    K = lambda i: t.m('COMPARE', k, float(i), .5)
    n1 = t.noise(ob, 4000., 4, .6); n2 = t.noise(ob, 25000., 2, .5); pits = t.vor(ob, 22000., 'F1', 'Distance')
    band = t.ramp(c, [(0., (.36, .155, .028)), (.32, (.33, .135, .024)), (.58, (.13, .055, .014)), (.8, (.045, .025, .012)), (1., (.028, .017, .010))])
    band = t.mix(t.m('MULTIPLY', t.rng(n1, .3, .7), .25), band, t.hsv(band, .5, 1.1, .7))
    ab = t.mix(t.rng(h, .60, .86, 0, 1, True), band, _bee_c4((.026, .015, .008)))
    ster = t.mix(t.rng(h, .7, .95, 0, 1, True), _bee_c4((.13, .065, .022)), _bee_c4((.05, .028, .012)))
    legc = t.mix(c, _bee_c4((.032, .020, .011)), _bee_c4((.10, .058, .022))); legc = t.mix(t.m('MULTIPLY', t.rng(h, .9, 1., 0, 1), .6), legc, _bee_c4((.02, .012, .007)))
    ring = t.rng(t.m('ABSOLUTE', t.m('SINE', t.m('MULTIPLY', c, math.pi))), 0, .22, 1, 0)
    flag = t.mix(t.m('MULTIPLY', ring, .6), _bee_c4((.040, .028, .018)), _bee_c4((.10, .07, .042)))
    mand = t.mix(t.rng(h, .55, .9, 0, 1, True), _bee_c4((.26, .11, .022)), _bee_c4((.03, .015, .008)))
    head = t.mix(t.m('MULTIPLY', c, .5), _bee_c4((.016, .012, .009)), _bee_c4((.035, .022, .012)))
    col = head
    for i, cc in ((1, _bee_c4((.026, .018, .011))), (2, ab), (3, ster), (4, legc), (5, _bee_c4((.030, .020, .012))), (6, flag), (7, mand), (8, _bee_c4((.018, .011, .007))), (9, _bee_c4((.30, .16, .05)))):
        col = t.mix(K(i), col, cc)
    rough = t.m('ADD', t.m('ADD', .36, t.m('MULTIPLY', K(2), -.06)), t.m('ADD', t.m('MULTIPLY', K(6), .14), t.m('MULTIPLY', K(4), .06)))
    rough = t.m('ADD', rough, t.m('MULTIPLY', t.m('SUBTRACT', n2, .5), .12))
    coat = t.m('ADD', t.m('ADD', .18, t.m('MULTIPLY', K(2), .14)), t.m('ADD', t.m('MULTIPLY', K(0), .15), t.m('MULTIPLY', K(7), .25)))
    sss = t.m('ADD', t.m('MULTIPLY', K(2), .25), t.m('MULTIPLY', K(9), .4))
    hgt = t.m('ADD', t.m('MULTIPLY', n1, .4), t.m('MULTIPLY', t.rng(pits, 0., .35, 0, 1), t.m('ADD', K(0), K(1))))
    hgt = t.m('ADD', hgt, t.m('MULTIPLY', t.m('MULTIPLY', ring, K(6)), .8))
    b = t.bump(hgt, .000003, .6)
    p = t.n('ShaderNodeBsdfPrincipled', {'Base Color': col, 'Roughness': rough, 'Specular IOR Level': .5, 'Coat Weight': coat, 'Coat Roughness': .12, 'Normal': b,
                                         'Subsurface Weight': sss, 'Subsurface Radius': (1., .45, .15), 'Subsurface Scale': .00015,
                                         'Sheen Weight': t.m('ADD', t.m('MULTIPLY', K(6), .7), t.m('MULTIPLY', K(4), .2)), 'Sheen Roughness': .3, 'Sheen Tint': (.8, .68, .5, 1)})
    t.out(p); return m

def _bee_mat_eye():
    m, t = material('wpc_bee_eye')
    if not t: return m
    k = t.attr('k'); uv = t.uv(); S = 1. / .000025; r3 = math.sqrt(3.)
    q = t.v('MULTIPLY', uv, (S, S, 0.))
    def cell(qq):
        qs = t.v('MULTIPLY', qq, (1., 1. / r3, 0.)); fl = t.v('FLOOR', qs); fr = t.v('SUBTRACT', qs, fl)
        a = t.v('MULTIPLY', t.v('SUBTRACT', fr, (.5, .5, 0.)), (1., r3, 0.)); return a, fl
    A, ia = cell(q); B, ib = cell(t.v('SUBTRACT', q, (.5, r3 / 2, 0.)))
    da = t.v('LENGTH', A, out=1); db = t.v('LENGTH', B, out=1); d = t.m('MINIMUM', da, db); sel = t.m('LESS_THAN', da, db)
    wa = t.n('ShaderNodeTexWhiteNoise', {'Vector': ia}, noise_dimensions='3D').outputs['Value']; wb = t.n('ShaderNodeTexWhiteNoise', {'Vector': t.v('ADD', ib, (517.5, 33.25, 0.))}, noise_dimensions='3D').outputs['Value']
    rnd = t.m('ADD', wb, t.m('MULTIPLY', t.m('SUBTRACT', wa, wb), sel))
    dome = t.m('SUBTRACT', 1., t.m('POWER', t.m('MULTIPLY', d, 2.), 2.), clamp=True); edge = t.rng(d, .40, .53, 0, 1, True)
    fac = t.m('SUBTRACT', 1., t.m('GREATER_THAN', k, .5))
    big = t.noise(t.coord('Object'), 900., 3, .5)
    col = t.mix(t.m('MULTIPLY', rnd, .6), _bee_c4((.009, .008, .007)), _bee_c4((.020, .017, .014)))
    col = t.mix(t.m('MULTIPLY', t.rng(big, .35, .7), .5), col, _bee_c4((.026, .018, .011)))
    col = t.mix(t.m('MULTIPLY', edge, .7), col, _bee_c4((.010, .008, .006))); col = t.mix(t.m('GREATER_THAN', k, .5), col, _bee_c4((.07, .04, .015)))
    b = t.bump(t.m('MULTIPLY', dome, fac), .0000025, .55)
    p = t.n('ShaderNodeBsdfPrincipled', {'Base Color': col, 'Roughness': t.m('ADD', .50, t.m('MULTIPLY', edge, .3)), 'Specular IOR Level': .12, 'Coat Weight': .30, 'Coat Roughness': .045,
                                         'Normal': b, 'Coat Normal': b})
    t.out(p); return m

def _bee_mat_hair():
    m, t = material('wpc_bee_hair')
    if not t: return m
    k = t.attr('k'); h = t.attr('h'); c = t.attr('c')
    K = lambda i: t.m('COMPARE', k, float(i), .5)
    col = _bee_c4((.40, .245, .090))
    for i, cc in ((1, (.44, .33, .19)), (2, (.50, .40, .26)), (3, (.30, .18, .07)), (4, (.42, .37, .30)), (5, (.42, .27, .10))): col = t.mix(K(i), col, _bee_c4(cc))
    col = t.hsv(col, t.m('ADD', .49, t.m('MULTIPLY', c, .02)), 1., t.m('ADD', .82, t.m('MULTIPLY', c, .36)))
    col = t.mix(t.m('MULTIPLY', h, .55), col, t.hsv(col, .5, .75, 1.35))
    pr = t.n('ShaderNodeBsdfPrincipled', {'Base Color': col, 'Roughness': .42, 'Specular IOR Level': .55, 'Sheen Weight': .5, 'Sheen Roughness': .35, 'Sheen Tint': (.95, .85, .65, 1)})
    tr = t.n('ShaderNodeBsdfTranslucent', {0: t.hsv(col, .5, 1.1, 1.25)})
    t.out(t.n('ShaderNodeMixShader', {0: .35, 1: pr, 2: tr})); return m

def _bee_mat_wing():
    m, t = material('wpc_bee_wing')
    if not t: return m
    k = t.attr('k'); ob = t.coord('Object'); n = t.noise(ob, 5000., 3, .6)
    fc0 = t.n('ShaderNodeLayerWeight', {'Blend': .5}).outputs['Facing']
    a = t.m('ADD', t.m('MULTIPLY', t.m('ADD', .13, t.m('MULTIPLY', n, .06)), t.m('SUBTRACT', 1., t.m('MULTIPLY', t.m('POWER', fc0, 2.), .75))), t.m('MULTIPLY', k, .82))
    tr = t.n('ShaderNodeBsdfTransparent', {0: (.97, .96, .93, 1)})
    body = t.n('ShaderNodeBsdfPrincipled', {'Base Color': t.mix(k, _bee_c4((.16, .14, .11)), _bee_c4((.045, .026, .012))), 'Roughness': t.rng(k, 0, 1, .2, .35), 'Specular IOR Level': .25})
    m1 = t.n('ShaderNodeMixShader', {0: a, 1: tr, 2: body})
    # no thin film (it was 430 nm): under the warm hive light at +5 stops the film turned the wings' whole reflection salmon pink (hanging bee, frames 662-686)
    # and mint green (the raised wing, 716-748); the gloss itself is .06 of what it was, or the wings glow pale instead
    gl = t.n('ShaderNodeBsdfPrincipled', {'Base Color': (0., 0., 0., 1), 'Roughness': .13, 'Specular IOR Level': .7, 'IOR': 1.56,
                                          'Normal': t.bump(n, .000002, .3)})
    blk = t.n('ShaderNodeEmission', {1: 0.})
    fc = t.n('ShaderNodeLayerWeight', {'Blend': .5}).outputs['Facing']
    g2 = t.n('ShaderNodeMixShader', {0: t.m('MULTIPLY', t.m('MULTIPLY', t.m('SUBTRACT', 1., k), .55 * .06), t.m('SUBTRACT', 1., t.m('MULTIPLY', t.m('POWER', fc, 3.), .9))), 1: blk, 2: gl})
    geo = t.n('ShaderNodeNewGeometry'); cosv = t.m('ABSOLUTE', t.v('DOT_PRODUCT', geo.outputs['True Normal'], geo.outputs['Incoming'], out=1))
    vis = t.rng(cosv, .12, .45, 0, 1, True)                                             # seen edge-on the sheet would read as a hard bright mirror line: let it go clear
    t.out(t.n('ShaderNodeMixShader', {0: vis, 1: t.n('ShaderNodeBsdfTransparent', {0: (1., 1., 1., 1)}), 2: t.n('ShaderNodeAddShader', {0: m1, 1: g2})})); return m

def bee_materials():
    """{'cuticle', 'eye', 'hair', 'wing'} -> bpy materials (names start 'wpc_bee_'); created once, then reused."""
    return {'cuticle': _bee_mat_cuticle(), 'eye': _bee_mat_eye(), 'hair': _bee_mat_hair(), 'wing': _bee_mat_wing()}

BEE_POSES = _bee_make_poses()
_bee_p0 = _bee_frames(_bee_full(BEE_POSES['stand']))
BEE_ANT_ROOT = (_bee_p0['head'][1] + _bee_p0['head'][0] @ BEE_SOCK) * _bee_S           # left antennal socket in the 'stand' pose (body space, m)
BEE_WING_ROOT = (_bee_p0['th'][1] + _bee_p0['th'][0] @ (BEE_WH + np.array([0, 0, BEE_WING_REST['lift'] + BEE_WING_REST['left_up']]))) * _bee_S   # left forewing hinge

# =========================================================================== WP-C: frames, combs, bees, guard, light, entrance-bee gate
CU = .2145                                         # comb half length along u (inside the end bars)
CZ0, CZ1 = H.BOTTOM_BAR_Z + .0095, H.TOP_BAR_Z - .019   # comb from the top of the bottom bar (0.4035) to the underside of the top bar (0.605)
DR = .0118                                         # midrib -> cell rim (the cappings reach COMB_T / 2 = 0.0125)
TILT = math.tan(math.radians(11.))                 # cells tilt up ~11 deg (the opening higher than the base)
E_, HF, HL, CH, CB, PO, LA, PA = range(8)          # cell kinds = template index
INFO = {}

def _rh(): return H.Rh()
def _Mw():
    M = np.eye(4); M[:3, :3] = _rh(); M[:3, 3] = H.C0; return M
def _ss(a, b, x): return G.ss(a, b, x)

def _mk(name, parts, smooth=None):
    """Mesh from (mesh dict, material) pairs; smooth: per part flags (default all flat)."""
    me = mesh_parts(name, parts, smooth=False)
    if smooth is not None and any(smooth):
        f4 = [len(p['f4']) for p, _ in parts]; f3 = [len(p['f3']) for p, _ in parts]
        sm = np.concatenate([np.full(n, bool(s)) for n, s in zip(f4, smooth)] + [np.full(n, bool(s)) for n, s in zip(f3, smooth)])
        me.polygons.foreach_set('use_smooth', sm); me.update()
    return me

# ------------------------------------------------------------------------------------------------ materials
def _mat_wax(name, inst):
    m, t = material(name)
    if not t: return m
    age = t.attr('age', True) if inst else t.attr('c'); k = t.attr('k'); ob = t.coord('Object')
    n = t.noise(ob, 1800., 3, .6); n2 = t.noise(ob, 140., 2, .5)
    col = t.ramp(age, [(0., (.78, .60, .29)), (.35, (.60, .39, .13)), (.7, (.33, .18, .06)), (1., (.15, .075, .028))])
    col = t.hsv(col, .5, 1., t.rng(t.m('ADD', t.m('MULTIPLY', n, .6), t.m('MULTIPLY', n2, .4)), 0, 1, .80, 1.18))
    col = t.mix(t.m('MULTIPLY', t.m('LESS_THAN', k, .5), .30), col, (.74, .55, .25, 1))                     # rims: fresher wax
    col = t.mix(t.m('MULTIPLY', t.m('GREATER_THAN', k, 1.5), .45), col, t.hsv(col, .5, 1.05, .6))           # cell bottoms darker (cocoons)
    p = t.n('ShaderNodeBsdfPrincipled', {'Base Color': col, 'Roughness': t.rng(n2, 0, 1, .32, .5), 'Specular IOR Level': .5, 'Coat Weight': .12, 'Coat Roughness': .2,
                                         'Normal': t.bump(n, .00002, .4)})
    tr = t.n('ShaderNodeBsdfTranslucent', {0: t.hsv(col, .5, 1.15, 1.4)})
    t.out(t.n('ShaderNodeMixShader', {0: .16, 1: p, 2: tr})); return m

def _mat_honey():
    m, t = material('wpc_honey')
    if not t: return m
    cr = t.attr('cr', True); ob = t.coord('Object')
    hc = t.ramp(cr, [(0., (.74, .44, .07)), (.45, (.56, .25, .03)), (1., (.30, .09, .012))])
    p = t.n('ShaderNodeBsdfPrincipled', {'Base Color': hc, 'Roughness': .035, 'Specular IOR Level': .65, 'IOR': 1.49, 'Coat Weight': 1., 'Coat Roughness': .015,
                                         'Normal': t.bump(t.noise(ob, 900., 2, .5), .00001, .15)})
    tr = t.n('ShaderNodeBsdfTranslucent', {0: t.hsv(hc, .5, 1.15, 1.6)})
    t.out(t.n('ShaderNodeMixShader', {0: .30, 1: p, 2: tr})); return m

def _mat_cap(name, brood):
    m, t = material(name)
    if not t: return m
    cr = t.attr('cr', True); ob = t.coord('Object'); por = t.vor(ob, 9000.); n = t.noise(ob, 2200., 3, .6)
    if brood:
        col = t.ramp(cr, [(0., (.52, .34, .15)), (.5, (.43, .27, .11)), (1., (.33, .20, .08))]); col = t.hsv(col, .5, 1., t.rng(n, 0, 1, .82, 1.15))
        sh = t.n('ShaderNodeBsdfPrincipled', {'Base Color': col, 'Roughness': .86, 'Specular IOR Level': .3, 'Normal': t.bump(t.m('ADD', t.rng(por, 0, .5), t.m('MULTIPLY', n, .5)), .00003, .6)})
    else:
        col = t.ramp(cr, [(0., (.86, .78, .57)), (.6, (.80, .70, .47)), (1., (.70, .58, .36))]); col = t.hsv(col, .5, 1., t.rng(n, 0, 1, .9, 1.06))
        p = t.n('ShaderNodeBsdfPrincipled', {'Base Color': col, 'Roughness': .5, 'Specular IOR Level': .45, 'Sheen Weight': .3, 'Sheen Tint': (1., .9, .7, 1),
                                             'Normal': t.bump(t.m('ADD', t.m('MULTIPLY', t.rng(por, 0, .6), .4), n), .00002, .35)})
        sh = t.n('ShaderNodeMixShader', {0: .25, 1: p, 2: t.n('ShaderNodeBsdfTranslucent', {0: t.hsv(col, .5, 1.1, 1.2)})})
    t.out(sh); return m

def _mat_pollen():
    m, t = material('wpc_pollen')
    if not t: return m
    pc = t.attr('pc', True); ob = t.coord('Object'); gr = t.vor(ob, 4200.); n = t.noise(ob, 700., 3, .6)
    col = t.ramp(pc, [(0., (.86, .62, .07)), (.22, (.82, .40, .04)), (.40, (.52, .17, .04)), (.55, (.66, .48, .14)), (.68, (.42, .42, .20)),
                      (.80, (.88, .76, .42)), (.90, (.58, .10, .06)), (.97, (.30, .22, .30))], 'CONSTANT')
    col = t.hsv(col, .5, 1., t.rng(n, 0, 1, .78, 1.15))
    t.out(t.n('ShaderNodeBsdfPrincipled', {'Base Color': col, 'Roughness': t.rng(n, 0, 1, .38, .7), 'Specular IOR Level': .45, 'Coat Weight': .2, 'Coat Roughness': .3,
                                           'Normal': t.bump(t.m('ADD', t.rng(gr, 0, .5), t.m('MULTIPLY', n, .6)), .00008, .7)})); return m

def _mat_larva():
    m, t = material('wpc_larva')
    if not t: return m
    h = t.attr('h'); ring = t.m('ABSOLUTE', t.m('SINE', t.m('MULTIPLY', h, 40.)))
    col = t.mix(t.rng(ring, 0, .3, 1, 0), (.86, .82, .70, 1), (.70, .64, .50, 1))
    t.out(t.n('ShaderNodeBsdfPrincipled', {'Base Color': col, 'Roughness': .22, 'Specular IOR Level': .55, 'Coat Weight': .6, 'Coat Roughness': .08, 'Subsurface Weight': .45,
                                           'Subsurface Radius': (1., .85, .6), 'Subsurface Scale': .0004, 'Normal': t.bump(ring, .00003, .4)})); return m

def _mat_wood():
    m, t = material('wpc_frame_wood')
    if not t: return m
    lp = t.n('ShaderNodeCombineXYZ', {0: t.attr('lx'), 1: t.attr('ly'), 2: t.attr('lz')}).outputs[0]; ob = t.coord('Object'); c = t.attr('c')
    gr = t.noise(t.scl(lp, (2.5, 300., 300.)), 1., 4, .6); fine = t.noise(t.scl(lp, (30., 3000., 3000.)), 1., 2, .5)
    col = t.mix(t.rng(gr, .35, .7), (.20, .115, .048, 1), (.115, .062, .024, 1)); col = t.hsv(col, .5, 1., t.rng(c, 0, 1, .85, 1.12))
    pr = t.m('MAXIMUM', t.rng(t.noise(ob, 35., 4, .6), .40, .62), t.m('MULTIPLY', t.rng(t.noise(ob, 260., 3, .6), .55, .65), .8))
    col = t.mix(t.m('MULTIPLY', pr, .85), col, (.06, .026, .008, 1))                                                                          # propolis varnish, patches and spots
    wx = t.m('MULTIPLY', t.rng(t.noise(ob, 120., 3, .6), .66, .74), 1.); col = t.mix(wx, col, (.55, .40, .17, 1))                            # wax smears
    sc = t.m('MULTIPLY', t.rng(t.noise(t.scl(ob, (900., 60., 60.)), 1., 2, .5), .62, .70), .6); col = t.mix(sc, col, (.30, .19, .09, 1))   # scraped streaks (hive tool)
    t.out(t.n('ShaderNodeBsdfPrincipled', {'Base Color': col, 'Roughness': t.m('SUBTRACT', .7, t.m('MULTIPLY', t.m('MAXIMUM', pr, wx), .35)), 'Specular IOR Level': .4,
                                           'Normal': t.bump(t.m('ADD', t.m('MULTIPLY', gr, .6), t.m('MULTIPLY', fine, .3)), .00015, .5)})); return m

# ------------------------------------------------------------------------------------------------ the wooden frames
def _frames_wood(Mw):
    g = np.random.default_rng(9300); parts = []
    for k, vk in enumerate(H.FRAME_V):
        c = float(g.random())
        def box(size, ctr, b=.0009): parts.append(G.xf_x(G.bevel_box(size, b=b, c=c), None, ctr))
        box((.480, .025, .019), (0., vk, H.TOP_BAR_Z - .0095), .0015)                                  # top bar (its ears rest in the rabbets)
        box((.448, .019, .0095), (0., vk, H.BOTTOM_BAR_Z + .00475))                                    # bottom bar
        for su in (-1, 1):
            box((.0095, .025, .1515), (su * (CU + .00475), vk, H.BOTTOM_BAR_Z + .1515 / 2))            # end bar, lower part
            box((.0095, .033, .0545), (su * (CU + .00475), vk, CZ1 - .0545 / 2))                       # end bar, Hoffman shoulder (33 mm)
    o = obj(mesh('wpc_frames', G.merge_x(parts), _mat_wood(), smooth=True, attrs=G.XATTR), 'wpc_frames', M=Mw); o.cycles.use_motion_blur = False
    return len(parts)

# ------------------------------------------------------------------------------------------------ cell templates (x across the face, y up, z out of the face; z = 0 at the midrib)
def _hexring(a, z, n=6):
    th = np.radians(30. + 60. * np.arange(n)); R = a * 2 / math.sqrt(3.); P = np.stack([R * np.cos(th), R * np.sin(th), np.full(n, float(z))], 1)
    return P
def _shear(P, D=DR): P = P.copy(); P[:, 1] += (P[:, 2] - D) * TILT; return P
def _rings(rings, k, cen=None, kc=None, h=None):
    """Quads between consecutive hex rings (outer -> inner / down) and an optional centre fan; per-ring k values."""
    V = np.concatenate(rings); n = 6; F4 = []; F3 = []; kk = np.concatenate([np.full(n, float(x)) for x in k])
    for j in range(len(rings) - 1):
        for i in range(n): a = j * n; F4.append((a + i, a + (i + 1) % n, a + n + (i + 1) % n, a + n + i))
    if cen is not None:
        ci = len(V); V = np.concatenate([V, [cen]]); kk = np.concatenate([kk, [float(kc if kc is not None else k[-1])]]); a = (len(rings) - 1) * n
        for i in range(n): F3.append((a + i, a + (i + 1) % n, ci))
    return G.M(_shear(V), f4=F4, f3=F3, uv=V[:, :2] / H.CELL + .5, k=kk, h=0. if h is None else h)

def _cell_parts(kind, mw, mats):
    d = H.CELL; a0 = d / 2; D = DR if kind != PA else DR * .38
    rim = [_hexring(a0, D - .00008), _hexring(a0 - .0001, D), _hexring(a0 - .00022, D - .0002)]
    walls = [_hexring(a0 - .00012, D - .0007), _hexring(a0 - .00012, .0012)]
    open_ = _rings(rim + walls, [0, 0, 0, 1, 1], cen=(0., 0., 0.), kc=2)
    if kind in (E_, PA): return [(open_, mw)], [0]
    if kind in (HF, HL):
        zh = D - (.0018 if kind == HF else .0052); aw = a0 - .00012
        hn = _rings([_hexring(aw, zh + .00035), _hexring(aw * .78, zh + .00008), _hexring(aw * .45, zh - .00008)], [0, 0, 0], cen=(0., 0., zh - .00012))
        return [(open_, mw), (hn, mats['honey'])], [0, 1]
    if kind in (CH, CB):
        ac = a0 - .0002; ze = D - .0002
        prof = [(1., 0.), (.8, .55), (.55, .85), (.28, .97)] if kind == CB else [(1., 0.), (.75, -.6), (.45, -.9), (.2, -1.)]
        dz = .00045 if kind == CB else .00028
        cap = _rings([_hexring(ac * f, ze + dz * q) for f, q in prof], [0] * len(prof), cen=(0., 0., ze + dz * (1.02 if kind == CB else -1.)))
        rimm = _rings(rim, [0, 0, 0])
        return [(rimm, mw), (cap, mats['cap_b' if kind == CB else 'cap_h'])], [0, 1]
    if kind == PO:
        zp = D - .0050; aw = a0 - .00012; g = np.random.default_rng(9399)
        rings = [_hexring(aw, zp + .0004), _hexring(aw * .7, zp + .0001), _hexring(aw * .35, zp - .0001)]
        for r in rings[1:]: r[:, 2] += g.normal(0, .00012, 6)
        po = _rings(rings, [0, 0, 0], cen=(0., 0., zp - .0001))
        return [(open_, mw), (po, mats['pollen'])], [0, 1]
    if kind == LA:                                                                     # a curled larva lying in the cell bottom (C shape)
        th = np.linspace(-.15, 1.55 * np.pi, 26); rr = .00105; P = np.stack([rr * np.cos(th), rr * np.sin(th), .0017 + .0001 * np.sin(th)], 1)
        rad = .00062 * np.sqrt(np.clip(np.minimum(th - th[0], th[-1] - th) / .5, .08, 1.)); la = G.tube(P, rad, 10, cap0=True, cap1=True, h=np.linspace(0, 1, 26)[:, None] * np.ones((1, 10)))
        la = dict(la, v=_shear(la['v']))
        return [(open_, mw), (la, mats['larva'])], [0, 1]

# ------------------------------------------------------------------------------------------------ combs
def _comb_edge(k):
    """Lowest comb point (z) as a function of u for comb k: attached to the bottom bar except for a few arched gaps and rounded lower corners."""
    g = np.random.default_rng(9300 + 50 + k); gaps = [(g.uniform(-.17, .17), g.uniform(.012, .04), g.uniform(.003, .013)) for _ in range(int(g.integers(2, 5)))]
    cr = g.uniform(.008, .03, 2)
    def zmin(u):
        u = np.asarray(u, float); z = np.full(u.shape, CZ0)
        for uc, hw, dep in gaps: z = z + dep * np.clip(1 - ((u - uc) / hw) ** 2, 0, 1) ** .7
        z = z + cr[0] * _ss(CU - .04, CU, -u) + cr[1] * _ss(CU - .04, CU, u)
        return z
    return zmin

def _layout(k, s, x, y, g):
    """Cell kind, wax age, honey colour and pollen colour per cell (x = u / CU in -1..1, y = height 0..1 in the comb)."""
    import bee_scene as BS
    cent = 1 - abs(k - 4.5) / 4.5; x0 = .05 * g.normal(); y0 = .36 + .03 * g.normal(); rx = .10 + .62 * cent; ry = .08 + .36 * cent
    nz = BS.nz2(x * 2.2 + k, y * 2.2 + 3 * s, 1.7, 9300 + k); r = np.hypot((x - x0) / rx, (y - y0) / ry) * (1 + .35 * (nz - .5))
    n = len(x); u1, u2 = g.random(n), g.random(n); kind = np.full(n, HF)
    brood = (r < 1) & (cent > .15); ring = (r >= 1) & (r < 1.32) & (cent > .15)
    po = .06 + .40 * _ss(.55, 1., r)
    kind = np.where(brood, np.where(u1 < po * .7, LA, np.where(u1 < po, E_, np.where(u1 > .975, PO, CB))), kind)
    kind = np.where(ring, np.where(u1 < .62, PO, np.where(u1 < .80, np.where(u2 < .5, HF, HL), E_)), kind)
    hz = ~(brood | ring); pc = _ss(1.3, 2.1, r) * (.45 + .55 * _ss(.40, .85, y)) + .5 * _ss(.82, .95, y)
    kind = np.where(hz, np.where(u1 < pc, CH, np.where(u1 < pc + .08, E_, np.where((r < 1.7) & (u2 < .12), PO, np.where(u2 < .55, HF, HL)))), kind)
    kind = np.where((y < .07) & (u2 < .45) & (kind != CB), E_, kind)
    age = np.clip(.95 - .5 * _ss(.9, 2.2, r), .08, 1.) * (.5 + .5 * cent) + .1 * (BS.nz2(x * 5, y * 5, 2., 9311 + k) - .5) - .2 * _ss(.85, 1., y)
    pcol = (BS.nz2(x * 3. + 7 * k, y * 3., 1.9, 9320 + k) * 1.6 + .25 * g.random(n)) % 1.
    return kind, np.clip(age, 0, 1), g.random(n), pcol

def _combs(Mw):
    mats = dict(honey=_mat_honey(), cap_h=_mat_cap('wpc_cap_honey', False), cap_b=_mat_cap('wpc_cap_brood', True), pollen=_mat_pollen(), larva=_mat_larva())
    mw = _mat_wax('wpc_wax', True)
    tm = []
    for kind in range(8):
        parts, sm = _cell_parts(kind, mw, mats); tm.append(_mk(f'wpc_cell{kind}', parts, sm))
    d = H.CELL; dz = d * math.sqrt(3.) / 2; Rc = d / math.sqrt(3.)
    nrow = int((CZ1 - CZ0 - Rc) / dz) + 1
    Ps, Es, Ix, Ag, Cr, Pc = [], [], [], [], [], []; mid_parts = []; zfun = {}; cnt = np.zeros(8, int)
    for k, vk in enumerate(H.FRAME_V):
        zmin = _comb_edge(k); zfun[k] = zmin
        for s in (-1, 1):
            if (k == 0 and s < 0) or (k == 9 and s > 0): continue                                          # faces against the side walls: never seen
            g = np.random.default_rng(9300 + 100 + 2 * k + (s > 0))
            U, Z = [], []
            for i in range(nrow):
                z = CZ0 + Rc + i * dz; off = (i % 2) * d / 2; u = np.arange(-CU + d / 2 + off, CU - d / 2 + 1e-9, d)
                U.append(u); Z.append(np.full(len(u), z))
            u = np.concatenate(U); z = np.concatenate(Z); lo = zmin(u)
            keep = z - Rc * .8 > lo; part = keep & (z - Rc * .8 < lo + dz * 1.2)
            u, z, part = u[keep], z[keep], part[keep]
            kind, age, cr, pc = _layout(k, s, u / CU, (z - CZ0) / (CZ1 - CZ0), g)
            kind = np.where(part, PA, kind)
            if k in (4, 5): INFO.setdefault('face_cells', {})[(k, s)] = (u.copy(), z.copy(), kind.copy())
            n = len(u); P = np.c_[u, np.full(n, vk), z]
            X = np.tile([-float(s), 0., 0.], (n, 1)); Zt = np.tile([0., float(s), 0.], (n, 1))
            Ps.append(P); Es.append(euler_from(X, Zt)); Ix.append(kind); Ag.append(age); Cr.append(cr); Pc.append(pc); cnt += np.bincount(kind, minlength=8)
        # midrib (a wax sheet following the irregular bottom edge) and the rounded wax edge along the bottom
        uu = np.linspace(-CU - .001, CU + .001, 160); zl = zmin(uu); tt = np.linspace(0, 1, 30)[:, None]
        Pm = np.stack(np.broadcast_arrays(uu[None], np.full((30, 160), vk), zl[None] - .0004 + tt * (CZ1 + .002 - zl[None])), -1)
        mid_parts.append(G.sheet(Pm, c=.75 + .2 * (1 - abs(k - 4.5) / 4.5)))
        ph = np.linspace(0, np.pi, 9)[:, None]
        Pe = np.stack(np.broadcast_arrays(uu[None], vk + (DR - .0003) * np.cos(ph), zl[None] + .0012 - .0022 * np.sin(ph)), -1)
        mid_parts.append(G.sheet(Pe, c=.75 + .2 * (1 - abs(k - 4.5) / 4.5), k=1.))
    # burr comb: tongues of comb the bees built down from the bottom bars into the 22 mm bee space (drone-size, shallow cells; capped drone brood, honey)
    burr = []; g = np.random.default_rng(9300 + 60); Sc = []
    for k in range(2, 8):
        vk = H.FRAME_V[k]
        for _ in range(int(g.integers(1, 4))):
            hw = g.uniform(.008, .022); uc = g.uniform(-.20 + hw, (.085 if k in (4, 5) else .20) - hw); dep = g.uniform(.005, .0125)
            if any(kk == k and abs(uc - u0) < hw + h0 + .004 for kk, u0, h0, _ in burr): continue
            burr.append((k, uc, hw, dep)); ztop = H.BOTTOM_BAR_Z; dd = d * 1.18; dz2 = dd * math.sqrt(3.) / 2; Rc2 = dd / math.sqrt(3.)
            gn = np.random.default_rng(9300 + 70 + len(burr)); a1, a2 = gn.uniform(0, 6.3, 2)
            def zb(u, uc=uc, hw=hw, dep=dep, a1=a1, a2=a2):
                q = np.clip(1 - ((u - uc) / hw) ** 2, 0, 1); return ztop - dep * q ** .65 * (1 + .12 * np.sin(u * 900 + a1) + .08 * np.sin(u * 2300 + a2))
            for s in (-1, 1):
                for i in range(12):
                    z = ztop - Rc2 * .6 - i * dz2; off = (i % 2) * dd / 2; u = np.arange(uc - hw + off, uc + hw, dd)
                    if not len(u): continue
                    ok = z - Rc2 * .5 > zb(u); u = u[ok]
                    if not len(u): continue
                    n = len(u); P_ = np.c_[u, np.full(n, vk), np.full(n, z)]; u1 = g.random(n)
                    kind = np.where(u1 < .55, CB, np.where(u1 < .72, HF, np.where(u1 < .80, CH, E_)))
                    Ps.append(P_); Es.append(euler_from(np.tile([-float(s), 0., 0.], (n, 1)), np.tile([0., float(s), 0.], (n, 1)))); Ix.append(kind)
                    Ag.append(np.full(n, .45) + .2 * g.random(n)); Cr.append(g.random(n)); Pc.append(g.random(n)); Sc.append(np.tile([1.18, 1.18, .58], (n, 1)))
            uu = np.linspace(uc - hw, uc + hw, 40); zl = zb(uu); tt = np.linspace(0, 1, 8)[:, None]
            Pm = np.stack(np.broadcast_arrays(uu[None], np.full((8, 40), vk), zl[None] + .0003 + tt * (ztop + .0005 - zl[None])), -1); mid_parts.append(G.sheet(Pm, c=.6))
            ph = np.linspace(0, np.pi, 7)[:, None]
            Pe = np.stack(np.broadcast_arrays(uu[None], vk + .0066 * np.cos(ph), zl[None] + .0008 - .0014 * np.sin(ph)), -1); mid_parts.append(G.sheet(Pe, c=.6, k=1.))
    INFO['burr'] = burr
    P = np.concatenate(Ps); E = np.concatenate(Es); I = np.concatenate(Ix); nb_ = sum(len(x) for x in Sc)
    SCL = np.concatenate([np.ones((len(P) - nb_, 3))] + Sc) if Sc else np.ones((len(P), 3))
    o = scatter('wpc_cells', tm, P, E, SCL, I, attrs=dict(age=np.concatenate(Ag), cr=np.concatenate(Cr), pc=np.concatenate(Pc)))
    o.matrix_world = Matrix(Mw.tolist()); o.cycles.use_motion_blur = False
    om = obj(mesh('wpc_midrib', G.merge(mid_parts), _mat_wax('wpc_midrib', False), smooth=True), 'wpc_midrib', M=Mw); om.cycles.use_motion_blur = False
    INFO['cells'] = len(P); INFO['cell_kinds'] = cnt.tolist(); INFO['zmin'] = zfun
    return len(P)

# ------------------------------------------------------------------------------------------------ bees
def _bee_mesh(name, params, seed, hair, ant=True, wings=True):
    mt = bee_materials(); b = bee_worker(params, seed, antennae=ant, wings=wings, hair=hair)
    parts = [(b[k], mt[k]) for k in ('cuticle', 'eye', 'hair', 'wing') if len(b[k]['v'])]
    return mesh_parts(name, parts, smooth=True)

def _frame_x(X, up):
    X = G.unit(X); Z = np.asarray(up, float) - X * (X @ up)
    if np.linalg.norm(Z) < 1e-6: Z = np.array([0, 0, 1.]) - X * X[2]
    Z = G.unit(Z); return np.stack([X, np.cross(Z, X), Z], 1)

def _keys(NF, step=3):
    if NF <= 480: return np.array([min(479, NF - 1)])
    f = list(range(479, NF, step))
    if f[-1] != NF - 1: f.append(NF - 1)
    return np.array(f)

def _place(o, Mw, fr, P, Rm):
    """Drive object o with hive-local positions P (n,3) and rotations Rm (n,3,3)."""
    Rw = np.einsum('ij,njk->nik', Mw[:3, :3], Rm); Pw = P @ Mw[:3, :3].T + Mw[:3, 3]
    if len(fr) == 1: o.location = tuple(Pw[0]); o.rotation_mode = 'QUATERNION'; o.rotation_quaternion = tuple(quat_of(Rw[0])); return
    drive(o, fr, Pw, np.array([quat_of(R_) for R_ in Rw]))

def _eye_local(TR, NF):
    e = H.to_local(np.asarray(TR['eye'], float)); return e

def _far_from_path(p, eyeL, NF, lo=600, r=.012):
    if NF <= 480: return True
    q = eyeL[lo:NF]; return float(np.min(np.linalg.norm(q - p, axis=1))) > r

def _ant_objs(parent, tag, seed=0):
    sc, fl = bee_antenna_parts(seed); mt = bee_materials()['cuticle']; out = {}
    ms, mf = mesh(f'wpc_scape_{tag}', sc, mt), mesh(f'wpc_flag_{tag}', fl, mt)
    for nm in 'LR': out[nm] = (obj(ms, f'{parent.name}_scape{nm}', parent=parent), obj(mf, f'{parent.name}_flag{nm}', parent=parent))
    return out

def _pose_ant(objs, fr, frames_by_side):
    """frames_by_side[nm] = (S (n,3), Ds (n,3), Df (n,3)) in the parent's space: key scape + flagellum."""
    for nm, (a, b) in objs.items():
        S, Ds, Df = frames_by_side[nm]; F = S + Ds * BEE_LS
        up = np.array([0, 0, 1.]); qa = np.array([quat_of(_frame_x(Ds[i], up)) for i in range(len(fr))]); qb = np.array([quat_of(_frame_x(Df[i], up)) for i in range(len(fr))])
        if len(fr) == 1:
            for o, L, q in ((a, S[0], qa[0]), (b, F[0], qb[0])): o.location = tuple(L); o.rotation_mode = 'QUATERNION'; o.rotation_quaternion = tuple(q)
        else: drive(a, fr, S, qa); drive(b, fr, F, qb)

def _comb_bees(Mw, TR, NF):
    """Bees on the comb faces (denser near the front, low down and on the brood), hanging from the bottom bars, and a few on the floor."""
    t0 = time.time(); eyeL = _eye_local(TR, NF); fr = _keys(NF, 3); fr2 = _keys(NF, 2); T = fr / 30.; T2 = fr2 / 30.
    far_p = ['stand', bee_walk(0.), bee_walk(.5), 'groom', 'head_in']
    far = [_bee_mesh(f'wpc_bee_far{i}', p, 11 + i, .35) for i, p in enumerate(far_p)]
    near_p = ['stand', bee_walk(.25), bee_walk(.75), 'groom', 'head_in']
    near = [_bee_mesh(f'wpc_bee_near{i}', p, 21 + i, 1.0, ant=False, wings=False) for i, p in enumerate(near_p)]
    hang = [_bee_mesh('wpc_bee_hang0', 'hang', 31, .8), _bee_mesh('wpc_bee_hang1', 'hang', 32, .4)]
    mt = bee_materials(); fw, hw = bee_wing_parts(5); wl = G.merge([fw, hw]); wr = _bee_mirror(wl)
    m_wl, m_wr = mesh('wpc_wingL', wl, mt['wing']), mesh('wpc_wingR', wr, mt['wing'])
    zmin = INFO.get('zmin', {})
    faces = [(4, 1, 70), (5, -1, 70), (4, -1, 50), (5, 1, 50), (3, 1, 45), (6, -1, 45), (3, -1, 25), (6, 1, 25), (2, 1, 20), (2, -1, 20), (7, 1, 20), (7, -1, 20), (1, 1, 10), (8, -1, 10)]
    bees = []                                                                                  # (k, s, u, z)
    for k, s, n in faces:
        g = np.random.default_rng(9300 + 300 + 2 * k + (s > 0)); acc = []; zf = zmin.get(k, lambda u: np.full(np.shape(u), CZ0))
        for _ in range(n * 40):
            if len(acc) >= n: break
            u = g.uniform(-CU + .008, CU - .008); z = g.uniform(CZ0 + .006, CZ1 - .007)
            if z < float(zf(np.array([u]))[0]) + .006: continue
            w = (.15 + .85 * _ss(-.2, .14, u)) * (.18 + .82 * _ss(.56, .425, z))
            if g.random() > w: continue
            if any((u - a) ** 2 + (z - b) ** 2 < .0072 ** 2 for a, b in acc): continue
            acc.append((u, z))
        bees += [(k, s, u, z) for u, z in acc]
    # near = the closest to her way in (detailed: own antennae and wings, animated)
    dist = np.array([np.min(np.linalg.norm(eyeL[600:NF] - np.array([u, H.FRAME_V[k] + s * DR, z]), axis=1)) if NF > 480 else 1. for k, s, u, z in bees])
    near_idx = set(np.argsort(dist)[:44][dist[np.argsort(dist)[:44]] < .06].tolist())
    nb = 0; nn = 0
    for j, (k, s, u, z) in enumerate(bees):
        g = np.random.default_rng(9300 + 1000 + j); vk = H.FRAME_V[k]; nrm = np.array([0., s, 0.])
        phi0 = g.uniform(0, 2 * np.pi) if g.random() < .5 else (np.pi / 2 + g.normal(0, .5)) * (1 if g.random() < .6 else -1)
        ein = np.array([-s, 0., 0.]); ez = np.array([0., 0., 1.])                                 # in-plane axes (left-right as seen from outside the face, up)
        def head(ph): return np.cos(ph) * ein + np.sin(ph) * ez
        isnear = j in near_idx; pose = int(g.choice(5, p=[.36, .2, .17, .11, .16]))
        if isnear:
            sw = .05 * np.sin(2 * np.pi * g.uniform(.15, .35) * T2 + g.uniform(0, 6.3)); ph = phi0 + sw
            P = np.array([[u, vk + s * DR, z]] * len(fr2)) + (.0003 * np.sin(2 * np.pi * .4 * T2 + g.uniform(0, 6.3)))[:, None] * head(phi0)[None]
            Rm = np.array([np.stack([head(p_), np.cross(nrm, head(p_)), nrm], 1) for p_ in ph])
            o = obj(near[pose], f'wpc_bee{j:03d}'); _place(o, Mw, fr2, P, Rm); INFO.setdefault('bees', []).append((o.name, k, s, True))
            prm =BEE_POSES[['stand', 'walk', 'walk', 'groom', 'head_in'][pose]] if pose != 1 and pose != 2 else near_p[pose]
            ants = _ant_objs(o, f'n{j}', 0); A = {}
            for nm in 'LR':
                y0, p0, e0 = prm.get('ant', {'L': (24., 52., 84.), 'R': (21., 56., 78.)})[nm]; ff = g.uniform(.6, 1.6, 3); pp = g.uniform(0, 6.3, 3)
                S_, Ds_, Df_ = [], [], []
                for tt in T2:
                    q = dict(prm); q['ant'] = dict(prm.get('ant', {})); q['ant'][nm] = (y0 + 10 * np.sin(2 * np.pi * ff[0] * tt + pp[0]), p0 + 12 * np.sin(2 * np.pi * ff[1] * tt + pp[1]), e0 + 9 * np.sin(2 * np.pi * ff[2] * tt + pp[2]))
                    S, Ds, _, Df = bee_ant_frames(q)[nm]; S_.append(S); Ds_.append(Ds); Df_.append(Df)
                A[nm] = (np.array(S_), np.array(Ds_), np.array(Df_))
            _pose_ant(ants, fr2, A)
            fl = np.zeros(len(fr2))                                                                    # wing flicks
            for _ in range(int(g.integers(0, 3))):
                tf = g.uniform(479, NF - 8); fl = np.maximum(fl, np.clip(1 - np.abs(fr2 - tf) / 3.5, 0, 1))
            for side, me_ in (('L', m_wl), ('R', m_wr)):
                w = obj(me_, f'{o.name}_wing{side}', parent=o); Lw, Qw = [], []
                for a in fl:
                    q = dict(prm); q['wing'] = (32. * a, 32. * a); Rw, hg = bee_wing_frames(q)[side]; Lw.append(hg); Qw.append(quat_of(Rw))
                if len(fr2) == 1: w.location = tuple(Lw[0]); w.rotation_mode = 'QUATERNION'; w.rotation_quaternion = tuple(Qw[0])
                else: drive(w, fr2, np.array(Lw), np.array(Qw))
            nn += 1
        else:
            sp = np.zeros(len(fr))
            for _ in range(int(g.integers(0, 3))):
                ta = g.uniform(479, max(480, NF - 20)); du = g.uniform(12, 40); v_ = g.uniform(.00010, .00022); sp = sp + v_ * np.clip(fr - ta, 0, du)
            ph = phi0 + .12 * np.sin(2 * np.pi * fr / g.uniform(90, 200) + g.uniform(0, 6.3))
            P = np.array([u, vk + s * DR, z]) + sp[:, None] * head(phi0)[None]
            P[:, 0] = np.clip(P[:, 0], -CU + .006, CU - .006); P[:, 2] = np.clip(P[:, 2], CZ0 + .004, CZ1 - .006)
            Rm = np.array([np.stack([head(p_), np.cross(nrm, head(p_)), nrm], 1) for p_ in ph])
            o = obj(far[pose], f'wpc_bee{j:03d}'); _place(o, Mw, fr, P, Rm); INFO.setdefault('bees', []).append((o.name, k, s, False))
        nb += 1
    # festoons: bees hanging head-up from the bottom bars (some in pairs), never close to her way in
    cl = bee_claws('hang'); front = (cl[0] + cl[3]) / 2; hind = (cl[2] + cl[5]) / 2; g = np.random.default_rng(9300 + 400); nh = 0; ac = []
    for _ in range(400):
        if nh >= 34: break
        k = int(g.integers(2, 8)); u = g.uniform(-.17, .20); v = H.FRAME_V[k] + g.uniform(-.0075, .0075)
        if any((u - a) ** 2 + (v - b) ** 2 < .008 ** 2 for a, b in ac): continue
        if any(kk == k and abs(u - uc) < hw + .008 for kk, uc, hw, _ in INFO.get('burr', [])): continue
        if not _far_from_path(np.array([u, v, H.BOTTOM_BAR_Z - .007]), eyeL, NF, 560, .017): continue
        if g.random() > .25 + .75 * _ss(-.15, .1, u): continue
        ac.append((u, v)); A_ = np.array([u, v, H.BOTTOM_BAR_Z - .0002]); chain = 2 if g.random() < .3 else 1
        az = g.uniform(0, 2 * np.pi); amp = g.uniform(.03, .07); f0 = g.uniform(.3, .6); p0 = g.uniform(0, 6.3)
        for c_ in range(chain):
            dzb = np.array([np.cos(az + c_ * 1.3), np.sin(az + c_ * 1.3), 0.]); R0 = np.stack([np.array([0, 0, 1.]), np.cross(dzb, [0, 0, 1.]), dzb], 1)
            Rm, P = [], []
            for tt in T:
                sw = amp * np.sin(2 * np.pi * f0 * tt + p0 + c_); Rs = G.rot(np.cross([0, 0, 1.], dzb), sw) @ R0; Rm.append(Rs); P.append(A_ - Rs @ front)
            o = obj(hang[c_ % 2 if nh % 3 else 1], f'wpc_hang{nh:02d}_{c_}'); _place(o, Mw, fr, np.array(P), np.array(Rm))
            INFO.setdefault('fest', []).append((o.name, nh, c_, np.array([u, v, H.BOTTOM_BAR_Z - .0002])))
            A_ = A_ - R0 @ front + R0 @ hind - np.array([0, 0, .0004])
            if not _far_from_path(A_ - np.array([0, 0, .007]), eyeL, NF, 560, .017): break
        nh += 1
    # a few bees on the floor in the dark, walking slowly
    g = np.random.default_rng(9300 + 500); nf_ = 0
    for _ in range(200):
        if nf_ >= 9: break
        u = g.uniform(-.05, .21); v = g.uniform(-.17, .17); p = np.array([u, v, H.FLOOR_Z])
        if not _far_from_path(p + [0, 0, .003], eyeL, NF, 560, .024): continue
        ph0 = g.uniform(0, 2 * np.pi); dv = np.array([np.cos(ph0), np.sin(ph0), 0.]); sp = g.uniform(.00006, .00016) * (fr - fr[0])
        P = p + sp[:, None] * dv; ok = all(_far_from_path(q + [0, 0, .003], eyeL, NF, 560, .02) for q in P[::6])
        if not ok: continue
        Rm = np.array([np.stack([dv, np.cross([0, 0, 1.], dv), np.array([0, 0, 1.])], 1)] * len(fr))
        o = obj(far[int(g.integers(0, 3))], f'wpc_floorbee{nf_}'); _place(o, Mw, fr, P, Rm); nf_ += 1; INFO.setdefault('floor', []).append(o.name)
    INFO.update(bees_comb=nb, bees_near=nn, bees_hang=nh, bees_floor=nf_)
    print(f'@@ wpc: bees on the combs {nb} ({nn} detailed with animated antennae and wings), festoons {nh}, floor {nf_}; {time.time() - t0:.1f}s', flush=True)

# ------------------------------------------------------------------------------------------------ the guard
def _guard(Mw, TR, NF):
    if NF <= 600: return 0
    t0 = time.time(); R = _rh(); eyeL = _eye_local(TR, NF); fr = np.arange(479, NF); n = len(fr)
    pw = [bee_walk(i / 8.) for i in range(8)]; pst = BEE_POSES['stand']
    mes = [_bee_mesh(f'wpc_guard_walk{i}', p, 41, 1.0, ant=False) for i, p in enumerate(pw)] + [_bee_mesh('wpc_guard_stand', pst, 41, 1.0, ant=False)]
    hR, ht = bee_head_frame(pst); hx = float(ht[0])
    GH = np.array(H.GUARD_AT, float); ug = GH[0] - hx                                       # origin (under the thorax) when its head is at GUARD_AT
    # timeline: hidden inside -> walks out (520..566) -> faces her (567..592) -> turns (592..598) -> back in ahead of her
    key = [(479, .190, .003, 0.), (520, .200, .003, 0.), (566, ug, .0, 0.), (592, ug, .0, 0.), (598, ug - .009, -.001, np.pi), (609, .238, -.001, np.pi),
           (625, .205, -.002, np.pi), (660, .150, -.008, np.pi + .15), (700, .085, -.022, np.pi + .35), (749, .055, -.03, np.pi + .45)]
    kf = np.array([q[0] for q in key], float)
    U = np.interp(fr, kf, [q[1] for q in key]); V = np.interp(fr, kf, [q[2] for q in key]); YW = np.interp(fr, kf, [q[3] for q in key])
    # smooth the walk (moving average) so starts and stops ease
    for A in (U, V, YW): A[:] = np.convolve(np.pad(A, 3, mode='edge'), np.ones(7) / 7, 'valid')
    # face her during the meeting
    mtg = (fr >= 566) & (fr <= 592)
    for i in np.nonzero(mtg)[0]:
        e = eyeL[fr[i]]; U[i] = U[i] + (min(e[0] - .0088 - hx, ug + .0035) - U[i]) * float(_ss(564, 569, fr[i]) * (1 - _ss(589, 593, fr[i])))   # steps up to her
        YW[i] = math.atan2(e[1] - V[i], e[0] - (U[i] + hx)) * .5
    spd = np.r_[0, np.hypot(np.diff(U), np.diff(V))] + np.r_[0, np.abs(np.diff(YW))] * .004
    phase = np.cumsum(np.where(spd > .00015, .19, 0.)) % 1.; moving = spd > .00015
    vis = (fr >= 520).astype(float)
    root = obj(None, 'wpc_guard'); root.empty_display_size = .005
    P = np.c_[U, V, np.full(n, H.FLOOR_Z)]; Rm = np.array([G.rot_z(a) for a in YW]); _place(root, Mw, fr, P, Rm); root.cycles.use_motion_blur = False
    animate(root, 'scale', fr, np.repeat(vis[:, None], 3, 1), interp=0)                          # not there at all before 520 (so not at 478 / 479)
    idx = np.where(moving, np.floor(phase * 8).astype(int) % 8, 8)
    for i, me_ in enumerate(mes):
        o = obj(me_, f'wpc_guard_body{i}', parent=root); on = (idx == i).astype(float)
        animate(o, 'scale', fr, np.repeat(on[:, None], 3, 1), interp=0); o.cycles.use_motion_blur = False
        o['wpc_flip'] = 1
    # antennae: free pose, reaching to her tips during the meeting (two-bone IK), touching at the guard touch times
    ants = _ant_objs(root, 'guard', 41); A = {}
    tch = np.asarray(TR.get('touch_hive', np.zeros(0)), float); what = np.asarray(TR.get('touch_hive_what', np.zeros(0)), float); tg = tch[what == 1] * 30.
    wt = np.zeros(n)
    for q in tg: wt = np.maximum(wt, np.exp(-((fr - q) / 1.6) ** 2))
    wmeet = _ss(558, 565, fr) * (1 - _ss(592, 597, fr)); wfol = wmeet * (.55 + .45 * wt)
    tips = {nm: H.to_local(np.asarray(TR['tip' + nm], float)) if 'tip' + nm in TR else None for nm in 'LR'}
    for nm, her in (('L', 'R'), ('R', 'L')):                                                       # its left meets her right (they face each other)
        S_, Ds_, Df_ = [], [], []
        for i, f in enumerate(fr):
            q = dict(pst); ph = 2 * np.pi * f / 30.; q['ant'] = dict(pst['ant']); y0, p0, e0 = pst['ant'][nm]
            q['ant'][nm] = (y0 + 6 * np.sin(ph * 1.3 + (nm == 'L')), p0 + 8 * np.sin(ph * 1.7 + 2 * (nm == 'L')), e0)
            S, Ds, _, Df = bee_ant_frames(q)[nm]
            if wfol[i] > 1e-3 and tips[her] is not None and np.isfinite(tips[her][f]).all():
                Tl = Rm[i].T @ (tips[her][f] - P[i]); Sv = S
                tipf = S + Ds * BEE_LS + Df * BEE_LF; Tt = tipf + (Tl - tipf) * wfol[i]
                tw = Tt - Sv; dd = float(np.linalg.norm(tw)); dd = min(max(dd, abs(BEE_LF - BEE_LS) * 1.05), (BEE_LS + BEE_LF) * .995); uu = tw / (np.linalg.norm(tw) + 1e-12)
                pole = np.array([.2, .9 if nm == 'L' else -.9, 1.]); pole = G.unit(pole - uu * (pole @ uu))
                ca = (BEE_LS ** 2 + dd ** 2 - BEE_LF ** 2) / (2 * BEE_LS * dd); al = math.acos(float(np.clip(ca, -1, 1)))
                Ds = math.cos(al) * uu + math.sin(al) * pole; E = Sv + Ds * BEE_LS; Df = G.unit(Sv + uu * dd - E)
            S_.append(S); Ds_.append(Ds); Df_.append(Df)
        A[nm] = (np.array(S_), np.array(Ds_), np.array(Df_))
    _pose_ant(ants, fr, A)
    for o in root.children: o.cycles.use_motion_blur = False
    # report: guard tip vs her tip at the touches
    rep = []
    for q in tg:
        i = int(round(q)) - 479
        if 0 <= i < n:
            for nm, her in (('L', 'R'), ('R', 'L')):
                S, Ds, Df = A[nm][0][i], A[nm][1][i], A[nm][2][i]; tip = P[i] + Rm[i] @ (S + Ds * BEE_LS + Df * BEE_LF)
                if tips[her] is not None: rep.append(float(np.linalg.norm(tip - tips[her][int(round(q))]))); INFO.setdefault('guard_touch', []).append((int(round(q)), nm, round(rep[-1] * 1e3, 2), round(float(np.linalg.norm(Rm[i].T @ (tips[her][int(round(q))] - P[i]) - S)) * 1e3, 2)))
    INFO['guard_tip_err_mm'] = (min(rep) * 1e3, max(rep) * 1e3) if rep else None
    print(f'@@ wpc: guard: out of the slot 520..566, meets her 567..592 (head at u {ug + hx:.4f}), back in ahead of her; tip-to-tip at the {len(tg)} touches '
          f'{"%.2f..%.2f mm" % INFO["guard_tip_err_mm"] if rep else "n/a"}; {time.time() - t0:.1f}s', flush=True)
    print(f'@@ wpc: guard touches (frame, its antenna, tip gap mm, her tip from its socket mm): {INFO.get("guard_touch")}', flush=True)
    INFO['guard_anim'] = dict(fr=fr, P=P, Rm=Rm, wmeet=wmeet, wfol=wfol, wt=wt, tg=tg, tips=tips, eyeL=eyeL, A=A, root=root.name, idx=idx)
    return 1

# ------------------------------------------------------------------------------------------------ the hero guard (src/hive_guard.py) on the frames she sees it close
GUARD_WIN = (520, 701)           # the hero replaces the old guard on every frame she can see it (ray-cast visibility: 520..701); outside, the old guard is untouched (env WPC_GUARD_WIN=a,b overrides)
def _guard_hero(Mw):
    ga = INFO.get('guard_anim')
    if not ga: return None
    try: import hive_guard as HG
    except ImportError: print('@@ wpc: no src/hive_guard.py: the old guard everywhere', flush=True); return None
    ev = os.environ.get('WPC_GUARD_WIN', ''); win = tuple(int(x) for x in ev.split(',')) if ev else GUARD_WIN
    her = dict(eye=ga['eyeL'], tipL=ga['tips']['L'], tipR=ga['tips']['R'], touch_frames=[int(round(q)) for q in ga['tg']], wmeet=ga['wmeet'], wfol=ga['wfol'], wt=ga['wt'],
               old_ant=ga['A'], old_idx=ga['idx'])
    t0 = time.time()
    try: coll = HG.build(Mw, ga['fr'], ga['P'], ga['Rm'], win, her)
    except Exception:
        import traceback; traceback.print_exc()
        c = bpy.data.collections.get('wpc_guard_hero')
        if c:
            for o in list(c.all_objects): bpy.data.objects.remove(o, do_unlink=True)
        print('@@ wpc: ERROR hive_guard.build failed (traceback above): the old guard everywhere', flush=True); return None
    o = bpy.data.objects[ga['root']]; S = _fc(o, 'scale')
    for j in range(3):
        for kp in S[j].keyframe_points:
            if win[0] - .01 <= kp.co[0] <= win[1] + .01: kp.co[1] = 0.; kp.handle_left[1] = kp.handle_right[1] = 0.
        S[j].update()
    print(f'@@ wpc: hero guard (hive_guard.py) on frames {win[0]}..{win[1]} ({len(coll.all_objects) if coll else 0} objects), the old guard hidden there; {time.time() - t0:.1f}s', flush=True)
    return coll

# ------------------------------------------------------------------------------------------------ light (inside the box only; off on every frame <= 479)
LIGHT = dict(floor=(.0012, .0022, .0026), top=.150, back=.120, front=.008, slot=.0016, alley=(.012, .008, .005))   # W: floor uplight front / middle / back strips, over the top bars, the back wall, the slot glow
L_COL = dict(floor=(1., .70, .36), top=(1., .66, .30), back=(1., .62, .26), front=(1., .74, .42), slot=(1., .80, .55), alley=(1., .68, .32))

def _lights(Mw, TR, NF):
    fr = np.arange(479, max(NF, 481)); on = _ss(480, 560, fr) * (fr >= 480)
    eyeL = _eye_local(TR, NF) if NF > 480 else None
    def area(name, sx, sy, ctr, Rl, P, col, gain):
        L = bpy.data.lights.new(name, 'AREA'); L.shape = 'RECTANGLE'; L.size = sx; L.size_y = sy; L.color = col; L.energy = 0.
        try: L.use_soft_falloff = True
        except Exception: pass
        M = np.eye(4); M[:3, :3] = Rl; M[:3, 3] = ctr; o = obj(L, name, M=Mw @ M); o.visible_camera = False
        animate(L, 'energy', fr, (P * gain)[:, None], interp=1); return o
    Rup = np.diag([1., -1., -1.])                                                                  # emits along +z (an area light shines along its -Z)
    xs = [(.10, .232), (-.05, .10), (-.232, -.05)]
    for (a, b), Pw in zip(xs, LIGHT['floor']):
        area(f'wpc_light_floor{int(a * 100):+d}', b - a, .366, ((a + b) / 2, 0., H.FLOOR_Z + .0012), Rup, Pw, L_COL['floor'], on)
    area('wpc_light_top', .46, .36, (0., 0., H.TOP_BAR_Z + .0045), np.eye(3), LIGHT['top'], L_COL['top'], on)
    Rb = np.stack([np.array([0, -1., 0]), np.array([0, 0, 1.]), np.array([-1., 0, 0])], 1)           # faces +u: a glow from deep in the hive, down the alleys
    area('wpc_light_back', .36, .20, (-H.INNER_U + .0025, 0., H.BOX0_Z[0] + .09), Rb, LIGHT['back'], L_COL['back'], on)
    Rf = np.stack([np.array([0, 1., 0]), np.array([0, 0, 1.]), np.array([1., 0, 0])], 1)            # faces -u: the front wall over the slot, into the alleys' front ends
    area('wpc_light_front', .36, .16, (H.INNER_U - .0025, 0., H.BOX0_Z[0] + .10), Rf, LIGHT['front'], L_COL['front'], on)
    for j, va in enumerate((0., -.035, .035, -.07, .07)):                                         # thin strips high in the central alleys (between the combs), shining down them
        area(f'wpc_light_alley{j}', .40, .005, (0., va, CZ1 - .016), np.eye(3), LIGHT['alley'][(j + 1) // 2], L_COL['alley'], on)
    Rs = np.stack([np.array([0, 1., 0]), np.array([0, 0, 1.]), np.array([1., 0, 0])], 1)           # faces -u, into the hive
    dip = np.ones(len(fr))
    if eyeL is not None:
        d = np.linalg.norm(eyeL[fr] - np.array([.2315, 0., H.FLOOR_Z + .0055]), axis=1); dip = .08 + .92 * _ss(.004, .02, d)
    area('wpc_light_slot', .075, .006, (.2315, 0., H.FLOOR_Z + .0055), Rs, LIGHT['slot'], L_COL['slot'], on * dip)

# ------------------------------------------------------------------------------------------------ WP2's entrance bees: keep them off her way (frames >= 480 only)
def _fc(o, path):
    ad = o.animation_data
    if not ad or not ad.action: return {}
    cb = anim_utils.action_ensure_channelbag_for_slot(ad.action, ad.action_slot); return {fc.array_index: fc for fc in cb.fcurves if fc.data_path == path}

def _gate_entrance(TR, NF):
    if NF <= 480: return []
    eye = np.asarray(TR['eye'], float); Rc = np.array([np.array(Quaternion(q).to_matrix()) for q in TR['quat']]); fr = np.arange(480, NF); slot = H.to_world((.245, 0., .375))
    eyeL = H.to_local(eye); gated = []
    for o in [o for o in bpy.data.objects if o.name.startswith('entrance_bee') and not o.name.endswith('_wings')]:
        L = _fc(o, 'location'); S = _fc(o, 'scale')
        if len(L) < 3 or len(S) < 3: continue
        P = np.stack([[L[j].evaluate(f) for f in fr] for j in range(3)], 1); sc = np.array([S[0].evaluate(f) for f in fr])
        d = np.linalg.norm(P - eye[fr], axis=1); Pl = H.to_local(P)
        bad = (sc > 1e-4) & ((d < .06) | ((np.linalg.norm(P - slot, axis=1) < .06) & (eyeL[fr, 0] < .40) & (eyeL[fr, 0] > .15)))
        if not bad.any(): continue
        v = (P - eye[fr]); cz = -np.einsum('nji,nj->ni', Rc[fr], v)[:, 2] / np.maximum(np.linalg.norm(v, axis=1), 1e-9)   # cos of the angle off the view axis
        out = (cz < math.cos(math.radians(80.))) | (sc < 1e-4) | (d > 2.)
        g = np.zeros(len(fr), bool); i = 0; bi = np.nonzero(bad)[0]
        a0 = bi[0]; a = a0
        while a > 0 and not out[a]: a -= 1
        b = len(fr) - 1                                                                           # once gone, it stays gone (no pop back into view)
        g[a:b + 1] = True; newsc = np.where(g, 0., sc)
        for j in range(3):
            fc = S[j]
            for kp in fc.keyframe_points:
                f = int(round(kp.co[0]))
                if f >= 480 and g[f - 480]: kp.co[1] = 0.; kp.handle_left[1] = 0.; kp.handle_right[1] = 0.
            fc.update()
        gated.append((o.name, int(fr[a]), bool(out[a]), float(d[bad].min())))
    INFO['gated'] = gated
    print(f'@@ wpc: entrance bees gated (scale 0 from the frame shown, kept 0 to the end): {[(n_, f, "unseen" if u_ else "SEEN") for n_, f, u_, _ in gated]}', flush=True)
    return gated

# ------------------------------------------------------------------------------------------------ the freeze (frames <= 688 never change) and her climb (rows >= 690)
# Rows 0..689 of track_hive_v2 are track_hive_v1's. Every placement decision above (bees, festoons, floor bees, the guard, the slot dip, the entrance gate,
# the random draws that depend on the track length) is made on track_hive_v1.npz, whatever track is loaded. The climb is then handled below by
# changing only keys at frames >= 690 (linear keys: frames <= 688, motion blur included, depend only on keys <= 689).
ROW_CLIMB = 690
CLEAR = dict(eye=.0085, tip=.003, body=.0045, gap=.0012, walk=.00045, fast=.0011, sep=.0068)    # m: clearances from her eye / antenna tips / body; bee spacing
_BP = np.array([[-.0055, 0., .0026], [0., 0., .0034], [.0037, 0., .0030]])                         # a bee in its own frame (x heading, z out of the face): abdomen, thorax, head

def _frozen_track(TR, NF):
    import bee_scene as BS
    p = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(BS.__file__))), 'build', 'track_hive_v1.npz')
    try: d = dict(np.load(p))
    except Exception as ex:
        print(f'@@ wpc: WARNING {p} not readable ({ex}): placement follows the loaded track', flush=True); return TR, NF
    n = min(len(d['eye']), NF, ROW_CLIMB); same = bool(np.array_equal(np.asarray(d['eye'][:n]), np.asarray(TR['eye'][:n])))
    print(f'@@ wpc: placement frozen on track_hive_v1.npz ({len(d["eye"])} rows); loaded track ({NF} rows) rows 0..{n - 1} {"identical" if same else "DIFFER"}', flush=True)
    return d, len(d['eye'])

def _her_points(TR, fr):
    """Her eye, antenna tips and body (hive-local) on frames fr, and the clearance each needs: (n, m, 3), (m,)."""
    e = H.to_local(np.asarray(TR['eye'], float)[fr]); P = [e]; r = [CLEAR['eye']]
    for nm in 'LR':
        if 'tip' + nm in TR:
            q = H.to_local(np.asarray(TR['tip' + nm], float)[fr]); P.append(np.where(np.isfinite(q), q, e)); r.append(CLEAR['tip'])
    if 'bq' in TR and 'beye' in TR:
        Mb = np.array([np.array(Quaternion(q).to_matrix()) for q in np.asarray(TR['bq'], float)[fr]]); be = np.asarray(TR['beye'], float)[fr]
        for d in (.0025, .0060, .0095): P.append(H.to_local(be + np.einsum('nij,j->ni', Mb, np.array([0., -.0012, d])))); r.append(CLEAR['body'])
    return np.stack(P, 1), np.array(r)

def _eval_obj(o, fr, Mw):
    """Hive-local location (n,3) and rotation (n,3,3) of o on frames fr, from its f-curves."""
    L = _fc(o, 'location'); Q = _fc(o, 'rotation_quaternion')
    Pw = np.stack([[L[j].evaluate(f) for f in fr] for j in range(3)], 1) if len(L) == 3 else np.tile(np.array(o.location), (len(fr), 1))
    q = np.stack([[Q[j].evaluate(f) for f in fr] for j in range(4)], 1) if len(Q) == 4 else np.tile(np.array(o.rotation_quaternion), (len(fr), 1))
    Rw = np.array([np.array(Quaternion(x).normalized().to_matrix()) for x in q]); Ri = Mw[:3, :3].T
    return (Pw - Mw[:3, 3]) @ Ri.T, np.einsum('ij,njk->nik', Ri, Rw)

def _gap(Pl, Rl, HP, HR):
    """Per frame: the smallest (distance - clearance) between the bee's sample points and her points."""
    B = Pl[:, None] + np.einsum('nij,aj->nai', Rl, _BP); d = np.linalg.norm(B[:, :, None] - HP[:, None], axis=-1) - HR[None, None]
    return d.min(axis=(1, 2))

def _rekey(o, Mw, fn):
    """Rewrite o's location / quaternion keys at frames >= ROW_CLIMB with fn(frames) -> (local P (n,3), local R (n,3,3))."""
    L = _fc(o, 'location'); Q = _fc(o, 'rotation_quaternion')
    kf = np.array([kp.co[0] for kp in L[0].keyframe_points]); sel = np.nonzero(kf >= ROW_CLIMB - .01)[0]
    if not len(sel): return
    P, R = fn(kf[sel]); Pw = P @ Mw[:3, :3].T + Mw[:3, 3]; qs = [quat_of(Mw[:3, :3] @ R_) for R_ in R]
    prev = np.array([Q[j].keyframe_points[sel[0] - 1].co[1] for j in range(4)]) if sel[0] > 0 else None
    for i, ki in enumerate(sel):
        q = np.array(qs[i], float)
        if prev is not None and q @ prev < 0: q = -q
        prev = q
        for j in range(3): kp = L[j].keyframe_points[ki]; kp.co[1] = Pw[i, j]; kp.handle_left[1] = kp.handle_right[1] = Pw[i, j]
        for j in range(4): kp = Q[j].keyframe_points[ki]; kp.co[1] = q[j]; kp.handle_left[1] = kp.handle_right[1] = q[j]
    for fc in list(L.values()) + list(Q.values()): fc.update()

_WALK = []
def _walk_meshes():
    if not _WALK: _WALK.extend(_bee_mesh(f'wpc_climb_walk{i}', bee_walk(i / 8.), 51, 1.0) for i in range(8))
    return _WALK

def _flipbook(o, Mw, w0, w1, fn, NF):
    """While o walks aside (frames w0..w1): hide o (its scale keys at half frames, so motion blur never mixes) and show a walking flipbook on the same path."""
    animate(o, 'scale', np.array([479., w0 - .5, w1 + .5]), np.array([[1.] * 3, [0.] * 3, [1.] * 3]), interp=0)
    fr = np.arange(w0 - 1, min(w1 + 2, NF)); P, R = fn(fr)
    root = obj(None, f'{o.name}_walk'); root.empty_display_size = .004; _place(root, Mw, fr, P, R); root.cycles.use_motion_blur = False
    spd = np.r_[0, np.linalg.norm(np.diff(P, axis=0), axis=1)] + np.r_[0, [math.acos(float(np.clip((np.trace(R[i].T @ R[i - 1]) - 1) / 2, -1, 1))) for i in range(1, len(fr))]] * .003
    ph = np.cumsum(spd / BEE_STRIDE); idx = np.floor(ph * 8).astype(int) % 8; on_ = (fr >= w0) & (fr <= w1)
    for i, me_ in enumerate(_walk_meshes()):
        c = obj(me_, f'{o.name}_walk{i}', parent=root); c.cycles.use_motion_blur = False
        animate(c, 'scale', fr, np.repeat(((idx == i) & on_).astype(float)[:, None], 3, 1), interp=0)

def _climb(Mw, TR, NF):
    """Bees, festoon bees and floor bees in her way up (rows >= 690) walk / swing aside, starting at frame >= 690; burr comb is checked."""
    if NF <= ROW_CLIMB + 2 or 'eye' not in TR: return
    t0 = time.time(); fr = np.arange(ROW_CLIMB, NF); n = len(fr); HP, HR = _her_points(TR, fr); allp = HP.reshape(-1, 3)
    zmin = INFO.get('zmin', {}); moved = []; occ = {}
    faces = {}                                                                                         # face -> [(name, uz at 690, uz at the end)]
    for nm, k, s, isnear in INFO.get('bees', []):
        o = bpy.data.objects.get(nm); P, _ = _eval_obj(o, [ROW_CLIMB, NF - 1], Mw); faces.setdefault((k, s), []).append([nm, P[0][[0, 2]], P[1][[0, 2]]])
    def near(P): return float(np.min(np.linalg.norm(allp[None] - P[:, None], axis=-1))) < .03
    # comb bees and floor bees: walk aside in their plane
    items = [(nm, k, s, isnear, 'comb') for nm, k, s, isnear in INFO.get('bees', [])] + [(nm, None, None, False, 'floor') for nm in INFO.get('floor', [])]
    cands = []
    for nm, k, s, isnear, kind in items:
        o = bpy.data.objects.get(nm); P2, _ = _eval_obj(o, [ROW_CLIMB, NF - 1], Mw)
        if not near(P2): continue
        Pl, Rl = _eval_obj(o, fr, Mw); gp = _gap(Pl, Rl, HP, HR)
        if gp.min() >= CLEAR['gap']: continue
        cands.append((int(np.argmax(gp < CLEAR['gap'])), nm, k, s, isnear, kind, Pl, Rl, gp))
    cands.sort(key=lambda c: c[0])
    th = np.linspace(0, 2 * np.pi, 24, endpoint=False); mags = np.arange(.0015, .040, .0015)
    for ih, nm, k, s, isnear, kind, Pl, Rl, gp in cands:
        o = bpy.data.objects[nm]; fh = int(fr[ih]); a, b = (np.array([1., 0, 0]), np.array([0, 0, 1.])) if kind == 'comb' else (np.array([1., 0, 0]), np.array([0, 1., 0]))
        chk = slice(max(0, ih - 12), n); best = None
        others = [] if kind != 'comb' else [x for x in faces[(k, s)] if x[0] != nm]; O = np.array([x[1] for x in others] + [x[2] for x in others]).reshape(-1, 2)
        for m in mags:
            for t_ in th:
                d = (np.cos(t_) * a + np.sin(t_) * b) * m; Pn = Pl + d; c2 = Pn[-1]
                if kind == 'comb':
                    zf = zmin.get(k, lambda u: np.full(np.shape(u), CZ0))
                    if abs(c2[0]) > CU - .006 or c2[2] > CZ1 - .007 or c2[2] < float(zf(np.array([c2[0]]))[0]) + .005: continue
                    if len(O) and float(np.min(np.linalg.norm(O - c2[[0, 2]], axis=1))) < CLEAR['sep']: continue
                elif abs(c2[0]) > H.INNER_U - .01 or abs(c2[1]) > H.INNER_V - .01: continue
                g2 = _gap(Pn[chk], Rl[chk], HP[chk], HR)
                if g2.min() < CLEAR['gap'] + .0005: continue
                cost = m * (1 + .35 * abs(np.sin(t_))) - .0005 * g2.min()
                if best is None or cost < best[0]: best = (cost, d, m)
            if best is not None and m > best[2] + .003: break
        if best is None: moved.append((nm, fh, None)); continue
        _, D, m = best
        w1 = fh - 3; dur = m / CLEAR['walk'] + 7; w0 = int(max(ROW_CLIMB, round(w1 - dur)))
        late = 0
        if (w1 - w0 - 7) * CLEAR['fast'] < m: w1n = int(math.ceil(w0 + 7 + m / CLEAR['fast'])); late = w1n - w1; w1 = w1n
        w1 = int(min(w1, NF - 1)); w0 = int(min(w0, w1 - 8))
        h0 = Rl[min(max(w0 - ROW_CLIMB, 0), n - 1)][:, 0]; nr = Rl[0][:, 2]; dn = G.unit(D)
        alpha = math.atan2(float(nr @ np.cross(h0, dn)), float(h0 @ dn))
        def fn(f, Pl=Pl, Rl=Rl, D=D, alpha=alpha, w0=w0, w1=w1):
            f = np.asarray(f, float); i = np.clip(np.round(f - ROW_CLIMB).astype(int), 0, n - 1)
            Pb = np.stack([np.interp(f, fr, Pl[:, j]) for j in range(3)], 1); Rb = Rl[i]
            sm = _ss(w0 + 5, w1, f); al = alpha * _ss(w0, w0 + 7, f)
            return Pb + sm[:, None] * D, np.array([G.rot(Rb[q][:, 2], al[q]) @ Rb[q] for q in range(len(f))])
        _rekey(o, Mw, fn); _flipbook(o, Mw, w0, w1, fn, NF)
        Pn, Rn = fn(fr); g3 = _gap(Pn, Rn, HP, HR)
        if kind == 'comb':
            for x in faces[(k, s)]:
                if x[0] == nm: x[1] = Pn[0][[0, 2]]; x[2] = Pn[-1][[0, 2]]
        moved.append((nm, fh, (w0, w1, round(m * 1e3, 1), round(float(g3.min()) * 1e3, 1), late, isnear)))
    # festoon bees: the chain swings aside about its anchor on the bottom bar
    chains = {}
    for nm, nh, c_, A in INFO.get('fest', []): chains.setdefault(nh, []).append((nm, A))
    swung = []
    for nh, lst in chains.items():
        ev = [(nm, A) + _eval_obj(bpy.data.objects[nm], fr, Mw) for nm, A in lst]
        gps = [_gap(Pl, Rl, HP, HR) for _, _, Pl, Rl in ev]; gmin = np.min(gps, axis=0)
        if gmin.min() >= CLEAR['gap']: continue
        ih = int(np.argmax(gmin < CLEAR['gap'])); A = lst[0][1]; c0 = ev[0][2][ih]
        hdir = G.unit(np.array([(c0 - HP[ih, 0])[0], (c0 - HP[ih, 0])[1], 0.])); ax = G.unit(np.cross(hdir, [0, 0, 1.])); best = None
        for ang in np.radians(np.r_[np.arange(4, 46, 3), -np.arange(4, 46, 3)]):
            Rr = G.rot(ax, ang); ok = True; gg = 1.
            for _, _, Pl, Rl in ev:
                Pn = A + (Pl - A) @ Rr.T; Rn = np.einsum('ij,njk->nik', Rr, Rl); g2 = _gap(Pn[max(0, ih - 12):], Rn[max(0, ih - 12):], HP[max(0, ih - 12):], HR); gg = min(gg, g2.min())
                if Pn[:, 2].min() < H.FLOOR_Z + .002: ok = False
            if ok and gg >= CLEAR['gap'] + .0005 and (best is None or abs(ang) < abs(best)): best = ang
        fh = int(fr[ih]); w1 = fh - 3; w0 = int(max(ROW_CLIMB, w1 - 24)); w1 = max(w1, w0 + 10)
        if best is None: swung.append((nh, fh, None)); continue
        for nm, _, Pl, Rl in ev:
            def fn(f, Pl=Pl, Rl=Rl, w0=w0, w1=w1, ang=best):
                f = np.asarray(f, float); i = np.clip(np.round(f - ROW_CLIMB).astype(int), 0, n - 1); a_ = ang * _ss(w0, w1, f)
                Pb = np.stack([np.interp(f, fr, Pl[:, j]) for j in range(3)], 1); Rs = [G.rot(ax, x) for x in a_]
                return np.array([A + Rs[q] @ (Pb[q] - A) for q in range(len(f))]), np.array([Rs[q] @ Rl[i[q]] for q in range(len(f))])
            _rekey(bpy.data.objects[nm], Mw, fn)
        swung.append((nh, fh, (w0, w1, round(math.degrees(best)))))
    # burr comb on frames 4 / 5 (static wax: it can only be reported)
    burr = []
    for k, uc, hw, dep in INFO.get('burr', []):
        q = np.array([np.clip(HP[:, 0, 0], uc - hw, uc + hw), np.full(n, H.FRAME_V[k]), np.clip(HP[:, 0, 2], H.BOTTOM_BAR_Z - dep, H.BOTTOM_BAR_Z)]).T
        burr.append((k, round(uc, 3), round(float(np.min(np.linalg.norm(HP[:, 0] - q, axis=1) - .004)) * 1e3, 1)))
    INFO.update(climb_moved=moved, climb_swung=swung, climb_burr=burr)
    print(f'@@ wpc: climb (rows >= {ROW_CLIMB}): bees walking aside (name, frame she would touch, (walk from, to, mm, clearance left mm, frames late, detailed)): {moved}', flush=True)
    print(f'@@ wpc: climb: festoon chains swinging aside (chain, frame, (from, to, deg)): {swung}; burr comb gaps to her eye (frame, u, mm): {sorted(burr, key=lambda x: x[2])[:3]}; {time.time() - t0:.1f}s', flush=True)

def _climb_late(TR, NF):
    """Keys at frames >= 690 only: the slot glow's dip follows the loaded track; more warm light up the alley while she climbs; the entrance gate re-checked."""
    if NF <= ROW_CLIMB + 2: return
    eyeL = H.to_local(np.asarray(TR['eye'], float))
    o = bpy.data.lights.get('wpc_light_slot'); fc = _fc(o, 'energy').get(0) if o else None
    if fc:
        for kp in fc.keyframe_points:
            f = int(round(kp.co[0]))
            if ROW_CLIMB <= f < NF:
                d = float(np.linalg.norm(eyeL[f] - np.array([.2315, 0., H.FLOOR_Z + .0055]))); kp.co[1] = LIGHT['slot'] * float(_ss(480, 560, f)) * (.08 + .92 * float(_ss(.004, .02, d)))
        fc.update()
    # up the alley: ramp the alley strips (and the climb light) in from 690 as her eye rises above the bottom bars
    rise = lambda f: float(_ss(ROW_CLIMB, ROW_CLIMB + 22, f))
    for nm, gain in CLIMB_LIGHT.items():
        L = bpy.data.lights.get(nm); fc = _fc(L, 'energy').get(0) if L else None
        if not fc: continue
        for kp in fc.keyframe_points:
            f = int(round(kp.co[0]))
            if f >= ROW_CLIMB: kp.co[1] = kp.co[1] * (1 + (gain - 1) * rise(f)); kp.handle_left[1] = kp.handle_right[1] = kp.co[1]
        fc.update()
    # a soft warm fill that climbs with her: in the middle of her alley, a little above her eye (so the two faces 3..8 mm away read: cells, honey, cappings)
    fr = np.arange(ROW_CLIMB - 1, NF); va = np.round(eyeL[fr, 1] / .035) * .035; Mw = _Mw()
    for nm, e_, dz, rad, kv in (('wpc_light_climb', CLIMB_FILL, CLIMB_FILL_DZ, .0025, 0.), ('wpc_light_climb_low', CLIMB_FILL2, .0005, .0012, .15)):   # the low one, ~2 mm off her eye toward the alley middle, lifts what she sees (cell interiors)
        Lc = bpy.data.lights.new(nm, 'POINT'); Lc.shadow_soft_size = rad; Lc.color = (1., .70, .38); Lc.energy = 0.
        try: Lc.use_soft_falloff = True
        except Exception: pass
        oc = obj(Lc, nm); oc.visible_camera = False
        Pl = np.stack([eyeL[fr, 0], va + kv * (eyeL[fr, 1] - va), eyeL[fr, 2] + dz], 1); animate(oc, 'location', fr, Pl @ Mw[:3, :3].T + Mw[:3, 3])
        animate(Lc, 'energy', fr, np.array([e_ * rise(f) for f in fr])[:, None], interp=1)
    # the sheen: a thin strip up the alley on the far side, seen only in glossy reflections (no diffuse light), so the honey right in front of her glistens
    sg = np.sign(eyeL[fr, 1] - va); sg[sg == 0] = 1.; Ls = bpy.data.lights.new('wpc_light_sheen', 'AREA'); Ls.shape = 'RECTANGLE'; Ls.size = .03; Ls.size_y = .004
    Ls.color = (1., .80, .55); Ls.energy = 0.; os_ = obj(Ls, 'wpc_light_sheen'); os_.visible_camera = False; os_.visible_diffuse = False
    os_.visible_transmission = False; os_.visible_volume_scatter = False
    Pl = np.stack([eyeL[fr, 0], va - sg * np.abs(eyeL[fr, 1] - va), eyeL[fr, 2] + .028], 1); Q = []
    for i in range(len(fr)):
        Z = -G.unit(np.array([0., .35 * sg[i], -1.])); X = np.array([1., 0, 0]); Y = np.cross(Z, X); Q.append(quat_of(Mw[:3, :3] @ np.stack([X, Y, Z], 1)))
    drive(os_, fr, Pl @ Mw[:3, :3].T + Mw[:3, 3], np.array(Q)); os_.cycles.use_motion_blur = False
    animate(Ls, 'energy', fr, np.array([CLIMB_SHEEN * rise(f) for f in fr])[:, None], interp=1)
    # entrance bees: any that comes close to her new path (rows >= 690) goes, from the frame >= 690 it is out of view
    eye = np.asarray(TR['eye'], float); Rc = np.array([np.array(Quaternion(q).to_matrix()) for q in TR['quat']]); f2 = np.arange(ROW_CLIMB, NF); late = []
    for o in [o for o in bpy.data.objects if o.name.startswith('entrance_bee') and not o.name.endswith('_wings')]:
        L = _fc(o, 'location'); S = _fc(o, 'scale')
        if len(L) < 3 or len(S) < 3: continue
        P = np.stack([[L[j].evaluate(f) for f in f2] for j in range(3)], 1); sc = np.array([S[0].evaluate(f) for f in f2]); d = np.linalg.norm(P - eye[f2], axis=1)
        bad = (sc > 1e-4) & (d < .06)
        if not bad.any(): continue
        v = P - eye[f2]; cz = -np.einsum('nji,nj->ni', Rc[f2], v)[:, 2] / np.maximum(np.linalg.norm(v, axis=1), 1e-9); out = (cz < math.cos(math.radians(80.))) | (d > 2.)
        a = int(np.nonzero(bad)[0][0])
        while a > 0 and not out[a]: a -= 1
        for j in range(3):
            for kp in S[j].keyframe_points:
                if kp.co[0] >= f2[a] - .01: kp.co[1] = 0.; kp.handle_left[1] = kp.handle_right[1] = 0.
            S[j].update()
        late.append((o.name, int(f2[a]), bool(out[a])))
    print(f'@@ wpc: climb light ramp {CLIMB_LIGHT}; entrance bees gated for rows >= {ROW_CLIMB}: {late}', flush=True)

def _mat_honey_climb():
    """The honey right in front of her on the climb (rows >= 690): brighter amber, glassier, more light through it."""
    m, t = material('wpc_honey_climb')
    if not t: return m
    cr = t.attr('cr', True); ob = t.coord('Object')
    hc = t.ramp(cr, [(0., (.80, .50, .10)), (.5, (.66, .34, .05)), (1., (.46, .18, .025))])
    # The gloss is a lobe of its own, soft and honey-tinted. As a mirror (roughness .015 + a full coat) the honey showed wpc_light_sheen's strip itself:
    # ~7-10 x white with hard edges, clipped paper-white (frames 712-748). The strip and its light on everything else are unchanged.
    nl = t.bump(t.noise(ob, 1400., 2, .5), .000004, .1)
    p = t.n('ShaderNodeBsdfPrincipled', {'Base Color': hc, 'Roughness': .5, 'Specular IOR Level': 0., 'IOR': 1.49, 'Normal': nl})
    tr = t.n('ShaderNodeBsdfTranslucent', {0: t.hsv(hc, .5, 1.2, 1.5)})
    gl = t.n('ShaderNodeBsdfAnisotropic', {'Color': (.42, .26, .12, 1), 'Roughness': .18, 'Normal': nl})
    t.out(t.n('ShaderNodeMixShader', {0: t.n('ShaderNodeFresnel', {'IOR': 1.49, 'Normal': nl}), 1: t.n('ShaderNodeMixShader', {0: .30, 1: p, 2: tr}), 2: gl})); return m

def _climb_cells(Mw, TR, NF):
    """The money shot (rows >= 690): the cells of comb 5's alley face right in front of her hold brimming, glistening honey, a few capped-honey and
    packed-pollen cells. A separate set of contents inside the existing cells, scale 0 until 689.5 (so frames <= 688 never see it)."""
    fc_ = INFO.get('face_cells', {}).get((5, -1))
    if fc_ is None or NF <= ROW_CLIMB + 2: return 0
    u, z, kind = fc_; g = np.random.default_rng(9300 + 800)
    e = H.to_local(np.asarray(TR['eye'], float)[ROW_CLIMB:NF]); uc = float(np.median(e[-30:, 0])) if len(e) >= 30 else .15
    w = _ss(.048, .030, np.abs(u - uc)) * _ss(.395, .402, z) * _ss(.472, .455, z)                     # a soft-edged patch around her way up
    sel = (g.random(len(u)) < w) & (kind != PA) & (kind != CB)
    if not sel.any(): return 0
    d = H.CELL; a0 = d / 2; D = DR; aw = a0 - .00012
    def honey(zh): return _rings([_hexring(aw, zh + .00045), _hexring(aw * .8, zh + .00012), _hexring(aw * .5, zh - .00004)], [0, 0, 0], cen=(0., 0., zh - .00008))
    ac = a0 - .0002; ze = D - .0002; prof = [(1., 0.), (.75, -.6), (.45, -.9), (.2, -1.)]
    cap = _rings([_hexring(ac * f, ze + .00028 * q) for f, q in prof], [0] * 4, cen=(0., 0., ze - .00028))
    zp = D - .0026; rr = np.random.default_rng(9398); rings = [_hexring(aw, zp + .0004), _hexring(aw * .7, zp + .0001), _hexring(aw * .35, zp - .0001)]
    for r in rings[1:]: r[:, 2] += rr.normal(0, .00012, 6)
    mh = _mat_honey_climb(); mats = bpy.data.materials
    tm = [_mk('wpc_climb_honey0', [(honey(D - .0007), mh)], [1]), _mk('wpc_climb_honey1', [(honey(D - .0016), mh)], [1]),
          _mk('wpc_climb_cap', [(cap, mats['wpc_cap_honey'])], [1]), _mk('wpc_climb_pollen', [(_rings(rings, [0, 0, 0], cen=(0., 0., zp - .0001)), mats['wpc_pollen'])], [1])]
    n = int(sel.sum()); q = g.random(n); I = np.where(q < .45, 0, np.where(q < .72, 1, np.where(q < .86, 2, 3)))
    P = np.c_[u[sel], np.full(n, H.FRAME_V[5]), z[sel]]; E = euler_from(np.tile([1., 0., 0.], (n, 1)), np.tile([0., -1., 0.], (n, 1)))
    o = scatter('wpc_climb_cells', tm, P, E, np.ones((n, 3)), I, attrs=dict(age=np.full(n, .5), cr=g.uniform(0., .75, n), pc=g.random(n)))
    o.matrix_world = Matrix(Mw.tolist()); o.cycles.use_motion_blur = False
    animate(o, 'scale', np.array([479., ROW_CLIMB - .5]), np.array([[0.] * 3, [1.] * 3]), interp=0)
    print(f'@@ wpc: climb cells on comb 5 (u {uc - .04:.3f}..{uc + .04:.3f}, z 0.40..0.47), from frame {ROW_CLIMB}: {n} cells = honey {int((I < 2).sum())}, capped {int((I == 2).sum())}, pollen {int((I == 3).sum())}', flush=True)
    return n

CLIMB_LIGHT = dict(wpc_light_alley0=7.0, wpc_light_alley1=2.0, wpc_light_alley2=2.0)
CLIMB_FILL, CLIMB_FILL_DZ, CLIMB_FILL2 = 5e-5, .010, 2.2e-5    # W, m above her eye; W (the fill beside her eye)
CLIMB_SHEEN = .0006                                             # W, glossy-only strip

# ------------------------------------------------------------------------------------------------ her own antennae in the dark
ANT_IN = (598, 612)                                             # frames: the last with the outdoor look, the first fully in the indoor one. While her head goes in under the entrance and the camera moves
                                                                # fastest; with post.py's lift (+1 -> +2.4 stops here) her antennae then darken steadily, as if into the shade, where the old ones turned pale blue-grey
def _antenna_inside(NF):
    """Her antennae hang ~2 mm from the eye, in the strongest light in the picture (the daylight from the slot behind her and the floor strips). At the eye's
    +5 stops inside, even a .045 cuticle, all lobes together (base, gloss, coat, sheen), goes pale. So mats.antenna()'s node tree, in this film only, gets a
    keyed value 0 -> 1 over ANT_IN that takes its reflectance down to a dark, matt brown with a faint warm fuzz at the edge. Value 0 = the material as it was,
    exactly (every frame <= ANT_IN[0]). A shader value is read once per frame, at its centre: the same whatever the order of the frames or the process."""
    m = bpy.data.materials.get('antenna')
    if m is None or NF <= ANT_IN[0]: return
    t = NT(m.node_tree, False); p = [n for n in m.node_tree.nodes if n.bl_idname == 'ShaderNodeBsdfPrincipled'][0]; I = p.inputs
    v = t.n('ShaderNodeValue'); v.name = 'wpc_inside'; k = v.outputs[0]; fr = np.arange(ANT_IN[0], ANT_IN[1] + 1)
    animate(m.node_tree, 'nodes["wpc_inside"].outputs[0].default_value', fr, _ss(ANT_IN[0], ANT_IN[1], fr.astype(float))[:, None])
    def old(nm): s = I[nm]; return s.links[0].from_socket if s.links else (tuple(s.default_value) if hasattr(s.default_value, '__len__') else s.default_value)
    def less(nm, f): t.put(I[nm], t.m('MULTIPLY', old(nm), t.m('SUBTRACT', 1., t.m('MULTIPLY', k, 1. - f))))      # x f inside
    c = old('Base Color'); t.put(I['Base Color'], t.mix(k, c, t.mix(1., c, (.14, .088, .048, 1), 'MULTIPLY')))
    less('Specular IOR Level', .25); less('Coat Weight', 0.); less('Sheen Weight', .45)
    t.put(I['Specular Tint'], t.mix(k, old('Specular Tint'), (1., .62, .35, 1))); t.put(I['Sheen Tint'], t.mix(k, old('Sheen Tint'), (1., .55, .24, 1))); t.put(I['Roughness'], t.m('ADD', old('Roughness'), t.m('MULTIPLY', k, .12)))

# ------------------------------------------------------------------------------------------------ entry point
def build(s):
    import bee_scene as BS
    t0 = time.time(); TR, NF = BS.TR, BS.NF; Mw = _Mw()
    TRF, NFR = _frozen_track(TR, NF)                                                                  # placement: v1 (frames <= 688 frozen)
    nfw = _frames_wood(Mw); t1 = time.time()
    nc = _combs(Mw); t2 = time.time()
    print(f'@@ wpc: {nfw} frame parts; {nc} cells {INFO["cell_kinds"]} (empty, honey, honey low, capped honey, capped brood, pollen, larva, edge) in {t2 - t1:.1f}s', flush=True)
    _comb_bees(Mw, TRF, NFR)
    _guard(Mw, TRF, NFR)
    _guard_hero(Mw)
    _lights(Mw, TRF, NFR)
    _gate_entrance(TRF, NFR)
    _climb(Mw, TR, NF)                                                                                # her climb (loaded track, rows >= 690): keys >= 690 only
    _climb_cells(Mw, TR, NF)
    _climb_late(TR, NF)
    _antenna_inside(NF)
    print(f'@@ wpc: inside built in {time.time() - t0:.1f}s', flush=True)
