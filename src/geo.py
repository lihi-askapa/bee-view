"""Procedural meshes for Bee View, numpy only. A mesh is a dict: v (n,3), f4 (quads), f3 (triangles), uv (n,2) and per-vertex floats
c (random tint), h (position along the part 0..1), k (part kind, read by the shaders). Units: metres unless a template says otherwise."""
import numpy as np
TAU = 2 * np.pi
ATTR = ('c', 'h', 'k')
GOLD = 2.399963229728653

def rng(s): return np.random.default_rng(s)
def unit(a): a = np.asarray(a, float); return a / (np.linalg.norm(a, axis=-1, keepdims=True) + 1e-12)
def ss(a, b, x): t = np.clip((np.asarray(x, float) - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)

def M(v, f4=(), f3=(), uv=None, **a):
    v = np.asarray(v, float).reshape(-1, 3); n = len(v)
    o = dict(v=v, f4=np.asarray(f4, np.int64).reshape(-1, 4), f3=np.asarray(f3, np.int64).reshape(-1, 3), uv=np.zeros((n, 2)) if uv is None else np.asarray(uv, float).reshape(-1, 2))
    for k in ATTR:
        x = np.asarray(a.get(k, 0.), float); o[k] = np.full(n, float(x)) if x.ndim == 0 else np.ascontiguousarray(x).reshape(-1).copy()
        assert len(o[k]) == n, (k, len(o[k]), n)
    return o

def merge(ms):
    ms = [m for m in ms if m is not None and len(m['v'])]; o = 0; out = {k: [] for k in ('v', 'f4', 'f3', 'uv') + ATTR}
    for m in ms:
        out['v'].append(m['v']); out['f4'].append(m['f4'] + o); out['f3'].append(m['f3'] + o); out['uv'].append(m['uv'])
        for k in ATTR: out[k].append(m[k])
        o += len(m['v'])
    if not ms: return M(np.zeros((0, 3)))
    return {k: np.concatenate(x) for k, x in out.items()}

def xf(m, R=None, t=None, s=1.):
    v = m['v'] * s
    if R is not None: v = v @ np.asarray(R).T
    if t is not None: v = v + t
    return dict(m, v=v)

def setk(m, **a):
    m = dict(m)
    for k, x in a.items(): m[k] = np.full(len(m['v']), float(x))
    return m

def grid(n, m, wrap=False, flip=False):
    i = np.arange(n - 1)[:, None]; j = np.arange(m if wrap else m - 1)[None]; a = i * m + j; b = i * m + (j + 1) % m
    q = np.stack([a, b, b + m, a + m], -1) if not flip else np.stack([a, a + m, b + m, b], -1)
    return q.reshape(-1, 4)

def _bc(a, n, m):
    out = {}
    for k, x in a.items():
        x = np.asarray(x, float); out[k] = x if x.ndim == 0 else np.broadcast_to(x, (n, m))
    return out

def sheet(P, uv=None, wrap=False, flip=False, **a):
    n, m = P.shape[:2]
    if uv is None: uv = np.stack(np.meshgrid(np.linspace(0, 1, m), np.linspace(0, 1, n)), -1)
    return M(P.reshape(-1, 3), grid(n, m, wrap, flip), uv=np.asarray(uv).reshape(-1, 2), **_bc(a, n, m))

def ringsheet(P, top=None, bot=None, uv=None, **a):
    """Closed ring rows (n, m, 3), columns counter-clockwise, rows rising: outward normals. Optional apex/bottom points close it."""
    n, m = P.shape[:2]; s = sheet(P, uv, True, **a); V = [s['v']]; F = [s['f3']]; U = [s['uv']]; ex = {k: [s[k]] for k in ATTR}; idx = n * m
    for p, r, rev in ((top, (n - 1) * m + np.arange(m), False), (bot, np.arange(m), True)):
        if p is None: continue
        V.append(np.asarray(p, float)[None]); t = np.stack([r, np.roll(r, -1), np.full(m, idx)], 1); F.append(t[:, [1, 0, 2]] if rev else t); U.append(s['uv'][r].mean(0)[None])
        for k in ATTR: ex[k].append(s[k][r].mean()[None])
        idx += 1
    o = dict(v=np.concatenate(V), f4=s['f4'], f3=np.concatenate(F), uv=np.concatenate(U))
    for k in ATTR: o[k] = np.concatenate(ex[k])
    return o

def revolve(R, Z, th): return np.stack([R * np.cos(th), R * np.sin(th), Z], -1)

def frames(P):
    """Parallel-transport frames along a polyline: tangent, normal, binormal."""
    T = unit(np.gradient(P, axis=0)); N = np.zeros_like(P); u = np.array([0, 0, 1.]) if abs(T[0, 2]) < .9 else np.array([1., 0, 0])
    N[0] = unit(u - T[0] * (T[0] @ u))
    for i in range(1, len(P)): v = N[i - 1] - T[i] * (N[i - 1] @ T[i]); N[i] = v / (np.linalg.norm(v) + 1e-12)
    return T, N, np.cross(T, N)

def tube(P, r, m=8, cap0=False, cap1=False, rmod=None, vlen=True, **a):
    """Tube along polyline P (n,3) with radius r (n,) and optional angular modulation rmod(theta)->factor. uv: u around, v = arc length (m) if vlen."""
    P = np.asarray(P, float); n = len(P); r = np.broadcast_to(np.asarray(r, float), (n,)); T, N, B = frames(P); th = np.linspace(0, TAU, m, endpoint=False)
    f = np.ones(m) if rmod is None else rmod(th); ca, sa = np.cos(th) * f, np.sin(th) * f
    V = P[:, None] + r[:, None, None] * (ca[None, :, None] * N[:, None] + sa[None, :, None] * B[:, None])
    L = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]); L = L if vlen else L / max(L[-1], 1e-12)
    uv = np.stack(np.broadcast_arrays(th[None] / TAU, L[:, None]), -1)
    # columns must run counter-clockwise about T for outward normals: N x B = T, so cos/sin order is right
    return ringsheet(V, top=P[-1] + T[-1] * r[-1] * .6 if cap1 else None, bot=P[0] - T[0] * r[0] * .6 if cap0 else None, uv=uv, **a)

def hermite(P0, T0, P1, T1, n):
    t = np.linspace(0, 1, n)[:, None]; h00 = 2 * t ** 3 - 3 * t * t + 1; h10 = t ** 3 - 2 * t * t + t; h01 = 3 * t * t - 2 * t ** 3; h11 = t ** 3 - t * t
    return h00 * P0 + h10 * T0 + h01 * P1 + h11 * T1

def rot(axis, a):
    x, y, z = unit(axis); c, s = np.cos(a), np.sin(a); C = 1 - c
    return np.array([[c + x * x * C, x * y * C - z * s, x * z * C + y * s], [y * x * C + z * s, c + y * y * C, y * z * C - x * s], [z * x * C - y * s, z * y * C + x * s, c + z * z * C]])

def frame_z(Z, X=None):
    """Rotation matrix whose columns are x, y, z with z = Z."""
    Z = unit(Z); X = np.array([1., 0, 0]) if X is None else np.asarray(X, float)
    if abs(X @ Z) > .95: X = np.array([0, 1., 0])
    X = unit(X - Z * (X @ Z)); return np.stack([X, np.cross(Z, X), Z], 1)

_ico = {}
def icosphere(sub=1):
    if sub in _ico: return _ico[sub]
    p = (1 + 5 ** .5) / 2; v = [(-1, p, 0), (1, p, 0), (-1, -p, 0), (1, -p, 0), (0, -1, p), (0, 1, p), (0, -1, -p), (0, 1, -p), (p, 0, -1), (p, 0, 1), (-p, 0, -1), (-p, 0, 1)]
    f = [(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9), (5, 11, 4), (11, 10, 2), (10, 7, 6), (7, 1, 8), (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9), (4, 9, 5), (2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1)]
    V = [np.array(q, float) / np.linalg.norm(q) for q in v]; F = f
    for _ in range(sub):
        mid = {}; nf = []
        def mp(a, b):
            k = (min(a, b), max(a, b))
            if k not in mid: V.append(unit(V[a] + V[b])); mid[k] = len(V) - 1
            return mid[k]
        for a, b, c in F: ab, bc, ca = mp(a, b), mp(b, c), mp(c, a); nf += [(a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)]
        F = nf
    _ico[sub] = (np.array(V), np.array(F)); return _ico[sub]

def ellipsoid(ctr, ax, r, sub=1, **a):
    """Ellipsoid centred at c with semi-axes r (3,) along the columns of ax (3x3)."""
    V, F = icosphere(sub); return M(ctr + (V * r) @ np.asarray(ax).T, f3=F, uv=V[:, :2] * .5 + .5, **a)

def noise3(P, freq, seed, n=6):
    """Cheap smooth 3-D noise, roughly 0..1: a sum of random plane waves."""
    g = rng(seed); z = 0
    for _ in range(n):
        d = unit(g.normal(0, 1, 3)); f = freq * g.uniform(.6, 1.6); z = z + np.sin(P @ d * f + g.uniform(0, TAU) + 1.2 * np.sin(P @ unit(g.normal(0, 1, 3)) * f * .7))
    return .5 + z / (2.2 * n ** .5)

# =========================================================================== disc florets (unit = floret width; axis +z; the top sits at z ~ 0)
def floret_bud(lod=0, seed=0):
    """Closed tubular disc floret: pentagonal tube, a domed top creased into five valves."""
    m = 28 if lod == 0 else 12; nb, nc = (7, 9) if lod == 0 else (3, 4); th = np.linspace(0, TAU, m, endpoint=False) + rng(seed).uniform(0, 1)
    u = (th - TAU / 10) % (TAU / 5); gro = np.exp(-(np.minimum(u, TAU / 5 - u) / .17) ** 2); pent = 1 + .045 * np.cos(5 * th)
    zb = np.linspace(-2.3, -.30, nb)[:, None]; rb = .47 * (1 + .05 * ss(-1.2, -.3, zb)) * pent
    p = np.linspace(0, 1, nc + 2)[1:-1, None]; a = p * np.pi / 2
    rc = .495 * np.cos(a) ** .8 * pent * (1 - .20 * gro * np.sin(np.pi * p)); zc = -.30 + .30 * np.sin(a) ** 1.3 - .13 * gro * np.sin(np.pi * p) ** .6
    R = np.concatenate([np.broadcast_to(rb, (nb, m)), rc]); Z = np.concatenate([np.broadcast_to(zb, (nb, m)), np.broadcast_to(zc, rc.shape)])
    return ringsheet(revolve(R, Z, th), top=(0, 0, .005), h=np.clip((Z + 2.3) / 2.3, 0, 1), k=0., c=rng(seed).random())

def floret_open(stage, lod=0, seed=0):
    """Open disc floret. stage 0 just opening, 1 shedding pollen (anther tube out), 2 female (stigma lobes curled)."""
    g = rng(seed); m = 40 if lod == 0 else 20; th = np.linspace(0, TAU, m, endpoint=False) + g.uniform(0, 1); lobe = (.5 + .5 * np.cos(5 * (th - th[0]))) ** 1.15
    a0, cu, top = [(.38, 1.0, -.01), (1.0, 1.7, -.12), (1.32, 2.8, -.20)][stage]; Ll = .50; nl = 8 if lod == 0 else 4
    q = np.linspace(0, 1, nl + 1)[1:, None]; ell = q * Ll * np.maximum(lobe, .012)[None]; phi = a0 + cu * ell
    dr = (np.cos(a0) - np.cos(phi)) / cu; dz = (np.sin(phi) - np.sin(a0)) / cu
    zt = top - dz.max(); rthr = .40; nt = 8 if lod == 0 else 3; zr = np.linspace(-2.3, zt, nt)[:, None]; rt = .37 + (rthr - .37) * ss(-1.4, zt, zr)
    cup = .035 * np.sin(np.pi * q) * (1 - lobe[None]) ** 2                                              # lobe edges turn up a little
    R = np.concatenate([np.broadcast_to(rt, (nt, m)), rthr + dr]); Z = np.concatenate([np.broadcast_to(zr, (nt, m)), zt + dz + cup])
    parts = [ringsheet(revolve(R, Z, th), h=np.clip((Z + 2.3) / 2.5, 0, 1), k=0., c=g.random())]
    # anther tube with a five-pointed crown
    ma = 16 if lod == 0 else 8; ta = np.linspace(0, TAU, ma, endpoint=False) + g.uniform(0, 1); za = [-.05, .15, .03][stage]
    zz = np.linspace(-1.2, za, 5 if lod == 0 else 2)[:, None]; crown = .085 * (.5 + .5 * np.cos(5 * ta)) ** 2
    Ra = np.concatenate([np.broadcast_to(.17 + 0 * zz, (len(zz), ma)), (.15 + 0 * ta)[None]]); Za = np.concatenate([np.broadcast_to(zz, (len(zz), ma)), (za + crown)[None]])
    parts.append(ringsheet(revolve(Ra, Za, ta), top=(0, 0, za - .02), h=1., k=1., c=g.random()))
    fr_ = np.linspace(.16, rthr * .98, 3)[:, None]; parts.append(ringsheet(revolve(np.broadcast_to(fr_, (3, m)), np.broadcast_to(zt - .05 + 0 * fr_, (3, m)), th)[::-1], h=.85, k=0., c=g.random()))   # floor of the throat
    if stage >= 1 and lod == 0:
        zs1 = za + [0, .08, .20][stage]; parts.append(tube(np.linspace((0, 0, za - .1), (0, 0, zs1), 4), .036, 6, k=2., h=1.))
        Lb = [0, .10, .24][stage]; ka = [0, 5., 11.][stage]; psi = g.uniform(0, TAU)
        for sgn in (1, -1):
            s = np.linspace(1e-4, Lb, 8); gam = .45 + ka * s; x = (np.cos(.45) - np.cos(gam)) / ka; z = (np.sin(gam) - np.sin(.45)) / ka
            d = np.array([np.cos(psi), np.sin(psi), 0]) * sgn; P = np.array([0, 0, zs1]) + x[:, None] * d + z[:, None] * np.array([0, 0, 1.])
            parts.append(tube(P, np.linspace(.034, .02, 8), 6, cap1=True, k=2., h=1.))
    return merge(parts)

def pollen_grain(): V, F = icosphere(1); return M(V, f3=F, uv=V[:, :2] * .5 + .5, k=0.)

ANTHER_Z = [-.05, .15, .03]

# =========================================================================== daisy (ox-eye)
def petal(L, W, seed, rows=34, cols=14):
    """Ray floret in petal-local coordinates: x outward from the base, y across, z up. Returns the mesh; uv.x across (0..1), uv.y along."""
    g = rng(seed); t = np.linspace(0, 1, rows + 1)[:, None]; s = np.linspace(-1, 1, cols + 1)[None]
    notch = .5 + .5 * np.cos(3 * np.pi * s); e = 1 - .028 * (1 - notch) - .07 * s ** 4 + g.normal(0, .006, s.shape)
    hw = W / 2 * (.30 + .70 * ss(0, .17, t)) * (1 - .12 * ss(.5, .95, t)) * (1 - .22 * ss(.86, 1, t) * s ** 2)
    tt = t * e; y = s * hw * (1 + .04 * np.sin(17 * t + g.uniform(0, 6)))
    zc = -.07 * W * np.exp(-(s / .22) ** 2) * ss(0, .3, t) * (1 - .5 * t) + g.uniform(.02, .10) * W * (s ** 2 - .33) * ss(.0, .25, t)   # midrib groove, slight cup
    zc = zc + .025 * W * np.sin(t * g.uniform(8, 14) + g.uniform(0, 6)) * s ** 3 + .010 * W * np.cos(s * np.pi * 3.5) * ss(.05, .4, t)   # wavy margin, grooves along the veins
    a0, a1, a2 = g.uniform(-.28, -.07), g.uniform(-.25, .20), g.uniform(-.35, .30)
    tw = g.normal(0, .14); n = rows + 1; xs = tt * L
    ang = a0 + a1 * tt + a2 * tt ** 2                                                                             # droop / curl along the length (per column, close enough)
    dx = np.cos(ang); dz = np.sin(ang); ds = np.diff(xs, axis=0, prepend=xs[:1])
    X = np.cumsum(dx * ds, 0); Zl = np.cumsum(dz * ds, 0)
    ca, sa = np.cos(tw * tt), np.sin(tw * tt); Y = y * ca - zc * sa; Z = Zl + y * sa + zc * ca * np.cos(ang)
    P = np.stack([X, Y, Z], -1); uv = np.stack(np.broadcast_arrays((s + 1) / 2, t), -1)
    return sheet(P, uv, flip=True, h=np.broadcast_to(t, P.shape[:2]), k=0., c=g.random())

def lance(L, W, seed, rows=10, cols=4, shape=.7):
    """Small pointed bract/sepal sheet along +x, y across, normal +z."""
    g = rng(seed); t = np.linspace(0, 1, rows + 1)[:, None]; s = np.linspace(-1, 1, cols + 1)[None]
    hw = W / 2 * np.sin(np.pi * np.clip(t, 0, 1) ** shape * .5 + np.pi * .5 * ss(0, .2, t) * 0) ** .9 * (1 - t ** 3) ** .7 + W * .15 * (1 - t)
    P = np.stack(np.broadcast_arrays(t * L, s * hw, .12 * W * s ** 2), -1)
    return sheet(P, np.stack(np.broadcast_arrays((s + 1) / 2, t), -1), flip=True, h=np.broadcast_to(t, P.shape[:2]), c=g.random())

def dome_z(rho, R, dome): return dome * (1 - np.clip(rho / R, 0, 1) ** 2) - dome

def daisy_head(seed, R=.011, dome=.0025, n_pet=21, PL=.024, PW=.0045, N=None, lod=0):
    """Head in head-local coordinates (origin: top of the disc, +z the disc normal).
    Returns dict: florets (pos, Z, scl, idx, ring), pollen (pos, scl), body mesh (receptacle, bracts, petals; k: 0 petal, 1 receptacle, 2 bract)."""
    g = rng(seed); N = N or int(np.pi * R * R / (.00078 ** 2)); k = np.arange(N); rho = R * .975 * np.sqrt((k + .5) / N); ang = k * GOLD + g.normal(0, .015, N)
    x, y = rho * np.cos(ang), rho * np.sin(ang); z = dome_z(rho, R, dome); d = np.sqrt(np.pi * R * R / N)
    nrm = unit(np.stack([2 * dome * rho / R ** 2 * np.cos(ang), 2 * dome * rho / R ** 2 * np.sin(ang), np.ones(N)], 1)); Zf = unit(nrm + g.normal(0, .05, (N, 3)))
    ring = rho / R + g.normal(0, .03, N); st = np.where(ring < .26, 0, np.where(ring < .40, 1, np.where(ring < .78, 2, 3)))     # 0 bud, 1..3 = open stage 0..2
    var = g.integers(0, 2, N); idx = st * 2 + var; scl = d * g.uniform(.95, 1.06, N) * (1 + .10 * np.clip(ring, 0, 1)) * np.where(st == 0, 1.13, 1.06)
    pos = np.stack([x, y, z], 1) - nrm * (.02 * d)
    out = dict(florets=dict(pos=pos, Z=Zf, scl=scl, idx=idx, ring=np.clip(ring, 0, 1.2), d=d))
    # pollen on florets that shed it, a little spilled on the lobes and in the disc
    P, S = [], []
    for i in np.nonzero(st >= 2)[0]:
        stg = st[i] - 1; za = ANTHER_Z[stg]; n = g.poisson(24 if stg == 1 else 7)
        if n == 0: continue
        r = np.abs(g.normal(0, .10, n)); r = np.where(g.random(n) < .25, g.uniform(.25, .65, n), np.minimum(r, .22)); a = g.uniform(0, TAU, n)
        zl = np.where(r < .23, za + .04 + np.abs(g.normal(0, .06, n)), -.13 - .1 * (stg == 2) + g.normal(0, .02, n))
        F = frame_z(Zf[i], g.normal(0, 1, 3)); loc = np.stack([r * np.cos(a), r * np.sin(a), zl], 1) * scl[i]; P.append(pos[i] + loc @ F.T); S.append(g.uniform(.018, .028, n) * 1e-3 * (1 + .9 * (g.random(n) < .06)))
    out['pollen'] = dict(pos=np.concatenate(P) if P else np.zeros((0, 3)), scl=np.concatenate(S) if S else np.zeros(0))
    body = []
    # receptacle under the florets (fills the gaps) and the bowl below
    mr = 64 if lod == 0 else 24; th = np.linspace(0, TAU, mr, endpoint=False); rr = np.linspace(0, 1, 12)[1:, None] * R * .995
    body.append(ringsheet(revolve(np.broadcast_to(rr, (11, mr)), np.broadcast_to(dome_z(rr, R, dome) - .55 * d, (11, mr)), th)[::-1], top=(0, 0, -.55 * d), h=0., k=1., c=.5))
    u = np.linspace(0, 1, 14)[:, None]; zb0 = -dome - .55 * d; bowl_r = .0017 + (R - .0017) * (1 - (1 - u) ** 2.2); bowl_z = zb0 - .0055 * (1 - u) ** 1.3
    body.append(ringsheet(revolve(np.broadcast_to(bowl_r, (14, mr)), np.broadcast_to(bowl_z, (14, mr)), th), h=0., k=1., c=.3))
    # phyllaries: two rows of lance-shaped bracts on the bowl
    br = lambda uu: (.0017 + (R - .0017) * (1 - (1 - uu) ** 2.2), zb0 - .0055 * (1 - uu) ** 1.3)
    nb = 22 if lod == 0 else 12
    for row in range(2):
        for j in range(nb):
            psi = (j + .5 * row) * TAU / nb + g.normal(0, .04); u0, u1 = .05 + .1 * row, min(1.0, 1.0 - .12 * row + g.normal(0, .02)); uu = np.linspace(u0, u1, 10 if lod == 0 else 4)
            r_, z_ = br(uu); C = np.stack([r_ * np.cos(psi), r_ * np.sin(psi), z_], 1); Tg = np.array([-np.sin(psi), np.cos(psi), 0]); tg = unit(np.gradient(C, axis=0)); out_n = unit(np.cross(Tg, tg))
            W = TAU * R / nb * g.uniform(1.0, 1.25) * (1.1 if row else 1); s = np.linspace(-1, 1, 5 if lod == 0 else 3)[None]; t = np.linspace(0, 1, len(uu))[:, None]
            hw = W / 2 * (np.sin(np.pi * np.clip(t, .02, 1) ** .6) ** .6 * (1 - t ** 4)) + W * .05
            flare = (.00025 + .00025 * row + .0007 * t ** 2.5)
            Pb = C[:, None] + Tg * (s * hw)[..., None] + out_n[:, None] * (flare + .0003 * s ** 2)[..., None]
            body.append(sheet(Pb, np.stack(np.broadcast_arrays((s + 1) / 2, t), -1), h=np.broadcast_to(t, Pb.shape[:2]), k=2., c=g.random()))
    # ray florets
    rows, cols = (34, 14) if lod == 0 else (10, 4)
    for j in range(n_pet):
        psi = j * TAU / n_pet + g.normal(0, .045); L_ = PL * g.uniform(.86, 1.08); W_ = PW * g.uniform(.85, 1.12); p = petal(L_, W_, seed * 100 + j, rows, cols)
        rho0 = R * .90; z0 = -dome - .00035 - .00025 * (j % 2) + g.normal(0, .00008); tilt = g.normal(0, .04)
        Rz = rot((0, 0, 1), psi) @ rot((1, 0, 0), tilt); v = p['v'] @ Rz.T + np.array([rho0 * np.cos(psi), rho0 * np.sin(psi), z0]); body.append(dict(setk(p, k=0.), v=v, c=p['c']))
    out['body'] = merge(body); return out

def florets_mesh(head, lod=1, seed=0):
    """Realise a head's florets into one mesh (for the lighter meadow daisies)."""
    T = [floret_bud(lod, seed), floret_bud(lod, seed + 1)] + [floret_open(s, lod, seed + 2 + 2 * s + v) for s in range(3) for v in range(2)]
    f = head['florets']; out = []; g = rng(seed)
    for i in range(len(f['pos'])):
        F = frame_z(f['Z'][i], g.normal(0, 1, 3)); m = T[f['idx'][i]]; out.append(dict(m, v=(m['v'] * f['scl'][i]) @ F.T + f['pos'][i], c=np.full(len(m['v']), f['ring'][i])))
    return merge(out)

def stem(P0, P1, T0, T1, r0, r1, seed, m=14, rows=50, ribs=5, k=3.):
    g = rng(seed); L = np.linalg.norm(P1 - P0); C = hermite(P0, unit(T0) * L * .9, P1, unit(T1) * L * .9, rows)
    C = C + np.stack([np.sin(np.linspace(0, g.uniform(2, 5), rows) + g.uniform(0, 6)), np.cos(np.linspace(0, g.uniform(2, 5), rows) + g.uniform(0, 6)), 0 * C[:, 0]], 1) * L * .006 * np.sin(np.linspace(0, np.pi, rows))[:, None]
    t = np.linspace(0, 1, rows); r = r0 + (r1 - r0) * t
    return tube(C, r, m, rmod=(lambda th: 1 + .07 * np.abs(np.cos(ribs * th / 2 * 2)) ** 3) if ribs else None, k=k, h=t[:, None] * np.ones((1, m)), c=g.random())

def leaf(L, W, seed, kind='lance', rows=22, cols=8, teeth=7, tooth=.22, fold=.22, rise=.6, droop=1.0, k=4.):
    """Leaf along +x (base at the origin), y across, upper face +z. kind: lance (daisy stem leaf), spatula (daisy basal), obovate (clover leaflet), ranunc (lobed)."""
    g = rng(seed); t = np.linspace(0, 1, rows + 1)[:, None]; s = np.linspace(-1, 1, cols + 1)[None]
    if kind == 'lance': hw = W / 2 * np.sin(np.pi * np.clip(t, 0, 1) ** .75) ** .7 + W * .22 * (1 - t) ** 4
    elif kind == 'spatula': p = .45; q = np.clip((t - p) / (1 - p), 0, 1); hw = np.where(t < p, W * .06 * (1 + t), W / 2 * np.sin(np.pi * q ** .55) ** .8 + W * .06)
    elif kind == 'obovate': hw = W / 2 * np.sin(np.pi * np.clip(t, 0, 1) ** .55) ** .75 * (1 - .10 * ss(.9, 1, t))
    else: hw = W / 2 * np.sin(np.pi * np.clip(t, 0, 1) ** .7) ** .8
    if teeth:
        ph = t * teeth + g.uniform(0, 1); saw = (ph % 1) ** 1.6; hw = hw * (1 + tooth * (saw - .5) * ss(.1, .3, t) * (1 - ss(.85, 1, t)))
    x = t * L; y = s * hw; z = fold * np.abs(y) - fold * .4 * hw + .02 * W * np.sin(t * 9 + g.uniform(0, 6)) * s ** 2
    ang = rise - droop * t ** 1.3; ds = np.diff(x, axis=0, prepend=x[:1]); X = np.cumsum(np.cos(ang) * ds, 0) - z * np.sin(ang); Z = np.cumsum(np.sin(ang) * ds, 0) + z * np.cos(ang)
    P = np.stack(np.broadcast_arrays(X, y, Z), -1)
    return sheet(P, np.stack(np.broadcast_arrays((s + 1) / 2, t), -1), flip=True, h=np.broadcast_to(t, P.shape[:2]), k=k, c=g.random())

def place(m, base, xdir, up=(0, 0, 1.)):
    """Put a +x / +z local mesh at base, x along xdir, z as close to up as possible."""
    X = unit(xdir); Z = unit(np.asarray(up, float) - X * (X @ unit(up))); Y = np.cross(Z, X); return dict(m, v=m['v'] @ np.stack([X, Y, Z], 1).T + base)

def daisy_plant(seed, head_c, head_n, lod=0, head_T=None, base=(0, 0, 0), leaves=True, N=None, scale=1.):
    """Whole ox-eye daisy in coordinates relative to its stem base. Returns (head dict, head frame (R, c), stem+leaf mesh)."""
    g = rng(seed); hc = np.asarray(head_c, float) - np.asarray(base, float); hn = unit(head_n); R = .011 * scale; dome = .0025 * scale
    head = daisy_head(seed, R, dome, 21, .024 * scale * g.uniform(.92, 1.06), .0045 * scale, N, lod)
    Fh = frame_z(hn, head_T if head_T is not None else g.normal(0, 1, 3))
    top = hc + hn * (-dome - .55 * .00078 - .0055); r1 = .0016 * scale
    st = stem(np.zeros(3), top, np.array([g.normal(0, .12), g.normal(0, .12), 1.]), hn, r1 * 1.35, r1, seed + 1, 14 if lod == 0 else 7, 60 if lod == 0 else 20, 5 if lod == 0 else 0)
    parts = [st]
    if leaves:
        C = st['v'].reshape(-1, 14 if lod == 0 else 7, 3).mean(1)
        for j, tt in enumerate((.18, .33, .5)[:2 + (lod == 0)]):
            i = int(tt * (len(C) - 1)); az = g.uniform(0, TAU); d = unit(np.array([np.cos(az), np.sin(az), .9])); Ll = g.uniform(.03, .05) * (1.2 - tt)
            lf = leaf(Ll, Ll * g.uniform(.18, .26), seed * 7 + j, 'lance', 18 if lod == 0 else 8, 6 if lod == 0 else 3, g.integers(5, 9), .28, rise=.0, droop=g.uniform(.3, .9))
            parts.append(place(lf, C[i] + d * .001, d))
        for j in range(g.integers(3, 6) if lod == 0 else 3):
            az = g.uniform(0, TAU); Ll = g.uniform(.06, .10); lf = leaf(Ll, Ll * .28, seed * 11 + j, 'spatula', 20 if lod == 0 else 8, 6 if lod == 0 else 3, 7, .22, rise=g.uniform(.5, 1.0), droop=g.uniform(.8, 1.5))
            parts.append(place(lf, np.array([0, 0, .004]), (np.cos(az), np.sin(az), 0)))
    return head, (Fh, hc), merge(parts)

# =========================================================================== grass
def blade(g, L, w, lean, az, droop, twist, rows, base, kind, tint):
    s = np.linspace(0, 1, rows + 1); ang = lean + droop * s ** 1.5; ds = L / rows; d = np.array([np.cos(az), np.sin(az), 0])
    hor = np.concatenate([[0], np.cumsum(np.sin(ang[:-1]) * ds)]); ver = np.concatenate([[0], np.cumsum(np.cos(ang[:-1]) * ds)])
    C = base + hor[:, None] * d + ver[:, None] * np.array([0, 0, 1.]); T = np.sin(ang)[:, None] * d + np.cos(ang)[:, None] * np.array([0, 0, 1.])
    B0 = np.array([-np.sin(az), np.cos(az), 0]); tw = twist * s; Nn0 = np.cross(B0, T)
    B = B0 * np.cos(tw)[:, None] + Nn0 * np.sin(tw)[:, None]; Nn = np.cross(B, T)
    wv = w * (.6 + .4 * ss(0, .06, s)) * np.clip((1 - s) / .28, 0, 1) ** .75; fold = .22
    V = np.stack([C - B * wv[:, None] / 2 - Nn * (fold * wv / 2)[:, None], C, C + B * wv[:, None] / 2 - Nn * (fold * wv / 2)[:, None]], 1)
    uv = np.stack(np.broadcast_arrays(np.array([0, .5, 1.])[None], s[:, None]), -1)
    return sheet(V, uv, h=s[:, None] * np.ones((1, 3)), k=kind, c=tint)

def seed_head(g, H, kind, base=np.zeros(3)):
    """Grass flowering stem: culm + spike (timothy-like) or panicle (meadow-grass-like). k: 2 culm, 3 head."""
    lean = g.uniform(.03, .18); az = g.uniform(0, TAU); d = np.array([np.cos(az), np.sin(az), 0]); n = 16; t = np.linspace(0, 1, n)
    C = base + (np.sin(lean * t ** 1.3) * H)[:, None] * d + (t * H * np.cos(lean))[:, None] * np.array([0, 0, 1.]); parts = [tube(C, np.linspace(.0010, .0006, n), 5, k=2., h=t[:, None] * np.ones((1, 5)), c=g.random())]
    top = C[-1]; ax = unit(C[-1] - C[-2]); tint = g.random()
    if kind == 'spike':
        Ls = g.uniform(.035, .075); q = np.linspace(0, 1, 26); P = top + ax * (q * Ls)[:, None]; r = .0032 * np.sin(np.pi * np.clip(q * .92 + .05, 0, 1)) ** .5 * g.uniform(.8, 1.15)
        parts.append(tube(P, r, 10, cap1=True, rmod=lambda th: 1 + .10 * np.sin(7 * th) ** 2, k=3., h=1., c=tint))
    else:
        Fz = frame_z(ax)
        for wl in range(5):
            z = -.075 * (wl / 4) ** 1.1; p0 = top + ax * z; nbr = 2 + (wl > 1) * g.integers(1, 3)
            for b in range(nbr):
                psi = g.uniform(0, TAU); el = g.uniform(.45, .9); Lb = g.uniform(.012, .035) * (1 + wl * .35); dirb = Fz @ np.array([np.sin(el) * np.cos(psi), np.sin(el) * np.sin(psi), np.cos(el)])
                tb = np.linspace(0, 1, 6); Pb = p0 + dirb * (tb * Lb)[:, None] - np.array([0, 0, 1.]) * (.25 * Lb * tb ** 2)[:, None]; parts.append(tube(Pb, .00028, 4, k=2., h=1., c=tint))
                for sp in range(g.integers(2, 5)):
                    q = g.uniform(.4, 1.0); c = Pb[int(q * 5)]; ax2 = unit(dirb + g.normal(0, .3, 3)); parts.append(ellipsoid(c + ax2 * .002, frame_z(ax2), np.array([.0011, .0008, .0028]) * g.uniform(.8, 1.2), 0, k=3., h=1., c=tint))
    return merge(parts)

def grass_clump(seed, n=30, H=.40, spread=.014, rows=12, dead=.12, heads=0, head_kind='spike', lean=(.05, .45), droop=(.3, 1.4), width=(.0025, .0055)):
    g = rng(seed); parts = []
    for i in range(n):
        L = H * g.uniform(.35, 1.0) ** .6; w = g.uniform(*width) * (.7 + .5 * L / H); a = g.uniform(0, TAU); r = spread * np.sqrt(g.random())
        base = np.array([r * np.cos(a), r * np.sin(a), -.01]); kind = 1. if g.random() < dead else 0.
        parts.append(blade(g, L + .01, w, g.uniform(*lean), g.uniform(0, TAU), g.uniform(*droop) * (L / H) ** .7, g.normal(0, .9), rows, base, kind, g.random()))
    for i in range(heads): parts.append(seed_head(g, H * g.uniform(1.15, 1.75), head_kind, np.array([g.normal(0, spread * .5), g.normal(0, spread * .5), -.01])))
    return merge(parts)

# =========================================================================== clover, buttercup
def clover_head(g, R, n, red=False):
    """Globular head of small pea flowers around the origin; k: 5 flower."""
    parts = []
    for i in range(n):
        z = 1 - 2 * (i + .5) / n; a = i * GOLD; r = np.sqrt(1 - z * z); d = np.array([r * np.cos(a), r * np.sin(a), z * (1.15 if red else 1)]); d = unit(d)
        age = ss(.4, -.6, d[2]) if not red else 0.; d2 = unit(d + np.array([0, 0, -1.4 * age])) if not red else d
        L = R * g.uniform(.75, 1.0); q = np.linspace(0, 1, 5); P = (q * L)[:, None] * d2; parts.append(tube(P, R * np.array([.05, .07, .09, .11, .02]) * (1.2 if red else 1), 5, k=5., h=q[:, None] * np.ones((1, 5)), c=age + .01 * g.random()))
    return merge(parts)

def clover_plant(seed, red=False):
    """White (or red) clover: trifoliate leaves on petioles and a flower head on a stalk. k: 4 leaf, 3 stalk, 5 flower."""
    g = rng(seed); parts = []; nl = g.integers(4, 9) if not red else g.integers(3, 6)
    for i in range(nl):
        az = g.uniform(0, TAU); Hp = g.uniform(.04, .12) * (1.6 if red else 1); d = np.array([np.cos(az), np.sin(az), 0]); t = np.linspace(0, 1, 10)
        P = (t * Hp * .5)[:, None] * d + (np.sin(t * np.pi / 2) * Hp)[:, None] * np.array([0, 0, 1.]); parts.append(tube(P, .0006, 5, k=3., h=t[:, None] * np.ones((1, 5)), c=g.random()))
        top = P[-1]; rot0 = g.uniform(0, TAU); Lf = g.uniform(.009, .014) * (1.5 if red else 1)
        for j in range(3):
            a = rot0 + j * TAU / 3; lf = leaf(Lf, Lf * (.75 if not red else .5), seed * 31 + i * 3 + j, 'obovate', 8, 6, 0, 0, .15, rise=g.uniform(-.1, .25), droop=.25, k=4.)
            parts.append(place(lf, top, (np.cos(a), np.sin(a), g.uniform(-.1, .2))))
    for i in range(g.integers(1, 3)):
        az = g.uniform(0, TAU); Hs = g.uniform(.10, .18) * (1.8 if red else 1); t = np.linspace(0, 1, 12); d = np.array([np.cos(az), np.sin(az), 0])
        P = (np.sin(t * 1.2) * Hs * .25)[:, None] * d + (t * Hs)[:, None] * np.array([0, 0, 1.]); parts.append(tube(P, .0007 * (1.4 if red else 1), 5, k=3., h=t[:, None] * np.ones((1, 5)), c=g.random()))
        R = .009 if not red else .012; hd = clover_head(g, R, 46 if not red else 60, red); parts.append(dict(hd, v=hd['v'] + P[-1] + np.array([0, 0, R * .55])))
        if red:
            for j in range(2): a = az + j * np.pi + .4; lf = leaf(.02, .009, seed * 5 + j, 'lance', 8, 4, 0, 0, .1, rise=.3, droop=.4, k=4.); parts.append(place(lf, P[-1], (np.cos(a), np.sin(a), .1)))
    return merge(parts)

def buttercup_flower(g, R=.011):
    """Cup of 5 glossy petals + stamens + carpels at the origin facing +z. k: 6 petal, 7 centre, 4 sepal."""
    parts = []
    for j in range(5):
        a = j * TAU / 5 + g.normal(0, .06); L = R * g.uniform(.95, 1.08); t = np.linspace(0, 1, 9)[:, None]; s = np.linspace(-1, 1, 8)[None]
        hw = L * .5 * np.sin(np.pi * np.clip(t, 0, 1) ** .45) ** .7 * (1 - .15 * ss(.85, 1, t) * s ** 2); x = t * L; y = s * hw; cup = .12 * L * s ** 2
        el = .72 - .25 * t; X = np.cumsum(np.cos(el) * np.diff(x, axis=0, prepend=x[:1]), 0) - cup * np.sin(el); Z = np.cumsum(np.sin(el) * np.diff(x, axis=0, prepend=x[:1]), 0) + cup * np.cos(el)
        P = np.stack(np.broadcast_arrays(X + R * .12, y, Z), -1) @ rot((0, 0, 1), a).T; parts.append(sheet(P, np.stack(np.broadcast_arrays((s + 1) / 2, t), -1), flip=True, h=np.broadcast_to(t, P.shape[:2]), k=6., c=g.random()))
        sp = lance(R * .55, R * .35, int(g.integers(0, 1 << 30)), 5, 3); sp = xf(sp, rot((0, 0, 1), a + np.pi / 5) @ rot((0, 1, 0), -.3), np.array([0, 0, -.001])); parts.append(setk(sp, k=4.))
    for i in range(40):
        a = i * GOLD; r = R * (.10 + .13 * np.sqrt((i + .5) / 40)); b = np.array([r * np.cos(a), r * np.sin(a), 0]); d = unit(b / max(r, 1e-6) * .7 + np.array([0, 0, 1.]))
        parts.append(tube(np.array([b, b + d * R * .22]), R * .012, 4, cap1=True, k=7., h=1., c=.8 + .2 * g.random()))
    parts.append(ellipsoid(np.array([0, 0, R * .05]), np.eye(3), np.array([R * .1, R * .1, R * .1]), 1, k=7., h=0., c=0.))
    return merge(parts)

def buttercup_plant(seed):
    g = rng(seed); parts = []; H = g.uniform(.32, .60); t = np.linspace(0, 1, 24); az = g.uniform(0, TAU); d = np.array([np.cos(az), np.sin(az), 0])
    C = (np.sin(t * 1.4) * H * g.uniform(.03, .10))[:, None] * d + (t * H)[:, None] * np.array([0, 0, 1.]); parts.append(tube(C, np.linspace(.0013, .0008, 24), 6, k=3., h=t[:, None] * np.ones((1, 6)), c=g.random()))
    tips = [(C[-1], unit(C[-1] - C[-3]))]
    for b in range(g.integers(1, 3)):
        i = int(g.uniform(.55, .8) * 23); a = g.uniform(0, TAU); db = unit(np.array([np.cos(a), np.sin(a), 1.4])); Lb = H * g.uniform(.2, .35); tb = np.linspace(0, 1, 10)
        Pb = C[i] + (tb * Lb)[:, None] * db + np.array([0, 0, 1.]) * (Lb * .3 * tb ** 2)[:, None]; parts.append(tube(Pb, .0008, 5, k=3., h=tb[:, None] * np.ones((1, 5)), c=g.random())); tips.append((Pb[-1], unit(Pb[-1] - Pb[-3])))
        if g.random() < .7: lf = leaf(.03, .006, seed * 3 + b, 'lance', 8, 4, 0, 0, .1, rise=.4, droop=.6); parts.append(place(lf, C[i], (np.cos(a + 1), np.sin(a + 1), .4)))
    for j, (p, ax) in enumerate(tips):
        if j > 0 and g.random() < .3: parts.append(ellipsoid(p + ax * .003, frame_z(ax), np.array([.003, .003, .0035]), 1, k=4., h=1., c=g.random())); continue
        fl = buttercup_flower(g, .010 * g.uniform(.85, 1.15)); F = frame_z(unit(ax + np.array([g.normal(0, .3), g.normal(0, .3), .3]))); parts.append(dict(fl, v=fl['v'] @ F.T + p + ax * .001))
    for j in range(g.integers(3, 6)):
        a = g.uniform(0, TAU); lf = leaf(g.uniform(.03, .05), .025, seed * 13 + j, 'ranunc', 10, 7, 5, .55, .1, rise=.6, droop=1.2); parts.append(place(lf, np.array([0, 0, .01]), (np.cos(a), np.sin(a), 0)))
    return merge(parts)

# =========================================================================== far: woodland edge and hedgerows (seen from 90-450 m)
def _clumps(g, seed, C, R, sub=1, amp=.5):
    """Leaf clumps: one small noisy icosphere per centre."""
    V0, F0 = icosphere(sub); out = []
    for i, (c, r) in enumerate(zip(C, R)):
        P = c + V0 * r; disp = 1 + amp * (noise3(P, 2.4 / r, seed * 17 + i, 4) - .5) + .25 * (noise3(P, 7. / r, seed * 23 + i, 3) - .5)
        out.append(M(c + V0 * (r * disp)[:, None], f3=F0, uv=V0[:, :2] * .5 + .5, k=0., c=g.random()))
    return out
def far_tree(seed, H, Wd, kind=0):
    """A broad-leaved tree for the distant woodland edge: many small noisy leaf clumps in a lop-sided, lumpy crown envelope (ragged outline with sky holes
    near the edge) over a dense core, on a trunk that shows below the crown. kind 0 broad (oak/ash), 1 narrow and tall (poplar), 2 open and ragged."""
    g = rng(seed); base = H * (g.uniform(.24, .40) if kind != 1 else g.uniform(.08, .16)); zc, rz, rx = (base + H) / 2, (H - base) / 2, Wd / 2
    n = (120, 80, 70)[kind]; lean = g.normal(0, .07, 2) * Wd
    D = unit(g.normal(0, 1, (n, 3))); D[:, 2] = np.maximum(D[:, 2], -.7)
    env = .78 + .44 * noise3(D, 1.7, seed * 7, 5)                                       # the crown outline: irregular bulges and bites, no spikes
    if kind == 2: env *= np.where(g.random(n) < .2, g.uniform(.55, .85, n), 1.)          # open crown: some clumps fall back, leaving holes
    C = np.array([0, 0, zc]) + D * np.array([rx, rx, rz]) * (g.uniform(.35, 1., n) ** .4 * env)[:, None]
    C[:, :2] += lean[None] * ((C[:, 2] - base) / (H - base))[:, None]
    R = Wd * (g.uniform(.10, .17, n) if kind == 1 else g.uniform(.06, .12, n)); C[:, 2] = np.maximum(C[:, 2], base + R * .6)
    parts = _clumps(g, seed, C, R)
    parts.append(ellipsoid(np.array([lean[0] * .5, lean[1] * .5, zc]), np.eye(3), np.array([rx, rx, rz]) * .62, 2, k=0., c=.5))     # dense core: not see-through in the middle
    parts.append(tube(np.array([[0, 0, -1.5], [lean[0] * .3, lean[1] * .3, base + rz * .5]]), np.array([Wd * .045, Wd * .03]), 6, k=1.))
    m = merge(parts); m['h'] = np.clip(m['v'][:, 2] / H, 0, 1); return m
def hedge(seed, L, H, Wd):
    """A field hedgerow L long (along x): a ragged strip of shrub clumps whose height wanders, with the odd gap and taller bush."""
    g = rng(seed); n = int(L * H * 2.2); x = g.uniform(-L / 2, L / 2, n); X = np.stack([x, np.zeros(n), np.zeros(n)], 1)
    top = H * (.55 + .8 * noise3(X * .12, 1., seed, 4)); keep = noise3(X * .07, 1., seed + 3, 4) > .28
    z = g.uniform(.1, 1., n) ** .6 * top; r = H * g.uniform(.14, .28, n); y = g.normal(0, Wd * .2, n)
    m = merge(_clumps(g, seed, np.stack([x, y, z], 1)[keep], r[keep])); m['h'] = np.clip(m['v'][:, 2] / H, 0, 1); return m

# =========================================================================== long film only (BEE_SEG=new): the hive, its lawn, the entrance bees.
# Nothing above this line uses these, so the 6 s film's meshes are unchanged.
BOX_ATTR = ('lx', 'ly', 'lz', 'hx', 'hy', 'hz', 'p')      # box-local position and half sizes (edge wear, grain), p = 1 inside a hand-hold
XATTR = ATTR + BOX_ATTR

def merge_x(ms, keys=XATTR):
    """merge() for meshes with extra per-vertex floats (a missing key is filled with 0)."""
    ms = [m for m in ms if m is not None and len(m['v'])]; o = 0; out = {k: [] for k in ('v', 'f4', 'f3', 'uv') + tuple(keys)}
    for m in ms:
        n = len(m['v']); out['v'].append(m['v']); out['f4'].append(m['f4'] + o); out['f3'].append(m['f3'] + o); out['uv'].append(m['uv'])
        for k in keys: out[k].append(np.asarray(m[k], float).reshape(-1) if k in m else np.zeros(n))
        o += n
    return {k: np.concatenate(x) for k, x in out.items()}

def xf_x(m, R=None, t=None):
    """Move a mesh (rotation R, then translation t); the box-local attributes stay as they are."""
    v = m['v'] if R is None else m['v'] @ np.asarray(R).T
    return dict(m, v=v if t is None else v + np.asarray(t, float))

def rot_z(a): c, s = np.cos(a), np.sin(a); return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.]])

def bevel_box(size, b=.003, n=2, pockets=(), c=0., k=0.):
    """Closed box centred at the origin with rounded edges of radius b (2n segments per edge), built directly (no Bevel modifier, so motion blur is safe).
    size: full lengths (x, y, z). pockets: hand-hold recesses cut into the side faces, each (axis 0|1, sign +1|-1, centre along the face, centre z, width, height, depth);
    the back of a pocket is raised (the cut runs in and up, like a real dado hand-hold). Flat faces keep flat shading under smooth shading (a guard row next to every bevel).
    Per vertex: c, k as given, h = height 0..1, lx ly lz = box-local position, hx hy hz = half sizes, p = 0 outside / 1 at the back of a pocket."""
    h = np.abs(np.asarray(size, float)) / 2; b = float(min(b, h.min() * .45)); gd = b * .2; t = np.tan(np.linspace(0, np.pi / 4, n + 1))
    cuts = [[], [], []]
    for a, sg, cu, cz, wu, wz, dep in pockets: cuts[1 - a] += [cu - wu / 2, cu + wu / 2]; cuts[2] += [cz - wz / 2, cz + wz / 2]
    L = []
    for a in range(3):
        side = np.concatenate([h[a] - b + b * t, [h[a] - b - gd]]); L.append(np.unique(np.round(np.concatenate([side, -side, np.asarray(cuts[a], float)]), 12)))
    FACES = (((0, 1), (1, 2)), ((0, -1), (2, 1)), ((1, 1), (2, 0)), ((1, -1), (0, 2)), ((2, 1), (0, 1)), ((2, -1), (1, 0)))
    Q, F4, face_of = [], [], {}
    for (a, sg), (ua, va) in FACES:
        qu, qv = L[ua], L[va]; Vv, Uu = np.meshgrid(qv, qu, indexing='ij'); P = np.zeros(Vv.shape + (3,)); P[..., a] = sg * h[a]; P[..., ua] = Uu; P[..., va] = Vv
        nr, nc = Vv.shape; base = sum(len(q) for q in Q); Q.append(P.reshape(-1, 3))
        i, j = np.meshgrid(np.arange(nr - 1), np.arange(nc - 1), indexing='ij'); i, j = i.ravel(), j.ravel(); a0 = base + i * nc + j
        quads = np.stack([a0, a0 + 1, a0 + nc + 1, a0 + nc], 1); cen = (P[i, j] + P[i + 1, j + 1]) / 2
        face_of[(a, sg)] = (len(F4), quads, cen, ua, va); F4.append(quads)
    Q = np.concatenate(Q); F4 = list(F4)
    key = np.round(Q * 1e9).astype(np.int64); uq, inv = np.unique(key, axis=0, return_inverse=True); inv = inv.reshape(-1)
    Qw = np.zeros((len(uq), 3)); Qw[inv] = Q
    inner = np.clip(Qw, -(h - b), h - b); d = Qw - inner; V = inner + b * d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-15)
    P_ = np.zeros(len(V)); extra_v, extra_q = [], []
    lut = {tuple(kk): ii for ii, kk in enumerate(uq)}
    def vid(p): return lut[tuple(np.round(np.asarray(p) * 1e9).astype(np.int64))]
    for a, sg, cu, cz, wu, wz, dep in pockets:
        fi, quads, cen, ua, va = face_of[(a, sg)]; ha = 1 - a
        inside = (np.abs(cen[:, ha] - cu) < wu / 2) & (np.abs(cen[:, 2] - cz) < wz / 2); F4[fi] = F4[fi][~inside]
        uu = (cu - wu / 2, cu + wu / 2) if ua == ha else (cz - wz / 2, cz + wz / 2); vv = (cu - wu / 2, cu + wu / 2) if va == ha else (cz - wz / 2, cz + wz / 2)
        rim = []
        for (iu, iv) in ((0, 0), (1, 0), (1, 1), (0, 1)):                       # counter-clockwise about the outward normal
            p = np.zeros(3); p[a] = sg * h[a]; p[ua] = uu[iu]; p[va] = vv[iv]; rim.append(p)
        nrm = np.zeros(3); nrm[a] = sg; ids = [vid(p) for p in rim]; back = []
        for p in rim:
            q = p - nrm * dep; q[ha] = cu + (q[ha] - cu) * .9; q[2] = q[2] + .3 * wz; back.append(len(V) + sum(len(x) for x in extra_v)); extra_v.append(q[None])
        for m_ in range(4): extra_q.append([ids[m_], ids[(m_ + 1) % 4], back[(m_ + 1) % 4], back[m_]])
        extra_q.append(back)
    if extra_v: V = np.concatenate([V] + extra_v); P_ = np.concatenate([P_, np.ones(sum(len(x) for x in extra_v))])
    f4 = np.concatenate([inv[q] for q in F4] + ([np.asarray(extra_q, np.int64)] if extra_q else []))
    n_ = len(V); o = dict(v=V, f4=f4, f3=np.zeros((0, 3), np.int64), uv=np.zeros((n_, 2)), c=np.full(n_, float(c)), k=np.full(n_, float(k)), h=np.clip((V[:, 2] + h[2]) / (2 * h[2]), 0, 1),
                          lx=V[:, 0].copy(), ly=V[:, 1].copy(), lz=V[:, 2].copy(), hx=np.full(n_, h[0]), hy=np.full(n_, h[1]), hz=np.full(n_, h[2]), p=P_)
    return o

def cut_blade(g, L, w, lean, az, droop, twist, rows, kind, tint):
    """A mown grass blade: like blade(), but cut off square at the top (a lawn after the mower), so the tip stays wide."""
    s = np.linspace(0, 1, rows + 1); ang = lean + droop * s ** 1.5; ds = L / rows; d = np.array([np.cos(az), np.sin(az), 0])
    hor = np.concatenate([[0], np.cumsum(np.sin(ang[:-1]) * ds)]); ver = np.concatenate([[0], np.cumsum(np.cos(ang[:-1]) * ds)])
    C = hor[:, None] * d + ver[:, None] * np.array([0, 0, 1.]) - np.array([0, 0, .006]); T = np.sin(ang)[:, None] * d + np.cos(ang)[:, None] * np.array([0, 0, 1.])
    B0 = np.array([-np.sin(az), np.cos(az), 0]); tw = twist * s; Nn0 = np.cross(B0, T); B = B0 * np.cos(tw)[:, None] + Nn0 * np.sin(tw)[:, None]; Nn = np.cross(B, T)
    wv = w * (.6 + .4 * ss(0, .08, s)) * (1 - .2 * ss(.8, 1, s)); fold = .25
    V = np.stack([C - B * wv[:, None] / 2 - Nn * (fold * wv / 2)[:, None], C, C + B * wv[:, None] / 2 - Nn * (fold * wv / 2)[:, None]], 1)
    return sheet(V, np.stack(np.broadcast_arrays(np.array([0, .5, 1.])[None], s[:, None]), -1), h=s[:, None] * np.ones((1, 3)), k=kind, c=tint)

def lawn_clump(seed, n=60, H=.065, spread=.045, dead=.06):
    """A tuft of mown lawn grass (blades H tall at most, cut square)."""
    g = rng(seed); parts = []
    for i in range(n):
        L = H * g.uniform(.55, 1.0); w = g.uniform(.0018, .0035); a = g.uniform(0, TAU); r = spread * np.sqrt(g.random()); kind = 1. if g.random() < dead else 0.
        b = cut_blade(g, L + .006, w, g.uniform(.05, .55), g.uniform(0, TAU), g.uniform(.05, .45), g.normal(0, .7), 4, kind, g.random())
        parts.append(dict(b, v=b['v'] + np.array([r * np.cos(a), r * np.sin(a), 0])))
    return merge(parts)

def disc_sheet(R, nr=10):
    """Flat irregular disc in the xy plane: R = radius per angle (na,), counter-clockwise from +x. h = r / R (0 centre .. 1 rim)."""
    R = np.asarray(R, float); na = len(R); th = np.linspace(0, TAU, na, endpoint=False); q = np.linspace(0, 1, nr + 1)[1:, None]
    P = np.stack([q * R[None] * np.cos(th)[None], q * R[None] * np.sin(th)[None], 0 * q * R[None]], -1)[:, ::-1]      # columns clockwise: faces +z
    return ringsheet(np.ascontiguousarray(P), bot=(0., 0., 0.), h=np.broadcast_to(q, (nr, na)), uv=np.stack([P[..., 0], P[..., 1]], -1))

def small_bee(seed=0):
    """A worker honeybee in flight, 12 mm long, seen from 0.2-3 m (a few pixels): head, thorax and banded abdomen (k 0/1/2, h = 0..1 along the abdomen)
    and the blur of the two beating wings as translucent fans (k 3, h = position in the stroke 0..1, c = r / span). Body axis +x (head forward), z up."""
    g = rng(seed); mm = .001; parts = []
    parts.append(ellipsoid(np.array([4.3, 0, .2]) * mm, rot((0, 1, 0), .25), np.array([1.3, 1.9, 1.8]) * mm, 2, k=0., h=0., c=g.random()))
    parts.append(ellipsoid(np.array([1.6, 0, .4]) * mm, np.eye(3), np.array([2.0, 1.95, 1.9]) * mm, 2, k=1., h=0., c=g.random()))
    ab = ellipsoid(np.array([0, 0, 0.]), np.eye(3), np.array([3.6, 2.15, 1.95]) * mm, 2, k=2., c=g.random())
    ab['h'] = np.clip((3.6 * mm - ab['v'][:, 0]) / (7.2 * mm), 0, 1); R = rot((0, 1, 0), .28); parts.append(dict(ab, v=ab['v'] @ R.T + np.array([-2.9, 0, -.5]) * mm))
    for sg in (-1, 1):
        rr = np.linspace(.9, 9.0, 5)[:, None] * mm; ph = np.linspace(np.radians(-35), np.radians(62), 11)[None]; root = np.array([1.4, sg * 1.3, 1.6]) * mm
        P = root + np.stack([-rr * np.sin(ph) * np.ones_like(ph), sg * rr * np.cos(ph) * np.ones_like(rr), .25 * rr * np.cos(ph)], -1)
        m = sheet(P, np.stack(np.broadcast_arrays((ph - ph.min()) / np.ptp(ph), rr / rr.max()), -1), flip=sg < 0, k=3., h=np.broadcast_to((ph - ph.min()) / np.ptp(ph), P.shape[:2]), c=np.broadcast_to(rr / rr.max(), P.shape[:2]))
        parts.append(m)
    return merge(parts[:3]), merge(parts[3:])                                      # body, wing blur
