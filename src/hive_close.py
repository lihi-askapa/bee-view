"""Part 3 (BEE_SEG=hive), WP-B: the entrance close up and the opened lower box (world_hive.py). Called once from Bee.__init__ after extras(),
before hive_inside.build() and before MT.haze() (so every material made here gets the air like the rest).
  1. hive_cav (the near-black block under box 0) is removed.
  2. Box 0 (inside the merged mesh hive_paint) loses its flat bottom; a new object hive_box0_inside adds its inner walls (raw, propolis-stained wood,
     WALL thick, rabbets in the front and back walls), the closed ring at the wall bottoms and a raw-wood ceiling just under box 1's bottom face.
  3. The entrance close up: hive_wood (landing board, reducer, floor, rails) gets bee-scale detail (fine grain, hairline checks, the trodden lane,
     propolis rim and smears round the slot, travel stain, pollen dust; inside the hive a dark propolis-varnished floor with wax and pollen specks),
     faded in by camera distance (CameraData View Distance, NEAR_D) through a Mix Shader, so beyond NEAR_D[0] the closure is exactly the old one.
     Real debris (wax cappings flakes, pollen crumbs, grit, propolis bits) is instanced: hive_debris_inside (u < MOUTH_U, never seen from outside)
     and hive_debris_near + hive_propolis_beads (the board, the slot and its mouth), both scaled 0 in every frame where the eye is farther than SHOW_D
     from the slot mouth, and faded in by camera distance (transparent beyond FADE_D[0], solid inside FADE_D[1]) so nothing pops.
Continuity: from frame 479 (eye 1.055 m from the slot, >= 0.93 m from any wood) nothing here is seen except through the slot's indirect light.
Nothing runs unless BEE_SEG=hive (bee_scene calls build() only then)."""
import bpy, bmesh, numpy as np, math, os, time
from bl import *
import geo as G, mats as MT, world_hive as H

NEAR_D = (.85, .55)            # m from the camera: the close-up shading fades in from NEAR_D[0] (none) to NEAR_D[1] (full)
SHOW_D = .85                   # m eye -> slot: the near debris and propolis beads exist only closer than this (from frame 488; absent at 479) ...
FADE_D = (.60, .35)            # ... and are transparent beyond FADE_D[0] from the camera, solid inside FADE_D[1] (a hard switch popped at ~0.45 m)
MOUTH_U = .200                 # hive-local u: debris behind this is never in view from outside (it is in hive_debris_inside, always on)
SLOT_C = (H.REDUCER_U[0] + H.REDUCER_U[1]) / 2, 0., H.FLOOR_Z + H.SLOT_H / 2          # centre of the slot (hive-local) = (0.245, 0, 0.375)
SLOT_HALF = (H.REDUCER_U[1] - H.REDUCER_U[0]) / 2 + .0001, H.SLOT_W / 2, H.SLOT_H / 2 + .0001
ENT = np.array([H.REDUCER_U[1], 0., SLOT_C[2]])                                          # mouth of the slot (hive-local)
RABBET_D, RABBET_W = .016, .010  # rabbet in the front and back walls: ledge 16 mm below the box top (z 0.616), 10 mm into the wall (to |u| 0.246 box-local)
CEIL_GAP = .0004               # the raw-wood ceiling sits this far under box 1's bottom face (z 0.632)
INFO = {}                      # what was built (read by the test scripts and the report)

def build(s):
    t0 = time.time(); import bee_scene as BS
    cav = bpy.data.objects.get('hive_cav')
    if cav is not None: bpy.data.objects.remove(cav, do_unlink=True)
    hp = bpy.data.objects['hive_paint']; Mw = np.array(hp.matrix_world)
    R0, t0_, hb = box0_frame(hp); INFO.update(box0_R=R0, box0_t=t0_, box0_half=hb, Mw=Mw)
    nf = open_box0(hp, hb)
    T = np.eye(4); T[:3, :3] = R0; T[:3, 3] = t0_
    o = obj(mesh('hive_box0_inside', box0_inside(hb), inner_wood(), attrs=G.ATTR), 'hive_box0_inside', M=Mw @ T); o.cycles.use_motion_blur = False
    wood_detail()
    eye = H.to_local(np.asarray(BS.TR['eye'], float)); dslot = np.linalg.norm(eye - ENT, axis=1); show = (dslot < SHOW_D).astype(float)
    on = np.nonzero(show)[0]; INFO.update(show_from=int(on[0]) if len(on) else None, dslot=dslot)
    n_in, n_near = debris(Mw, show); nb = beads(Mw, show)
    a = math.degrees(math.atan2(R0[1, 0], R0[0, 0]))
    print(f'@@ hive close: cavity removed; box 0 opened ({nf} bottom faces), offset u {t0_[0] * 1000:+.2f} mm v {t0_[1] * 1000:+.2f} mm yaw {a:+.3f} deg; '
          f'inner walls, rabbets, ring, ceiling; hive_wood detail within {NEAR_D[0]:.2f} m of the eye; debris {n_in} inside + {n_near} near, {nb} propolis beads '
          f'(near set shown from frame {INFO["show_from"]}, eye < {SHOW_D:.2f} m from the slot); {time.time() - t0:.1f}s', flush=True)

# ---------------------------------------------------------------------------------------------------- box 0
def _attr(me, k):
    a = np.empty(len(me.vertices), np.float32); me.attributes[k].data.foreach_get('value', a); return a.astype(float)

def box0_frame(hp):
    """Rigid transform box-local -> hive-local of box 0 (k = 0, a deep box), fitted to its vertices' box-local attributes (bee_scene gave it a small random offset and yaw)."""
    me = hp.data; n = len(me.vertices); P = np.empty(n * 3, np.float32); me.vertices.foreach_get('co', P); P = P.reshape(-1, 3).astype(float)
    k, hz = _attr(me, 'k'), _attr(me, 'hz'); sel = (np.abs(k) < 1e-4) & (np.abs(hz - (H.BOX0_Z[1] - H.BOX0_Z[0]) / 2) < 1e-5)
    L = np.c_[_attr(me, 'lx'), _attr(me, 'ly'), _attr(me, 'lz')][sel]; P = P[sel]; Lc, Pc = L.mean(0), P.mean(0)
    U, _, Vt = np.linalg.svd((L - Lc).T @ (P - Pc)); D = np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))]); R = Vt.T @ D @ U.T; t = Pc - R @ Lc
    err = np.abs(L @ R.T + t - P).max(); assert err < 2e-6, f'box 0 fit error {err}'
    hb = np.array([_attr(me, kk)[sel][0] for kk in ('hx', 'hy', 'hz')]); return R, t, hb

def open_box0(hp, hb, b=.003):
    """Delete the flat part of box 0's bottom face (inside its guard rows); the bevelled rim stays, hive_box0_inside closes the 19 mm ring."""
    me = hp.data; k = _attr(me, 'k'); lx, ly, lz = _attr(me, 'lx'), _attr(me, 'ly'), _attr(me, 'lz'); hz = _attr(me, 'hz')
    fx, fy = hb[0] - b - b * .2 + 1e-6, hb[1] - b - b * .2 + 1e-6
    ok = (np.abs(k) < 1e-4) & (np.abs(hz - hb[2]) < 1e-5) & (np.abs(lz + hb[2]) < 1e-6) & (np.abs(lx) <= fx) & (np.abs(ly) <= fy)
    bm = bmesh.new(); bm.from_mesh(me); bm.faces.ensure_lookup_table()
    dead = [f for f in bm.faces if all(ok[v.index] for v in f.verts)]
    bmesh.ops.delete(bm, geom=dead, context='FACES_ONLY'); bm.to_mesh(me); bm.free(); me.update()
    INFO['bottom_faces'] = len(dead); return len(dead)

def _quad(V, F, U, K, p, nrm, uvf, kind):
    """One quad p (4 x 3) with its normal along nrm (flipped if needed); uvf(point) -> (along grain, across)."""
    p = np.asarray(p, float)
    if np.cross(p[1] - p[0], p[3] - p[0]) @ np.asarray(nrm, float) < 0: p = p[::-1]
    i = sum(len(x) for x in V); V.append(p); F.append([i, i + 1, i + 2, i + 3]); U.append(np.array([uvf(q) for q in p])); K.append(np.full(4, float(kind)))

def box0_inside(hb):
    """Box-local mesh: the inner faces of the four walls (WALL thick), the rabbets (ledge + face) in the front (+x) and back walls, the ring under the
    walls (z = -hz, out to the guard rows of the outer skin) and the ceiling. k: 0 wall, 1 ledge, 2 ceiling, 3 ring. uv = (along the grain, across)."""
    hx, hy, hz = hb; X, Y = hx - H.WALL, hy - H.WALL; XR = X + RABBET_W; zl = hz - RABBET_D; zc = hz - CEIL_GAP; fx, fy = hx - .0036, hy - .0036
    V, F, U, K = [], [], [], []
    for sx in (1, -1):                                                         # front / back walls with the rabbet
        _quad(V, F, U, K, [(sx * X, -Y, -hz), (sx * X, Y, -hz), (sx * X, Y, zl), (sx * X, -Y, zl)], (-sx, 0, 0), lambda q: (q[1], q[2]), 0)
        _quad(V, F, U, K, [(sx * X, -Y, zl), (sx * X, Y, zl), (sx * XR, Y, zl), (sx * XR, -Y, zl)], (0, 0, 1), lambda q: (q[1], q[0]), 1)
        _quad(V, F, U, K, [(sx * XR, -Y, zl), (sx * XR, Y, zl), (sx * XR, Y, zc), (sx * XR, -Y, zc)], (-sx, 0, 0), lambda q: (q[1], q[2]), 1)
        _quad(V, F, U, K, [(sx * X, -fy, -hz), (sx * X, fy, -hz), (sx * fx, fy, -hz), (sx * fx, -fy, -hz)], (0, 0, -1), lambda q: (q[1], q[0]), 3)
    for sy in (1, -1):                                                         # side walls (run the full length, into the rabbets)
        _quad(V, F, U, K, [(-XR, sy * Y, -hz), (XR, sy * Y, -hz), (XR, sy * Y, zc), (-XR, sy * Y, zc)], (0, -sy, 0), lambda q: (q[0], q[2]), 0)
        _quad(V, F, U, K, [(-X, sy * Y, -hz), (X, sy * Y, -hz), (X, sy * fy, -hz), (-X, sy * fy, -hz)], (0, 0, -1), lambda q: (q[0], q[1]), 3)
    _quad(V, F, U, K, [(-XR, -Y, zc), (XR, -Y, zc), (XR, Y, zc), (-XR, Y, zc)], (0, 0, -1), lambda q: (q[0], q[1]), 2)
    V = np.concatenate(V); return G.M(V, f4=np.array(F), uv=np.concatenate(U), k=np.concatenate(K), c=.5, h=(V[:, 2] + hz) / (2 * hz))

def inner_wood():
    """Inside of the deep box: planed pine gone honey-brown with age, varnished by the bees with propolis (patchy, heavier low down and in the
    corners and the rabbets), annual rings and grain in the bump. Object space = box-local (the walls' object carries box 0's transform)."""
    m, t = material('hive_inner_wood')
    if not t: return m
    uvv = t.uv(); ob = t.coord('Object'); k = t.attr('k'); x, y, z = t.sep(ob); X0, Y0 = .255 - H.WALL, .205 - H.WALL
    gr = t.noise(t.scl(uvv, (2.2, 95., 1.)), 1., 3, .62); fib = t.noise(t.scl(uvv, (30., 2600., 1.)), 1., 1, .5)
    ring = t.m('SINE', t.m('ADD', t.m('MULTIPLY', t.sep(uvv)[1], 1400.), t.m('MULTIPLY', gr, 12.)))                     # annual rings across the board
    late = t.rng(ring, .55, .95)
    col = t.mix(late, (.32, .20, .095, 1), (.20, .115, .05, 1)); col = t.mix(t.m('MULTIPLY', t.rng(gr, .3, .7), .4), col, (.26, .15, .07, 1))
    xr = t.m('ADD', X0, t.m('MULTIPLY', RABBET_W, t.m('GREATER_THAN', z, .12 - RABBET_D - .0005)))
    a = [t.m('SUBTRACT', xr, t.m('ABSOLUTE', x)), t.m('SUBTRACT', Y0, t.m('ABSOLUTE', y)), t.m('ADD', z, .12)]
    mn = t.m('MINIMUM', t.m('MINIMUM', a[0], a[1]), a[2]); mx = t.m('MAXIMUM', t.m('MAXIMUM', a[0], a[1]), a[2])
    e = t.m('SUBTRACT', t.m('SUBTRACT', t.m('ADD', t.m('ADD', a[0], a[1]), a[2]), mn), mx)                                # distance to the nearest corner on this face
    n1 = t.noise(ob, 22., 2, .6); n2 = t.noise(ob, 95., 1, .55)
    corner = t.rng(e, t.m('ADD', .004, t.m('MULTIPLY', .010, n1)), .0005)                                               # propolis packed into the corners
    low = t.rng(z, -.12, -.03, .85, .25)                                                                                 # more varnish low down (bee traffic)
    var = t.m('MAXIMUM', t.m('MULTIPLY', t.rng(t.m('ADD', n1, t.m('MULTIPLY', n2, .25)), .62, .42), low), t.m('MULTIPLY', t.m('LESS_THAN', t.m('ABSOLUTE', t.m('SUBTRACT', k, 1.)), .5), .8))
    col = t.mix(t.m('MULTIPLY', var, .75), col, (.13, .065, .025, 1)); col = t.mix(corner, col, (.07, .028, .009, 1))
    col = t.mix(t.m('MULTIPLY', t.m('LESS_THAN', t.m('ABSOLUTE', t.m('SUBTRACT', k, 2.)), .5), .35), col, (.10, .06, .03, 1))  # ceiling: darker, smoked
    pc = t.m('MAXIMUM', var, corner)
    rgh = t.m('SUBTRACT', .72, t.m('MULTIPLY', pc, .40))
    hgt = t.m('ADD', t.m('MULTIPLY', late, .5), t.m('MULTIPLY', fib, .3))
    spec = t.m('ADD', .3, t.m('MULTIPLY', pc, .25))
    full = t.n('ShaderNodeBsdfPrincipled', {'Base Color': col, 'Roughness': rgh, 'Specular IOR Level': spec, 'Normal': t.bump(hgt, .00012, .5)})
    t.out(t.n('ShaderNodeMixShader', {0: t.n('ShaderNodeLightPath').outputs['Is Camera Ray'], 1: t.n('ShaderNodeBsdfPrincipled', {'Base Color': col, 'Roughness': rgh, 'Specular IOR Level': spec}), 2: full}))
    return m

# ---------------------------------------------------------------------------------------------------- hive_wood close up
def _src(sock): return sock.links[0].from_socket if sock.links else sock.default_value

def _ncol(t, vec, scale, detail=2., rough=.55, dim='3D'):
    """Three decorrelated noise channels from one Noise Texture (its Color output)."""
    return t.sep(t.n('ShaderNodeTexNoise', {'Vector': vec, 'Scale': scale, 'Detail': detail, 'Roughness': rough}, noise_dimensions=dim).outputs['Color'])

def wood_detail():
    """hive_wood (landing board, floor, rails, reducer, stand): a close-up branch mixed in by camera distance (and, outside the hive, for camera rays
    only: bounce light keeps the old shader). Beyond NEAR_D[0] the Mix Shader's factor is exactly 0, so the closure (and every pixel seen from frame
    479) is the old one; the branch's own nodes are skipped there by the SVM compiler. Inside the hive (u < 0.235) its own, darker look, also for
    bounce light (a cheap version without specks and bump), so the interior's indirect light is right."""
    m = bpy.data.materials['hive_wood']; nt = m.node_tree; t = NT(nt, False)
    out = [n for n in nt.nodes if n.bl_idname == 'ShaderNodeOutputMaterial' and n.inputs[0].links][0]; P0 = out.inputs[0].links[0].from_node
    assert P0.bl_idname == 'ShaderNodeBsdfPrincipled', P0.bl_idname
    col0, rgh0 = _src(P0.inputs['Base Color']), _src(P0.inputs['Roughness']); bm0 = P0.inputs['Normal'].links[0].from_node; hgt0 = _src(bm0.inputs['Height'])
    ob = t.coord('Object'); u, v, z = t.sep(ob); av = t.m('ABSOLUTE', v); nz = t.sep(t.n('ShaderNodeNewGeometry').outputs['Normal'])[2]
    lp = t.n('ShaderNodeCombineXYZ', {0: t.attr('lx'), 1: t.attr('ly'), 2: t.attr('lz')}).outputs[0]
    near = t.rng(t.n('ShaderNodeCameraData').outputs['View Distance'], NEAR_D[0], NEAR_D[1], 0., 1., True); cam = t.n('ShaderNodeLightPath').outputs['Is Camera Ray']
    top = t.rng(nz, .6, .9)
    q = t.v('SUBTRACT', t.v('ABSOLUTE', t.v('SUBTRACT', ob, SLOT_C)), SLOT_HALF); dsl = t.v('LENGTH', t.v('MAXIMUM', q, (0., 0., 0.)), out='Value')   # to the slot box
    box = t.m('MULTIPLY', t.m('LESS_THAN', av, .1858), t.m('MULTIPLY', t.m('LESS_THAN', z, .3925), t.m('GREATER_THAN', z, .3695)))
    ins = t.m('MULTIPLY', t.rng(u, .247, .228), box); out_ = t.m('SUBTRACT', 1., ins)
    # shared noise: N1 ~12 cm blobs, N2 ~2 cm, N3 ~5 mm (all in hive-local metres); G0, G1 along the grain (box-local), CK the drying checks
    # (render cost: every texture in the bump heights below is evaluated three times per shading point, so they are single, low-octave noises)
    p2 = t.n('ShaderNodeCombineXYZ', {0: t.m('ADD', u, z), 1: v}).outputs[0]                     # 2-D texture space that works on the board (u, v) and the reducer's face (z, v)
    n1a, n1b, n1c = _ncol(t, p2, 8., 0., dim='2D'); n2a, n2b, n2c = _ncol(t, p2, 55., 0., dim='2D'); n3a, n3b, n3c = _ncol(t, ob, 220., 0.)
    g0a = g0b = g0c = t.noise(t.scl(lp, (1., 60., 60.)), 1., 1, .55); g1a = t.noise(t.scl(lp, (5., 1400., 1400.)), 1., 1, .55); g1c = t.noise(t.scl(lp, (40., 6000., 6000.)), 1., 0, .5)
    ck = t.rng(t.noise(t.scl(lp, (2., 520., 520.)), 1., 1, .5), .752, .772)                                                # hairline drying checks
    gc = t.noise(t.scl(lp, (2.2, 110., 110.)), 1., 2, .62)                                                                 # the coarse grain (stands in for the old bump)
    v1 = t.n('ShaderNodeTexVoronoi', {'Vector': p2, 'Scale': 900.}, voronoi_dimensions='2D'); d1 = v1.outputs['Distance']; c1 = t.sep(v1.outputs['Color'])[0]
    v2 = t.n('ShaderNodeTexVoronoi', {'Vector': p2, 'Scale': 1400.}, voronoi_dimensions='2D'); d2 = v2.outputs['Distance']; c2r, c2g, _ = t.sep(v2.outputs['Color'])
    def band(x, a, b): return t.m('MULTIPLY', t.m('GREATER_THAN', x, a), t.m('LESS_THAN', x, b))
    # weathered late wood: raised, sun-bleached ridges, dirt in the worn valleys between (lines along the grain, wobbling)
    lx_, ly_, lz_ = t.sep(lp); across = t.m('ADD', ly_, t.m('MULTIPLY', lz_, .8))
    wob = t.m('MULTIPLY', t.m('SINE', t.m('ADD', t.m('MULTIPLY', across, 170.), t.m('MULTIPLY', lx_, 3.))), 4.)       # ring spacing varies ~3..10 mm (no texture: it is in the bump)
    rings = t.m('SINE', t.m('ADD', t.m('ADD', t.m('MULTIPLY', across, 1300.), wob), t.m('MULTIPLY', g0a, 11.)))
    valh = t.rng(rings, -.55, -.92); val = t.m('MULTIPLY', valh, t.rng(n1b, .3, .6, .55, 1.)); rid = t.rng(rings, .35, .95)
    # ---- outside: the board, the reducer, the slot
    col = t.mix(t.rng(g0c, .3, .7), t.hsv(col0, .5, .95, .82), t.hsv(col0, .5, 1.05, 1.16))
    col = t.mix(t.rng(t.m('ADD', g1a, t.m('MULTIPLY', g1c, .5)), .45, 1.05), t.hsv(col, .5, 1., .88), t.hsv(col, .5, 1., 1.10))
    col = t.mix(t.m('MULTIPLY', val, .45), col, t.hsv(col, .5, 1.05, .55)); col = t.mix(t.m('MULTIPLY', rid, .30), col, t.hsv(col, .5, .85, 1.22))
    col = t.mix(t.m('MULTIPLY', ck, .9), col, (.028, .022, .016, 1))
    dsp = t.m('MULTIPLY', t.m('MULTIPLY', t.rng(d1, .10, .05), t.m('LESS_THAN', c1, .18)), t.rng(n1c, .40, .65)); col = t.mix(t.m('MULTIPLY', dsp, .8), col, (.03, .024, .017, 1))
    vs = t.n('ShaderNodeTexVoronoi', {'Vector': p2, 'Scale': 260.}, voronoi_dimensions='2D'); spot = t.m('MULTIPLY', t.rng(t.m('ADD', vs.outputs['Distance'], t.m('MULTIPLY', n3a, .08)), .15, .09), t.rng(t.sep(vs.outputs['Color'])[2], .89, .91))
    col = t.mix(t.m('MULTIPLY', spot, .7), col, t.mix(n3c, (.20, .13, .045, 1), (.12, .07, .025, 1)))                    # cleansing-flight spots, few, ragged
    lane = t.m('MULTIPLY', t.m('MULTIPLY', t.rng(av, .03, .095, 1., 0., True), t.rng(u, .336, .252, .2, 1., True)), t.m('MULTIPLY', top, out_))
    lane = t.m('MULTIPLY', lane, t.rng(n2a, .3, .7, .6, 1.)); col = t.mix(t.m('MULTIPLY', lane, .55), col, (.075, .056, .036, 1))   # the trodden lane
    rw = t.m('ADD', .0012, t.m('MULTIPLY', .0040, n3a)); rim = t.n('ShaderNodeMapRange', {0: dsl, 1: rw, 2: t.m('MULTIPLY', rw, .3), 3: 0., 4: 1.}).outputs[0]
    inslot = t.rng(dsl, .00035, .00005); coat = t.m('MULTIPLY', inslot, t.m('MULTIPLY', t.rng(n3b, .36, .56), t.m('SUBTRACT', 1., t.m('MULTIPLY', top, .55))))
    rim = t.m('MAXIMUM', t.m('MULTIPLY', rim, t.m('SUBTRACT', 1., t.m('MAXIMUM', inslot, t.m('MULTIPLY', top, .8)))), coat)   # propolis on the reducer's faces round the slot
    smear = t.m('MULTIPLY', t.rng(n2b, .66, .70), t.rng(dsl, .04, .006)); pr = t.m('MULTIPLY', t.m('MAXIMUM', rim, smear), out_)
    ts = t.m('MULTIPLY', t.m('MULTIPLY', t.rng(dsl, .026, .0, 0., 1., True), t.rng(n2c, .3, .7, .55, 1.)), out_)      # travel stain round and below the slot
    col = t.mix(t.m('MULTIPLY', ts, .75), col, (.05, .032, .017, 1)); col = t.mix(pr, col, t.mix(n3c, (.13, .055, .016, 1), (.075, .03, .009, 1)))
    dm = t.m('MULTIPLY', t.m('MULTIPLY', t.rng(n1c, .52, .78), t.rng(dsl, .07, .0, .08, .8)), t.m('MULTIPLY', top, out_))  # pollen dust, thicker toward the slot
    pk = t.m('MULTIPLY', t.m('MULTIPLY', t.rng(d2, .17, .08), t.m('LESS_THAN', c2r, .5)), dm); col = t.mix(pk, col, t.mix(c2g, (.80, .55, .07, 1), (.70, .30, .03, 1)))
    wx = t.m('MULTIPLY', t.m('MULTIPLY', t.rng(d1, .09, .05), band(c1, .18, .26)), t.m('MULTIPLY', t.rng(n2b, .45, .7), top)); col = t.mix(wx, col, (.50, .40, .22, 1))
    pol = t.m('MAXIMUM', lane, t.m('MULTIPLY', ts, .6))
    rgh = _float_mix(t, pr, t.m('SUBTRACT', rgh0, t.m('MULTIPLY', pol, .30)), .30)
    flat = t.m('SUBTRACT', 1., t.m('MULTIPLY', t.m('MAXIMUM', t.m('MAXIMUM', pol, pr), t.m('MULTIPLY', ins, .5)), .7))
    # one height (m) for both looks, one bump (its height is evaluated three times per shading point: four single low-octave noises)
    hm = t.m('ADD', t.m('MULTIPLY', g1a, .5), t.m('SUBTRACT', t.m('MULTIPLY', rid, .35), t.m('ADD', t.m('MULTIPLY', valh, .9), t.m('MULTIPLY', ck, 1.2))))
    bB = t.bump(t.m('ADD', t.m('MULTIPLY', gc, .0008 * .55 * .6), t.m('MULTIPLY', hm, .00006 * .8)), 1., flat)
    Pout = t.n('ShaderNodeBsdfPrincipled', {'Base Color': col, 'Roughness': rgh, 'Specular IOR Level': t.m('ADD', .3, t.m('MULTIPLY', t.m('MAXIMUM', pr, pol), .25)), 'Normal': bB})
    # ---- inside: floor and rail faces varnished dark with propolis; wax, pollen and dark specks; propolis blobs
    cin = t.mix(t.rng(g0b, .3, .7), (.115, .07, .038, 1), (.065, .038, .019, 1)); cin = t.mix(t.m('MULTIPLY', t.rng(n1c, .45, .72), .55), cin, (.16, .10, .05, 1))
    cin = t.mix(t.m('MULTIPLY', val, .5), cin, t.hsv(cin, .5, 1., .6))
    cin = t.mix(t.m('MULTIPLY', t.rng(n2b, .64, .70), .9), cin, (.06, .024, .008, 1)); rin = t.m('SUBTRACT', .66, t.m('MULTIPLY', t.rng(n1c, .4, .7), .2))
    Pin0 = t.n('ShaderNodeBsdfPrincipled', {'Base Color': cin, 'Roughness': rin, 'Specular IOR Level': .3})                              # for bounce light
    wi = t.m('MULTIPLY', t.m('MULTIPLY', t.rng(d1, .14, .06), band(c1, .18, .45)), t.m('MULTIPLY', t.rng(n2a, .40, .70), top)); cf = t.mix(wi, cin, (.52, .42, .22, 1))
    pi_ = t.m('MULTIPLY', t.m('MULTIPLY', t.rng(d2, .12, .05), t.m('LESS_THAN', c2r, .45)), t.m('MULTIPLY', t.rng(n2c, .5, .72), top))
    cf = t.mix(pi_, cf, t.mix(c2g, (.75, .45, .05, 1), (.55, .38, .10, 1)))
    cf = t.mix(t.m('MULTIPLY', t.m('MULTIPLY', t.rng(d1, .10, .05), t.m('LESS_THAN', c1, .18)), t.rng(n1a, .45, .65)), cf, (.025, .016, .010, 1))
    Pin = t.n('ShaderNodeBsdfPrincipled', {'Base Color': cf, 'Roughness': rin, 'Specular IOR Level': .3, 'Normal': bB})
    inner = t.n('ShaderNodeMixShader', {0: ins, 1: Pout, 2: t.n('ShaderNodeMixShader', {0: cam, 1: Pin0, 2: Pin})})
    fac = t.m('MULTIPLY', near, t.m('MAXIMUM', cam, ins))
    mx = t.n('ShaderNodeMixShader', {0: fac, 1: P0, 2: inner}); nt.links.new(mx.outputs[0], out.inputs[0])
    return m

def _float_mix(t, f, a, b):
    d = t.nt.nodes.new('ShaderNodeMix'); d.data_type = 'FLOAT'; t.put(d.inputs[0], f); t.put(d.inputs[2], a); t.put(d.inputs[3], b); return d.outputs[0]

# ---------------------------------------------------------------------------------------------------- debris and propolis beads
def _flake(g):
    """A wax cappings fragment, ~1 mm across (scaled per instance): an irregular, slightly cupped plate 0.12-0.25 mm thick."""
    n = 14; th = np.linspace(0, 2 * np.pi, n, endpoint=False) + g.uniform(-.15, .15, n); r = np.clip(1 + .42 * g.normal(size=n), .35, 1.6)
    r = (2 * r + np.roll(r, 1) + np.roll(r, -1)) / 4 * .0008; P = np.c_[r * np.cos(th) * g.uniform(1., 2.0), r * np.sin(th)]
    tt = g.uniform(.00010, .00022); kap = min(g.uniform(30, 160), .00028 / (P ** 2).sum(1).max()); zb = kap * (P ** 2).sum(1) + .00006 * np.sin(P[:, 0] * g.uniform(2e3, 5e3))
    V = np.concatenate([[[0, 0, tt]], np.c_[P, zb + tt], [[0, 0, 0]], np.c_[P, zb]]); f3, f4 = [], []
    for i in range(n):
        j = (i + 1) % n; f3 += [(0, 1 + i, 1 + j), (n + 1, n + 2 + j, n + 2 + i)]; f4.append((n + 2 + i, n + 2 + j, 1 + j, 1 + i))
    return G.M(V, f4=f4, f3=f3, uv=V[:, :2] * 500 + .5, c=g.random(), k=0.)

def _crumb(g):
    """A crumb of pollen, grit or propolis, ~0.4 mm (scaled per instance): a lumpy, flattened ball resting on the floor."""
    V, F = G.icosphere(1); V = V * np.clip(1 + .18 * g.normal(size=(len(V), 1)), .7, 1.3) * np.array([g.uniform(.9, 1.3), 1., g.uniform(.55, .8)]) * .0004
    V[:, 2] -= V[:, 2].min() + .12 * (V[:, 2].max() - V[:, 2].min()); return G.M(V, f3=F, uv=V[:, :2] * 1000 + .5, c=g.random(), k=1.)

def debris_mat(name='hive_debris', fade=False):
    """dk (instancer): 0 wax (pale cream .. old brown, waxy, a little translucent), 1 pollen (yellow, orange, ochre, grey-green), 2 grit, 3 propolis."""
    m, t = material(name)
    if not t: return m
    dk = t.attr('dk', True); dc = t.attr('dc', True); ob = t.coord('Object')
    wax = t.ramp(dc, [(0., (.30, .23, .11)), (.5, (.24, .16, .065)), (.8, (.16, .095, .037)), (1., (.10, .055, .022))])   # old cappings: honey-brown, not chalk (orchestrator, after the quick pass: the paler ones read as white chips)
    pol = t.ramp(dc, [(0., (.78, .58, .07)), (.35, (.74, .36, .03)), (.6, (.50, .36, .10)), (.8, (.36, .37, .20)), (1., (.62, .22, .04))], 'CONSTANT')
    grit = t.hsv((.11, .095, .075, 1), .5, 1., t.rng(dc, 0, 1, .6, 1.5)); prop = (.10, .04, .012, 1)
    col = t.mix(t.m('GREATER_THAN', dk, .5), wax, pol); col = t.mix(t.m('GREATER_THAN', dk, 1.5), col, grit); col = t.mix(t.m('GREATER_THAN', dk, 2.5), col, prop)
    w = t.m('LESS_THAN', dk, .5); pp = t.m('GREATER_THAN', dk, 2.5)
    rgh = t.m('SUBTRACT', t.m('SUBTRACT', .78, t.m('MULTIPLY', w, .33)), t.m('MULTIPLY', pp, .45))
    gran = t.vor(ob, 26000.); hgt = t.m('ADD', t.m('MULTIPLY', t.rng(gran, 0, .5), t.m('SUBTRACT', 1., w)), t.m('MULTIPLY', t.noise(ob, 4000., 2), .5))
    sh = t.n('ShaderNodeBsdfPrincipled', {'Base Color': col, 'Roughness': rgh, 'Specular IOR Level': t.m('ADD', .35, t.m('MULTIPLY', t.m('MAXIMUM', w, pp), .2)),
                                          'Sheen Weight': t.m('MULTIPLY', w, .3), 'Sheen Tint': (1., .85, .5, 1), 'Normal': t.bump(hgt, .00002, .5)})
    t.out(_fade(t, sh) if fade else sh)
    return m

def _fade(t, sh):
    """Transparent beyond FADE_D[0] from the camera, fully there inside FADE_D[1]: the near debris and beads grow in smoothly as she comes (no pop)."""
    f = t.rng(t.n('ShaderNodeCameraData').outputs['View Distance'], FADE_D[0], FADE_D[1], 0., 1., True)
    return t.n('ShaderNodeMixShader', {0: f, 1: t.n('ShaderNodeBsdfTransparent'), 2: sh})

def _place(g, Mw, n, u0, u1, v0, v1, wfun, kinds, kp, path_clear=True):
    """n candidates in the hive-local box, kept with probability wfun(u, v); kind per piece from kinds/kp; returns world positions etc."""
    u = g.uniform(u0, u1, n); v = g.uniform(v0, v1, n); keep = g.random(n) < wfun(u, v); kd = g.choice(kinds, n, p=kp)
    board = u > H.REDUCER_U[1]; kd = np.where(board, g.choice([0, 1, 2, 3], n, p=[.05, .55, .35, .05]), kd)     # outside: mostly pollen dust and grit
    sc = np.where(kd == 0, g.uniform(.45, 1.15, n) ** 2.0, np.where(kd == 1, g.uniform(.35, 1.15, n), np.where(kd == 2, g.uniform(.3, 1.0, n), g.uniform(.5, 1.4, n))))
    slot = (u > H.REDUCER_U[0] - .004) & ~board                                                                # in the slot and just behind it: small bits
    sc = sc * np.where(board, np.where(kd == 1, .7, .45), np.where(slot, .6, 1.))
    if path_clear: keep &= ~((kd > 0) & (np.abs(v - .003) < .009) & (u > .11) & (u < .325) & (sc > .55))    # no tall crumbs right on her way in
    if path_clear: keep &= ~((kd == 0) & (np.abs(v - .001) < .005) & (u > .11) & (u < .325))                 # her own walking lane is trodden clear of flakes (they filled the foreground)
    u, v, kd, sc = u[keep], v[keep], kd[keep], sc[keep]; m = len(u)
    z = H.FLOOR_Z + np.where(kd == 0, .000006, 0.)
    P = np.c_[u, v, z] @ Mw[:3, :3].T + Mw[:3, 3]
    yaw = g.uniform(0, 2 * np.pi, m); X = np.c_[np.cos(yaw), np.sin(yaw), np.zeros(m)] @ Mw[:3, :3].T
    Z = G.unit(np.c_[g.normal(0, np.where(kd == 0, .05, .18)), g.normal(0, np.where(kd == 0, .05, .18)), np.ones(m)])
    ix = np.where(kd == 0, g.integers(0, 3, m), 3 + g.integers(0, 3, m))
    return P, euler_from(X, Z), sc, ix, kd.astype(float), g.random(m)

def debris(Mw, show):
    g = np.random.default_rng(9300); me = [mesh(f'hive_flake{i}', _flake(np.random.default_rng(9310 + i)), debris_mat(), smooth=False) for i in range(3)]
    me += [mesh(f'hive_crumb{i}', _crumb(np.random.default_rng(9320 + i)), debris_mat()) for i in range(3)]
    combs = H.FRAME_V
    def w_in(u, v):                                                            # under the combs (wax falls from them), thinning toward the back
        dv = np.abs(v[:, None] - combs[None]).min(1); return (.25 + .75 * np.exp(-(dv / .009) ** 2)) * (.35 + .65 * G.ss(-.24, .15, u))
    P, E, S, I, K, C = _place(g, Mw, 9000, -.233, MOUTH_U, -.183, .183, w_in, [0, 1, 2, 3], [.62, .20, .10, .08])
    oi = scatter('hive_debris_inside', me, P, E, S, I, attrs=dict(dk=K, dc=C)); oi.cycles.use_motion_blur = False
    def w_near(u, v):                                                          # board: dust along the lane, crumbs gathered at the slot; slot floor; mouth: like inside
        av = np.abs(v); lane = np.exp(-(np.maximum(av - .03, 0) / .03) ** 2) * G.ss(.336, .255, u)
        mouth = np.where(av < .183, .55 * (.25 + .75 * np.exp(-(np.abs(v[:, None] - combs[None]).min(1) / .009) ** 2)), 0.)
        return np.where(u > H.REDUCER_U[1], .03 + .30 * lane, np.where(u > H.REDUCER_U[0] + .0005, np.where(av < .043, .15, 0.), np.where(u < H.REDUCER_U[0] - .0005, mouth, 0.)))
    P, E, S, I, K, C = _place(g, Mw, 5000, MOUTH_U, H.BOARD_U1 - .003, -.19, .19, w_near, [0, 1, 2, 3], [.30, .42, .22, .06])
    Ew = ENT @ Mw[:3, :3].T + Mw[:3, 3]
    mn = [mesh(f'hive_flake_near{i}', _flake(np.random.default_rng(9310 + i)), debris_mat('hive_debris_near', True), smooth=False) for i in range(3)]
    mn += [mesh(f'hive_crumb_near{i}', _crumb(np.random.default_rng(9320 + i)), debris_mat('hive_debris_near', True)) for i in range(3)]
    on = scatter('hive_debris_near', mn, P - Ew, E, S, I, attrs=dict(dk=K, dc=C)); on.location = tuple(Ew); _gate(on, show)
    n_in = len(oi.data.vertices); return n_in, len(P)

def _gate(o, show):
    """Scale 0 in every frame where show is 0 (constant keys, no motion blur): the object is then not there at all."""
    fr = np.arange(len(show)); animate(o, 'scale', fr, np.repeat(np.asarray(show, float)[:, None], 3, 1), interp=0); o.cycles.use_motion_blur = False; o['wpb_near'] = 1

def propolis_mat():
    m, t = material('hive_propolis')
    if not t: return m
    ob = t.coord('Object'); n = t.noise(ob, 900., 4, .6); col = t.mix(t.rng(n, .3, .7), (.14, .06, .018, 1), (.07, .028, .008, 1))
    t.out(_fade(t, t.n('ShaderNodeBsdfPrincipled', {'Base Color': col, 'Roughness': t.rng(t.noise(ob, 300., 2), .3, .7, .22, .45), 'Specular IOR Level': .5,
                                                    'Normal': t.bump(t.m('ADD', n, t.m('MULTIPLY', t.noise(ob, 3000., 2), .3)), .00008, .4)})))
    return m

def beads(Mw, show):
    """Propolis and grime packed into the slot's lower corners and the groove under the reducer's rounded bottom edge, and lumps at the slot's corners
    (hive-local, then the object is put at the slot mouth so its gate scales about it)."""
    g = np.random.default_rng(9330); parts = []; z0 = H.FLOOR_Z; u0, u1 = H.REDUCER_U; sw = H.SLOT_W / 2
    def bead(P, r):
        P = np.asarray(P, float); n = len(P); lump = 1 + .35 * np.sin(np.linspace(0, g.uniform(8, 14), n) + g.uniform(0, 6)) * np.sin(np.linspace(0, g.uniform(3, 6), n) + g.uniform(0, 6))
        parts.append(G.tube(P, np.maximum(r * lump, .00008), 8, cap0=True, cap1=True, k=0., c=g.random()))
    for sv in (-1, 1):
        uu = np.linspace(u0 - .0005, u1 + .0006, 24); bead(np.c_[uu, sv * (sw + .0004) * np.ones_like(uu), z0 + .0002 * np.ones_like(uu)], .0011)   # slot's bottom corners
        vv = sv * np.linspace(sw + .001, sw + g.uniform(.035, .06), 40); bead(np.c_[(u1 + .0004) * np.ones_like(vv), vv, z0 + .0002 * np.ones_like(vv)], .0007 * G.ss(sw + .07, sw, np.abs(vv)) + .0002)
        for zc, rr in ((z0 + .0008, .0016), (z0 + H.SLOT_H - .0006, .0011)):     # lumps at the slot's front corners
            parts.append(G.ellipsoid(np.array([u1 + .0002, sv * (sw + .0003), zc]), np.eye(3), np.array([rr * .8, rr, rr * 1.1]) * g.uniform(.8, 1.2, 3), 2, k=0., c=g.random()))
    mm = G.merge(parts); Ew = ENT; mm['v'] = mm['v'] - Ew
    M = Mw.copy(); M[:3, 3] = Mw[:3, :3] @ Ew + Mw[:3, 3]
    o = obj(mesh('hive_propolis_beads', mm, propolis_mat()), 'hive_propolis_beads', M=M); _gate(o, show); return len(parts)
