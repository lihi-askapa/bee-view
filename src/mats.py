"""All shaders of Bee View: procedural only (noise, voronoi, mesh attributes c / h / k, instancer attributes)."""
from bl import *

def _k(t, k, lo, hi): return t.m('MULTIPLY', t.m('GREATER_THAN', k, lo), t.m('LESS_THAN', k, hi))

def floret(inst=True):
    """Disc florets. inst: instanced on the hero heads (ring from the instancer), else realised meshes (ring in c)."""
    m, t = material('floret_i' if inst else 'floret_r')
    if not t: return m
    k = t.attr('k'); h = t.attr('h'); ring = t.attr('ring', True) if inst else t.attr('c'); rnd = t.rnd() if inst else t.m('FRACT', t.m('MULTIPLY', ring, 37.7))
    ob = t.coord('Object'); fine = t.noise(ob, 38., 3, .6); cells = t.vor(ob, 26.)
    cor = t.mix(t.rng(ring, .05, .30, smooth=True), (.78, .60, .030, 1), (.95, .52, .012, 1))
    cor = t.mix(t.rng(h, .80, .60), cor, (.80, .40, .006, 1))                                          # darker, more orange down in the throat
    cor = t.hsv(cor, t.rng(rnd, 0, 1, .49, .51), 1., t.rng(rnd, 0, 1, .86, 1.10))
    cor = t.mix(t.m('MULTIPLY', t.rng(fine, .35, .7), .25), cor, t.hsv(cor, .5, 1.1, .8))
    anth = t.mix(t.rng(fine, .3, .7), (.80, .34, .006, 1), (.95, .48, .010, 1)); sty = (.95, .66, .03, 1)
    col = t.mix(_k(t, k, .5, 1.5), cor, anth); col = t.mix(t.m('GREATER_THAN', k, 1.5), col, sty)
    b = t.bump(t.m('ADD', t.m('MULTIPLY', cells, .6), t.m('MULTIPLY', fine, .4)), .00004, .9)
    p = t.n('ShaderNodeBsdfPrincipled', {'Base Color': col, 'Roughness': .42, 'Specular IOR Level': .42, 'Sheen Weight': .35, 'Sheen Roughness': .35, 'Sheen Tint': (1, .9, .55, 1),
                                         'Subsurface Weight': .30, 'Subsurface Radius': (1.0, .45, .12), 'Subsurface Scale': .00025, 'Normal': b})
    t.out(p); return m

def pollen():
    m, t = material('pollen')
    if not t: return m
    ob = t.coord('Object'); sp = t.vor(ob, 5.5); rnd = t.rnd()
    col = t.hsv((1.0, .60, .025, 1), t.rng(rnd, 0, 1, .485, .515), 1, t.rng(rnd, 0, 1, .85, 1.15))
    b = t.bump(t.m('SUBTRACT', 1., t.rng(sp, 0, .35)), .0000025, 1.)
    p = t.n('ShaderNodeBsdfPrincipled', {'Base Color': col, 'Roughness': .35, 'Specular IOR Level': .5, 'Sheen Weight': .3, 'Subsurface Weight': .25, 'Subsurface Radius': (1, .5, .1), 'Subsurface Scale': .00002, 'Normal': b})
    t.out(p); return m

def _petal(t):
    uv = t.uv(); u, v, _ = t.sep(uv); c = t.attr('c'); back = t.n('ShaderNodeNewGeometry').outputs['Backfacing']; ob = t.coord('Object')
    wob = t.m('MULTIPLY', t.m('SUBTRACT', t.noise(t.n('ShaderNodeCombineXYZ', {0: t.m('MULTIPLY', u, 3.), 1: t.m('MULTIPLY', v, 6.), 2: t.m('MULTIPLY', c, 9.)}), 2.5, 2), .5), .25)
    vs = t.m('ABSOLUTE', t.m('SINE', t.m('MULTIPLY', t.m('ADD', u, wob), math.pi * 8.))); vein = t.m('SUBTRACT', 1., t.rng(vs, 0., .22, smooth=True))
    vein = t.m('MULTIPLY', vein, t.rng(v, .0, .12, .5, 1.))
    white = t.mix(t.rng(v, .10, .02, smooth=True), (.80, .80, .765, 1), (.78, .66, .25, 1))
    white = t.mix(t.m('MULTIPLY', t.rng(c, .85, 1.), t.rng(v, .82, 1.)), white, (.55, .45, .30, 1))      # a few petals browning at the tip
    white = t.mix(t.m('MULTIPLY', back, .55), white, (.62, .66, .56, 1)); white = t.mix(t.m('MULTIPLY', vein, .30), white, (.62, .63, .56, 1))
    cell = t.vor(ob, 16000.); b = t.bump(t.m('ADD', t.m('MULTIPLY', vein, -.8), t.m('MULTIPLY', cell, .5)), .00002, .8)
    p = t.n('ShaderNodeBsdfPrincipled', {'Base Color': white, 'Roughness': .55, 'Specular IOR Level': .28, 'Sheen Weight': .25, 'Sheen Roughness': .3, 'Normal': b})
    tl = t.n('ShaderNodeBsdfTranslucent', {0: t.mix(t.m('MULTIPLY', vein, .35), (.86, .84, .72, 1), (.70, .68, .52, 1)), 1: b})
    return t.n('ShaderNodeMixShader', {0: .40, 1: p, 2: tl}).outputs[0]

def _green(t, base, tip, trans=.3, rough=.45, sheen=0., spec=.35, along='h', margin=False, chevron=False):
    h = t.attr(along); c = t.attr('c'); rnd = t.rnd(); col = t.mix(h, (*base, 1), (*tip, 1))
    col = t.hsv(col, t.rng(t.m('FRACT', t.m('ADD', c, rnd)), 0, 1, .485, .515), 1, t.rng(t.m('FRACT', t.m('ADD', t.m('MULTIPLY', c, 3.1), rnd)), 0, 1, .78, 1.2))
    u, v, _ = t.sep(t.uv())
    if margin: col = t.mix(t.rng(t.m('ABSOLUTE', t.m('SUBTRACT', u, .5)), .30, .44, smooth=True), col, (.20, .12, .05, 1)); col = t.mix(t.rng(v, .78, 1.), col, (.18, .10, .045, 1))
    if chevron:
        ch = t.m('SUBTRACT', v, t.m('ADD', .42, t.m('MULTIPLY', t.m('ABSOLUTE', t.m('SUBTRACT', u, .5)), .55))); band = t.m('SUBTRACT', 1., t.rng(t.m('ABSOLUTE', ch), .03, .09, smooth=True))
        col = t.mix(t.m('MULTIPLY', band, .55), col, (.36, .42, .30, 1))
    vein = t.m('ABSOLUTE', t.m('SUBTRACT', u, .5)); b = t.bump(t.m('ADD', t.rng(vein, 0, .05, 1, 0), t.m('MULTIPLY', t.noise(t.coord('Object'), 900., 3), .3)), .00005, .5)
    p = t.n('ShaderNodeBsdfPrincipled', {'Base Color': col, 'Roughness': rough, 'Specular IOR Level': spec, 'Sheen Weight': sheen, 'Sheen Roughness': .35, 'Sheen Tint': (.9, 1, .85, 1), 'Normal': b})
    tl = t.n('ShaderNodeBsdfTranslucent', {0: t.hsv(col, .49, 1.15, 1.8), 1: b})
    return t.n('ShaderNodeMixShader', {0: trans, 1: p, 2: tl}).outputs[0]

def daisy_body():
    """Head body: k 0 ray petals, 1 receptacle, 2 phyllaries."""
    m, t = material('daisy_body')
    if not t: return m
    k = t.attr('k'); pet = _petal(t); rec = _green(t, (.10, .14, .02), (.22, .25, .03), .25, .5, .2); br = _green(t, (.05, .10, .015), (.08, .13, .02), .25, .45, .4, margin=True)
    s = t.n('ShaderNodeMixShader', {0: t.m('GREATER_THAN', k, .5), 1: pet, 2: rec}); s = t.n('ShaderNodeMixShader', {0: t.m('GREATER_THAN', k, 1.5), 1: s, 2: br}); t.out(s); return m

def daisy_green():
    """Stem (k 3) and leaves (k 4) of the daisies."""
    m, t = material('daisy_green')
    if not t: return m
    k = t.attr('k'); st = _green(t, (.05, .10, .018), (.075, .13, .022), .22, .5, .55, .3); lf = _green(t, (.035, .085, .014), (.045, .10, .016), .32, .42, .15, .4)
    t.out(t.n('ShaderNodeMixShader', {0: t.m('GREATER_THAN', k, 3.5), 1: st, 2: lf})); return m

def grass():
    """k 0 green blade, 1 dead blade, 2 culm, 3 seed head; h along the blade; c per blade."""
    m, t = material('grass')
    if not t: return m
    k = t.attr('k'); h = t.attr('h'); c = t.attr('c'); rnd = t.rnd(); u, v, _ = t.sep(t.uv())
    g = t.ramp(h, [(0, (.020, .050, .010)), (.35, (.050, .115, .016)), (.8, (.085, .150, .022)), (1, (.13, .16, .035))])
    r1 = t.m('FRACT', t.m('ADD', t.m('MULTIPLY', c, 7.3), t.m('MULTIPLY', rnd, 3.1)))
    g = t.hsv(g, t.rng(r1, 0, 1, .478, .518), t.rng(rnd, 0, 1, .85, 1.15), t.rng(t.m('FRACT', t.m('MULTIPLY', r1, 5.7)), 0, 1, .72, 1.25))
    dry = t.m('MULTIPLY', t.rng(h, t.rng(c, 0, 1, .55, 1.3), t.rng(c, 0, 1, .75, 1.6), smooth=True), t.m('GREATER_THAN', r1, .45))
    straw = t.hsv((.32, .25, .12, 1), t.rng(r1, 0, 1, .48, .52), t.rng(c, 0, 1, .6, 1.1), t.rng(c, 0, 1, .55, 1.25))
    col = t.mix(dry, g, straw); col = t.mix(_k(t, k, .5, 1.5), col, straw)
    culm = t.hsv((.10, .15, .035, 1), .5, 1, t.rng(r1, 0, 1, .8, 1.2)); head = t.mix(t.rng(c, .3, .7), (.30, .27, .15, 1), (.22, .13, .14, 1))
    col = t.mix(_k(t, k, 1.5, 2.5), col, culm); col = t.mix(t.m('GREATER_THAN', k, 2.5), col, head)
    st = t.m('ABSOLUTE', t.m('SINE', t.m('MULTIPLY', u, math.pi * 6.))); b = t.bump(t.m('ADD', st, t.m('MULTIPLY', t.noise(t.coord('Object'), 300., 3), .5)), .00004, .45)
    p = t.n('ShaderNodeBsdfPrincipled', {'Base Color': col, 'Roughness': .40, 'Specular IOR Level': .45, 'Normal': b})
    tl = t.n('ShaderNodeBsdfTranslucent', {0: t.hsv(col, .485, 1.2, 1.9), 1: b})
    tr = t.mix(_k(t, k, .5, 1.5), (.45, .45, .45, 1), (.25, .25, .25, 1)); tr = t.mix(t.m('GREATER_THAN', k, 1.5), tr, (.22, .22, .22, 1))
    t.out(t.n('ShaderNodeMixShader', {0: t.sep(tr)[0], 1: p, 2: tl})); return m

def clover():
    """k 3 stalk, 4 leaf, 5 flower (c = age: 0 fresh white, 1 brown)."""
    m, t = material('clover')
    if not t: return m
    k = t.attr('k'); c = t.attr('c'); h = t.attr('h')
    st = _green(t, (.06, .11, .02), (.08, .13, .025), .25, .5, .2); lf = _green(t, (.030, .080, .014), (.040, .095, .016), .35, .40, .05, .4, chevron=True)
    fl = t.mix(t.rng(h, 0, .35), (.20, .26, .12, 1), (.80, .80, .76, 1)); fl = t.mix(t.rng(c, .2, .9), fl, (.42, .26, .20, 1))
    fp = t.n('ShaderNodeBsdfPrincipled', {'Base Color': fl, 'Roughness': .5, 'Sheen Weight': .3, 'Specular IOR Level': .3}); ft = t.n('ShaderNodeBsdfTranslucent', {0: fl})
    f = t.n('ShaderNodeMixShader', {0: .35, 1: fp, 2: ft})
    s = t.n('ShaderNodeMixShader', {0: t.m('GREATER_THAN', k, 3.5), 1: st, 2: lf}); s = t.n('ShaderNodeMixShader', {0: t.m('GREATER_THAN', k, 4.5), 1: s, 2: f}); t.out(s); return m

def red_clover():
    m, t = material('red_clover')
    if not t: return m
    k = t.attr('k'); h = t.attr('h')
    st = _green(t, (.06, .10, .02), (.08, .12, .025), .2, .55, .6); lf = _green(t, (.035, .080, .015), (.045, .090, .016), .3, .45, .3, .35, chevron=True)
    fl = t.mix(t.rng(h, 0, .5), (.25, .10, .14, 1), (.55, .10, .30, 1)); fp = t.n('ShaderNodeBsdfPrincipled', {'Base Color': fl, 'Roughness': .5, 'Sheen Weight': .4}); ft = t.n('ShaderNodeBsdfTranslucent', {0: fl})
    f = t.n('ShaderNodeMixShader', {0: .3, 1: fp, 2: ft})
    s = t.n('ShaderNodeMixShader', {0: t.m('GREATER_THAN', k, 3.5), 1: st, 2: lf}); s = t.n('ShaderNodeMixShader', {0: t.m('GREATER_THAN', k, 4.5), 1: s, 2: f}); t.out(s); return m

def buttercup():
    """k 3 stem, 4 leaf/sepal, 6 glossy petal, 7 centre."""
    m, t = material('buttercup')
    if not t: return m
    k = t.attr('k'); h = t.attr('h'); back = t.n('ShaderNodeNewGeometry').outputs['Backfacing']
    st = _green(t, (.05, .10, .02), (.07, .12, .02), .22, .5, .4); lf = _green(t, (.03, .075, .013), (.04, .09, .015), .3, .4, .2, .4)
    pc = t.mix(t.m('MULTIPLY', back, .7), (1.0, .62, .0, 1), (.75, .62, .10, 1)); pc = t.mix(t.rng(h, .15, 0), pc, (.55, .45, .02, 1))
    pp = t.n('ShaderNodeBsdfPrincipled', {'Base Color': pc, 'Roughness': .30, 'Specular IOR Level': .5, 'Coat Weight': t.m('MULTIPLY', t.m('SUBTRACT', 1., back), .8), 'Coat Roughness': .04})
    pe = t.n('ShaderNodeMixShader', {0: .2, 1: pp, 2: t.n('ShaderNodeBsdfTranslucent', {0: (1, .7, .05, 1)})})
    ce = t.n('ShaderNodeBsdfPrincipled', {'Base Color': t.mix(t.attr('c'), (.20, .25, .03, 1), (.95, .60, .02, 1)), 'Roughness': .5})
    s = t.n('ShaderNodeMixShader', {0: t.m('GREATER_THAN', k, 3.5), 1: st, 2: lf}); s = t.n('ShaderNodeMixShader', {0: t.m('GREATER_THAN', k, 5.5), 1: s, 2: pe}); s = t.n('ShaderNodeMixShader', {0: t.m('GREATER_THAN', k, 6.5), 1: s, 2: ce}); t.out(s); return m

def ground():
    """Meadow floor between the grass: dark soil, dry grass, a little moss."""
    m, t = material('ground')
    if not t: return m
    ob = t.coord('Object'); n1 = t.noise(ob, 3., 4); n2 = t.noise(ob, 40., 4, .6); n3 = t.noise(t.scl(ob, (260, 60, 260)), 1., 3, .6); vo = t.vor(ob, 120.)
    col = t.mix(t.rng(n1, .35, .65), (.022, .017, .011, 1), (.040, .031, .018, 1)); col = t.mix(t.m('MULTIPLY', t.rng(n3, .40, .70), .85), col, (.15, .12, .065, 1))
    col = t.mix(t.m('MULTIPLY', t.rng(n2, .50, .70), .7), col, (.035, .060, .014, 1))
    b = t.bump(t.m('ADD', t.m('MULTIPLY', n3, .6), t.m('MULTIPLY', vo, .4)), .002, .8)
    t.out(t.n('ShaderNodeBsdfPrincipled', {'Base Color': col, 'Roughness': .9, 'Specular IOR Level': .25, 'Normal': b})); return m

def far_ground():
    """The field beyond the detailed meadow: sward seen at grazing angles, with flower speckle."""
    m, t = material('far_ground')
    if not t: return m
    ob = t.coord('Object'); n1 = t.noise(ob, .08, 4); n2 = t.noise(ob, .7, 4); sp = t.vor(ob, 3.)
    col = t.mix(t.rng(n1, .35, .65), (.050, .085, .016, 1), (.11, .13, .03, 1)); col = t.mix(t.m('MULTIPLY', t.rng(n2, .55, .75), .5), col, (.16, .14, .07, 1))
    col = t.mix(t.m('MULTIPLY', t.rng(sp, .05, .0), t.rng(n2, .3, .6)), col, (.6, .6, .55, 1))
    t.out(t.n('ShaderNodeBsdfPrincipled', {'Base Color': col, 'Roughness': 1., 'Specular IOR Level': 0., 'Normal': t.bump(n2, .05, .5)})); return m

def tree():
    """k 0 foliage (leaf-clump shading), 1 trunk. With distance from the eye the foliage loses saturation and relief and drifts to blue-grey;
    the haze group then adds the air light on top."""
    m, t = material('tree')
    if not t: return m
    k = t.attr('k'); h = t.attr('h'); ob = t.coord('Object'); rnd = t.rnd(); cl = t.vor(ob, 2.2); fl = t.vor(ob, 11.); n = t.noise(ob, .4, 3)
    far = t.rng(t.n('ShaderNodeCameraData').outputs['View Distance'], 100., 420., 0., 1.)
    col = t.mix(t.rng(n, .3, .7), (.014, .030, .008, 1), (.035, .058, .013, 1)); col = t.hsv(col, t.rng(rnd, 0, 1, .48, .53), 1, t.rng(rnd, 0, 1, .7, 1.3)); col = t.mix(t.m('MULTIPLY', t.rng(cl, .35, .0), .7), col, t.hsv(col, .5, 1.1, 1.9)); col = t.mix(t.m('MULTIPLY', t.rng(fl, .0, .25), .5), col, t.hsv(col, .5, 1, .35))
    b = t.bump(t.m('ADD', t.m('MULTIPLY', cl, .7), t.m('MULTIPLY', fl, .3)), .25, t.m('SUBTRACT', 1., t.m('MULTIPLY', far, .7)))
    col = t.mix(t.rng(h, .45, .15), col, t.hsv(col, .5, 1, .45))
    col = t.hsv(col, .5, t.m('SUBTRACT', 1., t.m('MULTIPLY', far, .45)), 1.); col = t.mix(t.m('MULTIPLY', far, .25), col, (.028, .040, .040, 1))
    fo = t.n('ShaderNodeMixShader', {0: .15, 1: t.n('ShaderNodeBsdfPrincipled', {'Base Color': col, 'Roughness': .75, 'Specular IOR Level': .15, 'Normal': b}), 2: t.n('ShaderNodeBsdfTranslucent', {0: t.hsv(col, .48, 1.2, 1.5)})})
    tr = t.n('ShaderNodeBsdfPrincipled', {'Base Color': (.03, .025, .02, 1), 'Roughness': .9})
    t.out(t.n('ShaderNodeMixShader', {0: t.m('GREATER_THAN', k, .5), 1: fo, 2: tr})); return m

def antenna():
    """Honeybee antenna: dark glossy scape, the flagellum velvety with sensilla. h: 0..1 along the part, k: 0 scape, 1 flagellum; c: segment phase."""
    m, t = material('antenna')
    if not t: return m
    k = t.attr('k'); c = t.attr('c'); ob = t.coord('Object'); n = t.noise(ob, 9000., 3, .6)
    hair = t.noise(t.scl(ob, (2500., 70000., 70000.)), 1., 2, .5)                          # fine sensilla: short streaks along the segment axis (x)
    col = t.mix(k, (.028, .019, .011, 1), (.045, .032, .022, 1)); ring = t.rng(t.m('ABSOLUTE', t.m('SINE', t.m('MULTIPLY', c, math.pi))), 0, .22, 1, 0)
    col = t.mix(t.m('MULTIPLY', ring, .65), col, (.11, .075, .045, 1)); col = t.mix(t.m('MULTIPLY', t.rng(hair, .55, .75), t.m('MULTIPLY', k, .5)), col, (.16, .13, .09, 1))
    b = t.bump(t.m('ADD', t.m('ADD', t.m('MULTIPLY', n, .5), t.m('MULTIPLY', ring, .7)), t.m('MULTIPLY', t.m('MULTIPLY', hair, k), .6)), .000004, .7)
    p = t.n('ShaderNodeBsdfPrincipled', {'Base Color': col, 'Roughness': t.rng(k, 0, 1, .30, .42), 'Specular IOR Level': .5, 'Coat Weight': t.rng(k, 0, 1, .45, .22), 'Coat Roughness': .14,
                                         'Sheen Weight': t.rng(k, 0, 1, .3, .75), 'Sheen Roughness': .28, 'Sheen Tint': (.78, .70, .56, 1), 'Normal': b})
    t.out(p); return m

def leg():
    """Honeybee foreleg: yellow-brown cuticle (darker femur, lighter tarsus, dark joints), k 0 cuticle, 1 claw, 2 bristle (golden brown, not creamy)."""
    m, t = material('leg')
    if not t: return m
    ob = t.coord('Object'); n = t.noise(ob, 6000., 3); h = t.attr('h'); k = t.attr('k'); c = t.attr('c')
    col = t.mix(h, (.10, .058, .018, 1), (.19, .115, .035, 1)); col = t.mix(t.m('MULTIPLY', t.rng(c, .92, 1.), .7), col, (.035, .020, .008, 1))
    col = t.mix(t.m('GREATER_THAN', k, .5), col, (.020, .013, .008, 1)); col = t.mix(t.m('GREATER_THAN', k, 1.5), col, (.26, .16, .055, 1))
    t.out(t.n('ShaderNodeBsdfPrincipled', {'Base Color': col, 'Roughness': t.rng(k, 0, 2, .50, .60), 'Specular IOR Level': .32, 'Coat Weight': t.rng(k, 0, 2, .10, 0), 'Coat Roughness': .25,
                                           'Sheen Weight': .22, 'Sheen Roughness': .35, 'Sheen Tint': (.85, .60, .30, 1), 'Normal': t.bump(n, .000004, .5)})); return m

def proboscis():
    """k 0 galea / sheath (dark brown, glossy), 1 glossa (amber, translucent, annulated by c), 2 glossal hair (pale amber)."""
    m, t = material('proboscis')
    if not t: return m
    k = t.attr('k'); c = t.attr('c'); ob = t.coord('Object'); n = t.noise(ob, 8000., 3)
    ring = t.rng(t.m('ABSOLUTE', t.m('SINE', t.m('MULTIPLY', c, math.pi))), 0, .35, 1, 0)
    gl = t.mix(t.m('MULTIPLY', ring, .55), (.30, .115, .018, 1), (.13, .045, .008, 1))
    col = t.mix(t.m('GREATER_THAN', k, .5), (.045, .024, .010, 1), gl); col = t.mix(t.m('GREATER_THAN', k, 1.5), col, (.34, .16, .035, 1))
    p = t.n('ShaderNodeBsdfPrincipled', {'Base Color': col, 'Roughness': t.rng(k, 0, 1, .30, .36), 'Specular IOR Level': .45, 'Coat Weight': t.rng(k, 0, 1, .40, .25), 'Coat Roughness': .12,
                                         'Subsurface Weight': t.rng(k, 0, 1, 0, .35), 'Subsurface Radius': (1., .40, .10), 'Subsurface Scale': .00005,
                                         'Sheen Weight': t.rng(k, 0, 1, .08, .18), 'Sheen Roughness': .3, 'Sheen Tint': (.85, .55, .25, 1), 'Normal': t.bump(t.m('ADD', n, ring), .000003, .5)})
    t.out(p); return m

# --------------------------------------------------------------------------- air
NEAR = {'antenna', 'leg', 'proboscis', 'floret_i', 'pollen'}
def haze(sun, sky=None, sky_e=1., beta=.00035, warm=(1.0, .80, .58), lobe=.2, beta2=.0010, d2=80., tint=(.78, .87, 1.0)):
    """Aerial perspective in every material (after Squirrel View's air.py): along the camera ray the surface fades into the sky's own colour
    near the horizon in that direction (same sky texture), plus a little warm forward scatter toward the sun.
    A second, bluer veil (horizon colour x tint) starts d2 metres out, so the woodland and hills go blue-grey and soft while the meadow is untouched;
    far away the plain horizon colour wins again, so the ground still meets the sky without a seam."""
    g = bpy.data.node_groups.new('haze', 'ShaderNodeTree'); g.interface.new_socket('Shader', in_out='INPUT', socket_type='NodeSocketShader'); g.interface.new_socket('Shader', in_out='OUTPUT', socket_type='NodeSocketShader')
    t = NT(g, False); gi, go = t.n('NodeGroupInput'), t.n('NodeGroupOutput'); lp = t.n('ShaderNodeLightPath').outputs
    f = t.m('MULTIPLY', lp['Is Camera Ray'], t.m('SUBTRACT', 1., t.m('EXPONENT', t.m('MULTIPLY', t.m('MAXIMUM', t.m('SUBTRACT', lp['Ray Length'], 2.), 0.), -beta))))
    inc = t.n('ShaderNodeNewGeometry').outputs['Incoming']; x, y, z = t.sep(inc); dv = t.v('NORMALIZE', t.n('ShaderNodeCombineXYZ', {0: t.m('MULTIPLY', x, -1.), 1: t.m('MULTIPLY', y, -1.), 2: t.m('MAXIMUM', t.m('MULTIPLY', z, -1.), .035)}))
    sk = t.n('ShaderNodeTexSky')
    for k, v in (sky or {}).items(): setattr(sk, k, v)
    t.put(sk.inputs[0], dv)
    c = t.m('MAXIMUM', t.v('DOT_PRODUCT', dv, tuple(np.asarray(sun, float)), 'Value'), 0.)
    a = t.n('ShaderNodeEmission', {'Color': sk, 'Strength': sky_e * .75}); b = t.n('ShaderNodeEmission', {'Color': (*warm, 1), 'Strength': t.m('MULTIPLY', t.m('POWER', c, 12.), lobe * sky_e)})
    f2 = t.m('MULTIPLY', lp['Is Camera Ray'], t.m('SUBTRACT', 1., t.m('EXPONENT', t.m('MULTIPLY', t.m('MAXIMUM', t.m('SUBTRACT', lp['Ray Length'], d2), 0.), -beta2))))
    a2 = t.n('ShaderNodeEmission', {'Color': t.mix(1., sk, (*tint, 1), 'MULTIPLY'), 'Strength': sky_e * .75})
    s2 = t.n('ShaderNodeMixShader', {0: f2, 1: gi.outputs[0], 2: t.n('ShaderNodeAddShader', {0: a2, 1: b})})
    t.put(go.inputs[0], t.n('ShaderNodeMixShader', {0: f, 1: s2, 2: t.n('ShaderNodeAddShader', {0: a, 1: b})}))
    for m in bpy.data.materials:
        if m.name in NEAR or not m.node_tree: continue
        for o in [n for n in m.node_tree.nodes if n.bl_idname == 'ShaderNodeOutputMaterial']:
            l = o.inputs[0].links
            if not l: continue
            s = l[0].from_socket; q = m.node_tree.nodes.new('ShaderNodeGroup'); q.node_tree = g; m.node_tree.links.new(s, q.inputs[0]); m.node_tree.links.new(q.outputs[0], o.inputs[0])
        m.cycles.emission_sampling = 'NONE'
    return g

# =========================================================================== long film only (BEE_SEG=new): hive, stand, lawn soil, entrance bees.
# Built before haze(), so they get the air like everything else. Nothing above uses them: the 6 s film's materials are unchanged.
ENT_LOCAL = (.255, 0., .375)                    # hive entrance in hive-local object coordinates (world_long.ENTRANCE; the hive objects sit at HIVE_C, turned to HIVE_AZ)

def _edge(t):
    """Box-local attributes -> (distance to the nearest edge of the face being shaded, [distance to the x, y, z faces]). Second smallest of h - |l|."""
    a = [t.m('SUBTRACT', t.attr(hk), t.m('ABSOLUTE', t.attr(lk))) for lk, hk in (('lx', 'hx'), ('ly', 'hy'), ('lz', 'hz'))]
    mn = t.m('MINIMUM', t.m('MINIMUM', a[0], a[1]), a[2]); mx = t.m('MAXIMUM', t.m('MAXIMUM', a[0], a[1]), a[2])
    return t.m('SUBTRACT', t.m('SUBTRACT', t.m('ADD', t.m('ADD', a[0], a[1]), a[2]), mn), mx), a

def _lpos(t, k=(1., 1., 1.)): return t.scl(t.n('ShaderNodeCombineXYZ', {0: t.attr('lx'), 1: t.attr('ly'), 2: t.attr('lz')}).outputs[0], k)

def _ent_stain(t, ob, rx=.13, ry=.11, rz=.07):
    """0..1: how much bee traffic has browned the wood and paint round the entrance (propolis, wax, dirt), broken up by noise."""
    d = t.v('LENGTH', t.scl(t.v('SUBTRACT', ob, ENT_LOCAL), (1 / rx, 1 / ry, 1 / rz)), out='Value')
    return t.m('MULTIPLY', t.rng(d, 1.5, .25, 0., 1., True), t.rng(t.noise(ob, 70., 4, .6), .25, .65, .45, 1.))

def hive_paint():
    """Hive boxes and roof skirt: k 0 cream, 1 pale blue, 2 pale yellow, 3 off-white. Old exterior paint: sun-chalked, rain streaks under the box tops,
    green grime splashed up from the ground, propolis in the box seams and round the entrance, paint worn through to grey wood on the edges and in chips,
    hand-holds (p) grubby; brushed paint over wood grain in the bump."""
    m, t = material('hive_paint')
    if not t: return m
    k = t.attr('k'); c = t.attr('c'); p = t.attr('p'); ob = t.coord('Object'); wz = t.sep(t.n('ShaderNodeNewGeometry').outputs['Position'])[2]
    d2, ax = _edge(t); dz = ax[2]; lz = t.attr('lz'); hz = t.attr('hz')
    # albedos kept well under white: the low sun strikes the hive's sides about 3x harder than the ground (test stills: brighter ones burnt out to white)
    col = t.mix(t.m('GREATER_THAN', k, .5), (.47, .38, .22, 1), (.20, .32, .42, 1)); col = t.mix(t.m('GREATER_THAN', k, 1.5), col, (.52, .38, .12, 1)); col = t.mix(t.m('GREATER_THAN', k, 2.5), col, (.40, .40, .37, 1))
    col = t.hsv(col, t.rng(c, 0, 1, .495, .505), t.rng(c, 0, 1, .92, 1.05), t.rng(c, 0, 1, .95, 1.03))
    n1 = t.noise(ob, 3.2, 4, .55); n2 = t.noise(t.scl(ob, (26., 26., 1.6)), 1., 3, .55); nb = t.noise(ob, 55., 4, .6)
    col = t.mix(t.m('MULTIPLY', t.rng(n1, .42, .72), .55), col, t.hsv(col, .5, .80, 1.02))                                          # sun-chalked, paler and flatter
    drip = t.m('ADD', .35, t.m('MULTIPLY', .65, t.rng(t.m('SUBTRACT', hz, lz), 0., .13, 1., 0.)))                                   # rain streaks hang under each box top
    col = t.mix(t.m('MULTIPLY', t.m('MULTIPLY', t.rng(n2, .45, .78), drip), .42), col, t.hsv(col, .5, .75, .60))
    col = t.mix(t.m('MULTIPLY', t.rng(wz, .62, .40), t.rng(t.noise(ob, 14., 4), .3, .7, .35, .85)), col, (.20, .22, .15, 1))        # green-grey grime splashed up from the ground
    seam = t.m('MULTIPLY', t.rng(dz, .0055, .0015), t.rng(t.noise(ob, 90., 3), .3, .6, .4, 1.))                                     # propolis squeezed out of the box joints
    col = t.mix(t.m('MULTIPLY', seam, .85), col, (.11, .065, .028, 1))
    thr = t.m('ADD', .0015, t.m('MULTIPLY', .0075, t.rng(nb, .30, .78)))
    wear = t.n('ShaderNodeMapRange', {0: d2, 1: thr, 2: t.m('MULTIPLY', thr, .45), 3: 0., 4: 1.}).outputs[0]                        # paint worn off the edges, unevenly
    chip = t.m('MULTIPLY', t.rng(t.noise(ob, 24., 5, .65), .69, .73), t.rng(t.noise(ob, 2.5, 2), .52, .70))                       # a few flaked patches
    bare = t.m('MAXIMUM', wear, chip)
    gr = t.noise(_lpos(t, (3., 3., 140.)), 1., 4, .6)
    wood = t.mix(t.rng(gr, .35, .65), (.30, .27, .22, 1), (.19, .16, .12, 1))
    col = t.mix(bare, col, wood)
    col = t.mix(t.m('MULTIPLY', p, .8), col, t.hsv(col, .5, .7, .42))                                                              # grubby hand-holds
    st = _ent_stain(t, ob); col = t.mix(t.m('MULTIPLY', st, .85), col, (.085, .052, .022, 1))
    rgh = t.m('ADD', t.rng(n1, 0, 1, .48, .66), t.m('MULTIPLY', bare, .22)); rgh = t.m('SUBTRACT', rgh, t.m('MULTIPLY', t.m('MAXIMUM', seam, st), .18))
    hgt = t.m('ADD', t.m('ADD', t.m('MULTIPLY', t.rng(gr, .3, .7), .55), t.m('MULTIPLY', t.noise(ob, 700., 2), .25)), t.m('MULTIPLY', t.m('SUBTRACT', 1., bare), .5))
    p_ = t.n('ShaderNodeBsdfPrincipled', {'Base Color': col, 'Roughness': rgh, 'Specular IOR Level': .38, 'Normal': t.bump(hgt, .0005, .35)})
    t.out(p_); return m

def hive_wood():
    """Bare outdoor timber (bottom board, landing board, stand): silver-grey weathered softwood with brown where it is sheltered, grain and drying cracks
    along the board (local x), algae near the ground, bee traffic stain round the entrance."""
    m, t = material('hive_wood')
    if not t: return m
    c = t.attr('c'); ob = t.coord('Object'); wz = t.sep(t.n('ShaderNodeNewGeometry').outputs['Position'])[2]; d2, ax = _edge(t)
    gr = t.noise(_lpos(t, (2.2, 110., 110.)), 1., 5, .62); fine = t.noise(_lpos(t, (14., 900., 900.)), 1., 2, .5)
    crack = t.rng(t.noise(_lpos(t, (1.2, 260., 260.)), 1., 3, .5), .74, .80)
    col = t.mix(t.rng(gr, .35, .66), (.23, .21, .18, 1), (.12, .105, .085, 1)); col = t.hsv(col, t.rng(c, 0, 1, .49, .51), t.rng(c, 0, 1, .8, 1.25), t.rng(c, 0, 1, .82, 1.1))
    col = t.mix(t.m('MULTIPLY', t.rng(t.noise(ob, 4., 3), .45, .75), .55), col, (.30, .21, .13, 1))                                    # less weathered, browner patches
    col = t.mix(t.m('MULTIPLY', t.rng(wz, .16, .02), .8), col, (.10, .12, .055, 1))                                                     # algae near the ground
    col = t.mix(t.m('MULTIPLY', t.rng(d2, .004, .0), .35), col, (.12, .10, .08, 1))
    col = t.mix(t.m('MULTIPLY', crack, .9), col, (.05, .04, .03, 1))
    st = _ent_stain(t, ob, .16, .12, .05); col = t.mix(t.m('MULTIPLY', st, .9), col, (.07, .045, .02, 1))
    hgt = t.m('SUBTRACT', t.m('ADD', t.m('MULTIPLY', gr, .6), t.m('MULTIPLY', fine, .25)), t.m('MULTIPLY', crack, .8))
    t.out(t.n('ShaderNodeBsdfPrincipled', {'Base Color': col, 'Roughness': t.m('SUBTRACT', .86, t.m('MULTIPLY', st, .25)), 'Specular IOR Level': .3, 'Normal': t.bump(hgt, .0008, .55)})); return m

def hive_metal():
    """Galvanised steel sheet on the roof: spangle crystals of slightly different sheen, dull white-rust patches, grime specks, a little rust at the folds."""
    m, t = material('hive_metal')
    if not t: return m
    ob = t.coord('Object'); d2, _ = _edge(t); sp = t.sep(t.vor(ob, 32., 'F1', 'Color'))[0]
    dull = t.m('MULTIPLY', t.rng(t.noise(ob, 4.5, 4, .6), .50, .72), .8); spk = t.m('MULTIPLY', t.rng(t.vor(ob, 150., 'F1', 'Distance'), .10, .04), t.rng(t.noise(ob, 8., 3), .5, .7))
    rust = t.m('MULTIPLY', t.rng(d2, .006, .0), t.rng(t.noise(ob, 40., 4), .5, .75))
    col = t.mix(dull, t.hsv((.52, .53, .54, 1), .5, 1., t.rng(sp, 0, 1, .9, 1.08)), (.50, .50, .47, 1)); col = t.mix(t.m('MULTIPLY', rust, .7), col, (.28, .13, .05, 1)); col = t.mix(spk, col, (.06, .055, .04, 1))
    mt = t.m('SUBTRACT', 1., t.m('MAXIMUM', t.m('MAXIMUM', t.m('MULTIPLY', dull, .7), spk), rust))
    rg = t.m('ADD', t.rng(sp, 0, 1, .22, .40), t.m('MULTIPLY', t.m('MAXIMUM', dull, rust), .40))
    t.out(t.n('ShaderNodeBsdfPrincipled', {'Base Color': col, 'Metallic': mt, 'Roughness': rg, 'Normal': t.bump(t.m('ADD', sp, t.m('MULTIPLY', t.noise(ob, 300., 2), .5)), .00015, .3)})); return m

def concrete():
    """Cast concrete pads under the stand legs: grey with aggregate and pores, weathered darker, lichen (grey-green crusts and orange Xanthoria rosettes), moss at the foot."""
    m, t = material('concrete')
    if not t: return m
    ob = t.coord('Object'); wz = t.sep(t.n('ShaderNodeNewGeometry').outputs['Position'])[2]; c = t.attr('c')
    ag = t.sep(t.vor(ob, 260., 'F1', 'Color'))[0]; pore = t.rng(t.vor(ob, 420., 'F1', 'Distance'), .10, .03)
    col = t.mix(t.rng(ag, .2, .9), (.20, .19, .17, 1), (.29, .28, .25, 1)); col = t.hsv(col, .5, 1., t.rng(c, 0, 1, .9, 1.1))
    col = t.mix(t.m('MULTIPLY', t.rng(t.noise(ob, 6., 4), .4, .75), .55), col, (.17, .17, .15, 1))
    col = t.mix(t.m('MULTIPLY', pore, .8), col, (.08, .08, .07, 1))
    crust = t.rng(t.noise(ob, 14., 5, .6), .64, .68); col = t.mix(crust, col, (.42, .45, .36, 1))
    xan = t.m('MULTIPLY', t.rng(t.vor(ob, 28., 'F1', 'Distance'), .22, .14), t.rng(t.noise(ob, 5., 3), .58, .66)); col = t.mix(xan, col, (.55, .30, .05, 1))
    col = t.mix(t.m('MULTIPLY', t.rng(wz, .035, -.01), .85), col, (.05, .085, .02, 1))
    t.out(t.n('ShaderNodeBsdfPrincipled', {'Base Color': col, 'Roughness': .92, 'Specular IOR Level': .25, 'Normal': t.bump(t.m('SUBTRACT', t.m('MULTIPLY', ag, .4), pore), .0012, .7)})); return m

def brick():
    """A weathered clay brick (weight on the roof): red-brown, burnt patches, old mortar in the corners, pitted."""
    m, t = material('brick')
    if not t: return m
    ob = t.coord('Object'); d2, _ = _edge(t); c = t.attr('c'); n = t.noise(ob, 9., 4, .6); pit = t.rng(t.vor(ob, 180., 'F1', 'Distance'), .12, .04)
    col = t.mix(t.rng(n, .35, .7), (.30, .10, .05, 1), (.20, .07, .035, 1)); col = t.hsv(col, .5, 1., t.rng(c, 0, 1, .9, 1.1))
    col = t.mix(t.m('MULTIPLY', t.rng(d2, .008, .001), t.rng(t.noise(ob, 30., 4), .45, .7)), col, (.36, .34, .30, 1)); col = t.mix(t.m('MULTIPLY', pit, .7), col, (.08, .03, .02, 1))
    t.out(t.n('ShaderNodeBsdfPrincipled', {'Base Color': col, 'Roughness': .9, 'Specular IOR Level': .3, 'Normal': t.bump(t.m('SUBTRACT', n, pit), .001, .6)})); return m

def hive_cavity():
    """The dark inside of the hive seen through the entrance slot."""
    m, t = material('hive_cavity')
    if not t: return m
    t.out(t.n('ShaderNodeBsdfPrincipled', {'Base Color': (.006, .0045, .003, 1), 'Roughness': .9, 'Specular IOR Level': .2})); return m

def soil():
    """Bare trodden soil under and in front of the hive (h: 0 centre .. 1 rim, where it blends into the meadow floor): dry crumbly earth, dead grass,
    small stones, a few dark specks (dead bees and debris carried out of the hive)."""
    m, t = material('soil')
    if not t: return m
    h = t.attr('h'); ob = t.coord('Object'); n1 = t.noise(ob, 2.2, 4, .6); n2 = t.noise(ob, 60., 4, .6); n3 = t.noise(ob, 9., 3, .55)
    col = t.mix(t.rng(n1, .32, .72), (.15, .112, .075, 1), (.075, .056, .036, 1)); col = t.mix(t.rng(n2, .55, .75), col, (.20, .165, .12, 1))       # dry brown earth, damper patches
    col = t.mix(t.m('MULTIPLY', t.rng(n3, .55, .72), .6), col, (.055, .062, .03, 1))                                                     # moss and fine weed seedlings
    straw = t.m('MULTIPLY', t.rng(t.noise(t.scl(ob, (240., 30., 240.)), 1., 3, .5), .64, .70), t.rng(t.noise(ob, 3., 2), .3, .6)); col = t.mix(straw, col, (.30, .24, .12, 1))
    stone = t.rng(t.vor(ob, 140., 'F1', 'Distance'), .17, .11); col = t.mix(t.m('MULTIPLY', stone, .8), col, (.21, .20, .18, 1))
    spec = t.m('MULTIPLY', t.rng(t.vor(ob, 45., 'F1', 'Distance'), .05, .025), t.rng(h, .9, .4)); col = t.mix(spec, col, (.02, .014, .008, 1))
    rim = t.rng(h, .55, 1., 0., 1., True); col = t.mix(rim, col, t.mix(t.rng(t.noise(ob, 40., 4), .5, .7), (.030, .024, .014, 1), (.035, .060, .014, 1)))
    t.out(t.n('ShaderNodeBsdfPrincipled', {'Base Color': col, 'Roughness': .95, 'Specular IOR Level': .2, 'Normal': t.bump(t.m('ADD', t.m('MULTIPLY', n2, .5), t.m('MULTIPLY', stone, .8)), .0015, .7)})); return m

def bee_body():
    """Small flying honeybees: k 0 head (dark, glossy eyes), 1 thorax (brown, golden fuzz), 2 abdomen (amber and dark bands, h front 0 .. tip 1)."""
    m, t = material('bee_body')
    if not t: return m
    k = t.attr('k'); h = t.attr('h')
    band = t.m('GREATER_THAN', t.m('SINE', t.m('MULTIPLY', t.m('ADD', h, .06), math.pi * 7.)), .15)
    ab = t.mix(band, (.36, .17, .03, 1), (.03, .02, .012, 1)); ab = t.mix(t.rng(h, .55, .85), ab, (.035, .022, .012, 1))
    col = t.mix(t.m('GREATER_THAN', k, .5), (.022, .017, .012, 1), (.15, .095, .04, 1)); col = t.mix(t.m('GREATER_THAN', k, 1.5), col, ab)
    t.out(t.n('ShaderNodeBsdfPrincipled', {'Base Color': col, 'Roughness': t.rng(k, 0, 2, .30, .45), 'Specular IOR Level': .5, 'Sheen Weight': t.rng(k, 0, 2, .2, .7), 'Sheen Roughness': .3, 'Sheen Tint': (.9, .75, .45, 1)})); return m

def wing_blur():
    """The blur of beating wings: mostly transparent, a faint glassy sheen, densest at the two ends of the stroke (h 0 and 1), fading to the tips (c)."""
    m, t = material('wing_blur')
    if not t: return m
    h = t.attr('h'); c = t.attr('c'); ends = t.m('SUBTRACT', 1., t.m('POWER', t.m('SINE', t.m('MULTIPLY', h, math.pi)), 2.))
    a = t.m('MULTIPLY', t.m('ADD', .07, t.m('MULTIPLY', ends, .22)), t.m('SUBTRACT', 1., t.m('POWER', c, 4.)))
    t.out(t.n('ShaderNodeBsdfPrincipled', {'Base Color': (.55, .55, .56, 1), 'Roughness': .25, 'Specular IOR Level': .5, 'Alpha': a})); return m
