"""Thin Blender layer (after Squirrel View's bl.py): numpy mesh dict -> Blender mesh, node helper, geometry-nodes instancer with wind, f-curves."""
import bpy, numpy as np, math, os
from mathutils import Matrix, Vector, Quaternion
from bpy_extras import anim_utils
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

def mesh(name, m, mat=None, smooth=True, attrs=('c', 'h', 'k')):
    """m: dict v, f4, f3, uv (per vertex), and per-vertex float attributes."""
    v = np.asarray(m['v'], np.float32); f4 = np.asarray(m.get('f4', np.zeros((0, 4))), np.int32); f3 = np.asarray(m.get('f3', np.zeros((0, 3))), np.int32)
    loops = np.concatenate([f4.ravel(), f3.ravel()]).astype(np.int32); sizes = np.concatenate([np.full(len(f4), 4), np.full(len(f3), 3)]).astype(np.int32)
    me = bpy.data.meshes.new(name); me.vertices.add(len(v)); me.vertices.foreach_set('co', v.ravel()); me.loops.add(len(loops)); me.loops.foreach_set('vertex_index', loops)
    me.polygons.add(len(sizes)); me.polygons.foreach_set('loop_start', (np.cumsum(sizes) - sizes).astype(np.int32))
    if 'uv' in m and m['uv'] is not None and len(m['uv']):
        l = me.uv_layers.new(name='UVMap'); l.uv.foreach_set('vector', np.asarray(m['uv'], np.float32)[loops].ravel())
    for k in attrs:
        if k in m: a = me.attributes.new(k, 'FLOAT', 'POINT'); a.data.foreach_set('value', np.asarray(m[k], np.float32).ravel())
    me.polygons.foreach_set('use_smooth', np.full(len(sizes), smooth, bool)); me.update()
    if mat: me.materials.append(mat)
    return me

def mesh_parts(name, parts, smooth=True):
    """One mesh from (mesh dict, material) pairs, with material slots."""
    import geo
    mm = geo.merge([p for p, _ in parts]); me = mesh(name, mm, None, smooth)
    for _, mat in parts: me.materials.append(mat)
    mi = np.concatenate([np.full(len(p['f4']), j) for j, (p, _) in enumerate(parts)] + [np.full(len(p['f3']), j) for j, (p, _) in enumerate(parts)]).astype(np.int32)
    me.polygons.foreach_set('material_index', mi); me.update(); return me

def obj(data, name=None, M=None, coll=None, parent=None):
    o = bpy.data.objects.new(name or (data.name if data else 'empty'), data); (coll or bpy.context.scene.collection).objects.link(o)
    if parent is not None: o.parent = parent
    if M is not None: o.matrix_world = M if not isinstance(M, np.ndarray) else Matrix(M.tolist())
    return o

def empty(name, loc=(0, 0, 0)):
    o = obj(None, name); o.empty_display_size = .02; o.location = tuple(map(float, loc)); return o

class NT:
    def __init__(s, nt, clear=True):
        s.nt = nt
        if clear: nt.nodes.clear()
    def n(s, t, i=None, **p):
        d = s.nt.nodes.new(t)
        for k, v in p.items(): setattr(d, k, v)
        for k, v in (i or {}).items(): s.put(d.inputs[k], v)
        return d
    def put(s, sock, v):
        if isinstance(v, bpy.types.Node): v = v.outputs[0]
        if isinstance(v, bpy.types.NodeSocket): s.nt.links.new(v, sock)
        else: sock.default_value = v
    def m(s, op, a, b=0., c=0., clamp=False): return s.n('ShaderNodeMath', {0: a, 1: b, 2: c}, operation=op, use_clamp=clamp).outputs[0]
    def v(s, op, a, b=(0, 0, 0), out=0): return s.n('ShaderNodeVectorMath', {0: a, 1: b}, operation=op).outputs[out]
    def mix(s, f, a, b, t='MIX'):
        d = s.nt.nodes.new('ShaderNodeMix'); d.data_type = 'RGBA'; d.blend_type = t; s.put(d.inputs[0], f); s.put(d.inputs[6], a); s.put(d.inputs[7], b); return d.outputs[2]
    def ramp(s, v, stops, interp='LINEAR'):
        d = s.n('ShaderNodeValToRGB', {0: v}); e = d.color_ramp; e.interpolation = interp
        while len(e.elements) < len(stops): e.elements.new(.5)
        for q, (p, c) in zip(e.elements, stops): q.position = p; q.color = (*c, 1) if len(c) == 3 else c
        return d.outputs[0]
    def rng(s, v, a, b, c=0., d=1., smooth=False): return s.n('ShaderNodeMapRange', {0: v, 1: a, 2: b, 3: c, 4: d}, interpolation_type='SMOOTHSTEP' if smooth else 'LINEAR').outputs[0]
    def attr(s, k, inst=False): return s.n('ShaderNodeAttribute', attribute_name=k, attribute_type='INSTANCER' if inst else 'GEOMETRY').outputs['Fac']
    def noise(s, uv, scale, detail=3., rough=.55, dist=0., dim='3D'): return s.n('ShaderNodeTexNoise', {'Vector': uv, 'Scale': scale, 'Detail': detail, 'Roughness': rough, 'Distortion': dist}, noise_dimensions=dim).outputs[0]
    def vor(s, uv, scale, feat='F1', out='Distance', rnd=1.): return s.n('ShaderNodeTexVoronoi', {'Vector': uv, 'Scale': scale, 'Randomness': rnd}, feature=feat).outputs[out]
    def scl(s, uv, k): return s.n('ShaderNodeVectorMath', {0: uv, 1: k}, operation='MULTIPLY').outputs[0]
    def hsv(s, c, h=.5, sa=1., v=1.): return s.n('ShaderNodeHueSaturation', {'Hue': h, 'Saturation': sa, 'Value': v, 'Color': c}).outputs[0]
    def sep(s, v): return s.n('ShaderNodeSeparateXYZ', {0: v}).outputs
    def bump(s, h, dist, strength=1., normal=None):
        i = {'Height': h, 'Distance': dist, 'Strength': strength}
        if normal: i['Normal'] = normal
        return s.n('ShaderNodeBump', i).outputs[0]
    def coord(s, k='Object'): return s.n('ShaderNodeTexCoord').outputs[k]
    def uv(s): return s.n('ShaderNodeUVMap').outputs[0]
    def rnd(s): return s.n('ShaderNodeObjectInfo').outputs['Random']
    def out(s, sh): s.n('ShaderNodeOutputMaterial', {0: sh})

def material(name):
    m = bpy.data.materials.get(name)
    if m: return m, None
    m = bpy.data.materials.new(name)
    try: m.use_nodes = True
    except Exception: pass
    return m, NT(m.node_tree)

# ------------------------------------------------------------------------------------------- instancer
_gn = {}
def _inst_tree(wind):
    """Geometry nodes: instance a collection's children on points (attributes rot = euler, scl, idx); with wind, sway each instance about its own
    origin: gusts that travel across the field (attributes wa = amplitude in rad, ph = phase)."""
    key = 'wind' if wind else 'still'
    if key in _gn: return _gn[key]
    g = bpy.data.node_groups.new('scatter_' + key, 'GeometryNodeTree'); g.interface.new_socket('Geometry', in_out='INPUT', socket_type='NodeSocketGeometry'); g.interface.new_socket('Set', in_out='INPUT', socket_type='NodeSocketCollection'); g.interface.new_socket('Geometry', in_out='OUTPUT', socket_type='NodeSocketGeometry')
    t = NT(g, False); gi = t.n('NodeGroupInput'); go = t.n('NodeGroupOutput')
    ci = t.n('GeometryNodeCollectionInfo', {'Collection': gi.outputs[1]}); ci.inputs['Separate Children'].default_value = True; ci.inputs['Reset Children'].default_value = True
    na = lambda k, ty: t.n('GeometryNodeInputNamedAttribute', {'Name': k}, data_type=ty).outputs[0]
    e = t.n('FunctionNodeEulerToRotation', {0: na('rot', 'FLOAT_VECTOR')}); ip = t.n('GeometryNodeInstanceOnPoints', {'Points': gi.outputs[0], 'Instance': ci.outputs[0], 'Pick Instance': True, 'Instance Index': na('idx', 'INT'), 'Rotation': e.outputs[0], 'Scale': na('scl', 'FLOAT_VECTOR')})
    res = ip.outputs[0]
    if wind:
        wd = (math.cos(WIND_AZ), math.sin(WIND_AZ), 0.); tm = t.n('GeometryNodeInputSceneTime').outputs['Seconds']; pos = t.n('GeometryNodeInputPosition').outputs[0]
        d = t.v('DOT_PRODUCT', pos, wd, 'Value'); wa = na('wa', 'FLOAT'); ph = na('ph', 'FLOAT')
        def wave(f, k, a, p0, pj):                     # a * sin(2 pi f t - k d + p0 + pj * ph)
            return t.m('MULTIPLY', t.m('SINE', t.m('ADD', t.m('ADD', t.m('MULTIPLY', tm, 2 * math.pi * f), t.m('MULTIPLY', d, -k)), t.m('ADD', p0, t.m('MULTIPLY', ph, pj)))), a)
        s1 = t.m('ADD', t.m('ADD', wave(.42, 1.3, .50, 0., .3), wave(.97, 3.1, .28, 1.7, .6)), t.m('ADD', wave(2.3, 6.0, .14, 3.1, 1.), wave(.11, .35, .45, .4, .1)))
        ang = t.m('MULTIPLY', t.m('ADD', s1, .35), wa)                                                     # leans a little downwind on average
        r1 = t.n('FunctionNodeAxisAngleToRotation', {'Axis': (-wd[1], wd[0], 0.), 'Angle': ang})
        a2 = t.m('MULTIPLY', t.m('ADD', wave(1.6, 4.0, .5, .9, 2.), wave(3.7, 8., .25, 2.2, 3.)), wa)       # sideways flutter
        r2 = t.n('FunctionNodeAxisAngleToRotation', {'Axis': wd, 'Angle': t.m('MULTIPLY', a2, .45)})
        rr = t.n('FunctionNodeRotateRotation', {'Rotation': r2.outputs[0], 'Rotate By': r1.outputs[0]})
        ri = t.n('GeometryNodeRotateInstances', {'Instances': res, 'Rotation': rr.outputs[0], 'Pivot Point': pos}); ri.inputs['Local Space'].default_value = False; res = ri.outputs[0]
    t.put(go.inputs[0], res); _gn[key] = g; return g
WIND_AZ = math.radians(200.)                           # the breeze blows from the north-east, toward the south-west

def scatter(name, meshes, pos, eul, scl, idx, attrs=None, wind=None, parent=None, coll=None):
    """Instance meshes (in index order) on points. attrs: extra per-point floats (read in shaders as INSTANCER attributes). wind: per-point amplitude (rad) or None."""
    co = bpy.data.collections.new(name + '_set')
    for i, me in enumerate(meshes): co.objects.link(bpy.data.objects.new(f'{name}_{i:03d}', me))
    pos = np.asarray(pos, np.float32).reshape(-1, 3); n = len(pos); scl = np.asarray(scl, np.float32); scl = np.repeat(scl[:, None], 3, 1) if scl.ndim == 1 else scl
    me = bpy.data.meshes.new(name + '_pts'); me.vertices.add(n); me.vertices.foreach_set('co', pos.ravel())
    a = me.attributes.new('rot', 'FLOAT_VECTOR', 'POINT'); a.data.foreach_set('vector', np.asarray(eul, np.float32).ravel()); a = me.attributes.new('scl', 'FLOAT_VECTOR', 'POINT'); a.data.foreach_set('vector', scl.ravel())
    a = me.attributes.new('idx', 'INT', 'POINT'); a.data.foreach_set('value', np.asarray(idx, np.int32).ravel())
    ex = dict(attrs or {})
    if wind is not None: ex['wa'] = np.broadcast_to(np.asarray(wind, np.float32), (n,)); ex.setdefault('ph', np.random.default_rng(n).uniform(0, 6.283, n))
    for k, v in ex.items(): a = me.attributes.new(k, 'FLOAT', 'POINT'); a.data.foreach_set('value', np.asarray(v, np.float32).ravel())
    me.update(); o = obj(me, name, coll=coll, parent=parent)
    m = o.modifiers.new('s', 'NODES'); m.node_group = _inst_tree(wind is not None); set_input(m, [s for s in m.node_group.interface.items_tree if s.name == 'Set'][0].identifier, co); return o

def set_input(m, ident, value):
    """Blender 5.2 moved Geometry Nodes modifier inputs from ID properties (m['Socket_1']) to RNA (m.properties.inputs.Socket_1.value)."""
    pr = getattr(m, 'properties', None); ins = getattr(pr, 'inputs', None) if pr is not None else None
    if ins is not None:
        for get in (lambda: getattr(ins, ident), lambda: ins[ident]):
            try: get().value = value; _say('modifier.properties.inputs'); return
            except Exception: pass
    m[ident] = value; _say('modifier[identifier] (pre-5.2 API)' + (' -- WARNING: 5.2+ RNA path failed, scatter may be empty' if ins is not None else ''))
_said = set()
def _say(k):
    if k not in _said: _said.add(k); print('@@ geometry-nodes input set via', k, flush=True)

def euler_from(X, Z):
    """XYZ euler angles of the frames with x-axis X and z-axis ~Z (n x 3 arrays)."""
    X = X / np.linalg.norm(X, axis=1, keepdims=True); Y = np.cross(Z, X); Y /= np.linalg.norm(Y, axis=1, keepdims=True) + 1e-12; Zz = np.cross(X, Y)
    return np.stack([np.arctan2(Y[:, 2], Zz[:, 2]), -np.arcsin(np.clip(X[:, 2], -1, 1)), np.arctan2(X[:, 1], X[:, 0])], 1)
def euler_z(Z, g):
    """Random twist about given z axes."""
    Z = Z / np.linalg.norm(Z, axis=1, keepdims=True); X = np.cross(Z, g.normal(0, 1, Z.shape)); return euler_from(X, Z)

# ------------------------------------------------------------------------------------------- animation
def animate(o, path, frames, vals, interp=1):
    """F-curves for a whole property at once (frames n, vals n x k); interp 1 = linear."""
    ad = o.animation_data or o.animation_data_create()
    if not ad.action: act = bpy.data.actions.new(o.name); slot = act.slots.new(id_type=o.id_type if hasattr(o, 'id_type') else 'OBJECT', name=o.name); ad.action = act; ad.action_slot = slot
    cb = anim_utils.action_ensure_channelbag_for_slot(ad.action, ad.action_slot); vals = np.asarray(vals, float).reshape(len(frames), -1)
    for k in range(vals.shape[1]):
        fc = cb.fcurves.new(path, index=k); fc.keyframe_points.add(len(frames)); fc.keyframe_points.foreach_set('co', np.stack([np.asarray(frames, float), vals[:, k]], 1).ravel()); fc.keyframe_points.foreach_set('interpolation', np.full(len(frames), interp, np.int32)); fc.extrapolation = 'CONSTANT'; fc.update()
def qcont(q):
    q = np.array(q, float); s = np.sign((q[1:] * q[:-1]).sum(1)); s[s == 0] = 1; q[1:] *= np.cumprod(s)[:, None]; return q
def drive(o, frames, loc=None, quat=None):
    o.rotation_mode = 'QUATERNION'
    if loc is not None: animate(o, 'location', frames, loc)
    if quat is not None: animate(o, 'rotation_quaternion', frames, qcont(quat))
def quat_of(Rm): return np.array(list(Matrix(np.asarray(Rm).tolist()).to_quaternion()))
