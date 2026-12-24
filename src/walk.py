"""Part 3 (BEE_SEG=hive), WP-A: the walking rig's numbers and pure-numpy geometry, shared by film_hive.py (venv Python) and the BEE_SEG=hive branches
of bee_scene.py (Blender). No bpy here. Camera space as bee_scene: x right, y up, -z forward (metres).
The antenna and leg numbers are COPIES of bee_scene.py's (ANT_ROOT, LS, LF, the elbow formula, hip_c, Lfe/Lti/Lta): change them together."""
import numpy as np

# ---------------------------------------------------------------- antennae (bee_scene.antennae / pose_antennae)
ANT_ROOT = np.array([.00034, .00050, -.00030])   # camera space; the left antenna mirrors x
LS, LF = .00112, .00330                           # scape, pedicel + flagellum
ANT_K = 3.0                                       # flight draw scale
SIDE = {'L': -1, 'R': 1}
KI = {'L': 0, 'R': 1}
PH = ((1.7, 3.1, .3, 2.2), (1.25, 2.6, 1.9, .7))   # (f1, f2, p1, p2) per antenna, as pose_antennae

def ant_al(t, nm, land=0.):
    """elbow angle (rad) at scene time t (pose_antennae: .80 + .10 land + (.05, -.04) + .03 sin(2 pi .9 t + p1))."""
    k = KI[nm]; return .80 + .10 * land + (.05, -.04)[k] + .03 * np.sin(2 * np.pi * .9 * np.asarray(t, float) + PH[k][2])

def ant_wobble(t, nm):
    """pose_antennae's own small searching motion (added to lift, spread when there is no touch): (n, 2)."""
    f1, f2, p1, p2 = PH[KI[nm]]; t = np.asarray(t, float)
    return np.stack([.035 * np.sin(2 * np.pi * f1 * t + p1) + .015 * np.sin(2 * np.pi * f2 * t + p2), .025 * np.sin(2 * np.pi * f1 * .8 * t + p2)], -1)

def ant_reach(al):
    """root-to-tip distance of the elbowed antenna (the tip lies exactly on the chord direction D, see pose_antennae.geom)."""
    al = np.asarray(al, float); be = np.arcsin(np.minimum(.99, LS * np.sin(al) / LF)); return LS * np.cos(al) + LF * np.cos(be)

def ant_dir(lift, spread, side):
    lift, spread = np.asarray(lift, float), np.asarray(spread, float)
    return np.stack([np.cos(lift) * np.sin(spread) * side, np.sin(lift), -np.cos(lift) * np.cos(spread)], -1)

def ant_root(side): return ANT_ROOT * np.array([side, 1, 1])

def ant_tip_cam(lift, spread, nm, al, kk=1.):
    """camera-space tip of antenna nm for effective (lift, spread), elbow al, draw scale kk."""
    s = SIDE[nm]; return np.asarray(kk, float)[..., None] * (ant_root(s) + ant_reach(al)[..., None] * ant_dir(lift, spread, s))

def ant_aim(c, nm, kk=1.):
    """(lift, spread, distance from the root) that point the antenna chord at the camera-space point c (drawn at scale kk)."""
    s = SIDE[nm]; d = np.asarray(c, float) / np.asarray(kk, float)[..., None] - ant_root(s); n = np.linalg.norm(d, axis=-1); D = d / n[..., None]
    return np.arcsin(np.clip(D[..., 1], -1, 1)), np.arctan2(s * D[..., 0], -D[..., 2]), n

# ---------------------------------------------------------------- front legs (bee_scene.legs)
LFE, LTI, LTA = .0019, .0019, .0021               # femur, tibia, tarsus
HIP_C = lambda side: np.array([side * .0006, -.0012, .0006])     # camera/body space, from the eye
TARSUS_RISE = .38                                  # rad: the tarsus rises from the claws toward the ankle
STEP_LIFT = .00035                                 # swing height of a foot (as the daisy steps)
TUCK_C = lambda side: np.array([side * .0010, -.0033, .0012])    # folded under and behind the head (out of view), camera/body space
HANG_C = np.array([0, .6, .8]) / np.linalg.norm([0, .6, .8])     # ankle -> foot hangs down-forward when tucked
BULGE_C = lambda side: np.array([side * .0005, -.0003, -.0004])  # the swing-in arc

def tarsus_off(F, hip, up=np.array([0, 0, 1.])):
    """ankle - claws for a planted foot F (world) on a surface with normal `up`: the tarsus points from the claws toward the hip, rising TARSUS_RISE."""
    F, hip = np.asarray(F, float), np.asarray(hip, float); b = hip - F; b = b - up * (b @ up); b = b / (np.linalg.norm(b) + 1e-12)
    return LTA * (np.cos(TARSUS_RISE) * b + np.sin(TARSUS_RISE) * up)

# ---------------------------------------------------------------- gait (a walking worker honeybee; see film_hive.py for the sources)
def stride_len(v):
    """stride length (m) at walking speed v (m/s): ~5.5 mm at 3 cm/s, shorter when slow."""
    return .0030 + .085 * np.asarray(v, float)

def stride_freq(v):
    """stride frequency (Hz) = v / stride length: ~5.4 Hz at 3 cm/s, ~2.6 Hz at 1 cm/s, 0 standing."""
    v = np.maximum(np.asarray(v, float), 0.); return v / stride_len(v)

MID_FOOT = np.array([.0034, .0012])               # mid-stance claw position, body frame horizontal: (lateral out, forward of the eye) m
