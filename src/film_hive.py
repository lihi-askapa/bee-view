"""Part 3 "Into the hive" (world_hive.py): the 750-row track build/track_hive.npz = scene frames 0..749 (25.0 s at 30 fps).
Rows 0..479 are COPIED from build/track_long.npz for every per-frame key ('fade' and 'seg' excepted); rows 480..749 are new: from the hover ~1.06 m
out she brakes and descends, hovers in front of the landing board with the legs coming forward, touches down (F_TOUCH), walks to the slot (a guard
walks out and meets her: antennae touching, F_GUARD), walks through the 10 mm slot into the dark (the eye adapts: ev ramps up), walks in under the
combs and tilts the view up into the alley v = 0 between combs 4 and 5. Frame 479 is rendered again in BEE_SEG=hive; it must match the long film.
film_long.py is imported read-only (sys.dont_write_bytecode) only for its bob() (the hover bob and wing-beat tremor in absolute scene time).
Run with the venv Python:  film_hive.py [BUILD_DIR] [--draft]
                           film_hive.py --v2   (the new ending up onto comb 5 -> build/track_hive_v2.npz; rows 0..689 from build/track_hive_v1.npz; see V2 ENDING)

JOIN (row 479 -> 480), C2 in the sense of the rendered rows:
  eye: the old rows are a smooth base + film_long.bob(t). The base state (p, v, a) at 479 is the quadratic through rows 477..479 (what the frames
       show; the long film's dense path stops dead at 16.0 s, 1 frame later, so its dense derivatives are not what the rows show). The new base
       is a designed path plus the residual (d0 + d1 dt + d2 dt^2 / 2) w(t), w = 1 - mj(dt / TAU); the bob continues and fades out near the board.
  rotation: row 479 continued with its angular velocity (rows 477..479), blended into the new gaze over TAU (film_long's rot_blend).
  foc (log), fst, ev, speed: the same residual blend; antL / antR continue film_long's formula (absolute time) and blend into the walking pose.

KEYS (per frame, NH = 750 rows; as track_long unless said):
  eye quat fwd up foc fst ev antL antR wing speed land fade t seg
     wing  1 in flight, 0 = wings folded (from F_TOUCH - 3 on): audio.py's own-wing buzz follows it
     land  0 on every new row (bee_scene.body_frame / legs and audio.py take the first..last landed row as ONE window: the daisy)
     antL / antR  (lift, spread) of each antenna BEFORE pose_antennae adds its own searching wobble; in BEE_SEG=hive that wobble is multiplied
                  by (1 - walk) on rows >= 480 (on walking rows the keys are the antennae's exact pose)
     seg   1 = 6 s film, 2 = long film, 3 = this part
  new per-frame keys (rows 0..479: neutral values that reproduce the long film):
     walk  (NH,)   0..1: the walking rig (legs on the floor plane, antennae at true size, wobble off); 0 on 0..479, ramps in over the final hover
     antk  (NH,)   antenna draw scale (bee_scene draws them ANT_K = 3x in flight); rows 0..479 = bee_scene's own formula value
     bq    (NH,4)  body (thorax) frame, quaternion w-first, camera convention (x right, y up, -z forward); = quat on 0..479 and in flight
     beye  (NH,3)  body reference point (the eye position without the head's own small motions); = eye on 0..479
     footL footR (NH,3)  world position of each front leg's claws (tarsus tip) on rows 480..749 (NaN on 0..479: bee_scene's own rules); tucked under the
                   head (as the long film) until ~F_TOUCH - 14, coming forward in the body frame, planted on the floor plane z = FLOOR_Z from F_TOUCH
     fcL fcR (NH,)  1 = that foot planted (stance, its position does not change), 0 = in the air (swing; 55..100 ms, 0.35 mm high)
     legu  (NH,)   0 = legs tucked (the long film's rule) .. 1 = walking rig (from F_TOUCH); bee_scene interpolates the tarsus direction with it
     tipL tipR (NH,3)  world position of each antenna tip as bee_scene poses it (walk.py's copy of its geometry; bee_scene's hive_report prints the
                   difference); NaN on 0..479. For WP-C: the guard's antenna tips meet these at the guard touch times in touch_hive
  non-per-frame: touch path path_new F0 copied unchanged (the mown ring and cut plants derive from path_new);
     touch_hive (n,) scene times (s) of antenna touches in part 3 (board taps, the guard); touch_hive_what (n,) 0 = floor/board, 1 = guard, 2 = slot roof
WINDOWS used: world_hive.py's, unchanged (approach 480..539, touchdown 540, walk 540..609 with the stop at the guard ~568..590, slot 610..639 (the eye
is under the reducer on rows 612..634), inside 640..749, look-up head saccades at 684 / 702 / 720 to 46 deg, fade 734..749).
GAIT numbers (walk.py): stride 3.0 mm + 0.085 s x speed (5.5 mm at 3 cm/s, ~5.4 strides/s; slower and shorter when slowing), duty factor 0.62,
front legs in antiphase (alternating tripod), body bob 0.07 mm twice per stride, sway 0.12 mm, body yaw 2 deg / roll 1.5 deg once per stride
(the eye keeps a third of the yaw and half the roll). Insect walking: Wilson 1966 (tripod gait), Full & Tu 1991 (body bob); a worker walks
1-5 cm/s; the numbers here are chosen in that range, not measured."""
import sys, os
sys.dont_write_bytecode = True
import numpy as np
from scipy.interpolate import PchipInterpolator, CubicHermiteSpline
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation as Ro
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import world_hive as H
import world_long as WL
import walk as WK
from world import FPS, unit, HERO_S

NH, OLD = H.NH, 480                       # rows 0..479 copied from track_long (row 479 is rendered again but its keys are the long film's)
I0 = 479; TS = I0 / FPS                   # the join: last old row
DT = 1 / 480; T3 = TS + np.arange(int(round((NH / FPS + .3 - TS) / DT)) + 1) * DT   # dense grid from the join to 25.3 s (same step as film_long)
TAU = 0.40
Z = np.array([0, 0, 1.]); D = np.radians
Rh = H.Rh()
FZ = H.FLOOR_Z; EH = H.EYE_H
F_TOUCH = H.F_TOUCH; T_TD = F_TOUCH / FPS
WIN = dict(F_APPROACH=H.F_APPROACH, F_TOUCH=H.F_TOUCH, F_WALK=H.F_WALK, F_GUARD=H.F_GUARD, F_SLOT=H.F_SLOT, F_INSIDE=H.F_INSIDE, F_FADE_OUT=H.F_FADE_OUT)

# ------------------------------------------------------------------ small maths (film.py / film_long.py helpers, explicit time)
def ss(a, b, x): t = np.clip((np.asarray(x, float) - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)
def mj(x): x = np.clip(x, 0, 1); return x ** 3 * (10 - 15 * x + 6 * x * x)
def sacct(t, K, v0=0.):
    o = np.zeros(len(t)) + v0; prev = v0
    for t0, v, d in K: o = o + mj((t - t0) / d) * (v - prev); prev = v
    return o
def wobt(t, f, seed, n=4): g = np.random.default_rng(seed); return sum(np.sin(2 * np.pi * f * g.uniform(.6, 1.5) * t + g.uniform(0, 6.28)) for _ in range(n)) / n ** .5
def perp(v, n): return unit(v - n * (v * n).sum(-1, keepdims=True))
def sm(x, s): return gaussian_filter1d(x, s / DT, axis=0, mode='nearest')
def fr(i): return i / FPS                                                  # frame -> scene time
def at(x, t): return np.stack([np.interp(t, T3, x[:, k]) for k in range(x.shape[1])], 1) if x.ndim == 2 else np.interp(t, T3, x)
def ang(a, b): return np.degrees(np.arccos(np.clip((a * b).sum(-1), -1, 1)))
def L2W(v): return np.asarray(v, float) @ Rh.T                             # hive-local vector -> world vector
def W2L(v): return np.asarray(v, float) @ Rh
def vec_az_pit(az, pit): a, p = D(az), D(pit); return np.stack([np.cos(p) * np.cos(a), np.cos(p) * np.sin(a), np.sin(p)], -1)
def az_of(v): return np.degrees(np.arctan2(v[..., 1], v[..., 0]))
def pit_of(v): return np.degrees(np.arcsin(np.clip(v[..., 2] / np.linalg.norm(v, axis=-1), -1, 1)))
def unwrap_deg(a): return np.degrees(np.unwrap(np.radians(a)))
def Rm(f, u): u = perp(u, f); x = unit(np.cross(f, u)); return np.stack([x, u, -f], -1)    # camera matrix: columns right, up, -forward
def bob_w(t):                                                              # film_long.bob (world): hover bob + side wobble + wing-beat tremor
    t = np.asarray(t, float)
    return np.stack([0 * t, 0 * t, .004 * np.sin(2 * np.pi * 3.3 * t)], 1) + HERO_S * (.005 * wobt(t, 1.1, 3))[:, None] \
        + np.stack([wobt(t, 37, 11), wobt(t, 41, 12), wobt(t, 43, 13)], 1) * .00022
def bob_parts(t):
    t = np.asarray(t, float)
    slow = np.stack([0 * t, 0 * t, .004 * np.sin(2 * np.pi * 3.3 * t)], 1) + HERO_S * (.005 * wobt(t, 1.1, 3))[:, None]
    trem = np.stack([wobt(t, 37, 11), wobt(t, 41, 12), wobt(t, 43, 13)], 1) * .00022
    return slow, trem

# ------------------------------------------------------------------ the old rows and the boundary state at row 479
BUILD = os.path.join(os.path.dirname(HERE), 'build')
LONG = {k: np.asarray(v) for k, v in np.load(os.path.join(BUILD, WL.TRACK_LONG)).items()}
assert len(LONG['eye']) == OLD
tr = np.arange(OLD) / FPS
import film_long as FLG                                                    # read-only: its bob() must be the one in the rows
assert np.allclose(FLG.bob(tr[-30:]), bob_w(tr[-30:]), atol=1e-15)
eL = W2L(LONG['eye'] - H.C0)                                               # old eye rows, hive-local
bL = eL - W2L(bob_w(tr))                                                   # the smooth base under the bob
h = 1 / FPS
p0 = bL[I0]; v0 = (3 * bL[I0] - 4 * bL[I0 - 1] + bL[I0 - 2]) / (2 * h); a0 = (bL[I0] - 2 * bL[I0 - 1] + bL[I0 - 2]) / h ** 2
R_old = Ro.from_quat(LONG['quat'], scalar_first=True)
r1 = (R_old[I0] * R_old[I0 - 1].inv()).as_rotvec(); r2 = (R_old[I0 - 1] * R_old[I0 - 2].inv()).as_rotvec()
omega0 = (3 * r1 - r2) / (2 * h)                                           # world-frame angular velocity at row 479 (backward, 2nd order)

# ------------------------------------------------------------------ geometry of part 3 (hive-local u, v, z)
WAY = {k: np.array(v) for k, v in H.WAY.items() if v is not None}
P_TD = WAY[F_TOUCH]                                                        # eye at touchdown
SLOT_C = np.array([H.REDUCER_U[1], 0., FZ + H.SLOT_H / 2])                 # centre of the slot mouth
GUARD_HEAD = np.array(H.GUARD_AT) + np.array([0, 0, .0026])                # the guard's head centre (GUARD_AT is on the floor under it)

# ---------------------------------------------------------------- 1. the approach: a cubic Bezier from p0 to the touchdown eye point, a speed profile
END_DIR = unit(np.array([-1., -.06, -.42]))                                # final glide: toward the slot, 23 deg down
def bezier(P, n=6001):
    s = np.linspace(0, 1, n)[:, None]; B = (1 - s) ** 3 * P[0] + 3 * (1 - s) ** 2 * s * P[1] + 3 * (1 - s) * s ** 2 * P[2] + s ** 3 * P[3]
    S = np.r_[0, np.cumsum(np.linalg.norm(np.diff(B, axis=0), axis=1))]; return B, S
BZ, BZS = bezier([p0, p0 + unit(v0) * .30, P_TD - END_DIR * .22, P_TD]); L_AP = BZS[-1]
V_TD = 0.034                                                               # speed along the glide at touchdown (m/s)
fl = (T3 <= T_TD + 1e-12)
tfl = T3[fl]
V0N = np.linalg.norm(v0); A0T = float(a0 @ unit(v0))                      # speed and tangential acceleration (braking) the rows end with
V_CR = .74                                                                 # cruise in toward the board; the rows' braking relaxes into it (tau = dV / |a|)
TAU_B = max((V0N - V_CR) / max(-A0T, .3), .02)
vs = PchipInterpolator([TS, 16.85, 17.15, 17.38, 17.58, 17.80, T_TD], [V_CR, V_CR, .52, .30, .13, .055, V_TD])(tfl) + (V0N - V_CR) * np.exp(-(tfl - TS) / TAU_B)
B0, B1 = TS + .30, 17.20                                                   # a gentle bump in the cruise matches the path length (no dip, no surge)
bump = np.where((tfl > B0) & (tfl < B1), np.sin(np.pi * (tfl - B0) / (B1 - B0)) ** 2, 0.)
c_b = (L_AP - np.trapezoid(vs, tfl)) / np.trapezoid(bump, tfl); vs = vs + c_b * bump
s_fl = np.r_[0, np.cumsum((vs[1:] + vs[:-1]) / 2 * DT)]; s_fl *= L_AP / s_fl[-1]
X_fl = np.stack([np.interp(s_fl, BZS, BZ[:, k]) for k in range(3)], 1)
# the residual: the designed path already starts at p0; d1, d2 bring v and a to the rows' values (C2)
def d_fwd(X):
    return (-3 * X[0] + 4 * X[1] - X[2]) / (2 * DT), (2 * X[0] - 5 * X[1] + 4 * X[2] - X[3]) / DT ** 2
vx, ax = d_fwd(X_fl); RES = {}
d0e, d1e, d2e = p0 - X_fl[0], v0 - vx, a0 - ax; RES['eye'] = (d0e, d1e, d2e)
dtf = tfl - TS; wfl = 1 - mj(dtf / TAU)
X_fl = X_fl + (d0e + d1e * dtf[:, None] + d2e * dtf[:, None] ** 2 / 2) * wfl[:, None]
V_end = (X_fl[-1] - X_fl[-2]) / DT

# ---------------------------------------------------------------- 2. walking: progress along u with a pause at the guard, the line in v, the touchdown settle
UK = [(F_TOUCH, P_TD[0]), (566, .2876), (574, .2849), (580, WAY[580][0]), (588, .2833), (609, WAY[609][0]), (639, WAY[639][0]), (700, .1650), (735, .1338), (749, WAY[749][0])]
uk_t = np.array([fr(k) for k, _ in UK]); uk_u = np.array([u for _, u in UK])
sl = PchipInterpolator(uk_t, uk_u).derivative()(uk_t); sl[0] = V_end[0]   # walking starts at the glide's along-u speed
U_of_t = CubicHermiteSpline(uk_t, uk_u, sl)
vk = sorted([(WAY[k][0], WAY[k][1]) for k in WAY] + [(.300, .0045), (.250, 0.), (.180, 0.)]); V_of_u = PchipInterpolator([a for a, _ in vk], [b for _, b in vk])
wk = T3 >= T_TD - 1e-12; tw = T3[wk]
uw = U_of_t(np.minimum(tw, fr(749))); uw = np.where(tw > fr(749), uw[-1] if len(uw) else 0, uw)
X_wk = np.stack([uw, V_of_u(uw), FZ + EH + V_end[2] * (tw - T_TD) * np.exp(-(tw - T_TD) / .07)], 1)    # the legs take the descent: a ~0.3 mm settle
X = np.concatenate([X_fl[:-1], X_wk], 0); assert len(X) == len(T3)
g_ = ss(T_TD - .25, T_TD - .10, T3) * (1 - ss(T_TD + .10, T_TD + .25, T3)); X = X * (1 - g_[:, None]) + sm(X, .03) * g_[:, None]   # rounds the touchdown corner (< 0.1 mm)
BASE = X.copy()                                                            # hive-local smooth base (no bob, no gait)

# ---------------------------------------------------------------- 3. bob (fading out near the board), wing, the walk weight
dist_td = np.linalg.norm(BASE - P_TD, axis=1)
near = ss(.004, .09, dist_td) * (T3 < T_TD)                               # the slow hover bob fades over the last 9 cm
wing = 1 - ss(fr(F_TOUCH - 3.4), fr(F_TOUCH - .4), T3)                     # wings stop at touchdown (film.py: ss(4.22, 4.32))
slow, trem = bob_parts(T3)
EYE_L = BASE + W2L(slow) * near[:, None] + W2L(trem) * wing[:, None]
walk = ss(fr(F_TOUCH - 18), fr(F_TOUCH), T3)

# ---------------------------------------------------------------- 3b. the gait (after touchdown): stride phase from the walking speed, small body motions
# A worker walks with an alternating tripod gait (front leg of one side with the middle leg of the other and the hind leg of the first); the front legs
# step in antiphase. Stride ~5.5 mm at 3 cm/s (walk.stride_len), so ~5 strides/s; duty factor ~0.6 (stance 60 %). The body bobs twice per stride
# (each tripod change), sways and yaws once per stride (insects yaw a few degrees with the tripod gait; the head counter-turns, so the eye yaws less).
vB = np.gradient(sm(BASE, .02), DT, axis=0); v_w = sm(np.linalg.norm(vB[:, :2], axis=1), .05) * (T3 >= T_TD)
act = ss(.002, .012, v_w) * ss(T_TD, T_TD + .2, T3)
f_st = WK.stride_freq(v_w); PHI0 = .80
phi = PHI0 + np.r_[0, np.cumsum((f_st[1:] + f_st[:-1]) / 2 * DT)]
dvdu = V_of_u.derivative()(np.minimum(BASE[:, 0], P_TD[0])); head = unwrap_deg(az_of(np.stack([-np.ones(len(T3)), -dvdu], 1)))   # the path's own direction (robust when she stands)
hd = D(head); latv = np.stack([-np.sin(hd), np.cos(hd), 0 * hd], 1)          # left of the heading
GZ, GL, GY, GR, GP = .00007, .00012, 2.0, 1.5, .6                            # bob (m, twice per stride), sway (m), body yaw / roll / pitch (deg)
c1, c2 = 2 * np.pi * phi, 4 * np.pi * phi
EYE_L = EYE_L + latv * (GL * act * np.sin(c1))[:, None] + Z * (-GZ * act * np.cos(c2))[:, None]
yaw_b = GY * act * np.sin(c1 + .5); roll_b = GR * act * np.sin(c1 + 1.6); pitch_b = GP * act * np.cos(c2)
SWF = .38                                                                    # swing fraction of a stride

# ---------------------------------------------------------------- 4. gaze (hive-local azimuth / pitch, degrees), then roll and up
look_slot = SLOT_C - EYE_L; az_s = unwrap_deg(az_of(look_slot)); pit_s = pit_of(look_slot)
f479 = W2L(LONG['fwd'][I0]); daz0 = az_of(f479) - az_s[0]; daz0 -= 360 * np.round(daz0 / 360); dpit0 = pit_of(f479) - pit_s[0]
az_s = az_s + daz0 * (1 - ss(TS, TS + .7, T3)); pit_s = pit_s + dpit0 * (1 - ss(TS, TS + .7, T3))     # row 479 looks ~5 deg right of the slot: let it go
land_spot = P_TD + np.array([-.014, -.0015, -EH])                          # the board just ahead of the touchdown point
look_land = land_spot - EYE_L; az_l = unwrap_deg(az_of(look_land)); az_l = az_l - 360 * np.round((az_l - az_s) / 360); pit_l = pit_of(look_land)
w_l = ss(17.05, 17.55, T3) * (1 - ss(T_TD - .05, T_TD + .30, T3))         # final hover: look down at the landing spot
az = az_s * (1 - w_l) + az_l * w_l; pit = pit_s * (1 - w_l) + pit_l * w_l
# walking: heading of the path, pitch down a little toward the slot; the guard; the slot; inside: look up into the alley in head saccades
head = head - 360 * np.round((head - az_s[0]) / 360)
hw = ss(T_TD, T_TD + .35, T3)
az_w = head + .35 * yaw_b + sacct(T3, [(fr(552), 9, .12), (fr(560), -6, .12), (fr(566), 0, .10), (fr(596), 7, .12), (fr(604), 0, .10), (fr(652), -10, .14), (fr(664), 8, .14),
                         (fr(676), 0, .12), (fr(718), 6, .12), (fr(731), 0, .12)])
pit_w = sacct(T3, [(fr(F_TOUCH + 2), -16, .25), (fr(566), -3, .12), (fr(594), -12, .12), (fr(611), -4, .15), (fr(645), -7, .15), (fr(684), 14, .15), (fr(702), 30, .15), (fr(720), 46, .15)], pit_l[np.searchsorted(T3, T_TD)])
pit_w = pit_w + .3 * pitch_b
az = az * (1 - hw) + az_w * hw; pit = pit * (1 - hw) + pit_w * hw
az = sm(az, .004); pit = sm(pit, .004)
fwd_L = vec_az_pit(az, pit)
acc_b = sm(np.gradient(np.gradient(sm(EYE_L, .03), DT, axis=0), DT, axis=0), .06)
lft = unit(np.cross(Z, fwd_L)); lat_acc = (acc_b * lft).sum(1)
roll = (np.clip(-.045 * lat_acc, -.45, .45) + D(1.5) * wobt(T3, .7, 21)) * (1 - walk) + D(.5 * roll_b) * walk     # walking: half the body's roll (the head levels)
# the body (thorax) frame while walking: along the path, its own yaw / roll / pitch from the gait, and lifted a third of the way when the head looks up
pit_body = pitch_b + .35 * np.maximum(pit, 0.) * hw
fb_L = vec_az_pit(head + yaw_b, pit_body); ub_L = perp(Z + 0 * fb_L, fb_L); rb_ = unit(np.cross(fb_L, ub_L)); rr = D(roll_b)
ub_L = perp(ub_L * np.cos(rr)[:, None] - rb_ * np.sin(rr)[:, None], fb_L)
up_L = perp(Z + 0 * fwd_L, fwd_L); r_ = unit(np.cross(fwd_L, up_L)); up_L = up_L * np.cos(roll)[:, None] - r_ * np.sin(roll)[:, None]; up_L = perp(up_L, fwd_L)

# ---------------------------------------------------------------- 5. focus (ray to the contract geometry), f-stop, exposure
def ray_hit(o, d):
    """distance along d (hive-local, unit) from o to the first hive surface of the contract (board / floor plane, front face with the slot, slot roof,
    reducer inner face, comb boxes, inner walls); 3 m where it misses."""
    n = len(o); best = np.full(n, 3.)
    def plane(axis, val, ok):
        with np.errstate(divide='ignore', invalid='ignore'):
            tt = (val - o[:, axis]) / d[:, axis]
        P = o + d * tt[:, None]; m = (tt > 1e-5) & ok(P); best[m] = np.minimum(best[m], tt[m])
    av, ins = np.abs, lambda P: (av(P[:, 1]) < H.INNER_V)
    plane(2, FZ, lambda P: (P[:, 0] < H.BOARD_U1) & (P[:, 0] > -H.INNER_U) & (av(P[:, 1]) < H.HW))                       # board + floor
    plane(0, H.HD, lambda P: (P[:, 2] > FZ) & (P[:, 2] < 1.2) & (av(P[:, 1]) < H.HW) & ~((av(P[:, 1]) < H.SLOT_W / 2) & (P[:, 2] < FZ + H.SLOT_H)))   # front face
    plane(2, FZ + H.SLOT_H, lambda P: (P[:, 0] > H.REDUCER_U[0]) & (P[:, 0] < H.REDUCER_U[1]) & (av(P[:, 1]) < H.SLOT_W / 2))                        # slot roof
    plane(0, H.REDUCER_U[0], lambda P: ins(P) & (P[:, 2] > FZ) & (P[:, 2] < FZ + H.RAIL_H) & ((P[:, 2] > FZ + H.SLOT_H) | (av(P[:, 1]) > H.SLOT_W / 2)))  # reducer inner face
    plane(0, -H.INNER_U, lambda P: ins(P) & (P[:, 2] > FZ) & (P[:, 2] < H.TOP_BAR_Z))                                     # back wall
    for sv in (-1, 1): plane(1, sv * H.INNER_V, lambda P: (av(P[:, 0]) < H.INNER_U) & (P[:, 2] > FZ) & (P[:, 2] < H.TOP_BAR_Z))   # side walls
    plane(2, H.TOP_BAR_Z, lambda P: (av(P[:, 0]) < H.INNER_U) & ins(P))                                                   # under the top bars
    for vc in H.FRAME_V:                                                                                                   # comb boxes (bars included)
        lo = np.array([-H.INNER_U + .012, vc - H.COMB_T / 2, H.BOTTOM_BAR_Z]); hi = np.array([H.INNER_U - .012, vc + H.COMB_T / 2, H.TOP_BAR_Z])
        with np.errstate(divide='ignore', invalid='ignore'):
            t1 = (lo - o) / d; t2 = (hi - o) / d
        tn = np.nanmax(np.minimum(t1, t2), 1); tf_ = np.nanmin(np.maximum(t1, t2), 1); m = (tf_ >= tn) & (tn > 1e-5); best[m] = np.minimum(best[m], tn[m])
    return best
hitd = ray_hit(EYE_L, fwd_L)
dS = np.linalg.norm(SLOT_C - EYE_L, axis=1)
dG = np.linalg.norm(GUARD_HEAD - EYE_L, axis=1) - .0012                    # the guard's face
with np.errstate(divide='ignore', invalid='ignore'): dBar = np.where(fwd_L[:, 2] > .05, (H.BOTTOM_BAR_Z - EYE_L[:, 2]) / fwd_L[:, 2], 3.)   # looking up: the combs' lower edges
Lf = np.log(np.clip(np.where(T3 < 17.2, dS, hitd), .004, 3.))
wG = ss(fr(H.F_GUARD[0] - 6), fr(H.F_GUARD[0]), T3) * (1 - ss(fr(H.F_GUARD[1]), fr(H.F_GUARD[1] + 6), T3)); Lf = Lf * (1 - wG) + np.log(np.clip(dG, .004, 3.)) * wG
wU = ss(fr(680), fr(705), T3); Lf = Lf * (1 - wU) + np.log(np.clip(np.minimum(dBar, hitd), .004, 3.)) * wU
Lf = sm(Lf, .06)
fst_n = PchipInterpolator([TS, fr(492), fr(516), fr(532), fr(F_TOUCH), 30.], [5.6, 5.6, 8., 11., 16., 16.])(T3)
ev_old = float(LONG['ev'][I0]); ev_n = ev_old + H.INSIDE_EV * ss(fr(H.F_SLOT[0]), fr(H.F_SLOT[1] + 30), T3)

antk = 1 + (WK.ANT_K - 1) * ss(.03, .12, dist_td) * (T3 < T_TD)          # antennae drawn at true size within ~3-12 cm of the touchdown point (the daisy rule)

# ---------------------------------------------------------------- residual blends for scalar channels (one-sided row derivatives at 479)
def resid(xn, xo_rows, log=False):
    xo = np.log(xo_rows) if log else np.asarray(xo_rows, float); xn = np.log(xn) if log else xn
    q0 = xo[I0]; q1 = (3 * xo[I0] - 4 * xo[I0 - 1] + xo[I0 - 2]) / (2 * h); q2 = (xo[I0] - 2 * xo[I0 - 1] + xo[I0 - 2]) / h ** 2
    n1, n2 = d_fwd(xn); d0, d1, d2 = q0 - xn[0], q1 - n1, q2 - n2; dt = T3 - TS; w = 1 - mj(dt / TAU)
    sh = (-1,) + (1,) * (xn.ndim - 1); out = xn + (d0 + d1 * dt.reshape(sh) + d2 * (dt ** 2).reshape(sh) / 2) * w.reshape(sh)
    return (np.exp(out) if log else out), (d0, d1, d2)
FOC, RES['foc'] = resid(np.exp(Lf), LONG['foc'], True)
FST, RES['fst'] = resid(fst_n, LONG['fst'])
EV, RES['ev'] = resid(ev_n, LONG['ev'])

# ---------------------------------------------------------------- sample the rows
tn = np.arange(OLD, NH) / FPS; NN = NH - OLD
def rows(x): return at(x, tn)
EYE_W = H.C0 + L2W(EYE_L)
f_r = unit(L2W(rows(fwd_L))); u_r = perp(L2W(rows(up_L)), f_r)
Rn = Ro.from_matrix(Rm(f_r, u_r))
def rot_blend(R_new, t):
    R_oc = Ro.from_rotvec(np.outer(t - TS, omega0)) * R_old[I0]; w = (1 - mj((t - TS) / TAU)) * (t > TS)
    return Ro.from_rotvec((R_oc * R_new.inv()).as_rotvec() * w[:, None]) * R_new
rot_res = np.degrees((R_old[I0] * Ro.from_matrix(Rm(unit(L2W(fwd_L[:1])), L2W(up_L[:1])))[0].inv()).magnitude())
Rb = rot_blend(Rn, tn); Mb = Rb.as_matrix(); fwd_r, up_r = -Mb[:, :, 2], Mb[:, :, 1]
vel_d = sm(np.gradient(EYE_W, DT, axis=0), .03); spd_d = np.linalg.norm(vel_d, axis=1)
SPD = spd_d + (LONG['speed'][I0] - spd_d[0]) * (1 - mj((T3 - TS) / TAU)); RES['speed'] = (LONG['speed'][I0] - spd_d[0], 0., 0.)   # C0 (the old key's slope is the dense stop)

# ---------------------------------------------------------------- 7. body frame (rows): the camera in flight, slerped to the walking thorax over the final hover
tidx = np.round((tn - T3[0]) / DT).astype(int); assert np.allclose(T3[tidx], tn)
Rbw_d = Rm(unit(L2W(fb_L)), L2W(ub_L))                                     # dense walking body frames (world)
wb_r = ss(fr(F_TOUCH - 12), fr(F_TOUCH - 1), tn)
R_bw_r = Ro.from_matrix(Rbw_d[tidx]); R_body_r = Ro.from_rotvec((R_bw_r * Rb.inv()).as_rotvec() * wb_r[:, None]) * Rb
Mbody = R_body_r.as_matrix(); eye_r = EYE_W[tidx]

# ---------------------------------------------------------------- 8. the front feet: planted on the floor plane while in stance (no sliding), quick swings
# Lift-off of a front leg when its stride phase crosses k + (1 - SWF) (left: phi, right: phi + 1/2); swing time SWF / f (55..100 ms); the new foothold is
# where the leg reaches forward (anterior extreme) from the body as it will be at landing. Before touchdown the legs come forward from the tuck (body frame).
I_TD = int(round((T_TD - T3[0]) / DT)); R_TDROW = F_TOUCH - OLD
def foothold(j, sd):
    Ls = WK.stride_len(v_w[j]); off = np.array([sd * WK.MID_FOOT[0], 0., -(WK.MID_FOOT[1] + (1 - SWF) / 2 * Ls)])
    p = EYE_W[j] + Rbw_d[j] @ off; p[2] = FZ; return p
FEET, FC, STEPS = {}, {}, {}
for nm in 'LR':
    sd = WK.SIDE[nm]; ph = phi + (0. if nm == 'L' else .5); kk_ = np.floor(ph - (1 - SWF)); ev = np.nonzero(np.diff(kk_) > 0)[0] + 1; ev = ev[T3[ev] >= T_TD + .05]
    F = np.full((len(T3), 3), np.nan); C_ = np.zeros(len(T3)); hold = foothold(I_TD, sd); F[I_TD:] = hold; C_[I_TD:] = 1; st = []
    for e_ in ev:
        d = float(np.clip(SWF / max(f_st[e_], 1e-6), .055, .10)); jl = min(e_ + int(round(d / DT)), len(T3) - 1); new = foothold(jl, sd)
        u = (np.arange(e_, jl + 1) - e_) / max(jl - e_, 1); us = ss(0, 1, u)
        F[e_:jl + 1] = hold + (new - hold) * us[:, None]; F[e_:jl + 1, 2] = FZ + WK.STEP_LIFT * np.sin(np.pi * u); C_[e_:jl] = 0
        F[jl:] = new; C_[jl:] = 1; st.append((T3[e_], T3[jl], float(np.linalg.norm(new[:2] - hold[:2])))); hold = new
    FEET[nm], FC[nm], STEPS[nm] = F, C_, st
legu_r = ss(T_TD - .47, T_TD - .02, tn); legu_r[tn >= T_TD - 1e-9] = 1.
foot_r = {}
for nm in 'LR':
    sd = WK.SIDE[nm]; fr_ = FEET[nm][tidx].copy(); offb = Mbody[R_TDROW].T @ (fr_[R_TDROW] - eye_r[R_TDROW]); pre = tn < T_TD - 1e-9
    loc = WK.TUCK_C(sd)[None] + (offb - WK.TUCK_C(sd))[None] * legu_r[:, None] + WK.BULGE_C(sd)[None] * np.sin(np.pi * legu_r)[:, None]
    fr_[pre] = eye_r[pre] + np.einsum('nij,nj->ni', Mbody[pre], loc[pre]); foot_r[nm] = fr_

# ---------------------------------------------------------------- 9. antennae (rows): flight formula -> designed tips (true size): reaching for the board,
# tapping it (alternating, ~2.6 taps/s each), antennating with the guard (quick flicks at its antennae), sweeping in the slot, tapping inside, raised when
# she looks up. The keys are the exact pose (bee_scene adds its searching wobble only by (1 - walk)); a tip never goes below the floor plane.
walk_r = rows(walk); kk_r = rows(antk); head_r = D(rows(head)); fh = L2W(np.stack([np.cos(head_r), np.sin(head_r), 0 * head_r], 1)); rh = L2W(np.stack([np.sin(head_r), -np.cos(head_r), 0 * head_r], 1))
def wnd(a, b, ra=6, rb=6): return ss(fr(a - ra), fr(a), tn) * (1 - ss(fr(b), fr(b + rb), tn))
W_APP = 1 - ss(fr(F_TOUCH - 2), fr(F_TOUCH + 4), tn); W_GRD = wnd(568, 590); W_SLOT = wnd(612, 638); W_UP = ss(fr(688), fr(706), tn)
W_TAP = np.clip(1 - W_APP - W_GRD - W_SLOT - W_UP, 0, 1)
TAP_HZ, TAP_W = 2.6, .05
ANT, TIPS, TOUCH_EV = {}, {}, []
for nm in 'LR':
    sd = WK.SIDE[nm]; k_ = WK.KI[nm]; al = WK.ant_al(tn, nm); Ra = WK.ant_reach(al) * kk_r
    root_w = eye_r + np.einsum('nij,nj->ni', Mb, kk_r[:, None] * WK.ant_root(sd)[None])
    def eps_at(zt): return np.degrees(np.arcsin(np.clip((zt - root_w[:, 2]) / Ra, -1, 1)))
    e_floor = eps_at(FZ + .00006); e_roof = eps_at(FZ + H.SLOT_H - .0002)
    t0 = fr(543) + (0 if nm == 'L' else .5 / TAP_HZ); tk = np.round((t0 + np.arange(60) / TAP_HZ) * FPS) / FPS
    tap = np.zeros(len(tn))
    for q in tk: dq = tn - q; tap = np.maximum(tap, ss(-TAP_W, -TAP_W / 3, dq) * (1 - ss(TAP_W / 3, TAP_W, dq)))
    php = (0., 1.9)[k_]
    eps_d = (W_APP * -32. + W_TAP * (e_floor + 16. * (1 - tap)) + W_GRD * (-3. + 4.5 * np.sin(2 * np.pi * 6.5 * tn + php))
             + W_SLOT * (-9. + 7. * np.sin(2 * np.pi * 1.3 * tn + php)) + W_UP * (22. + 6. * np.sin(2 * np.pi * .9 * tn + php)))
    alp_d = (W_APP * 20. + W_TAP * (24. + 8. * np.sin(2 * np.pi * .8 * tn + php)) + W_GRD * (9. + 2. * np.sin(2 * np.pi * 3. * tn + php))
             + W_SLOT * (14. + 6. * np.sin(2 * np.pi * 1.1 * tn + php)) + W_UP * (18. + 7. * np.sin(2 * np.pi * .7 * tn + php)))
    in_slot = (eye_r[:, 0] * 0 == 0) & (W2L(eye_r - H.C0)[:, 0] < H.REDUCER_U[1] + .006) & (W2L(eye_r - H.C0)[:, 0] > H.REDUCER_U[0] - .006)
    eps_d = np.where(in_slot, np.minimum(eps_d, e_roof), eps_d); eps_d = np.maximum(eps_d, e_floor)
    ea, aa = D(eps_d), D(alp_d)
    tip_w = root_w + Ra[:, None] * (np.cos(ea)[:, None] * (np.cos(aa)[:, None] * fh + np.sin(aa)[:, None] * sd * rh) + np.sin(ea)[:, None] * Z)
    c = np.einsum('nji,nj->ni', Mb, tip_w - eye_r); lift, spread, dist = WK.ant_aim(c, nm, kk_r)
    assert np.allclose(dist, WK.ant_reach(al), atol=1e-9)
    wob = WK.ant_wobble(tn, nm) * (1 - walk_r)[:, None]
    form = np.stack([.40 + .035 * wobt(tn, 9, (31, 33)[k_]), .36 + .03 * wobt(tn, 2, (32, 34)[k_])], 1)
    dw = mj((tn - fr(506)) / (fr(530) - fr(506)))[:, None]
    key = form * (1 - dw) + (np.stack([lift, spread], 1) - wob) * dw
    eff = key + wob; TIPS[nm] = eye_r + np.einsum('nij,nj->ni', Mb, WK.ant_tip_cam(eff[:, 0], eff[:, 1], nm, al, kk_r)); ANT[nm] = key
    hgt = TIPS[nm][:, 2] - FZ; on = (hgt < .0001) & (walk_r > .5); st_ = np.nonzero(on & ~np.r_[False, on[:-1]])[0]
    TOUCH_EV += [(tn[i], 0.) for i in st_]
    tg = (np.pi / 2 - php + 2 * np.pi * np.arange(400)) / (2 * np.pi * 6.5); gi = np.unique(np.round(tg * FPS).astype(int)) - OLD   # flick maxima: her tip meets the guard's antenna
    gi = gi[(gi >= 0) & (gi < NN)]; gi = gi[W_GRD[gi] > .9]; TOUCH_EV += [(tn[i], 1.) for i in gi]
TOUCH_EV.sort()

def build(draft=False):
    q = Rb.as_quat(scalar_first=True); prev = LONG['quat'][-1]
    for i in range(NN):
        if (q[i] * prev).sum() < 0: q[i] = -q[i]
        prev = q[i]
    per = {'eye': rows(EYE_W), 'quat': q, 'fwd': fwd_r, 'up': up_r, 'foc': rows(FOC), 'fst': rows(FST), 'ev': rows(EV), 'antL': ANT['L'], 'antR': ANT['R'],
           'wing': rows(wing), 'speed': rows(SPD), 'land': np.zeros(NN)}
    O = {}
    for k, v in per.items(): O[k] = np.concatenate([LONG[k], np.asarray(v, float).reshape((NN,) + LONG[k].shape[1:])], 0)
    tf = np.arange(NH) / FPS; O['t'] = tf
    fade = np.ones(NH); fade[:12] = LONG['fade'][:12]; fade[H.F_FADE_OUT[0]:] = 1 - ss(H.F_FADE_OUT[0] - 1, H.F_FADE_OUT[1], np.arange(H.F_FADE_OUT[0], NH)); O['fade'] = fade
    O['seg'] = np.r_[LONG['seg'], 3 * np.ones(NN)]
    for k in ('touch', 'path', 'path_new', 'F0'): O[k] = LONG[k].copy()
    O['walk'] = np.r_[np.zeros(OLD), rows(walk)]
    kk_old = 1 + (WK.ANT_K - 1) * ss(.03, .12, np.linalg.norm(LONG['eye'] - np.array([0., 0., .42]), axis=1)) * (1 - ss(0, 1, LONG['land']))
    O['antk'] = np.r_[kk_old, rows(antk)]
    qb = R_body_r.as_quat(scalar_first=True); prev = LONG['quat'][-1]
    for i in range(NN):
        if (qb[i] * prev).sum() < 0: qb[i] = -qb[i]
        prev = qb[i]
    O['bq'] = np.r_[LONG['quat'], qb]; O['beye'] = O['eye'].copy(); O['legu'] = np.r_[np.zeros(OLD), legu_r]
    for nm in 'LR':
        O['foot' + nm] = np.r_[np.full((OLD, 3), np.nan), foot_r[nm]]; O['fc' + nm] = np.r_[np.zeros(OLD), FC[nm][tidx]]; O['tip' + nm] = np.r_[np.full((OLD, 3), np.nan), TIPS[nm]]
    O['touch_hive'] = np.array([a for a, _ in TOUCH_EV]); O['touch_hive_what'] = np.array([b for _, b in TOUCH_EV])
    return O

def write(O, path):
    tmp = path[:-4] + '.part.npz'; np.savez(tmp, **{k: np.asarray(v, np.float64) for k, v in O.items()}); os.replace(tmp, path)

def checks(O):
    fails = []
    def need(c, msg):
        if not c: fails.append(msg)
        print(('PASS  ' if c else 'FAIL  ') + msg)
    for k in ['eye', 'quat', 'fwd', 'up', 'foc', 'fst', 'ev', 'antL', 'antR', 'wing', 'speed', 'land', 't']:
        need(np.array_equal(O[k][:OLD], LONG[k]), 'rows 0..479 of %s equal track_long' % k)
    for k in ('touch', 'path', 'path_new', 'F0'): need(np.array_equal(O[k], LONG[k]), '%s copied unchanged' % k)
    need(np.array_equal(O['fade'][:12], LONG['fade'][:12]) and (O['fade'][12:H.F_FADE_OUT[0]] == 1).all() and O['fade'][-1] == 0, 'fade: rows 0..11 old, 1 to %d, 0 at 749' % (H.F_FADE_OUT[0] - 1))
    need(np.array_equal(O['seg'][:OLD], LONG['seg']) and (O['seg'][OLD:] == 3).all(), 'seg old on 0..479, 3 on 480+')
    need(all(np.isfinite(np.asarray(v)).all() for k, v in O.items() if k not in ('footL', 'footR', 'tipL', 'tipR')) and np.isfinite(O['footL'][OLD:]).all() and np.isfinite(O['tipR'][OLD:]).all(), 'no NaN / inf (foot / tip keys may be NaN by design)')
    need(((O['quat'][1:] * O['quat'][:-1]).sum(1) > 0).all(), 'quat hemisphere continuous')
    need(abs(O['land'][OLD:]).max() == 0, 'land = 0 on all new rows')
    need(np.allclose(np.linalg.norm(O['quat'], axis=1), 1) and np.allclose((O['fwd'] * O['up']).sum(1), 0, atol=1e-9), 'quat / fwd / up unit and orthogonal')
    eL_ = W2L(O['eye'] - H.C0)
    for k, p in WAY.items(): need(np.linalg.norm(eL_[k] - p) < .0012 if k >= F_TOUCH else np.linalg.norm(eL_[k] - p) < .002, 'WAY %d: eye %s vs %s (%.2f mm)' % (k, np.round(eL_[k], 4), p, np.linalg.norm(eL_[k] - p) * 1e3))
    # ---- the join (film_long's limits: |d0| < 5 mm, |d1| < 0.15 m/s, rotation < 8 deg; jerk <= 1.5 x the old rows' median; turn <= 22 deg/frame)
    d0, d1, d2 = RES['eye']
    need(np.linalg.norm(d0) < .005 and np.linalg.norm(d1) < .15, 'eye residual at the join |d0| = %.3f mm, |d1| = %.3f m/s  (|d2| = %.2f m/s2, info: the rows end braking at %.2f m/s2)' % (np.linalg.norm(d0) * 1e3, np.linalg.norm(d1), np.linalg.norm(d2), -A0T))
    need(rot_res < 8, 'rotation residual at the join = %.2f deg (< 8)' % rot_res)
    for k in ('foc', 'fst', 'ev'): print('   residual %s: d0 %.4f d1 %.3f d2 %.2f' % (k, RES[k][0], RES[k][1], RES[k][2]))
    e = O['eye']; f = O['fwd']; u = O['up']; n = NH
    spd = np.r_[0, np.linalg.norm(np.diff(e, axis=0), axis=1)] * FPS
    a = np.zeros((n, 3)); a[1:-1] = (e[2:] - 2 * e[1:-1] + e[:-2]) * FPS ** 2; a_n = np.linalg.norm(a, axis=1); jerk = np.r_[0, np.linalg.norm(np.diff(a, axis=0), axis=1)]
    turn = np.r_[0, ang(f[1:], f[:-1])]
    Rr = Ro.from_matrix(np.stack([unit(np.cross(f, u)), u, -f], -1)); rturn = np.r_[0, np.degrees((Rr[1:] * Rr[:-1].inv()).magnitude())]
    u0 = perp(Z + 0 * f, f); r0 = unit(np.cross(f, u0)); roll_ = np.degrees(np.arctan2(-(u * r0).sum(1), (u * u0).sum(1)))
    print('\nJOIN REPORT (rows 470..495; frame differences of the eye rows; * = new row)\n row   t     speed  |acc|  jerk  turn_fwd turn_rot  roll')
    for i in range(470, 496): print('%4d%s %6.3f  %5.3f %6.2f %6.2f  %6.2f  %6.2f  %6.2f' % (i, '*' if i >= OLD else ' ', i / FPS, spd[i], a_n[i], jerk[i], turn[i], rturn[i], roll_[i]))
    jo = np.median(jerk[460:479]); jm = jerk[460:479].max(); jj = jerk[479:485].max(); jmax_old = jerk[181:479].max()
    need(jj <= jm, 'jerk at the join: max |da| rows 479..484 (each uses a new row) = %.2f m/s2 <= the old rows'' own max over rows 460..478 = %.2f  (old median %.2f; old rows 181..478 max %.2f; new rows 485..749 max %.2f)' % (jj, jm, jo, jmax_old, jerk[485:].max()))
    bb = W2L(O['eye'][:540] - H.C0) - np.r_[W2L(bob_w(np.arange(OLD) / FPS)), rows(W2L(slow) * near[:, None] + W2L(trem) * wing[:, None])[:60]]   # the smooth base under the bob / tremor
    ab = np.zeros_like(bb); ab[1:-1] = (bb[2:] - 2 * bb[1:-1] + bb[:-2]) * FPS ** 2; jb = np.r_[0, np.linalg.norm(np.diff(ab, axis=0), axis=1)]
    print('   base path (bob and tremor removed): |acc| rows 476..484 %s m/s2; jerk rows 476..484 %s (old rows 460..478 max %.2f)' % (np.round(np.linalg.norm(ab[476:485], axis=1), 2).tolist(), np.round(jb[476:485], 2).tolist(), jb[460:479].max()))
    need(turn[OLD:].max() <= 22 and rturn[OLD:].max() <= 22, 'turn per frame (new rows): fwd max %.1f (row %d), full rotation max %.1f (row %d) <= 22 deg' % (turn[OLD:].max(), OLD + turn[OLD:].argmax(), rturn[OLD:].max(), OLD + rturn[OLD:].argmax()))
    need(abs(spd[480] - spd[479]) < .15 and abs(roll_[480] - roll_[479]) < 3.0, 'step at the join: speed %.3f -> %.3f m/s, roll %.2f -> %.2f deg' % (spd[479], spd[480], roll_[479], roll_[480]))
    # ---- clearances (hive-local)
    eL = W2L(O['eye'] - H.C0)[OLD:]; HEAD = .002
    sl = (eL[:, 0] > H.REDUCER_U[0] - .004) & (eL[:, 0] < H.REDUCER_U[1] + .004); ri = np.nonzero(sl)[0] + OLD
    need(sl.any() and (FZ + H.SLOT_H - eL[sl, 2]).min() > HEAD and (eL[sl, 2] - FZ).min() > .002 and (H.SLOT_W / 2 - np.abs(eL[sl, 1])).min() > HEAD,
         'slot rows %d..%d: eye %.2f..%.2f mm over the floor, %.2f mm under the slot roof (head %.0f mm), %.1f mm from the reducer sides' % (ri[0], ri[-1], (eL[sl, 2] - FZ).min() * 1e3, (eL[sl, 2] - FZ).max() * 1e3,
                                                                                                                                 (FZ + H.SLOT_H - eL[sl, 2]).min() * 1e3, HEAD * 1e3, (H.SLOT_W / 2 - np.abs(eL[sl, 1])).min() * 1e3))
    ins = eL[:, 0] < H.REDUCER_U[0]; walkr = O['walk'][OLD:] > .99
    need((eL[walkr, 2] - FZ).min() > .0025 and (eL[walkr, 2] - FZ).max() < .0035, 'walking: eye %.2f..%.2f mm over the floor plane' % ((eL[walkr, 2] - FZ).min() * 1e3, (eL[walkr, 2] - FZ).max() * 1e3))
    need((H.BOTTOM_BAR_Z - eL[ins, 2]).min() > HEAD + .01, 'inside: eye %.1f mm under the frames\' bottom bars; |v| <= %.2f mm (alley faces at +-%.1f mm, but those are above the bars)' % ((H.BOTTOM_BAR_Z - eL[ins, 2]).min() * 1e3, np.abs(eL[ins, 1]).max() * 1e3, (H.FRAME_V[5] - H.COMB_T / 2) * 1e3))
    for nm in 'LR':
        tl = W2L(O['tip' + nm] - H.C0)[OLD:]; w_ = O['walk'][OLD:] > .5; hgt = tl[:, 2] - FZ
        tsl = (tl[:, 0] > H.REDUCER_U[0]) & (tl[:, 0] < H.REDUCER_U[1]) & (np.abs(tl[:, 1]) < H.SLOT_W / 2)
        tin = tl[:, 0] < H.REDUCER_U[0]
        need(hgt[w_].min() > .00004 and (not tsl.any() or (FZ + H.SLOT_H - tl[tsl, 2]).min() > .00015) and (H.BOTTOM_BAR_Z - tl[tin, 2]).min() > .005,
             'antenna %s tip: >= %.3f mm over the floor (touches at 0.06), %s; %.1f mm under the bottom bars inside; ahead of the reducer face or inside the slot opening always' % (nm, hgt[w_].min() * 1e3,
             ('%.2f mm under the slot roof' % ((FZ + H.SLOT_H - tl[tsl, 2]).min() * 1e3)) if tsl.any() else 'never under the slot roof', (H.BOTTOM_BAR_Z - tl[tin, 2]).min() * 1e3))
        bad = (tl[:, 0] > H.REDUCER_U[0]) & (tl[:, 0] < H.REDUCER_U[1]) & ((np.abs(tl[:, 1]) >= H.SLOT_W / 2) | (tl[:, 2] >= FZ + H.SLOT_H))
        need(not bad.any(), 'antenna %s tip never inside the reducer wood' % nm)
    # ---- feet: planted feet do not slide; on the floor; legs reach (hip -> ankle <= femur + tibia)
    for nm in 'LR':
        F_ = O['foot' + nm][OLD:]; c_ = O['fc' + nm][OLD:] > .5; both = c_[1:] & c_[:-1]; slide = np.linalg.norm(np.diff(F_, axis=0), axis=1)[both]
        sd = WK.SIDE[nm]; Mb_ = Ro.from_quat(O['bq'][OLD:], scalar_first=True).as_matrix(); hip = O['beye'][OLD:] + np.einsum('nij,j->ni', Mb_, WK.HIP_C(sd))
        st = np.nonzero(c_)[0]; ank = np.array([F_[i] + WK.tarsus_off(F_[i], hip[i]) for i in st]); dd = np.linalg.norm(ank - hip[st], axis=1)
        need(slide.max() < 1e-9 and abs(F_[c_, 2] - FZ).max() < 1e-9 and dd.max() < .995 * (WK.LFE + WK.LTI) and dd.min() > .0006,
             'foot %s: planted on %d rows, slides at most %.2g mm between planted rows, on the floor plane; hip-ankle %.2f..%.2f mm (femur + tibia %.1f); %d steps' % (nm, c_.sum(), slide.max() * 1e3, dd.min() * 1e3, dd.max() * 1e3, (WK.LFE + WK.LTI) * 1e3, len(STEPS[nm])))
    print('touches (part 3): %d on the floor, %d with the guard (rows %s)' % ((O['touch_hive_what'] == 0).sum(), (O['touch_hive_what'] == 1).sum(), (O['touch_hive'][O['touch_hive_what'] == 1] * FPS).round().astype(int).tolist()))
    gi = np.arange(H.F_GUARD[0], H.F_GUARD[1] + 1)
    print('guard window %d..%d: eye (local, mm) %s .. %s; tips L %s .. %s, R %s .. %s' % (gi[0], gi[-1], np.round(W2L(O['eye'][gi[0]] - H.C0) * 1e3, 1), np.round(W2L(O['eye'][gi[-1]] - H.C0) * 1e3, 1),
          np.round(W2L(O['tipL'][gi] - H.C0).min(0) * 1e3, 1), np.round(W2L(O['tipL'][gi] - H.C0).max(0) * 1e3, 1), np.round(W2L(O['tipR'][gi] - H.C0).min(0) * 1e3, 1), np.round(W2L(O['tipR'][gi] - H.C0).max(0) * 1e3, 1)))
    plot(O, spd, a_n, jerk, turn, rturn, roll_)
    if fails: print('\nFAILED CHECKS: %d' % len(fails)); [print('  -', m) for m in fails]
    else: print('\nALL CHECKS PASS')
    return fails

def plot(O, spd, a_n, jerk, turn, rturn, roll_):
    from PIL import Image, ImageDraw
    ob = os.path.join(BUILD, 'hive-test', 'track'); os.makedirs(ob, exist_ok=True)
    eL = W2L(O['eye'] - H.C0); hz = (eL[:, 2] - FZ) * 1e3; pit = pit_of(W2L(O['fwd']))
    r0, r1 = 450, NH; W_, PH = 1500, 200
    series = [('speed (m/s, log10)', np.log10(np.maximum(spd, 1e-3))), ('|accel| (m/s2)', a_n), ('jerk |da| per frame (m/s2)', jerk), ('turn (deg/frame): fwd blue, rotation orange', None),
              ('roll (deg)', roll_), ('eye over the floor plane (mm, clipped at 40)', np.minimum(hz, 40)), ('pitch (deg) and ev x 10 (green)', pit)]
    H_ = 40 + PH * len(series); im = Image.new('RGB', (W_, H_), 'white'); dr = ImageDraw.Draw(im)
    ph = ['approach', 'touch', 'walk / guard', 'slot', 'inside']; pt = [480, H.F_TOUCH, H.F_WALK[0] + 1, H.F_SLOT[0], H.F_INSIDE[0], NH]
    for p, (name, y) in enumerate(series):
        x0, x1, y0, y1 = 70, W_ - 20, 30 + p * PH, 30 + p * PH + PH - 50
        arrs = [turn, rturn] if y is None else ([y, O['ev'] * 10] if name.startswith('pitch') else [y])
        lo = min(a[r0:r1].min() for a in arrs); hi = max(a[r0:r1].max() for a in arrs); pad = (hi - lo) * .06 + 1e-9; lo, hi = lo - pad, hi + pad
        X = lambda i: x0 + (i - r0) / (r1 - r0) * (x1 - x0); Y = lambda v: y1 - (v - lo) / (hi - lo) * (y1 - y0)
        dr.rectangle([x0, y0, x1, y1], outline='black'); dr.text((x0, y0 - 16), name, fill='black')
        for i in range(r0, r1 + 1, 25): dr.line([X(i), y1, X(i), y1 + 4], fill='black'); dr.text((X(i) - 10, y1 + 6), str(i), fill='black')
        for g in np.linspace(lo, hi, 5): dr.line([x0 - 4, Y(g), x0, Y(g)], fill='black'); dr.text((4, Y(g) - 6), '%.2f' % g, fill='black')
        dr.line([X(479.5), y0, X(479.5), y1], fill=(200, 0, 0), width=2)
        for j, b in enumerate(pt[:-1]): dr.line([X(b), y0, X(b), y1], fill=(190, 190, 190)); dr.text((X(b) + 3, y0 + 2), ph[j], fill=(120, 120, 120))
        gx = [X(H.F_GUARD[0]), X(H.F_GUARD[1])]; dr.line([gx[0], y1 - 3, gx[1], y1 - 3], fill=(150, 0, 150), width=3)
        if y is None:
            for a, c in [(turn, (30, 90, 220)), (rturn, (240, 130, 0))]: dr.line([(X(i), Y(a[i])) for i in range(r0, r1)], fill=c, width=2)
        else:
            dr.line([(X(i), Y(y[i])) for i in range(r0, r1)], fill=(30, 90, 220), width=2)
            if name.startswith('pitch'): dr.line([(X(i), Y(O['ev'][i] * 10)) for i in range(r0, r1)], fill=(0, 150, 0), width=2)
    dr.text((70, 8), 'Bee film part 3, into the hive: rows 450..749 (red = join 479/480; purple bar = F_GUARD)', fill='black')
    im.save(os.path.join(ob, 'join.png'))

# ===================================================================================================== V2 ENDING -> build/track_hive_v2.npz
# Rows 0..689 are build/track_hive_v1.npz's, every key (frozen: frames 479..688 are rendered from it); rows 690..749 are new. She walks two more rows on
# the v1 path, lifts off at F_LO (a short hop: 'wing' 1, front legs tucked), rises between the bottom bars of frames 4 and 5 (bars at |v| >= 8 mm) while
# turning right to face comb 5 and pitching the gaze up, lands on comb 5's alley face (head up, belly on the cell rims, eye 3 mm off them) at F_LD and
# walks slowly up it (14 -> 8 mm/s), looking up the alley (pitched up 78 deg, i.e. 12 deg toward the face she is on: the cells fill the lower two thirds
# of the view at close range, the opposite face the top, the alley recedes upward between them), two gentle saccades; the fade (734..749) as v1.
# New keys: fn (NH,3) world normal of the plane the planted feet stand on (floor z, then comb 5's face), fpl (NH,) its offset (fn . claws = fpl).
# The eye after F_LO is a quintic from the v1 path's exact state (C2), the gaze / antenna keys / focus blend from v1 from row 689 with mj (C2 in the rows).
V2_ROW = 690; J2 = V2_ROW - 1
TRACK_V1, TRACK_V2 = 'track_hive_v1.npz', 'track_hive_v2.npz'
FACE_V = .0056                                    # comb 5 (v = +17.5 mm): open cell rims at 17.5 - 11.8 = 5.7 mm, cappings at 5.0 mm (hive_inside.py DR, COMB_T)
CU_, CZ0_, CZ1_, DR_ = .2145, H.BOTTOM_BAR_Z + .0095, H.TOP_BAR_Z - .019, .0118   # hive_inside.py: comb half length, comb bottom / top, midrib -> rim
BAR_HU, BAR_HV, BAR_H = .224, .0095, .0095        # bottom bar half length / half width / height
F_LO, F_LD = 692, 718                             # lift-off, landing on the face (feet planted)
U_LD, Z_LD = .1500, .4135                         # eye at the landing (hive-local); v = FACE_V - EYE_H
VC0, VC1 = .014, .008                             # walking up the face: speed at the landing, at 749 (m/s)
LEAN = D(4.)                                      # walking direction on the face: up, leaning 4 deg toward -u
PIT_END = 78.                                     # final gaze: facing comb 5 (az 90), pitched up 78 deg
N_CMB = np.array([0., -1., 0.])                   # hive-local normal of comb 5's alley face, toward her

def quintic(t, t0, t1, P0, V0, A0, P1, V1, A1):
    T = t1 - t0; s = np.clip((t - t0) / T, 0, 1)[:, None]; s3, s4, s5 = s ** 3, s ** 4, s ** 5
    return ((1 - 10 * s3 + 15 * s4 - 6 * s5) * P0 + (s - 6 * s3 + 8 * s4 - 3 * s5) * T * V0 + (.5 * s * s - 1.5 * s3 + 1.5 * s4 - .5 * s5) * T * T * A0
            + (10 * s3 - 15 * s4 + 6 * s5) * P1 + (-4 * s3 + 7 * s4 - 3 * s5) * T * V1 + (.5 * s3 - s4 + .5 * s5) * T * T * A1)

def v2_boxes():
    """(lo, hi, name) hive-local boxes of what she must not enter: bottom bars, combs (to the cell rims), top bars, floor, walls."""
    B = []
    for k, vk in enumerate(H.FRAME_V):
        B.append((np.array([-BAR_HU, vk - BAR_HV, H.BOTTOM_BAR_Z]), np.array([BAR_HU, vk + BAR_HV, H.BOTTOM_BAR_Z + BAR_H]), 'bar%d' % k))
        B.append((np.array([-CU_, vk - DR_, CZ0_]), np.array([CU_, vk + DR_, CZ1_]), 'comb%d' % k))
    IU, IV, TZ = H.INNER_U, H.INNER_V, H.TOP_BAR_Z
    B += [(np.array([-IU, -IV, CZ1_]), np.array([IU, IV, TZ + .02]), 'top'), (np.array([-IU, -IV, FZ - .02]), np.array([IU, IV, FZ]), 'floor'),
          (np.array([-IU - .02, -IV, FZ]), np.array([-IU, IV, TZ]), 'back'), (np.array([IU, -IV, FZ + H.SLOT_H]), np.array([IU + .02, IV, TZ]), 'front'),
          (np.array([-IU, IV, FZ]), np.array([IU, IV + .02, TZ]), 'side+'), (np.array([-IU, -IV - .02, FZ]), np.array([IU, -IV, TZ]), 'side-')]
    return B

def ray_v2(o, d):
    """distance along d from o (hive-local, n x 3) to the first box of v2_boxes(); 3 m where it misses."""
    best = np.full(len(o), 3.)
    for lo, hi, _ in v2_boxes():
        with np.errstate(divide='ignore', invalid='ignore'):
            t1 = (lo - o) / d; t2 = (hi - o) / d
        tn = np.nanmax(np.minimum(t1, t2), 1); tf_ = np.nanmin(np.maximum(t1, t2), 1); m = (tf_ >= tn) & (tn > 1e-5); best[m] = np.minimum(best[m], tn[m])
    return best

def box_dist(P, lo, hi):
    """distance (m) from hive-local points P to a box; negative = inside (depth)."""
    q = np.maximum(np.maximum(lo - P, P - hi), 0.); out = np.linalg.norm(q, axis=-1); ins = np.min(np.minimum(P - lo, hi - P), axis=-1)
    return np.where(out > 0, out, -np.maximum(ins, 0.))

def build_v2():
    V1 = {k: np.asarray(v) for k, v in np.load(os.path.join(BUILD, TRACK_V1)).items()}
    rr = np.arange(OLD, V2_ROW); ti = np.round((rr / FPS - T3[0]) / DT).astype(int)
    assert np.abs(EYE_W[ti] - V1['eye'][rr]).max() < 1e-12 and np.abs(FEET['L'][ti[60:]] - V1['footL'][rr[60:]]).max() < 1e-12, 'dense v1 path != frozen v1 file'
    T_LO, T_LD = fr(F_LO), fr(F_LD)
    def ix(t): return int(round((t - T3[0]) / DT))
    i_lo, i_ld = ix(T_LO), ix(T_LD); i_mid = (i_lo + i_ld) // 2
    # ---- eye (hive-local, dense): v1 to F_LO, the hop (quintic from v1's exact state), then up the face with the gait
    E2 = EYE_L.copy(); gait1 = EYE_L - BASE                                                  # v1's gait bob / sway: fades out over 0.2 s after lift-off (mj: C2)
    P0 = BASE[i_lo]; V0 = (BASE[i_lo + 1] - BASE[i_lo - 1]) / (2 * DT); A0 = (BASE[i_lo + 1] - 2 * BASE[i_lo] + BASE[i_lo - 1]) / DT ** 2
    d_c = np.array([-np.sin(LEAN), 0., np.cos(LEAN)]); P1 = np.array([U_LD, FACE_V - EH, Z_LD])
    mh = (T3 > T_LO) & (T3 <= T_LD); E2[mh] = quintic(T3[mh], T_LO, T_LD, P0, V0, A0, P1, VC0 * d_c, np.zeros(3)) + (gait1 * (1 - mj((T3 - T_LO) / .20))[:, None])[mh]
    vc = (VC0 + (VC1 - VC0) * ss(fr(728), fr(749), T3)) * (T3 >= T_LD)
    sc = np.r_[0, np.cumsum((vc[1:] + vc[:-1]) / 2 * DT)]; sc = sc - sc[i_ld]
    act2 = ss(.002, .012, vc) * mj((T3 - T_LD) / .20)
    f2 = WK.stride_freq(vc); phi2 = np.r_[0, np.cumsum((f2[1:] + f2[:-1]) / 2 * DT)]; phi2 = phi2 - phi2[i_ld] + PHI0
    c1b, c2b = 2 * np.pi * phi2, 4 * np.pi * phi2
    rgt = np.cross(d_c, N_CMB); lft = -rgt                                                     # her right on the face (= +u)
    mc = T3 > T_LD
    E2[mc] = (P1 + d_c * sc[:, None] + lft * (GL * act2 * np.sin(c1b))[:, None] + N_CMB * (-GZ * act2 * np.cos(c2b))[:, None])[mc]
    yaw_b2 = GY * act2 * np.sin(c1b + .5); roll_b2 = GR * act2 * np.sin(c1b + 1.6); pitch_b2 = GP * act2 * np.cos(c2b)
    EW2 = H.C0 + L2W(E2)
    # ---- gaze: v1's az / pitch / roll blended (from row 689) into the turn right (to face comb 5) and the pitch up; she banks into the turn
    i89 = ix(fr(J2)); az89, pit89 = float(az[i89]), float(pit[i89])
    az_t = az89 + (((90. - az89) + 180.) % 360. - 180.)
    az_n = az89 + (az_t - az89) * mj((T3 - fr(693)) / (fr(717) - fr(693)))
    pit_n = pit89 + (PIT_END - pit89) * mj((T3 - fr(691)) / (fr(717) - fr(691)))
    roll_n = D(.03 * np.gradient(az_n, DT) + .5 * roll_b2)
    mo = mj((T3 - fr(J2)) / (6 / FPS))
    az2, pit2, roll2 = az * (1 - mo) + az_n * mo, pit * (1 - mo) + pit_n * mo, roll * (1 - mo) + roll_n * mo
    fw2 = vec_az_pit(az2, pit2); up2 = perp(Z + 0 * fw2, fw2); r2 = unit(np.cross(fw2, up2)); up2 = perp(up2 * np.cos(roll2)[:, None] - r2 * np.sin(roll2)[:, None], fw2)
    yl = .35 * yaw_b2 + sacct(T3, [(fr(727), 9., .14), (fr(738), 3., .14)]); pl = .3 * pitch_b2 + sacct(T3, [(fr(727), 3., .14), (fr(738), 0., .14)])   # head saccades (camera axes)
    Rc2 = Ro.from_matrix(Rm(unit(L2W(fw2)), L2W(up2))) * Ro.from_euler('YX', np.stack([D(yl), D(pl)], 1))
    Mc_d = Rc2.as_matrix()
    # ---- body (thorax) frame: v1's walking frame -> the camera during the hop -> on the face (along the walk, back away from the face, gait wiggles)
    fbc = unit(d_c * np.cos(D(yaw_b2))[:, None] + lft * np.sin(D(yaw_b2))[:, None] + N_CMB * np.sin(D(pitch_b2))[:, None])
    ubc = perp(N_CMB + 0 * fbc, fbc); rbc = unit(np.cross(fbc, ubc)); ubc = perp(ubc * np.cos(D(roll_b2))[:, None] - rbc * np.sin(D(roll_b2))[:, None], fbc)
    def slerp_w(Ra, Rb_, w): return Ro.from_rotvec((Rb_ * Ra.inv()).as_rotvec() * w[:, None]) * Ra
    wb1 = mj((T3 - T_LO) / (5 / FPS)); wb2 = mj((T3 - (T_LD - 10 / FPS)) / (9 / FPS))
    R_bd = slerp_w(slerp_w(Ro.from_matrix(Rbw_d), Rc2, wb1), Ro.from_matrix(Rm(unit(L2W(fbc)), L2W(ubc))), wb2); MB = R_bd.as_matrix()
    # ---- front feet: v1's floor steps to F_LO, tucked in the body frame for the hop, reaching out to the face, then walking on the face plane
    lu = np.ones(len(T3)); lu = np.where(T3 > T_LO, 1 - ss(T_LO, T_LO + 5 / FPS, T3), lu); lu = np.where(T3 > T_LD - 9 / FPS, ss(T_LD - 9 / FPS, T_LD - .5 / FPS, T3), lu); lu[T3 >= T_LD] = 1.
    n_w = L2W(N_CMB); fpl_c = float(n_w @ (H.C0 + L2W(np.array([0., FACE_V, 0.]))))
    def on_face(p): pL = W2L(p - H.C0); pL[..., 1] = FACE_V; return H.C0 + L2W(pL)
    def foothold_c(j, sd):
        Ls = WK.stride_len(vc[j]); off = np.array([sd * WK.MID_FOOT[0], 0., -(WK.MID_FOOT[1] + (1 - SWF) / 2 * Ls)]); return on_face(EW2[j] + MB[j] @ off)
    FE2, FC2, ST2 = {}, {}, {}
    for nm in 'LR':
        sd = WK.SIDE[nm]; F = FEET[nm].copy(); C_ = FC[nm].copy(); hold = foothold_c(i_ld, sd)
        off_lo = MB[i_lo].T @ (F[i_lo] - EW2[i_lo]); off_ld = MB[i_ld].T @ (hold - EW2[i_ld])
        j = np.arange(i_lo + 1, i_ld); ofs = np.where((j <= i_mid)[:, None], off_lo[None], off_ld[None]); u_ = lu[j][:, None]
        loc = WK.TUCK_C(sd)[None] + (ofs - WK.TUCK_C(sd)[None]) * u_ + WK.BULGE_C(sd)[None] * np.sin(np.pi * u_)
        F[j] = EW2[j] + np.einsum('nij,nj->ni', MB[j], loc); C_[j] = 0
        ph = phi2 + (0. if nm == 'L' else .5); kq = np.floor(ph - (1 - SWF)); ev = np.nonzero(np.diff(kq) > 0)[0] + 1; ev = ev[T3[ev] >= T_LD + .05]
        F[i_ld:] = hold; C_[i_ld:] = 1; st = []
        for e_ in ev:
            d = float(np.clip(SWF / max(f2[e_], 1e-6), .055, .10)); jl = min(e_ + int(round(d / DT)), len(T3) - 1); new = foothold_c(jl, sd)
            u = (np.arange(e_, jl + 1) - e_) / max(jl - e_, 1); us = ss(0, 1, u)
            F[e_:jl + 1] = hold + (new - hold) * us[:, None] + n_w * (WK.STEP_LIFT * np.sin(np.pi * u))[:, None]; C_[e_:jl] = 0
            F[jl:] = new; C_[jl:] = 1; st.append((T3[e_], T3[jl], float(np.linalg.norm(new - hold)))); hold = new
        FE2[nm], FC2[nm], ST2[nm] = F, C_, st
    # ---- rows 690..749
    r2_ = np.arange(V2_ROW, NH); t2 = r2_ / FPS; ti2 = np.round((t2 - T3[0]) / DT).astype(int); assert np.allclose(T3[ti2], t2)
    Mc = Mc_d[ti2]; eye2 = EW2[ti2]
    ma = mj((r2_ - J2) / 6.)                                                                   # antenna keys: v1's -> raised and spread (out to the upper corners)
    ANT2, TIP2 = {}, {}
    for nm in 'LR':
        php = (0., 1.9)[WK.KI[nm]]
        new = np.stack([.50 + .05 * np.sin(2 * np.pi * .9 * t2 + php), .72 + .07 * np.sin(2 * np.pi * .7 * t2 + php + .6)], 1)
        key = V1['ant' + nm][r2_] * (1 - ma)[:, None] + new * ma[:, None]; al = WK.ant_al(t2, nm)
        ANT2[nm] = key; TIP2[nm] = eye2 + np.einsum('nij,nj->ni', Mc, WK.ant_tip_cam(key[:, 0], key[:, 1], nm, al, np.ones(len(t2))))
    hit = ray_v2(E2, W2L(-Mc_d[:, :, 2])); Lnew = sm(np.log(np.clip(hit, .004, 3.)), .06)
    mf = mj((T3 - fr(J2)) / (6 / FPS)); FOC2 = np.exp(np.log(FOC) * (1 - mf) + Lnew * mf)
    spd2 = np.linalg.norm(sm(np.gradient(EW2, DT, axis=0), .03), axis=1); ms = mj((T3 - fr(J2)) / (4 / FPS)); SPD2 = SPD * (1 - ms) + spd2 * ms
    wing2 = ss(T_LO - 1 / FPS, T_LO + 2 / FPS, t2) * (1 - ss(T_LD - 3 / FPS, T_LD, t2))
    O = {k: v.copy() for k, v in V1.items()}
    def put(k, x): O[k][V2_ROW:] = np.asarray(x, float).reshape(O[k][V2_ROW:].shape)
    def hemi(q, prev):
        q = q.copy()
        for i in range(len(q)):
            if (q[i] * prev).sum() < 0: q[i] = -q[i]
            prev = q[i]
        return q
    put('eye', eye2); put('quat', hemi(Ro.from_matrix(Mc).as_quat(scalar_first=True), V1['quat'][J2])); put('fwd', -Mc[:, :, 2]); put('up', Mc[:, :, 1])
    put('foc', FOC2[ti2]); put('speed', SPD2[ti2]); put('wing', wing2); put('antL', ANT2['L']); put('antR', ANT2['R']); put('tipL', TIP2['L']); put('tipR', TIP2['R'])
    put('bq', hemi(R_bd[ti2].as_quat(scalar_first=True), V1['bq'][J2])); put('beye', eye2); put('legu', lu[ti2])
    for nm in 'LR': put('foot' + nm, FE2[nm][ti2]); put('fc' + nm, FC2[nm][ti2])
    fn = np.tile([0., 0., 1.], (NH, 1)); fpl = np.full(NH, FZ); cm = ti2 >= i_mid; fn[V2_ROW:][cm] = n_w; fpl[V2_ROW:][cm] = fpl_c
    O['fn'], O['fpl'] = fn, fpl
    info = dict(V1=V1, steps=ST2, hit=hit[ti2], az_t=az_t, i_mid_row=int(r2_[cm][0]))
    return O, info

def checks_v2(O, info):
    V1 = info['V1']; fails = []
    def need(c, msg):
        if not c: fails.append(msg)
        print(('PASS  ' if c else 'FAIL  ') + msg)
    per = [k for k in V1 if V1[k].shape[:1] == (NH,)]; non = [k for k in V1 if k not in per]
    need(all(np.array_equal(O[k][:V2_ROW], V1[k][:V2_ROW], equal_nan=True) for k in per), 'rows 0..689 equal track_hive_v1 for all %d per-frame keys (%s)' % (len(per), ' '.join(per)))
    need(all(np.array_equal(O[k], V1[k], equal_nan=True) for k in non), 'non-per-frame keys unchanged (%s)' % ' '.join(non))
    need(set(O) - set(V1) == {'fn', 'fpl'} and np.allclose(O['fn'][:V2_ROW], [0, 0, 1]) and np.allclose(O['fpl'][:V2_ROW], FZ), 'new keys fn, fpl only (rows 0..689: the floor plane)')
    need(all(np.isfinite(O[k][V2_ROW:]).all() for k in O if O[k].shape[:1] == (NH,)), 'rows 690..749 finite in every key')
    need(((O['quat'][1:] * O['quat'][:-1]).sum(1) > 0).all() and ((O['bq'][1:] * O['bq'][:-1]).sum(1) > 0).all(), 'quat / bq hemisphere continuous')
    need(np.allclose(np.linalg.norm(O['quat'], axis=1), 1) and np.allclose((O['fwd'] * O['up']).sum(1), 0, atol=1e-9), 'quat / fwd / up unit and orthogonal')
    e = O['eye']; f = O['fwd']; u = O['up']
    a = np.zeros((NH, 3)); a[1:-1] = (e[2:] - 2 * e[1:-1] + e[:-2]) * FPS ** 2; jerk = np.r_[0, np.linalg.norm(np.diff(a, axis=0), axis=1)]; spd = np.r_[0, np.linalg.norm(np.diff(e, axis=0), axis=1)] * FPS
    Rr = Ro.from_matrix(np.stack([unit(np.cross(f, u)), u, -f], -1)); w = np.r_[np.zeros((1, 3)), (Rr[1:] * Rr[:-1].inv()).as_rotvec()]; rt = np.degrees(np.linalg.norm(w, axis=1))
    dw = np.r_[0, np.degrees(np.linalg.norm(np.diff(w, axis=0), axis=1))]
    print('\nJOIN v2 (rows 684..699; * = new row; speed m/s, |acc| m/s2, jerk |da| m/s2 per frame, rot deg/frame, d(rot) deg/frame2)')
    an = np.linalg.norm(a, axis=1)
    for i in range(684, 700): print('%4d%s  %6.4f  %6.3f  %6.3f  %6.2f  %6.2f' % (i, '*' if i >= V2_ROW else ' ', spd[i], an[i], jerk[i], rt[i], dw[i]))
    jo, jn = jerk[670:689].max(), jerk[689:696].max(); do_, dn = dw[670:689].max(), dw[689:696].max()
    need(jn <= max(jo, .5), 'eye at the join: max jerk rows 689..695 %.3f <= v1 rows 670..688 own max %.3f (or 0.5)' % (jn, jo))
    need(dn <= max(1.5 * do_, 1.), 'gaze at the join: max change of the rotation rate rows 689..695 %.2f deg/frame2 (v1 rows 670..688: %.2f)' % (dn, do_))
    need(rt[V2_ROW:].max() <= 22 and jerk[696:].max() < 3., 'rows 690..749: rotation max %.1f deg/frame (row %d) <= 22; eye jerk max %.2f' % (rt[V2_ROW:].max(), V2_ROW + rt[V2_ROW:].argmax(), jerk[696:].max()))
    # ---- clearances (hive-local)
    B = v2_boxes(); eL = W2L(e - H.C0)[V2_ROW:]
    de = np.stack([box_dist(eL, lo, hi) for lo, hi, _ in B], 1); k_ = de.min(1); kn = [B[j][2] for j in de.argmin(1)]
    need(k_.min() > .0024, 'eye clearance rows 690..749: >= %.2f mm from every bar / comb rim / floor / wall (row %d, %s)' % (k_.min() * 1e3, V2_ROW + k_.argmin(), kn[k_.argmin()]))
    sh = {}
    for nm in 'LR':
        sd = WK.SIDE[nm]; Mcm = Ro.from_quat(O['quat'][V2_ROW:], scalar_first=True).as_matrix(); al = WK.ant_al(np.arange(V2_ROW, NH) / FPS, nm); key = O['ant' + nm][V2_ROW:]
        Dd = WK.ant_dir(key[:, 0], key[:, 1], sd); root = WK.ant_root(sd)[None]; Y = np.array([0, 1., 0]); E0 = unit(Y - Dd * (Dd @ Y)[:, None]); psi = (.20, -.12)[WK.KI[nm]]
        Ee = np.cos(psi) * E0 + np.sin(psi) * np.cross(Dd, E0); elb = root + WK.LS * (np.cos(al)[:, None] * Dd + np.sin(al)[:, None] * Ee)
        tip = WK.ant_tip_cam(key[:, 0], key[:, 1], nm, al, np.ones(len(al))); pts = [elb, elb + .5 * (tip - elb), tip]
        dm = np.full(len(al), 9.); wh = [''] * len(al)
        for P in pts:
            PL = W2L(O['eye'][V2_ROW:] + np.einsum('nij,nj->ni', Mcm, P) - H.C0)
            for lo, hi, bn in B:
                dd = box_dist(PL, lo, hi); m = dd < dm; dm[m] = dd[m]
                for i in np.nonzero(m)[0]: wh[i] = bn
        terr = np.linalg.norm(O['eye'][V2_ROW:] + np.einsum('nij,nj->ni', Mcm, tip) - O['tip' + nm][V2_ROW:], axis=1).max()
        need(dm.min() > .0001 and terr < 1e-9, 'antenna %s (elbow, mid flagellum, tip) rows 690..749: >= %.2f mm from every surface (row %d, %s); tip key error %.1g' % (nm, dm.min() * 1e3, V2_ROW + dm.argmin(), wh[dm.argmin()], terr))
        sh[nm] = dm
    # ---- feet
    for nm in 'LR':
        F_ = O['foot' + nm][V2_ROW - 1:]; c_ = O['fc' + nm][V2_ROW - 1:] > .5; both = c_[1:] & c_[:-1]; slide = np.linalg.norm(np.diff(F_, axis=0), axis=1)[both]
        fnr, fpr = O['fn'][V2_ROW - 1:], O['fpl'][V2_ROW - 1:]; pe = np.abs(np.einsum('ij,ij->i', F_, fnr) - fpr)[c_]
        sd = WK.SIDE[nm]; Mb_ = Ro.from_quat(O['bq'][V2_ROW - 1:], scalar_first=True).as_matrix(); hip = O['beye'][V2_ROW - 1:] + np.einsum('nij,j->ni', Mb_, WK.HIP_C(sd))
        st = np.nonzero(c_)[0]; ank = np.array([F_[i] + WK.tarsus_off(F_[i], hip[i], fnr[i]) for i in st]); dd = np.linalg.norm(ank - hip[st], axis=1)
        lu_ok = (O['legu'][V2_ROW - 1:][c_] >= 1).all()
        need(slide.max() < 1e-9 and pe.max() < 1e-9 and dd.max() < .995 * (WK.LFE + WK.LTI) and dd.min() > .0006 and lu_ok,
             'foot %s rows 689..749: planted %d rows (legu 1), slides %.2g mm, on its plane (err %.1g mm); hip-ankle %.2f..%.2f mm; %d steps on the face' % (nm, c_.sum(), slide.max() * 1e3, pe.max() * 1e3, dd.min() * 1e3, dd.max() * 1e3, len(info['steps'][nm])))
    fl = O['footL'][V2_ROW:]; fLc = W2L(fl - H.C0)
    print('feet on the face from row %d (fn switches at row %d); planted claws z %.1f..%.1f mm, u %.1f..%.1f mm (comb 5 bottom edge z %.1f)' % (F_LD, info['i_mid_row'], *(np.array([fLc[F_LD - V2_ROW:, 2].min(), fLc[F_LD - V2_ROW:, 2].max(), fLc[F_LD - V2_ROW:, 0].min(), fLc[F_LD - V2_ROW:, 0].max(), CZ0_]) * 1e3)))
    # ---- where her eye is (for WP-C), focus, gaze
    print('\nEYE every 10 rows (hive-local mm: u, v, z; z over the floor; gaze az / pitch deg; foc mm; nearest surface)')
    for i in list(range(690, 750, 10)) + [749]:
        p = W2L(O['eye'][i] - H.C0); fl_ = W2L(O['fwd'][i]); j = i - V2_ROW
        print('  row %d: (%.1f, %.1f, %.1f)  over floor %.1f  az %.0f pitch %.0f  foc %.1f  nearest %s %.1f mm' % (i, *(p * 1e3), (p[2] - FZ) * 1e3, az_of(fl_), pit_of(fl_), O['foc'][i] * 1e3, kn[j], k_[j] * 1e3))
    print('turn target az %.1f; wing pulse rows %s' % (info['az_t'], np.nonzero(O['wing'][V2_ROW:] > .01)[0][[0, -1]] + V2_ROW))
    plot_v2(O, spd, an, jerk, rt, k_, sh)
    if fails: print('\nFAILED CHECKS: %d' % len(fails)); [print('  -', m) for m in fails]
    else: print('\nALL V2 CHECKS PASS')
    return fails

def plot_v2(O, spd, an, jerk, rt, clr, sh):
    from PIL import Image, ImageDraw
    ob = os.path.join(BUILD, 'hive-test', 'track'); os.makedirs(ob, exist_ok=True)
    eL = W2L(O['eye'] - H.C0); pit_ = pit_of(W2L(O['fwd'])); r0, r1 = 660, NH; W_, PH = 1300, 170
    pad = lambda x: np.r_[np.full(V2_ROW, np.nan), x]
    series = [('speed (m/s)', spd), ('|accel| (m/s2)', an), ('jerk |da| per frame (m/s2)', jerk), ('rotation (deg/frame)', rt), ('eye z over the floor (mm)', (eL[:, 2] - FZ) * 1e3),
              ('eye v (mm; comb 5 rims at 5.7)', eL[:, 1] * 1e3), ('gaze pitch (deg)', pit_), ('focus (mm, log10)', np.log10(O['foc'] * 1e3)), ('eye clearance (mm, rows 690+)', pad(clr * 1e3)),
              ('antenna clearance L (mm)', pad(sh['L'] * 1e3)), ('legu', O['legu'])]
    im = Image.new('RGB', (W_, 40 + PH * len(series)), 'white'); dr = ImageDraw.Draw(im)
    for p, (name, y) in enumerate(series):
        x0, x1, y0, y1 = 70, W_ - 20, 30 + p * PH, 30 + p * PH + PH - 45; ys = y[r0:r1]; ok = np.isfinite(ys); lo, hi = ys[ok].min(), ys[ok].max(); pd_ = (hi - lo) * .06 + 1e-9; lo, hi = lo - pd_, hi + pd_
        X = lambda i: x0 + (i - r0) / (r1 - r0) * (x1 - x0); Y = lambda v: y1 - (v - lo) / (hi - lo) * (y1 - y0)
        dr.rectangle([x0, y0, x1, y1], outline='black'); dr.text((x0, y0 - 15), name, fill='black')
        for i in range(r0, r1 + 1, 10): dr.line([X(i), y1, X(i), y1 + 4], fill='black'); dr.text((X(i) - 10, y1 + 6), str(i), fill='black')
        for g in np.linspace(lo, hi, 4): dr.text((4, Y(g) - 6), '%.3g' % g, fill='black')
        for b, c in ((689.5, (200, 0, 0)), (F_LO, (150, 150, 150)), (F_LD, (150, 150, 150)), (H.F_FADE_OUT[0], (0, 150, 0))): dr.line([X(b), y0, X(b), y1], fill=c)
        pts = [(X(i), Y(y[i])) for i in range(r0, r1) if np.isfinite(y[i])]
        if len(pts) > 1: dr.line(pts, fill=(30, 90, 220), width=2)
    dr.text((70, 8), 'Bee film part 3, v2 ending: rows 660..749 (red = join 689/690; grey = lift-off %d, landing %d; green = fade)' % (F_LO, F_LD), fill='black')
    im.save(os.path.join(ob, 'join_v2.png'))

if __name__ == '__main__':
    if '--v2' in sys.argv:                                     # writes build/track_hive_v2.npz only (never track_hive.npz)
        O2, info = build_v2(); f = checks_v2(O2, info); p2 = os.path.join(BUILD, TRACK_V2)
        if not f or '--force' in sys.argv: write(O2, p2); print('wrote', p2, 'fails:', len(f))
        else: print('NOT written (checks failed):', p2)
        sys.exit(0)
    a = [x for x in sys.argv[1:] if not x.startswith('--')]; out = a[0] if a else BUILD; draft = '--draft' in sys.argv
    O = build(draft); f = checks(O); write(O, os.path.join(out, H.TRACK_HIVE)); print('wrote', os.path.join(out, H.TRACK_HIVE), '(draft)' if draft else '', 'fails:', len(f))
