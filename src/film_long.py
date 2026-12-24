"""The long film's track, option 1 "The way home" (PLAN-long.md B.1, E): 480 rows = scene frames 0..479 (16.0 s) -> build/track_long.npz.
Rows 0..179 are copied from build/track_old.npz (frozen; only `fade` changes). Rows 180..479 are new: brake and turn back, look back at the daisy,
climb for the wide view, beeline home, arrive in front of the hive entrance (world_long.ENTRANCE).
film.py is imported READ-ONLY (sys.dont_write_bytecode) only for the boundary state at row 179; nothing of it is run or written.
Run with the venv Python:  film_long.py [BUILD_DIR]"""
import sys, os
sys.dont_write_bytecode = True
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation as Ro
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import film                                                              # read-only: boundary state only (A.1)
import world_long as WL
from world import FPS, unit, HERO_C, HERO_S, SUN_AZ, SUN_EL, sun_vec

NL, OLD_N = WL.NL, WL.OLD_N
DT = 1 / 480; TS = (OLD_N - 1) / FPS                                    # splice time: scene time of row 179 (5.9667 s)
T2 = -.2 + np.arange(int(round((16.4 + .2) / DT)) + 1) * DT             # dense grid of film.py extended to 16.4 s (same origin and step)
I_S = int(round((TS + .2) / DT)); assert abs(T2[I_S] - TS) < 1e-9 and abs(film.T[I_S] - TS) < 1e-9
NO = len(film.T)
Z = np.array([0, 0, 1.]); C = HERO_C; ENT = WL.ENTRANCE; HC = WL.HIVE_C
CANOPY = 0.87                                                            # assumed canopy top (m)
TAU = 0.40                                                               # C2 residual blend length (E.3)
SIG = 16                                                                 # sigma = 1 frame, in dense samples
LIM_D0, LIM_D1, LIM_ROT = 0.005, 0.15, 8.0                               # E.3 residual limits: m, m/s, deg

# ------------------------------------------------------------------ small maths: film.py's helpers with an explicit time argument
def ss(a, b, x): t = np.clip((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)
def mj(x): x = np.clip(x, 0, 1); return x ** 3 * (10 - 15 * x + 6 * x * x)
def sacct(t, K, v0=0.):
    o = np.zeros(len(t)) + v0; prev = v0
    for t0, v, d in K: o = o + mj((t - t0) / d) * (v - prev); prev = v
    return o
def wobt(t, f, seed, n=4): g = np.random.default_rng(seed); return sum(np.sin(2 * np.pi * f * g.uniform(.6, 1.5) * t + g.uniform(0, 6.28)) for _ in range(n)) / n ** .5
def perp(v, n): return unit(v - n * (v * n).sum(-1, keepdims=True))
D = np.radians
def sm(x, s): return gaussian_filter1d(x, s / DT, axis=0, mode='nearest')
def vec_az_pit(az, pit): a, p = D(az), D(pit); return np.stack([np.cos(p) * np.cos(a), np.cos(p) * np.sin(a), np.sin(p)], -1)
def az_of(v): return np.degrees(np.arctan2(v[..., 1], v[..., 0]))
def pit_of(v): return np.degrees(np.arcsin(np.clip(v[..., 2] / np.linalg.norm(v, axis=-1), -1, 1)))
def to_branch(a, ref): return a - 360 * np.round((a - ref) / 360)       # put an azimuth on the branch nearest to ref
def at(x, t): return np.stack([np.interp(t, T2, x[:, k]) for k in range(x.shape[1])], 1) if x.ndim == 2 else np.interp(t, T2, x)
def ang(a, b): return np.degrees(np.arccos(np.clip((a * b).sum(-1), -1, 1)))

# sanity: the explicit-time wob reproduces film.wob on film's grid (the antennae and roll wobble continue at absolute scene time)
for (f_, s_) in [(9, 31), (2, 32), (.7, 21), (37, 11), (1.1, 3)]: assert np.allclose(wobt(film.T, f_, s_), film.wob(f_, s_), atol=1e-12)

# ------------------------------------------------------------------ old boundary state (read-only), smoothed sigma = 1 frame (A.2)
pos_o = film.pos                                                         # dense old eye path (480 Hz)
v_o = np.gradient(sm(pos_o, DT * SIG), DT, axis=0); a_o = np.gradient(v_o, DT, axis=0)
p0, v0, a0 = pos_o[I_S].copy(), v_o[I_S].copy(), a_o[I_S].copy()
fw_o = unit(film.fwd); up_o = film.up
def Rm(f, u): u = perp(u, f); x = unit(np.cross(f, u)); return np.stack([x, u, -f], -1)
Rold = Ro.from_matrix(Rm(fw_o, up_o))                                    # dense old rotations
R_s = Rold[I_S]
omega_s = (Rold[I_S + SIG] * Rold[I_S - SIG].inv()).as_rotvec() / (2 * SIG * DT)   # world-frame angular velocity at the splice
AZ0, PIT0 = az_of(fw_o[I_S]), pit_of(fw_o[I_S])

# ------------------------------------------------------------------ geometry of the flight
# beeline: from the hover at the end of the climb to the arrival point, a quadratic Bezier (gentle left turn), height from the remaining distance
ARR_AZ = WL.HIVE_AZ + 20.0                                               # arrive 20 deg off the entrance axis (sun stays far from the gaze, see report)
P_E = ENT[:2] + 1.0 * np.array([np.cos(D(ARR_AZ)), np.sin(D(ARR_AZ))])   # about 1 m in front of the entrance
P_A = np.array([1.00, 0.77])                                            # end of the climb (above and behind the patch, ~1.3 m from C)
chord = az_of(P_E - P_A)
def bez_ctrl(th0, th1):                                                  # control point: ray from P_A at th0 meets the ray into P_E at th1
    d0, d1 = np.array([np.cos(D(th0)), np.sin(D(th0))]), np.array([np.cos(D(th1)), np.sin(D(th1))])
    s = np.linalg.solve(np.stack([d0, -d1], 1), P_E - P_A); return P_A + s[0] * d0
M_C = bez_ctrl(chord - 2, chord + 12)
uu = np.linspace(0, 1, 4001)[:, None]
BZ = (1 - uu) ** 2 * P_A + 2 * (1 - uu) * uu * M_C + uu ** 2 * P_E
BZ_S = np.r_[0, np.cumsum(np.linalg.norm(np.diff(BZ, axis=0), axis=1))]; L_BEE = BZ_S[-1]
BZ_T = np.gradient(BZ, axis=0)
def bez_pos(s): s = np.clip(s, 0, L_BEE); return np.stack([np.interp(s, BZ_S, BZ[:, 0]), np.interp(s, BZ_S, BZ[:, 1])], -1)
def bez_head(s): s = np.clip(s, 0, L_BEE); return np.degrees(np.arctan2(np.interp(s, BZ_S, BZ_T[:, 1]), np.interp(s, BZ_S, BZ_T[:, 0])))
Z_REM = PchipInterpolator([0, .76, 2.2, 5.0, 8.0, 11.0, L_BEE], [.60, .95, 1.08, 1.30, 1.55, 1.75, 1.80])   # height over the remaining distance
T_B0 = 10.2                                                              # beeline starts (hover until then)
def run_beeline(k, t):
    """integrate progress s(t) with speed = k * height * ramp-up * ramp-down; returns s(t) (clipped at the arrival)"""
    s = np.zeros(len(t)); cur = 0.
    for i in range(1, len(t)):
        if t[i] <= T_B0: s[i] = 0; continue
        rem = max(L_BEE - cur, 0.); v = k * float(Z_REM(rem)) * ss(T_B0, T_B0 + 1.5, t[i]) * (.55 + .45 * ss(0, 3.0, rem))
        cur = min(cur + v * (t[i] - t[i - 1]), L_BEE); s[i] = cur
    return s
tb = T2[(T2 >= 9.9) & (T2 <= 16.4)]
def arrival_time(k): s = run_beeline(k, tb); i = np.argmax(s >= L_BEE - 1e-6) if (s >= L_BEE - 1e-6).any() else len(tb) - 1; return tb[i] if s[i] >= L_BEE - 1e-6 else 99.
lo, hi = 1., 6.
for _ in range(40):
    mid = (lo + hi) / 2
    if arrival_time(mid) > 16.0: lo = mid
    else: hi = mid
K_FLOW = (lo + hi) / 2
S_B = np.zeros(len(T2)); S_B[(T2 >= 9.9) & (T2 <= 16.4)] = run_beeline(K_FLOW, tb); S_B[T2 > 16.4] = L_BEE
REM = L_BEE - S_B

# ------------------------------------------------------------------ the eye path (before the blend): X_new(t)
def bob(t):                                                              # film.py's hover bob and wing-beat tremor, continued at absolute scene time (fly = 1)
    return np.stack([0 * t, 0 * t, .004 * np.sin(2 * np.pi * 3.3 * t)], 1) + HERO_S * (.005 * wobt(t, 1.1, 3))[:, None] \
        + np.stack([wobt(t, 37, 11), wobt(t, 41, 12), wobt(t, 43, 13)], 1) * .00022
B_ = bob(T2); v_b = np.gradient(sm(B_, DT * SIG), DT, axis=0)[I_S]; a_b = np.gradient(np.gradient(sm(B_, DT * SIG), DT, axis=0), DT, axis=0)[I_S]
p0b, v0b, a0b = p0 - bob(np.array([TS]))[0], v0 - v_b, a0 - a_b                  # the smooth base path under the bob (the bob is added back after the keys)
TB = 0.45                                                                # braking manoeuvre length (s)
P1, V1 = np.array([.60, .46, .95]), np.array([0., 0., .12])
def quintic(t):                                                          # (p0,v0,a0) -> (P1,V1,0), exactly C2 at the splice
    x = np.clip((t - TS) / TB, 0, 1)[:, None]
    h = [1 - 10 * x ** 3 + 15 * x ** 4 - 6 * x ** 5, x - 6 * x ** 3 + 8 * x ** 4 - 3 * x ** 5, .5 * x ** 2 - 1.5 * x ** 3 + 1.5 * x ** 4 - .5 * x ** 5,
         10 * x ** 3 - 15 * x ** 4 + 6 * x ** 5, -4 * x ** 3 + 7 * x ** 4 - 3 * x ** 5, .5 * x ** 3 - x ** 4 + .5 * x ** 5]
    return h[0] * p0b + h[1] * TB * v0b + h[2] * TB ** 2 * a0b + h[3] * P1 + h[4] * TB * V1
U_C = unit(np.array([.60, .46, 0.]) - np.array([0, 0, 0.])); U_C = unit(P1 * [1, 1, 0]); L_C = np.cross(Z, U_C)   # lateral direction across the line of sight to the daisy
def arcs(t):                                                             # TBL: sideways arcs across the line of sight (period 1 s, growing), tapering into the climb
    env = ss(6.8, 7.15, t) * (1 - ss(8.1, 8.7, t)); A = .12 + .06 * ss(6.8, 8.4, t)
    return (env * A * np.sin(2 * np.pi * (t - 6.8) / 1.0))[:, None] * L_C
KEY = [(TS + .0, None), (6.8, (.58, .45, .97)), (7.6, (.70, .54, 1.10)), (8.4, (.88, .68, 1.30)), (9.2, (1.0, .78, 1.60)), (10.2, (P_A[0], P_A[1], 1.80)), (10.6, (P_A[0], P_A[1], 1.80))]
def base_path():
    kt = [TS - .2 + .05 * j for j in range(5)]; kp = [pos_o[int(round((t + .2) / DT))] - bob(np.array([t]))[0] for t in kt]       # old samples (their own bob removed)
    for t in np.arange(TS + .05, TS + TB + 1e-9, .05): kt.append(t); kp.append(quintic(np.array([t]))[0])
    for t, p in KEY[1:]: kt.append(t); kp.append(np.array(p))
    return PchipInterpolator(np.array(kt), np.array(kp), axis=0)
BP = base_path()
Xn = BP(np.clip(T2, TS - .2, 10.6))
g_ = ss(TS + TB, TS + TB + .25, T2)[:, None]; Xn = Xn * (1 - g_) + sm(Xn, .02) * g_          # as film.keys: a touch of smoothing on the PCHIP keys (not on the braking manoeuvre, it would shift the splice)
Xn = Xn + arcs(T2)
bee = T2 >= T_B0                                                        # the beeline replaces the hover keys from 10.2 s
xy = bez_pos(S_B); zb = np.array([float(Z_REM(r)) for r in REM])
Xn[bee] = np.stack([xy[bee, 0], xy[bee, 1], zb[bee]], 1)
Xn = Xn * (1 - g_) + sm(Xn, .03) * g_                                  # joins the hover and the beeline smoothly (tiny)
Xn = Xn + bob(T2)
# restore the exact key value at the splice: Xn(TS) must equal the old row (bob continues, the base was built from old samples)

def window(t): return 1 - mj((t - TS) / TAU)                             # w = 1 at the splice, 0 beyond TAU (E.3)
def resid_blend(Xnew, Xold, name, log=False):
    """C2 residual blend: X = Xnew + (d0 + d1 dt + d2 dt^2/2) w(t) for t > TS. d0 raw, d1/d2 from sigma = 1 frame smoothed derivatives. returns blended dense array and (d0,d1,d2)"""
    xo, xn = (np.log(Xold[:NO]), np.log(Xnew)) if log else (Xold[:NO], Xnew)
    if log: xo = np.log(Xold[:NO])
    so, sn = sm(xo, DT * SIG), sm(xn, DT * SIG)
    d0 = xo[I_S] - xn[I_S]
    d1 = np.gradient(so, DT, axis=0)[I_S] - np.gradient(sn, DT, axis=0)[I_S]
    d2 = np.gradient(np.gradient(so, DT, axis=0), DT, axis=0)[I_S] - np.gradient(np.gradient(sn, DT, axis=0), DT, axis=0)[I_S]
    dt = np.clip(T2[:len(xn)] - TS, 0, None); w = window(T2[:len(xn)]) * (T2[:len(xn)] > TS)
    sh = (-1,) + (1,) * (xn.ndim - 1)
    out = xn + (d0 + d1 * dt.reshape(sh) + d2 * (dt ** 2).reshape(sh) / 2) * w.reshape(sh)
    return out, (d0, d1, d2)

E_new, RES = {}, {}
E_new['eye'], RES['eye'] = resid_blend(Xn, pos_o, 'eye')
E = E_new['eye'].copy(); E[:I_S + 1] = pos_o[:I_S + 1]                    # old dense path up to the splice, blended new path after it
E[T2 > 16.0] = E[np.argmin(abs(T2 - 16.0))]                             # nothing happens after the film (filters only)
vel = sm(np.gradient(E, DT, axis=0), .03); speed_d = np.linalg.norm(vel, axis=1)
acc = sm(np.gradient(vel, DT, axis=0), .06)

# ------------------------------------------------------------------ gaze (E.4): explicit yaw schedule, then look-at modes blended with ss(), then saccades
tt = T2
vC = C - E; az_C = to_branch(az_of(vC), AZ0 - 180); pit_C = pit_of(vC)
vH = ENT - E; az_H = to_branch(az_of(vH), AZ0 - 180); pit_H = pit_of(vH)
# 1. turn back: four -45 deg yaw saccades clockwise (away from the sun), pitch down to -35
turn_az = sacct(tt, [(6.12, -45, .14), (6.30, -90, .14), (6.48, -135, .14), (6.64, -176, .14)], 0.) + AZ0
turn_pit = sacct(tt, [(6.12, -9, .14), (6.30, -18, .14), (6.48, -27, .14), (6.64, -35 - PIT0, .14)], 0.) + PIT0
turn_pit = np.where(tt < 6.12, PIT0, turn_pit)
# 2. turn-back-and-look: track the daisy, with small glances (0.08 s saccades)
glance = 8. + sacct(tt, [(7.05, 6, .08), (7.22, 0, .08), (7.35, 1, .08), (7.50, 0, .08), (7.70, 5, .08), (7.85, 0, .08), (8.05, 1, .08), (8.20, 0, .08)])    # +8 deg: the daisy sits a little left of centre, the sun stays out of the horizontal half-field
wC = ss(6.70, 7.20, tt)
az = (1 - wC) * turn_az + wC * (az_C + glance); pit = (1 - wC) * turn_pit + wC * pit_C
# 3. climb, wide view: yaw to the hive direction (a few degrees to the right, away from the sun), pitch up in two saccades, scans
HOME_OFF = 6.0
wH = ss(8.30, 9.00, tt)
az = (1 - wH) * az + wH * (az_H + HOME_OFF + sacct(tt, [(9.05, 22, .15), (9.45, 5, .15), (9.85, 0, .15)]))
m_up = mj((tt - 8.45) / .12)
pit_up = sacct(tt, [(8.80, -12, .12)], -26.)
pit = pit * (1 - m_up) + pit_up * m_up
# 4. beeline: along the path heading (a little to the right), 12 deg down; small corrections
head = to_branch(bez_head(S_B), AZ0 - 180)
az_b = head + 9.0 + sacct(tt, [(10.9, 3, .1), (11.6, -2, .1), (12.4, 3, .1), (13.3, -2, .1), (14.0, 2, .1)])
wV = ss(10.20, 10.90, tt)
az = (1 - wV) * az + wV * az_b; pit = (1 - wV) * pit + wV * (-14.)
# 5. arrival: look at the entrance, one -5 deg saccade at 15.1 s
wA = ss(13.60, 14.90, tt)
az = (1 - wA) * az + wA * az_H; pit = (1 - wA) * pit + wA * pit_H
az = az + sacct(tt, [(15.10, -5, .10)])
az = np.where(tt <= TS, AZ0, az); pit = np.where(tt <= TS, PIT0, pit)
az = sm(az, .004); pit = sm(pit, .004)
fwd_n = vec_az_pit(az, pit)
# up: world vertical with film.py's roll (banking into lateral acceleration, plus the slow wobble)
lft = unit(np.cross(Z, fwd_n)); lat_acc = (acc * lft).sum(1)
roll = np.clip(-.045 * lat_acc, -.45, .45) + D(1.5) * wobt(tt, .7, 21)
up_n = perp(Z + 0 * E, fwd_n); r_ = unit(np.cross(fwd_n, up_n)); up_n = up_n * np.cos(roll)[:, None] - r_ * np.sin(roll)[:, None]; up_n = perp(up_n, fwd_n)

# ------------------------------------------------------------------ focus, f-stop, exposure (E.5), antennae, wing
dC = np.linalg.norm(vC, axis=1); dE = np.linalg.norm(vH, axis=1)
fz = fwd_n[:, 2]; plane = np.where(fz < -1e-3, (E[:, 2] - .35) / np.maximum(-fz, 1e-3), 8.); plane = np.clip(plane, 1.5, 8.)
Lf = np.log(film.foc[I_S]) + 0 * tt
Lf = (1 - ss(6.10, 6.90, tt)) * Lf + ss(6.10, 6.90, tt) * np.log(dC)
Lf = (1 - ss(8.20, 8.80, tt)) * Lf + ss(8.20, 8.80, tt) * np.log(plane)
Lf = (1 - ss(12.5, 14.6, tt)) * Lf + ss(12.5, 14.6, tt) * np.log(dE)
Lf = sm(Lf, .05)
foc_o = film.foc
fst_n = PchipInterpolator([TS - .2, TS, 6.6, 20.], [film.fst[I_S - 96], film.fst[I_S], 5.6, 5.6])(tt)
ev_n = PchipInterpolator([TS - .2, TS, 6.6, 20.], [film.ev[I_S - 96], film.ev[I_S], .05, .05])(tt)
lift_n = .40 + .035 * wobt(tt, 9, 31)                                   # wing = 1
spread_n = .36 + .03 * wobt(tt, 2, 32)
antL_n = np.stack([.40 + .035 * wobt(tt, 9, 31), spread_n], 1)
antR_n = np.stack([.40 + .035 * wobt(tt, 9, 33), .36 + .03 * wobt(tt, 2, 34)], 1)
SC = {}
for nm, xn, xo, lg in [('foc', np.exp(Lf), foc_o, True), ('fst', fst_n, film.fst, False), ('ev', ev_n, film.ev, False), ('antL', antL_n, film.antL, False), ('antR', antR_n, film.antR, False)]:
    SC[nm], RES[nm] = resid_blend(xn, xo, nm, log=lg)
    if lg: SC[nm] = np.exp(SC[nm])

# ------------------------------------------------------------------ sample the rows
tf = np.arange(NL) / FPS; tn = tf[OLD_N:]; NN = NL - OLD_N
def rows(x, t=tn): return at(x, t)
f_r, u_r = unit(rows(fwd_n)), rows(up_n); u_r = perp(u_r, f_r)
Rn_r = Ro.from_matrix(Rm(f_r, u_r))
Rn_s = Ro.from_matrix(Rm(unit(fwd_n[I_S:I_S + 1]), up_n[I_S:I_S + 1]))[0]
rot_res_s = (R_s * Rn_s.inv()).magnitude()                              # rotation residual at the splice (rad)
def rot_blend(R_new, t):
    R_oc = Ro.from_rotvec(np.outer(t - TS, omega_s)) * R_s
    w = window(t) * (t > TS)
    return Ro.from_rotvec((R_oc * R_new.inv()).as_rotvec() * w[:, None]) * R_new
Rb = rot_blend(Rn_r, tn); Rm_b = Rb.as_matrix()
fwd_r, up_r = -Rm_b[:, :, 2], Rm_b[:, :, 1]
eye_r = rows(E)
spd_r = np.interp(tn, T2, speed_d)

def main(out):
    ob = os.path.join(out, 'long-test', 'join'); os.makedirs(ob, exist_ok=True)
    old = np.load(os.path.join(out, 'track_old.npz'))
    q = Ro.from_matrix(Rm_b).as_quat(scalar_first=True); prev = old['quat'][-1]
    for i in range(NN):
        if (q[i] * prev).sum() < 0: q[i] = -q[i]
        prev = q[i]
    fade = np.ones(NL); fade[:12] = old['fade'][:12]; tl = tf[12:]; fade[12:] = ss(0, .4, tl) * (1 - ss(15.5, 16.0, tl))
    per = {'eye': eye_r, 'quat': q, 'fwd': fwd_r, 'up': up_r, 'foc': rows(SC['foc']), 'fst': rows(SC['fst']), 'ev': rows(SC['ev']),
           'antL': rows(SC['antL']), 'antR': rows(SC['antR']), 'wing': np.ones(NN), 'speed': spd_r, 'land': np.zeros(NN)}
    O = {}
    for k, v in per.items(): O[k] = np.concatenate([old[k], np.asarray(v, float).reshape((NN,) + old[k].shape[1:])], 0)
    O['fade'] = fade; O['touch'] = old['touch'].copy(); O['path'] = old['path'].copy()
    O['path_new'] = at(E, np.arange(TS, 16.0 + 1e-9, .01)); O['F0'] = np.float64(0); O['t'] = tf.copy(); O['seg'] = np.r_[np.ones(OLD_N), 2 * np.ones(NN)]
    np.savez(os.path.join(out, TRACK_NAME), **{k: np.asarray(v, np.float64) for k, v in O.items()})
    checks(O, old, ob)

TRACK_NAME = 'track_long.npz'

def checks(O, old, ob):
    fails = []
    def need(c, msg):
        if not c: fails.append(msg)
        print(('PASS  ' if c else 'FAIL  ') + msg)
    # ---- E.6 asserts
    for k in ['eye', 'quat', 'fwd', 'up', 'foc', 'fst', 'ev', 'antL', 'antR', 'wing', 'speed', 'land']:
        need(np.array_equal(O[k][:OLD_N], old[k]), 'rows 0..179 of %s equal track_old' % k)
    need(np.array_equal(O['fade'][:12], old['fade'][:12]) and (O['fade'][168:180] == 1).all() or abs(O['fade'][168:180] - 1).max() < 1e-12, 'fade: rows 0..11 old, rows 168..179 = 1')
    need(np.array_equal(O['touch'], old['touch']) and np.array_equal(O['path'], old['path']), 'touch and path verbatim')
    need(all(np.isfinite(np.asarray(v)).all() for v in O.values()), 'no NaN / inf in any key')
    need(((O['quat'][1:] * O['quat'][:-1]).sum(1) > 0).all(), 'quat hemisphere continuous (rows 0..479)')
    lr = np.flatnonzero(O['land'] > 0); need(lr.min() >= 129 and lr.max() <= 155 and abs(O['land'][OLD_N:]).max() == 0, 'land is 0 outside the old landing rows (%d..%d) and 0 in all new rows' % (lr.min(), lr.max()))
    need(all(O[k].shape[0] == NL for k in ['eye', 'quat', 'fwd', 'up', 'foc', 'fst', 'ev', 'antL', 'antR', 'wing', 'speed', 'land', 'fade', 't', 'seg']), 'per-frame keys have NL = %d rows' % NL)
    need(np.allclose(np.linalg.norm(O['quat'], axis=1), 1) and np.allclose((O['fwd'] * O['up']).sum(1), 0, atol=1e-9) and np.allclose(np.linalg.norm(O['fwd'], axis=1), 1), 'quat/fwd/up unit and orthogonal')
    # ---- residual limits (E.3)
    d0, d1, d2 = RES['eye']
    need(np.linalg.norm(d0) < LIM_D0, 'eye residual |d0| = %.2f mm (< %.0f mm)' % (np.linalg.norm(d0) * 1e3, LIM_D0 * 1e3))
    need(np.linalg.norm(d1) < LIM_D1, 'eye residual |d1| = %.3f m/s (< %.2f)  |d2| = %.2f m/s2 (info)' % (np.linalg.norm(d1), LIM_D1, np.linalg.norm(d2)))
    need(np.degrees(rot_res_s) < LIM_ROT, 'rotation residual at the splice = %.2f deg (< %.0f)' % (np.degrees(rot_res_s), LIM_ROT))
    for k in ['foc', 'fst', 'ev', 'antL', 'antR']: print('   residual %s: d0 %s d1 %s d2 %s' % (k, np.round(RES[k][0], 4), np.round(RES[k][1], 3), np.round(RES[k][2], 2)))
    # ---- per-frame kinematics from the rows (frame differences)
    e = O['eye']; f = O['fwd']; u = O['up']; n = NL
    spd = np.r_[0, np.linalg.norm(np.diff(e, axis=0), axis=1)] * FPS
    a = np.zeros((n, 3)); a[1:-1] = (e[2:] - 2 * e[1:-1] + e[:-2]) * FPS ** 2; a_n = np.linalg.norm(a, axis=1)
    jerk = np.r_[0, np.linalg.norm(np.diff(a, axis=0), axis=1)]
    turn = np.r_[0, ang(f[1:], f[:-1])]
    Rr = Ro.from_matrix(np.stack([unit(np.cross(f, u)), u, -f], -1)); rturn = np.r_[0, np.degrees((Rr[1:] * Rr[:-1].inv()).magnitude())]
    u0 = perp(Z + 0 * f, f); r0 = unit(np.cross(f, u0)); roll = np.degrees(np.arctan2(-(u * r0).sum(1), (u * u0).sum(1)))
    print('\nJOIN REPORT (rows 170..195; speed, acc, jerk from frame differences of the eye rows; * = new row)')
    print(' row   t     speed  |acc|  jerk  turn_fwd turn_rot  roll')
    for i in range(170, 196): print('%4d%s %5.3f  %5.2f %6.2f %6.2f  %6.2f  %6.2f  %6.2f' % (i, '*' if i >= OLD_N else ' ', i / FPS, spd[i], a_n[i], jerk[i], turn[i], rturn[i], roll[i]))
    jo = np.median(jerk[160:180]); jj = jerk[178:184].max()
    need(jj <= 1.5 * jo, 'jerk at the join: max |da| rows 178..183 = %.2f m/s2 <= 1.5 x median old jerk rows 160..179 (%.2f) = %.2f' % (jj, jo, 1.5 * jo))
    need(turn.max() <= 22 and rturn.max() <= 22, 'turn per frame: fwd max %.1f (row %d), full rotation max %.1f (row %d) <= 22 deg' % (turn.max(), turn.argmax(), rturn.max(), rturn.argmax()))
    need(abs(spd[180] - spd[179]) < .45 and abs(roll[180] - roll[179]) < 3.0, 'step at the join: speed %.2f -> %.2f m/s, roll %.2f -> %.2f deg' % (spd[179], spd[180], roll[179], roll[180]))
    print('range rows 180..479: speed max %.2f m/s (row %d), |acc| max %.2f (row %d), roll %.1f..%.1f deg, turn_rot max %.1f' % (spd[180:].max(), 180 + spd[180:].argmax(), a_n[180:-1].max(), 180 + a_n[180:-1].argmax(), roll[180:].min(), roll[180:].max(), rturn[180:].max()))
    # ---- canopy height and the sun
    s = sun_vec(); fl = 18. / (2 * np.sin(D(32.5)))
    cam_x, cam_y, cam_z = (s * unit(np.cross(f, u))).sum(1), (s * u).sum(1), -(s * f).sum(1)
    th = np.arccos(np.clip(-cam_z, -1, 1)); phi = np.arctan2(cam_y, cam_x); r = 2 * fl * np.sin(th / 2)
    in_frame = (abs(r * np.cos(phi)) < 18) & (abs(r * np.sin(phi)) < 10.125) & (th < D(90))
    sun_ang = np.degrees(th); daz = abs(to_branch(az_of(f) - np.degrees(SUN_AZ), 0))
    dc = np.linalg.norm(e[:, :2] - HC[:2], axis=1)
    near_hive = dc < 2.2
    ez = np.array([E[int(round((i / FPS - 1 / 60 + .2) / DT)):int(round((i / FPS + 1 / 60 + .2) / DT)) + 1, 2].min() if i >= OLD_N else e[i, 2] for i in range(n)])
    hgt = ez - CANOPY
    sun_ok = np.ones(n, bool)
    rowsN = range(OLD_N, NL)
    print('\nPER NEW ROW: height above canopy top (%.2f m, min over the frame interval) and sun angle from the gaze' % CANOPY)
    print(' row   t     x      y     z   h_canopy  dist_hive  sun3D  dAz   flags')
    low, sunH, sunF = [], [], []
    for i in rowsN:
        fl_ = ''
        if ez[i] < .95 and not near_hive[i]: fl_ += ' LOW'; low.append(i)
        if daz[i] < 65: fl_ += ' SUN<65H'; sunH.append(i)
        if in_frame[i]: fl_ += ' SUN_IN_FRAME'; sunF.append(i)
        print('%4d %5.2f %6.2f %6.2f %5.2f  %6.2f   %6.2f   %6.1f %5.1f %s' % (i, i / FPS, e[i, 0], e[i, 1], e[i, 2], hgt[i], dc[i], sun_ang[i], daz[i], fl_))
    print('\nSUMMARY: min z over new rows %.3f m (row %d); min height above canopy %.3f' % (ez[OLD_N:].min(), OLD_N + ez[OLD_N:].argmin(), hgt[OLD_N:].min()))
    print('rows below 0.95 m away from the hive approach (dist to hive centre >= 2.2 m): %s' % (low if low else 'none'))
    print('rows below 0.95 m near the hive approach (<2.2 m): %s' % ([i for i in rowsN if ez[i] < .95 and near_hive[i]]))
    print('first row inside 2.2 m of the hive centre: %s; z at that row %.2f' % (np.argmax(near_hive[OLD_N:]) + OLD_N, e[np.argmax(near_hive[OLD_N:]) + OLD_N, 2]))
    print('sun: min 3D angle from gaze rows 180..479: %.1f deg (row %d); rows with |dAz| < 65 deg: %s; rows with the sun inside the fisheye frame: %s' % (sun_ang[OLD_N:].min(), OLD_N + sun_ang[OLD_N:].argmin(), sunH if sunH else 'none', sunF if sunF else 'none'))
    home = np.array([i for i in rowsN if i / FPS >= 9.85]); print('facing home (rows %d..479): min sun angle %.1f deg (row %d), sun < 80 deg on %d rows' % (home[0], sun_ang[home].min(), home[sun_ang[home].argmin()], (sun_ang[home] < 80).sum()))
    print('K_FLOW (speed / height) %.2f 1/s;  beeline length %.2f m;  bee at row 300 (t=%.2f): %s;  row 479: %s' % (K_FLOW, L_BEE, 300 / FPS, np.round(e[300], 3), np.round(e[479], 3)))
    h_ = e[:, 2]; fl_ratio = spd[330:438] / np.maximum(h_[330:438], .1)
    print('beeline speed/height (rows 330..437): %.2f..%.2f 1/s (old flight 1.5..2.4, take-off peak 3.3)' % (fl_ratio.min(), fl_ratio.max()))
    print('foc %.2f..%.2f m, fst %.2f..%.2f, ev %.2f..%.2f; entrance dist at row 479: %.2f m; hive centre dist %.2f m' % (O['foc'][OLD_N:].min(), O['foc'][OLD_N:].max(), O['fst'].min(), O['fst'].max(), O['ev'].min(), O['ev'].max(), np.linalg.norm(e[479] - ENT), dc[479]))
    plot(ob, spd, a_n, turn, rturn, roll)
    if fails: print('\nFAILED CHECKS: %d' % len(fails)); [print('  -', m) for m in fails]
    else: print('\nALL CHECKS PASS')

def plot(ob, spd, a_n, turn, rturn, roll):
    from PIL import Image, ImageDraw
    r0, r1 = 150, NL; W_, H_, PH = 1500, 1000, 240; im = Image.new('RGB', (W_, H_), 'white'); dr = ImageDraw.Draw(im)
    series = [('speed (m/s)', spd), ('|accel| (m/s2)', a_n), ('turn (deg/frame): fwd = blue, full rotation = orange', None), ('roll (deg)', roll)]
    ph = ['brake+turn', 'look back', 'climb', 'beeline', 'arrive']; pt = [180, 204, 252, 306, 438, 480]
    for p, (name, y) in enumerate(series):
        x0, x1, y0, y1 = 70, W_ - 20, 30 + p * PH, 30 + p * PH + PH - 55
        arrs = [turn, rturn] if y is None else [y]; lo = min(0, min(a[r0:r1].min() for a in arrs)); hi = max(a[r0:r1].max() for a in arrs) * 1.08 + 1e-9
        if y is None: hi = max(hi, 22.5)
        X = lambda i: x0 + (i - r0) / (r1 - r0) * (x1 - x0); Y = lambda v: y1 - (v - lo) / (hi - lo) * (y1 - y0)
        dr.rectangle([x0, y0, x1, y1], outline='black'); dr.text((x0, y0 - 16), name, fill='black')
        for i in range(r0, r1 + 1, 25): dr.line([X(i), y1, X(i), y1 + 4], fill='black'); dr.text((X(i) - 10, y1 + 6), str(i), fill='black')
        for g in np.linspace(lo, hi, 5): dr.line([x0 - 4, Y(g), x0, Y(g)], fill='black'); dr.text((6, Y(g) - 6), '%.1f' % g, fill='black')
        dr.line([X(179), y0, X(179), y1], fill=(200, 0, 0), width=2)
        for j, b in enumerate(pt[:-1]): dr.line([X(b), y0, X(b), y1], fill=(190, 190, 190)); dr.text((X(b) + 3, y0 + 2), ph[j], fill=(120, 120, 120))
        if y is None:
            dr.line([x0, Y(22), x1, Y(22)], fill=(255, 0, 0)); dr.text((x1 - 120, Y(22) - 12), 'limit 22 deg', fill=(255, 0, 0))
            for a, c in [(turn, (30, 90, 220)), (rturn, (240, 130, 0))]: dr.line([(X(i), Y(a[i])) for i in range(r0, r1)], fill=c, width=2)
        else: dr.line([(X(i), Y(y[i])) for i in range(r0, r1)], fill=(30, 90, 220), width=2)
        if name.startswith('roll'): dr.line([x0, Y(0), x1, Y(0)], fill=(160, 160, 160))
    dr.text((x0, 8), 'Bee film, the way home: frames 150..479 (red line = join, row 179/180)', fill='black')
    im.save(os.path.join(ob, 'join.png'))

if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(HERE), 'build'))







