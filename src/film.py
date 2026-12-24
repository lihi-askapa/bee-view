"""The bee's 6 seconds: eye path, gaze, focus, exposure, antennae, wings, landing -> BUILD/track.npz
Run with the venv Python:  film.py BUILD_DIR"""
import sys, os, numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation as Ro
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from world import *

DT = 1 / 480; END = NF / FPS; T = np.arange(-.2, END + .6, DT); Z = np.array([0, 0, 1.])
C, N, Tt, S = HERO_C, HERO_N, HERO_T, HERO_S
# ------------------------------------------------------------------ small maths (as in Squirrel View's film.py)
def ss(a, b, x): t = np.clip((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)
def mj(x): x = np.clip(x, 0, 1); return x ** 3 * (10 - 15 * x + 6 * x * x)
def keys(K, smooth=0.):
    t = np.array([k[0] for k in K], float); v = np.array([k[1] for k in K], float); o = PchipInterpolator(t, v, axis=0)(np.clip(T, t[0], t[-1]))
    return gaussian_filter1d(o, smooth / DT, axis=0, mode='nearest') if smooth else o
def sacc(K, v0=0.):                                                  # quick eye/head movements: (start, new value, duration)
    o = np.zeros(len(T)) + v0; prev = v0
    for t, v, d in K: o = o + mj((T - t) / d) * (v - prev); prev = v
    return o
def wob(f, seed, n=4): g = np.random.default_rng(seed); return sum(np.sin(2 * np.pi * f * g.uniform(.6, 1.5) * T + g.uniform(0, 6.28)) for _ in range(n)) / n ** .5
def perp(v, n): return unit(v - n * (v * n).sum(-1, keepdims=True))
def blend(a, b, w): w = np.asarray(w)[:, None]; return unit(a * (1 - w) + b * w)
def rot_about(v, axis, ang):                                         # Rodrigues, row-wise
    k = unit(axis); c, s = np.cos(ang)[:, None], np.sin(ang)[:, None]; return v * c + np.cross(k, v) * s + k * (k * v).sum(-1, keepdims=True) * (1 - c)
D = np.radians
P = lambda *a: np.array(a, float)

# ------------------------------------------------------------------ where the eye is
L0 = C + N * .0025 - Tt * .0070                                      # standing at the disc's near edge, head over the florets (eye ~4 mm above them, as on a real worker)
L1 = L0 + Tt * .0040                                                 # after a few small steps toward the centre
zig = lambda k: S * (.012 * (-1) ** k)                               # inspection hover: side to side in the disc plane
pos = keys([(-.2, P(-3.44, 1.0, .89)), (0.0, P(-3.2, .9, .85)), (.8, P(-2.3, .55, .70)), (1.6, P(-1.4, .15, .62)), (2.4, P(-.62, -.12, .57)),
            (2.80, C + N * .16 + S * .03), (3.05, C + N * .075), (3.25, C + N * .070 + zig(0)), (3.45, C + N * .062 + zig(1)), (3.65, C + N * .054 + zig(0) * .6), (3.85, C + N * .045 - Tt * .010),
            (4.15, C + N * .013 - Tt * .008), (4.30, L0), (4.50, L0), (5.00, L1), (5.15, L1),
            (5.40, C + N * .035 - Tt * .012), (5.70, C + N * .12 + P(.10, .05, .05)), (6.0, P(.48, .38, .80)), (6.8, P(1.25, .85, .98))], smooth=.012)
wing = 1 - ss(4.22, 4.32, T) * (1 - ss(5.08, 5.16, T))               # wings stop on the flower, start again at take-off
land = ((T >= 4.30) & (T < 5.15)) * 1.
near = np.clip(np.linalg.norm(pos - C, axis=1) / .04, 0, 1)          # close to the flower: no wide bobbing
fly = wing * near
pos = pos + Z * (.004 * np.sin(2 * np.pi * 3.3 * T) * fly)[:, None] + S * (.005 * wob(1.1, 3) * fly)[:, None] \
          + (np.stack([wob(37, 11), wob(41, 12), wob(43, 13)], 1) * .00022 * wing[:, None] * (.3 + .7 * near[:, None]))     # wing-beat tremor
# drinking: the head dips toward the florets twice
dip = np.exp(-((T - 4.66) / .09) ** 2) + np.exp(-((T - 4.98) / .07) ** 2)
pos = pos - N * (.0007 * dip)[:, None]
vel = gaussian_filter1d(np.gradient(pos, DT, axis=0), .03 / DT, axis=0, mode='nearest'); speed = np.linalg.norm(vel, axis=1)

# ------------------------------------------------------------------ where it looks
look_path = perp(unit(vel + 1e-6), Z) * np.cos(D(14)) - Z * np.sin(D(14))          # ahead along the flight, a little down to the flowers
look_path = unit(gaussian_filter1d(look_path, .12 / DT, axis=0, mode='nearest'))
look_hero = unit(C - pos)
stand = unit(Tt * np.cos(D(38)) - N * np.sin(D(38))) + 0 * pos                       # on the flower: along the disc, down into the florets
out = unit(P(1., .62, -.04)) + 0 * pos                                               # after take-off: out over the meadow, toward the low sun
fwd = blend(look_path, look_hero, ss(2.30, 2.75, T))
fwd = blend(fwd, stand, ss(4.10, 4.32, T) * (1 - ss(5.12, 5.40, T)))
fwd = blend(fwd, unit(Tt * np.cos(D(8)) + N * np.sin(D(8))) + 0 * pos, ss(5.12, 5.40, T) * (1 - ss(5.40, 5.75, T)))
fwd = blend(fwd, out, ss(5.40, 5.80, T))
# scanning saccades in flight, small ones while hovering and on the flower
yaw = sacc([(.45, 18, .15), (1.05, -14, .15), (1.70, 10, .12), (2.20, -6, .15), (2.55, 0, .2), (3.30, 4, .08), (3.50, -4, .08), (3.72, 0, .1),
            (4.55, 7, .12), (4.85, -6, .12), (5.10, 0, .12)])
pit = sacc([(.45, -6, .15), (1.05, 4, .15), (1.70, -8, .12), (2.20, 0, .15), (4.66 - .09, -24, .10), (4.74, 0, .10), (4.98 - .07, -20, .08), (5.05, 0, .08)])
upw = Z + 0 * pos
lft = unit(np.cross(upw, fwd)); fwd = rot_about(fwd, upw, D(yaw)); lft = unit(np.cross(upw, fwd)); fwd = rot_about(fwd, -lft, D(pit))
# up: world vertical in flight (banking into turns), the disc normal while standing
acc = gaussian_filter1d(np.gradient(vel, DT, axis=0), .06 / DT, axis=0, mode='nearest'); lat_acc = (acc * lft).sum(1)
roll = np.clip(-.045 * lat_acc, -.45, .45) * wing * near + D(1.5) * wob(.7, 21)
up = blend(Z + 0 * pos, N + 0 * pos, ss(4.05, 4.30, T) * (1 - ss(5.15, 5.60, T)))
up = perp(up, fwd); r = unit(np.cross(fwd, up)); up = up * np.cos(roll)[:, None] - r * np.sin(roll)[:, None]; up = perp(up, fwd)

# ------------------------------------------------------------------ focus, aperture, exposure
dist_hero = np.linalg.norm(C - pos, axis=1)
foc = np.exp(sacc([(.45, np.log(.7), .2), (1.05, np.log(1.6), .2), (1.70, np.log(.5), .15), (2.2, np.log(1.2), .2)], np.log(1.0)))
foc = np.exp(np.log(foc) * (1 - ss(2.35, 2.8, T)) + np.log(np.maximum(dist_hero, .008)) * ss(2.35, 2.8, T))
def disc_hit(p, f, smax=.04, n=800):
    """Distance along f from p to the domed disc (height -DISC_DOME (rho/DISC_R)^2 below its top, in the hero frame); smax where it misses."""
    s = np.linspace(0, smax, n); q = p[:, None, :] + f[:, None, :] * s[None, :, None] - C; a, b, h = q @ Tt, q @ S, q @ N; rho = np.hypot(a, b)
    below = (h <= -DISC_DOME * (rho / DISC_R) ** 2) & (rho <= DISC_R * 1.6); first = np.where(below.any(1), below.argmax(1), n - 1); return s[first]
hit = disc_hit(pos, unit(fwd))                                       # on the flower: focus exactly on the florets the centre ray meets
hit = np.exp(gaussian_filter1d(np.log(np.maximum(hit, .002)), .05 / DT, mode='nearest'))
foc = np.exp(np.log(foc) * (1 - ss(4.15, 4.32, T)) + np.log(hit) * ss(4.15, 4.32, T))
foc = np.exp(np.log(foc) * (1 - ss(5.15, 5.85, T)) + np.log(3.0) * ss(5.15, 5.85, T))
fst = keys([(-.2, 5.6), (2.3, 5.6), (3.0, 8.), (4.0, 11.), (4.3, 16.), (5.15, 16.), (5.6, 8.), (6.8, 5.6)])
ev = keys([(-.2, 0.), (2.4, 0.), (3.2, -.25), (4.3, -.45), (5.15, -.45), (5.6, -.15), (6.0, .05), (6.8, .05)])
fade = ss(0, .40, T) * (1 - ss(5.60, 6.00, T))

# ------------------------------------------------------------------ antennae: forward-up in flight, lowered to feel the florets, tapping on the flower
lift = keys([(-.2, .38), (3.0, .38), (3.6, .16), (4.25, -.10), (5.15, -.10), (5.45, .40), (6.8, .40)])
spread = keys([(-.2, .34), (3.0, .34), (3.6, .26), (4.3, .22), (5.15, .22), (5.45, .36), (6.8, .36)])
tap_f = 3.2; on = ss(4.32, 4.40, T) * (1 - ss(5.05, 5.12, T))
tapL = .5 + .5 * np.cos(2 * np.pi * tap_f * (T - 4.40)); tapR = .5 + .5 * np.cos(2 * np.pi * tap_f * (T - 4.40) + np.pi)
antL = np.stack([lift - .16 * (1 - tapL) * on + .035 * wob(9, 31) * wing, spread + .03 * wob(2, 32)], 1)
antR = np.stack([lift - .16 * (1 - tapR) * on + .035 * wob(9, 33) * wing, spread + .03 * wob(2, 34)], 1)
touch = np.array(                                                    # an antenna is down every half tap period (left and right alternate)
[4.40 + .5 / tap_f + k * .5 / tap_f for k in range(int((5.05 - 4.40) * tap_f * 2))])

# ------------------------------------------------------------------ sample the frames
def at(x, t): return np.stack([np.interp(t, T, x[:, k]) for k in range(x.shape[1])], 1) if x.ndim == 2 else np.interp(t, T, x)
def main(out):
    tf = np.arange(NF) / FPS; f, u = unit(at(fwd, tf)), at(up, tf); u = perp(u, f); x = unit(np.cross(f, u)); R = np.stack([x, u, -f], -1)      # columns: right, up, -forward
    q = Ro.from_matrix(R).as_quat(scalar_first=True); q[1:] *= np.sign((q[1:] * q[:-1]).sum(1, keepdims=True)).cumprod(0)                     # one hemisphere, no flips
    O = dict(eye=at(pos, tf), quat=q, fwd=f, up=u, foc=at(foc, tf), fst=at(fst, tf), ev=at(ev, tf), antL=at(antL, tf), antR=at(antR, tf), wing=at(wing, tf),
             speed=at(speed, tf), land=at(land, tf), fade=at(fade, tf), touch=touch, path=at(pos, np.arange(-.2, END + .6, .01)))
    os.makedirs(out, exist_ok=True); np.savez(out + '/track.npz', **{k: np.asarray(v, np.float64) for k, v in O.items()}); report(O)
def report(O):
    e = O['eye']; v = O['speed']; d = np.linalg.norm(e - C, axis=1); h = ((e - C) * N).sum(1)
    print('speed max %.2f m/s at frame %d' % (v.max(), v.argmax()))
    print('closest to hero disc centre: %.1f mm at frame %d; lowest height over the disc plane while near (<2 cm): %.1f mm' % (d.min() * 1e3, d.argmin(), h[d < .02].min() * 1e3))
    an = np.degrees(np.arccos(np.clip((O['fwd'][1:] * O['fwd'][:-1]).sum(1), -1, 1))); print('turn max %.1f deg/frame at %d' % (an.max(), an.argmax()))
    print('focus range %.3f..%.2f m, fstop %.1f..%.1f, touches %d' % (O['foc'].min(), O['foc'].max(), O['fst'].min(), O['fst'].max(), len(O['touch'])))
if __name__ == '__main__': main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'build'))
