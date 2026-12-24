"""python audio.py OUT.wav
Soundtrack of "Bee View" (6 s), synthesised from scratch with numpy - no samples. Driven by ../build/track.npz (same motion as the picture):
wing power, speed, head turns, landing, antenna touches. Meadow sources have places in the world, so they swing round when the bee turns.
Env BEE_TRACK = another track file. Length, fades and loudness window follow the track. With the 180-frame track the result is exactly the 6 s film's sound;
with a longer one (build/track_long.npz, 480 frames = 16 s) three things are added: the hive's hum (at world_long.HIVE_C), a few guard-bee passes with Doppler
near the end, and about 3 dB more wind above 1.5 m. Speed is always measured against the 6 s film's top speed (rows 0-179)."""
import sys, os, wave, numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.interpolate import CubicSpline
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); import world as W
SR = 48000; OLD_NF = 180                                          # the 6 s film; a longer track (env BEE_TRACK, e.g. build/track_long.npz) makes the long film

# ---------------------------------------------------------------- the track (or a stand-in made from the coarse path)
def standin():
    FR = np.arange(OLD_NF) / 30.; NF = OLD_NF
    kt = np.array([k[0] for k in W.PATH_KEYS]); kp = np.array([k[1] for k in W.PATH_KEYS], float)
    eye = gaussian_filter1d(np.stack([np.interp(FR, kt, kp[:, k]) for k in range(3)], 1), 4, axis=0)
    vel = gaussian_filter1d(np.gradient(eye, axis=0) * 30, 3, axis=0); sp = np.linalg.norm(vel, axis=1); fwd = np.zeros_like(vel); last = W.HERO_T
    for i in range(NF): last = vel[i] / sp[i] if sp[i] > .05 else last; fwd[i] = last
    fwd = W.unit(fwd); up = W.unit(np.array([0, 0, 1.]) - fwd * fwd[:, 2:3]); win = (FR >= 4.3) & (FR < 5.15)
    return dict(eye=eye, fwd=fwd, up=up, speed=sp, wing=np.where(win, 0., 1.), land=win.astype(float), touch=np.array([4.45, 4.6, 4.75, 4.95]),
                antL=np.zeros((NF, 2)), antR=np.zeros((NF, 2)))
tp = os.environ.get('BEE_TRACK') or os.path.join(HERE, '..', 'build', 'track.npz'); TR = dict(np.load(tp)) if os.path.exists(tp) else standin()
if not os.path.exists(tp): print('track.npz missing: using stand-in track')
NF = len(TR['eye']); DUR = NF / 30.; N = int(SR * DUR); t = np.arange(N) / SR; FR = np.arange(NF) / 30.   # everything below follows the track's length
LONG = NF > OLD_NF                                                # the long film: new sounds (hive, entrance bees, more wind up high) only then
HIVE = NF >= 750                                                  # part 3, "Into the hive" (build/track_hive.npz, 750 rows = 25 s): braking, landing, footsteps, the guard, the slot, the dark and the hum inside
if LONG:
    import world_long as WLG
    print('long track %s: %d frames, %.3f s' % (os.path.basename(tp), NF, DUR))
if HIVE:
    import world_hive as WH
    T_TOUCH = WH.F_TOUCH / 30.; T_G = (WH.F_GUARD[0] / 30., (WH.F_GUARD[1] + 1) / 30.); T_SLOT = (WH.F_SLOT[0] / 30., (WH.F_SLOT[1] + 1) / 30.); T_IN = WH.F_INSIDE[0] / 30.
    print('hive track: touch %.2f s, guard %.2f-%.2f s, slot %.2f-%.2f s, inside from %.2f s' % (T_TOUCH, T_G[0], T_G[1], T_SLOT[0], T_SLOT[1], T_IN))

def ss(a, b, x): q = np.clip((x - a) / (b - a), 0, 1); return q * q * (3 - 2 * q)
def tk(x, sm=0.):
    x = np.asarray(x, float); x = gaussian_filter1d(x, sm, axis=0) if sm else x
    return np.interp(t, FR, x) if x.ndim == 1 else np.stack([np.interp(t, FR, x[:, k]) for k in range(x.shape[1])], 1)
def rng(s): return np.random.default_rng(s)
def filt(x, fn): f = np.fft.rfftfreq(len(x), 1 / SR); return np.fft.irfft(np.fft.rfft(x) * fn(f), len(x))
def band(lo, hi, s=2): return lambda f: 1 / np.sqrt((1 + (lo / np.maximum(f, 1.)) ** (2 * s)) * (1 + (f / hi) ** (2 * s)))
def lp(f0, o=2): return lambda f: 1 / np.sqrt(1 + (f / f0) ** (2 * o))
def noise(n, seed, fn): y = filt(rng(seed).normal(size=n), fn); return y / y.std()
def drift(seed, fc, n=N): m = int(n / SR * fc * 8) + 16; y = gaussian_filter1d(rng(seed).normal(size=m), 3.2, mode='wrap'); return np.interp(np.arange(n) / SR * fc * 8, np.arange(m), y / y.std())
def put(o, at, x, g=1.):
    i = int(at * SR); n = min(len(x), len(o) - i)
    if n > 0 and i >= 0: o[i:i + n] += x[:n] * g
def add(bus, at, x, g=1., pan=0.):
    i = int(at * SR); n = min(len(x), N - i)
    if n > 0 and i >= 0: bus[i:i + n, 0] += x[:n] * g * np.sqrt(.5 * (1 - pan)); bus[i:i + n, 1] += x[:n] * g * np.sqrt(.5 * (1 + pan))
flut = lambda n, seed, lo, hi, k: np.exp(k * np.clip(noise(n, seed, band(lo, hi, 1)), -2.6, 1.9) - .5 * k * k)
new = lambda: np.zeros((N, 2)); st = lambda a: a[:, None] * np.ones(2)
def ring(fs, ds, am, dur, g): q = np.arange(int(dur * SR)) / SR; return sum(a * np.sin(2 * np.pi * f * q + g.uniform(0, 6.283)) * np.exp(-q / d) for f, d, a in zip(fs, ds, am)) * (1 - np.exp(-q / .0002))
def burst(dur, lo, hi, g, a=.001, d=.02, s=2): n = int(dur * SR); q = np.arange(n) / SR; x = filt(g.normal(size=n), band(lo, hi, s)); return x / (x.std() + 1e-9) * (1 - np.exp(-q / a)) * np.exp(-q / d)
def hump(n, a=.18, b=.35): q = np.linspace(0, 1, n); return ss(0, a, q) * (1 - ss(1 - b, 1, q))
def tone(f, amp, h2=.06, h3=.015): ph = 2 * np.pi * np.cumsum(f) / SR; return (np.sin(ph) + h2 * np.sin(2 * ph + .7) + h3 * np.sin(3 * ph)) * amp
def note(f0, f1, dur, bend=0., h2=.05, trem=0.): n = int(dur * SR); q = np.linspace(0, 1, n); f = f0 + (f1 - f0) * q + bend * np.sin(np.pi * q); return tone(f, hump(n) * (1 - trem * (.5 + .5 * np.sin(2 * np.pi * 62 * q * dur))), h2)

# ---------------------------------------------------------------- what the bee is doing
EYE = CubicSpline(FR, TR['eye'])(t); FW = W.unit(tk(TR['fwd'], 1.5)); UP = tk(TR['up'], 1.5); UP = W.unit(UP - FW * (UP * FW).sum(1, keepdims=True)); RT = W.unit(np.cross(FW, UP))
SPD = tk(TR['speed'], 2.); SN = SPD / max(1.5, TR['speed'][:OLD_NF].max())              # speed; 1 = the 6 s film's top speed (fixed reference: the frozen old rows), above 1 only in the long film's home flight
turn = np.r_[0, np.arccos(np.clip((TR['fwd'][1:] * TR['fwd'][:-1]).sum(1), -1, 1)) * 30]; TURN = np.clip(tk(turn, 2.5) / 2.5, 0, 1.5)   # rad/s
WING = tk(TR['wing'], 3.); LAND = TR['land'] > .5; WL = np.clip(tk(TR['wing'], 2.), 0, 1)
if HIVE:                                                          # part 3: the wings stop for good at touchdown (whatever the track's 'wing' says afterwards); the first landing flag below is still the flower's
    _stop = 1 - ss(WH.F_TOUCH / 30., WH.F_TOUCH / 30. + .08, t); WING = WING * _stop; WL = WL * _stop
if HIVE: LAND = LAND & (np.arange(NF) < 480)                      # part 3: the landing on the hive board is not the flower landing (its own sounds are made below)
t_land = FR[np.argmax(LAND)] if LAND.any() else None; t_off = FR[len(LAND) - 1 - np.argmax(LAND[::-1])] + 1 / 30. if LAND.any() else None
FADE = np.interp(t, FR, TR['fade']) if LONG else ss(0, .4, t) * (1 - ss(5.6, 6.0, t))        # long film: the track's own fade; the 6 s film keeps its closed formula (same numbers, bit-identical sound)
HUSH = FADE < .99                                                                                 # inside the fades

# ---------------------------------------------------------------- own wings, heard from inside the head
G = lambda x, c, w: np.exp(-(np.log2(np.maximum(x, 1.) / c) / w) ** 2)
def buzz(f, amp, nh=30, seed=0, detune=1., wob=.012):
    """Pulse-like wingbeat: harmonic series with body/thorax resonances; f is Hz per sample (array)."""
    g = rng(seed); f = f * detune * (1 + wob * drift(seed + 1, 1.3) * .5 + .006 * drift(seed + 2, 7.)); ph = 2 * np.pi * np.cumsum(f) / SR; o = np.zeros(N)
    for k in range(1, nh + 1):
        kf = k * f; a = k ** -.85 * (1 + 1.6 * G(kf, 650, .5) + 1.1 * G(kf, 1650, .45) + .5 * G(kf, 3100, .4)) * (kf < 8500); o += a * np.sin(k * ph + g.uniform(0, 6.28))
    return o * amp * (1 + .10 * drift(seed + 3, 5.))                                       # amplitude shimmer
def own():
    fF = 230 * (1 + .07 * SN + .05 * np.minimum(TURN, 1.2))
    if HIVE: br = brake(); fF = fF * (1 + .09 * br[0])                                                  # part 3: braking bends this one wingbeat (no second voice)
    f = 120 + (fF - 120) * ss(0, 1, WING) ** .8                                                        # spin-up from 120 Hz, falls on landing
    amp = ss(0, 1, WING) ** 1.2; o = new()
    if HIVE: amp = amp * (1 + (10 ** (2. / 20) - 1) * br[1])
    for k, (dt, sd) in enumerate(((.996, 10), (1.004, 20))): o[:, k] = buzz(f, amp, seed=sd, detune=dt)
    o = np.stack([filt(o[:, k], lambda q: lp(2600, 2)(q) * band(70, 1e5, 2)(q)) for k in range(2)], 1)
    air = noise(N, 5, band(250, 3000, 1)) * amp * .05; o += st(air * (1 + .5 * ss(0, 1, WING)))
    return o
RUSH_K = .12                                                                                      # long film: how far the air rush may rise above the old top speed (soft knee)
def rush():
    o = new(); v = np.clip(SN, 0, 1) ** 1.15
    if LONG: v = v + RUSH_K * (1 - np.exp(-2.2 * np.clip(SN - 1, 0, None)))                  # beeline home (up to ~4 m/s): the rush keeps rising, softly, above the old top speed
    for k in range(2):
        for fc, sd in ((150, 0), (400, 1), (1000, 2), (2500, 3), (6000, 4)):
            n = noise(N, 100 + 10 * k + sd, band(fc * .6, fc * 1.5, 2)) * flut(N, 150 + 10 * k + sd, 1.5, 12, .35); o[:, k] += n * v ** (1 + fc / 3000.) * (1.0 / (1 + (fc / (500 + 3500 * v)) ** 2)) * (.9 if fc < 1000 else .5)
    return o * .05

# ---------------------------------------------------------------- sources in the world
def place(s, pos, L=1., spread=.75):
    """Mono signal s (in source time) heard at the bee's head from world position pos (3,) or (N,3): direction in the camera frame -> pan and ITD,
    distance -> level, delay (so Doppler for moving sources) and air absorption (extra lowpass), behind the head -> duller."""
    p = np.broadcast_to(np.asarray(pos, float), (N, 3)); rel = p - EYE; d = np.linalg.norm(rel, axis=1); x = (rel * RT).sum(1); z = (rel * FW).sum(1); h = np.hypot(x, z) + .05
    sl = gaussian_filter1d(x / h, .01 * SR); fr = gaussian_filter1d(z / h, .01 * SR); gain = L / np.maximum(d, .15) * (.8 + .2 * fr)
    wA = ss(2, 12, d); wB = np.clip(ss(10, 45, d) + .5 * ss(.2, -.8, fr), 0, 1)
    S = [s, filt(s, lp(5000, 2)), filt(s, lp(1800, 2))]; o = np.empty((N, 2))
    for k, e in ((0, -1), (1, 1)):
        td = t - d / 343. + e * .0002 * sl; V = [np.interp(td, t, q, left=0, right=0) for q in S]
        o[:, k] = ((1 - wA) * V[0] + wA * ((1 - wB) * V[1] + wB * V[2])) * gain * np.sqrt(np.clip(.5 * (1 + e * spread * sl), .03, 1))
    return o
def cricket(seed, f=4600, per=.23, npulse=4, sp=.027, ofs=0.):
    g = rng(seed); s = np.zeros(N); at = ofs
    while at < DUR:
        for k in range(npulse): n = int(.016 * SR); q = np.arange(n) / SR; put(s, at + k * sp, np.sin(2 * np.pi * f * (1 + .004 * g.normal()) * q) * np.sin(np.pi * q / q[-1]) ** 1.5, .8 + .2 * k / npulse)
        at += per * g.uniform(.96, 1.05)
    return s
def hopper(seed, at0, f=6200):
    g = rng(seed); s = np.zeros(N)
    for a0 in (at0, at0 + 2.9):
        for k in range(26): put(s, a0 + k * .017, burst(.012, f * .7, f * 1.4, g, .001, .003) * (1 - .6 * abs(k - 13) / 13) * 1.2)
    return s
def sung(fn, first, gap, seed):
    g = rng(300 + seed); o = np.zeros(N); at = first
    while at < DUR: [put(o, at + a, x) for a, x in fn(g)]; at += gap * g.uniform(.8, 1.25)
    return o
def robin(g):
    o, at = [], 0.
    for k in range(g.integers(8, 13)): f = g.uniform(2700, 6300); d = g.uniform(.035, .17); o.append((at, note(f, f * g.uniform(.72, 1.3), d, g.uniform(-700, 700), .035, g.uniform(0, .5)) * g.uniform(.35, 1.))); at += d + g.choice([.012, .03, .09], p=[.5, .35, .15])
    return o
def tit(g): return [(k * .335 + o, note(f * (1 + g.normal(0, .004)), f * .985, d, 40, .04) * a) for k in range(g.integers(3, 5)) for o, f, d, a in ((0, 4250, .105, 1.), (.15, 3270, .135, .85))]
def finch(g):
    o, at, f = [], 0., 4700.
    for k in range(10): d = .08 - .003 * k; o.append((at, note(f * 1.12, f * .82, d * .82, 220, .05) * (.55 + .04 * k))); at += d + .022; f *= .955
    return o + [(at + .02, note(2600, 4700, .07, 0) * .9), (at + .10, note(4900, 2500, .16, 500))]
def meadow():
    o = new()
    for k, (pos, sd, kw, L) in enumerate((((-1.6, 3.4, .08), 1, dict(f=4550, per=.24), .16), ((-3.4, -2.8, .1), 2, dict(f=4900, per=.21, npulse=3, ofs=.05), .15), ((1.8, -3.2, .06), 3, dict(f=4300, per=.28, npulse=5, ofs=.11), .17),
                                         ((3.0, 2.4, .08), 4, dict(f=5100, per=.19, npulse=3, ofs=.17), .13), ((-6.0, 1.0, .08), 5, dict(f=4650, per=.26, ofs=.02), .17))): o += place(cricket(40 + sd, **kw), pos, L)
    o += place(hopper(9, .6), (-.8, -2.0, .1), .09) + place(hopper(10, 1.7), (2.2, 1.3, .12), .08)
    for fn, first, gap, pos, L, sd in ((robin, .25, 2.1, (9, 13, 4.5), .85, 1), (tit, 1.5, 2.2, (-12, -9, 6.), .75, 2), (finch, 2.7, 3.2, (14, -7, 3.5), .8, 3), (robin, 3.9, 2.6, (-8, 12, 5), .7, 4)):
        s = sung(fn, first, gap, sd)
        if HIVE and fn is tit: s = s * (1 - (1 - 10 ** (-10. / 20)) * ss(17.9, 18.5, t))                     # it sits almost above the hive: 10 dB softer once she is on the board (between two calls), or it covers the antennae
        o += place(s, pos, L)
    # another honeybee passing: same world-time signal, moving source, Doppler from the changing distance
    i = int(1.2 * 30); v1 = (TR['eye'][min(i + 1, NF - 1)] - TR['eye'][i - 1]) * 15; r1 = W.unit(np.cross(TR['fwd'][i], TR['up'][i])); c0 = TR['eye'][i] + TR['fwd'][i] * .30 + TR['up'][i] * .08
    pb = c0 + (v1 - r1 * 2.2) * (t - 1.2)[:, None]; fb = 205 * (1 + .015 * drift(70, .8)); sb = filt(buzz(fb, 1., 26, 71), lp(3200, 2)) * ss(0, .3, t) * (1 - ss(2.3, 2.6, t)); o += place(sb, pb, .020)
    return o
def wind():
    gust = np.exp(.32 * drift(11, .22) + .14 * drift(12, .7)); gust /= gust.mean(); o = new()
    for k in range(2): o[:, k] = noise(N, 20 + k, band(120, 900, 1)) * gust * .55 + noise(N, 22 + k, band(1500, 6500, 1)) * gust ** 1.8 * flut(N, 24 + k, 4, 40, .8) * .25 + noise(N, 26 + k, band(4000, 10000, 1)) * gust ** 2.2 * flut(N, 28 + k, 8, 70, .9) * .08
    if LONG: o *= (1 + (10 ** (3 / 20) - 1) * ss(1.2, 1.8, EYE[:, 2]))[:, None]                 # long film: about 3 dB more wind once the bee is above 1.5 m
    return o

# ---------------------------------------------------------------- long film only: the hive and its guard bees
LATE_AIR_DB, LATE_REST_DB = 6., 1.                                                                  # long film: late-film trim of the air rush / of everything else (see main)
HOP_G = .5
BOARD_G, GUARD_G, INSIDE_G, CRACKLE_G, ROOM_G = 3., 3., .05, .8, .30                               # part 3 stem levels (set against the rms printout; HIVE only)
HIVE_DB = -0.5                                                                                 # part 3: fixed final gain (dB) = what normalise() gave the 25 s film when its first 16 s were approved, so later changes in part 3 cannot move their level
HIVE_G = .07                                                                                    # stem level of the hum (set against the other stems, see the rms printout)
def hive():
    """Hum of a colony: ~30 detuned wingbeat voices at 180-260 Hz (each with its own slow wobble) over a 100-120 Hz rumble, at the hive centre (world_long.HIVE_C, box height)."""
    g = rng(600); o = np.zeros(N)
    for k in range(30):
        f = g.uniform(180, 260) * (1 + .012 * drift(610 + k, .9)); o += buzz(f, g.uniform(.6, 1.), 12, 620 + k, wob=.02)
    o = filt(o, lambda q: lp(2400, 2)(q) * band(90, 1e5, 2)(q)); o /= o.std()
    rum = sum(np.sin(2 * np.pi * np.cumsum(fr * (1 + .01 * drift(640 + j, .5))) / SR + g.uniform(0, 6.28)) for j, fr in enumerate((101., 108., 114., 119.)))
    rum = rum / rum.std() * (.55 + .25 * drift(650, .35)); o = o + rum * .6; o /= o.std()
    o *= (1 + .12 * drift(660, .6)) * ss(5.5, 8.5, t)                                               # the colony breathes (slow swell); faded in so the approved first 6 s stay as they were
    return place(o, WLG.HIVE_C + np.array([0, 0, .45]), .55)
def guards():
    """Entrance bees: a few fast passes in front of the entrance near the end; moving sources, so place() gives them Doppler (pitch falls as each passes)."""
    o = new(); g = rng(700)
    for k, (t0, side, lat, ht, spd) in enumerate(((12.7, 1, .6, .35, 3.2), (13.9, -1, .9, .55, 2.6), (14.6, 1, .5, .45, 3.0), (15.1, -1, .7, .30, 2.8))):
        if t0 > DUR - .3: continue
        out = WLG.ENTRANCE + WLG.HIVE_FWD * lat + np.array([0, 0, ht - .4]); lat_v = np.cross(WLG.HIVE_FWD, [0, 0, 1.]) * side
        pb = out + lat_v * spd * (t - t0 - .45)[:, None]                                          # crosses the entrance's front, 0.9 s from side to side
        fb = (210 + 25 * k) * (1 + .02 * drift(710 + k, 1.)); sb = filt(buzz(fb, 1., 22, 720 + k), lp(3200, 2)) * ss(t0, t0 + .15, t) * (1 - ss(t0 + .75, t0 + .9, t))
        o += place(sb, pb, .05)
    return o

# ---------------------------------------------------------------- part 3 only (HIVE): landing board, guard, the slot, inside the hive
def lpf2(x, f0): return np.stack([filt(x[:, k], lp(f0, 2)) for k in range(2)], 1)
def door():
    """Outside world through the slot: muffled (low-pass) while she passes the slot, then faint. Returns the (N,) muffle mix and the (N,) gain."""
    m = ss(T_SLOT[0] - .05, T_SLOT[1] + .1, t); gn = 1 - .93 * ss(T_SLOT[0], T_IN + 1.5, t); return m, gn
def muffled(x):
    m, gn = door(); return (x * (1 - m)[:, None] + lpf2(x, 380) * (.6 * m)[:, None]) * gn[:, None]
def brake():
    """Braking before the landing: how far the wingbeat rises (0..1; +9 % at most) and how far it swells (0..1; +2 dB: bigger strokes). own() applies both; the wings then stop at touchdown (WING)."""
    q = np.clip((t - WH.F_APPROACH[0] / 30.) / (T_TOUCH - WH.F_APPROACH[0] / 30.), 0, 1); return ss(.25, .8, q) * (1 - .55 * ss(.88, 1.0, q)), ss(.2, .85, q)
def claw(g, lo, hi, a=.0004, d=.0022): return burst(.014, lo, hi, g, a, d) + ring([g.uniform(900, 1500)], [.004], [.35], .014, g)
HOP0 = 690 / 30.                                                    # part 3 ending (track v2): a short hop inside the hive, rows ~692..717 ('wing' = 1), then she walks on a comb face
if HIVE:
    HOPENV = np.clip(tk(TR['wing'], 1.), 0, 1) * (t >= HOP0); _h = np.where(HOPENV > .5)[0]; COMB = ss(0, .25, t - (_h[-1] / SR if len(_h) else 1e9))
def hop():
    """The hop inside the hive: a short, soft, close wing buzz (warm, a few dB under the hive hum), driven by the track's 'wing' key from row 690 on."""
    f = 215 * (1 + .06 * ss(0, 1, HOPENV)) + 0 * t; o = new()
    for k, (dt, sd) in enumerate(((.997, 830), (1.003, 840))): o[:, k] = buzz(f, 1., 20, sd, detune=dt) * ss(.05, .6, HOPENV) ** 1.2
    return lpf2(o, 1500) * .050
def footfalls():
    """Her front feet coming down after the landing (each stands for its tripod), from the track's fcL / fcR: [(time, side)], and the row where both come down at once after the hop.
    The rows are whole frames; the times are eased toward an even rhythm by at most half a frame."""
    dn = {k: [i for i in range(WH.F_TOUCH + 1, NF) if TR[k][i] > .5 >= TR[k][i - 1]] for k in ('fcL', 'fcR')}; both = [i for i in dn['fcL'] if i in dn['fcR'] and i / 30. > HOP0]
    ev = sorted((i / 30., sd) for k, sd in (('fcL', -1.), ('fcR', 1.)) for i in dn[k] if i not in both); q0 = np.array([a for a, _ in ev]); q = q0.copy()
    for _ in range(40): q[1:-1] = np.where(q0[2:] - q0[:-2] < .3, np.clip(.5 * q[1:-1] + .25 * (q[:-2] + q[2:]), q0[1:-1] - 1 / 60., q0[1:-1] + 1 / 60.), q[1:-1])
    return [(a, sd) for a, (_, sd) in zip(q, ev)], (both[0] / 30. if both else None)
def board():
    """Landing (feet on the board), the walk (tripod gait: claws on wood, then duller on the wax inside) on the feet's own landings, and her antennae: against the guard's and on the floor (track keys touch_hive, touch_hive_what)."""
    o = new(); g = rng(900); inn = ss(T_SLOT[0], T_SLOT[1] + .3, t); ev, t_hop = footfalls()
    add(o, T_TOUCH - .004, ring([2100, 3600, 5200], [.0016, .0010, .0006], [1, .6, .35], .03, g) + burst(.03, 2000, 8000, g, .0004, .002) * .5, .085, -.1); add(o, T_TOUCH, ring([140], [.012], [1.], .06, g), .085, 0.)
    for tt, side in ev:
        m = float(np.interp(tt, t, inn)); cb = float(np.interp(tt, t, COMB)); lv = g.uniform(.5, 1.) * (.78 - .13 * m) * (1 - .4 * cb)          # on the comb (after the hop): wax, duller and softer than wood
        add(o, tt, claw(g, 2400 - 1300 * m - 500 * cb, (7500 - 4200 * m) * (1 - .3 * cb)) * lv, .045, side * .25)
    g = rng(905)
    if t_hop: add(o, t_hop, ring([120, 215], [.013, .008], [1., .4], .08, g) + burst(.08, 250, 1400, g, .0012, .006) * .30, .040, 0.)          # down on the comb after the hop: a soft wax thump
    g = rng(906); tch, what = np.asarray(TR['touch_hive'], float), np.asarray(TR['touch_hive_what'], float)
    for n, tt in enumerate(tch[what == 1]):                                                                                               # her antennae against the guard's (right and left in turn): tiny, dry ticks
        add(o, tt, ring([g.uniform(3800, 5200), 7000], [.0007, .0004], [1, .4], .01, g) + burst(.01, 3000, 9000, g, .0003, .0012) * .3, .058 * g.uniform(.6, 1.1), (.25, -.25)[n % 2])
    for tt in tch[what == 0]:                                                                                                             # an antenna tip on the floor: barely there
        m = float(np.interp(tt, t, inn)); add(o, tt, ring([g.uniform(2400, 3400) * (1 - .4 * m)], [.0007], [1.], .01, g) + burst(.01, 1800 - 700 * m, 6000 - 2800 * m, g, .0004, .0012) * .3, .013 * g.uniform(.6, 1.1), g.uniform(-.3, .3))
    return o
GSTEP = ((0, 34, 35, 36, 37, 38, 39, 57, 122), (521.2, 568.4, 570.5, 574.5, 580.5, 587.4, 591.0, 613.4, 703.6))   # the guard's tripod landings as animated (hive_guard._hg_gait): landing number -> row, linear between
GDIST = ((521, 534, 544, 554, 564, 574, 594, 604, 614, 634, 664, 694), (190, 98, 70, 44, 19, 11, 11, 19, 29, 41, 57, 78))   # mm from her eye to the guard, by row
def guard():
    """The guard bee on foot, wings folded: no wingbeat, only her body. A faint patter of claws as she comes out to meet her, steps, spins round and hurries back in ahead (level by distance), and a soft brush of hair and folded wings as she steps up and as she spins."""
    o = new(); g = rng(920); inn = ss(T_SLOT[0], T_SLOT[1] + .3, t)
    for n, row in enumerate(np.interp(np.arange(GSTEP[0][-1] + 1), *GSTEP)):
        near = 11. / np.interp(row, *GDIST); tt = row / 30. + g.uniform(-.004, .004); m = float(np.interp(tt, t, inn)); x = claw(g, 2000 - 1000 * m, (5600 - 2800 * m) * (.6 + .4 * near)) * g.uniform(.4, 1.)
        add(o, tt, x, .014 * near, (-1) ** n * .12)
    for a, b, lv, sd in ((557., 571., .0030, 921), (591.5, 603.5, .0060, 923)):                                                          # stepping up to her; the spin
        n = int((b - a) / 30. * SR); x = noise(n, sd, band(500, 2600, 1)) * flut(n, sd + 1, 8, 60, .7); add(o, a / 30., x * hump(n, .3, .5), lv, 0.)
    return o
def only_rises(h, a, b):
    """Gain (N,) for the hum h, 1 outside a..b: between the landing and deep inside its loudness (0.12 s average) may swell but not sink back, and gains at least 1.5 dB on the walk to the slot. The colony's own slow swell would otherwise dip just as she goes in."""
    m = 480; e = (h[:N // m * m] ** 2).mean(1).reshape(-1, m).mean(1); tb = (np.arange(len(e)) + .5) * m / SR; L = 10 * np.log10(gaussian_filter1d(e, 12) + 1e-12); r = 1.5 * ss(a, T_SLOT[0] + .5, tb); k = (tb >= a) & (tb <= b)
    up = np.zeros(len(L)); up[k] = np.maximum.accumulate((L - r)[k]) + r[k] - L[k]; return 10 ** (np.interp(t, tb, up * (1 - ss(b - .3, b, tb))) / 20)
def room(dry):
    """The box round her once she is in the slot: a short, dull, wooden reverberation (first reflections 1-3 ms, about 0.12 s) of the close sounds; the send opens while her eye passes the slot (rows 616..632)."""
    snd = dry.mean(1) * ss(616 / 30., 632 / 30., t); g = rng(980); n = int(.16 * SR); q = np.arange(n) / SR; o = new(); F = np.fft.rfft(snd, N + n)
    for k in range(2):
        h = g.normal(size=n) * np.exp(-q / .0174) * ss(.0008, .004, q) * .05
        for d in (.0010, .0017, .0026): h[int((d + g.uniform(-.0002, .0002)) * SR)] += g.choice([-1., 1.]) * g.uniform(.5, 1.)
        h = filt(h, band(220, 2400, 1)); h /= np.sqrt((h ** 2).sum()); o[:, k] = np.fft.irfft(F * np.fft.rfft(h, N + n), N + n)[:N]
    return o
def inside_hum():
    """Inside the hive: a dense warm hum of thousands of fanning bees - 44 detuned wingbeat voices (170-250 Hz, a few harmonics, panned all over) over a 100-124 Hz rumble that beats slowly and
    a band of 'air' noise - with single bees passing close (pan sweep and falling pitch), and a faint crackle of wax and wood."""
    g = rng(950); i0 = int((T_SLOT[0] - .2) * SR); n = N - i0; q = np.arange(n) / SR; bed = np.zeros((n, 2))
    for k in range(44):
        f = g.uniform(170, 250) * (1 + .014 * drift(960 + k, .9, n)); ph = 2 * np.pi * np.cumsum(f) / SR; pan = g.uniform(-.9, .9); a = g.uniform(.5, 1.)
        x = sum(h ** -1.1 * np.sin(h * ph + g.uniform(0, 6.28)) for h in range(1, 6)) * a * (1 + .25 * drift(1010 + k, .5, n))
        bed[:, 0] += x * np.sqrt(.5 * (1 - pan)); bed[:, 1] += x * np.sqrt(.5 * (1 + pan))
    for j, fr in enumerate((98., 103., 109., 113., 118., 124.)):
        r = np.sin(2 * np.pi * np.cumsum(fr * (1 + .006 * drift(1070 + j, .4, n))) / SR + g.uniform(0, 6.28)) * (1 + .3 * drift(1080 + j, .3, n)); pan = (j % 3 - 1) * .5
        bed[:, 0] += r * 1.4 * np.sqrt(.5 * (1 - pan)); bed[:, 1] += r * 1.4 * np.sqrt(.5 * (1 + pan))
    for k in range(2): bed[:, k] += noise(n, 1100 + k, band(140, 900, 1)) * (1 + .3 * drift(1110 + k, .5, n)) * 5.
    bed = np.stack([filt(bed[:, k], lambda f: lp(1900, 2)(f) * band(60, 1e5, 2)(f)) for k in range(2)], 1); bed /= bed.std()
    bed *= (1 + .10 * drift(1120, .35, n))[:, None]
    for _ in range(15):                                                                                           # single bees close by
        at = g.uniform(.6, n / SR - 1.3); d = g.uniform(.45, .9); m = int(d * SR); qq = np.arange(m) / SR; f = g.uniform(195, 260) * (1.05 - .1 * qq / d) * (1 + .01 * drift(int(g.integers(1 << 20)), 3., m))
        ph = 2 * np.pi * np.cumsum(f) / SR; x = sum(h ** -.8 * (1 + 1.2 * G(h * f, 700, .6)) * np.sin(h * ph + g.uniform(0, 6.28)) for h in range(1, 14)) * (1 + .1 * drift(int(g.integers(1 << 20)), 6., m))
        x = filt(x, lp(3000, 2)); x = x / x.std() * hump(m, .35, .5) * g.uniform(.28, .5); p = np.linspace(g.uniform(-.9, -.3), g.uniform(.3, .9), m) * g.choice([-1, 1]); i = int(at * SR)
        bed[i:i + m, 0] += x * np.sqrt(.5 * (1 - p)); bed[i:i + m, 1] += x * np.sqrt(.5 * (1 + p))
    o = new(); o[i0:] = bed * ss(0, 1.6, q)[:, None]
    cr = new(); at = T_SLOT[1] - .3
    while at < DUR: add(cr, at, burst(.05, 1400, 6500, g, .0003, .0012) * 10 ** g.normal(-1.1, .35) + (ring([g.uniform(500, 900)], [.01], [.15], .05, g) if g.random() < .15 else 0), .5, g.uniform(-.8, .8)); at += g.exponential(1 / 7.)
    return o, cr * ss(T_SLOT[0], T_SLOT[1] + .5, t)[:, None]

# ---------------------------------------------------------------- on the flower
def flower():
    o = new(); g = rng(55); aL, aR = TR['antL'], TR['antR']
    for k, tt in enumerate(TR['touch']):
        i = int(np.clip(round(tt * 30), 1, NF - 2)); side = 1. if np.abs(aR[i + 1] - aR[i - 1]).sum() > np.abs(aL[i + 1] - aL[i - 1]).sum() else -1.; side = side if np.abs(aR[i + 1] - aR[i - 1]).sum() + np.abs(aL[i + 1] - aL[i - 1]).sum() > 1e-6 else (-1.) ** k
        f = g.uniform(3000, 5200); x = ring([f, f * 1.58, f * 2.4], [.0013, .0009, .0005], [1, .5, .3], .02, g) + burst(.02, 2500, 9000, g, .0005, .002) * .4; add(o, tt, x, .50 * g.uniform(.8, 1.1), .35 * side)
        add(o, tt + .002, ring([g.uniform(900, 1300)], [.004], [1], .03, g), .07, .35 * side)
    if t_land is not None:
        add(o, t_land - .02, ring([1700, 2900], [.0025, .0015], [1, .6], .1, g) + ring([150], [.012], [1.], .1, g) * .6, .38)                      # wings down: a little clack
        for tt, lv, d in ((t_land + .02, 1., .45), (t_off - .06, .8, .35)):                                                                               # petals rustle at touchdown and take-off
            n = int(d * SR); x = noise(n, g.integers(1 << 30), band(1300, 7000, 1)) * flut(n, g.integers(1 << 30), 6, 60, 1.0) * .12
            for a in g.uniform(0, d - .02, int(240 * d)): f = g.uniform(1800, 8000); put(x, a, ring([f], [g.uniform(.0004, .0015)], [1], .01, g), min(.4, 10 ** g.normal(-1.0, .3)))
            add(o, tt, x * hump(n, .15, .55), .55 * lv, .1)
    for a0, a1 in ((4.50, 4.74), (4.77, 5.0)):                                                                                                           # drinking: licks and tiny wet ticks
        for a in np.arange(a0, a1, .13 * g.uniform(.9, 1.1)):
            q = np.arange(int(.03 * SR)) / SR; gl = np.sin(2 * np.pi * np.cumsum(700 + 700 * q / .03 + g.normal(0, 20)) / SR) * np.exp(-q / .009) * .5
            add(o, a, burst(.03, 450, 2400, g, .004, .012) * .6 + np.pad(gl, (0, int(.03 * SR) - len(gl))), .09, g.uniform(-.1, .1))
    return o

# ---------------------------------------------------------------- final normalisation: -16 LUFS integrated, true peak <= -2.6 dBTP (AAC raises peaks)
def measure(mix):
    import subprocess, tempfile, re
    f = tempfile.mktemp(suffix='.wav'); y = (np.clip(mix, -1, 1) * 8388607).round().astype('<i4'); b = y.reshape(-1).view(np.uint8).reshape(-1, 4)[:, :3].tobytes()
    w = wave.open(f, 'wb'); w.setnchannels(2); w.setsampwidth(3); w.setframerate(SR); w.writeframes(b); w.close()
    r = subprocess.run(['ffmpeg', '-hide_banner', '-nostats', '-i', f, '-af', 'ebur128=peak=true', '-f', 'null', '-'], capture_output=True, text=True).stderr; os.remove(f)
    sm = r[r.rfind('Summary:'):]; return float(re.search(r'I:\s+(-?[\d.]+) LUFS', sm).group(1)), float(re.search(r'Peak:\s+(-?[\d.]+) dBFS', sm).group(1))
def normalise(mix, target=-16., tpmax=-2.6):
    for _ in range(4):
        I, tp = measure(mix); gdb = target - I
        if abs(gdb) < .03: break
        if tp + gdb > tpmax:                                                  # would overshoot the peak limit: soft-limit the peaks first (gentle tanh knee), then re-measure
            ceil = 10 ** ((tpmax - gdb - .3) / 20); mix = np.sign(mix) * np.where(np.abs(mix) > ceil * .7, ceil * .7 + (ceil * .3) * np.tanh((np.abs(mix) - ceil * .7) / (ceil * .3)), np.abs(mix))
            I, tp = measure(mix); gdb = target - I; gdb = min(gdb, tpmax - tp)
        mix = mix * 10 ** (gdb / 20)
    I, tp = measure(mix); print('normalised: %.2f LUFS, true peak %.2f dBTP' % (I, tp)); return mix
if __name__ == '__main__':
    out = sys.argv[1]
    stems = dict(wings=own() * .035, air=rush() * 1.2, wind=wind() * .020, meadow=meadow() * .9, flower=flower() * .5)
    if LONG: stems.update(hive=hive() * HIVE_G, guards=guards() * .35)                                              # long film only
    if LONG:                                                    # the home flight is long and fast: trim the late film so the whole-film -16 LUFS keeps the first 6 s as loud as in the 6 s film
        late = ss(6.5, 9.0, t)
        for k in stems: stems[k] = stems[k] * (1 - (1 - 10 ** (-(LATE_AIR_DB if k == 'air' else LATE_REST_DB) / 20)) * late)[:, None]
    if HIVE:                                                    # part 3: the outside is muffled and fades through the slot; board, guard and the hive's inside are new (all zero before 16 s)
        dh = np.linalg.norm(EYE - (WLG.HIVE_C + np.array([0, 0, .45])), axis=1); near = np.where(t < 16., 1., np.minimum(1, dh / dh[int(16. * SR)]))
        stems['hive'] = stems['hive'] * (near ** .80 * (1 - ss(T_SLOT[0] + .45, T_IN + .40, t)))[:, None]      # from 16 s on the hum outside grows much slower than 1 / distance (it would swamp the landing), keeps rising to the slot, then hands over to the hum inside: it is what she walks into, so the slot does not muffle it
        for k in ('wind', 'meadow', 'air', 'guards', 'flower'): stems[k] = muffled(stems[k])
        ins, crk = inside_hum(); up = only_rises(stems['hive'] + ins * INSIDE_G, T_TOUCH - .3, 22.2)[:, None]; stems['hive'] = stems['hive'] * up
        stems.update(hop=hop() * HOP_G, board=board() * BOARD_G, guard=guard() * GUARD_G, inside=ins * up * INSIDE_G, crackle=crk * CRACKLE_G)
        stems['room'] = room(stems['board'] + stems['guard'] + stems['crackle'] + .6 * stems['hop']) * ROOM_G
    mix = sum(stems.values()) * st(FADE)
    core = (t > .5) & (t < 5.5); mix *= 10 ** (-18.5 / 20) / np.sqrt((mix[core] ** 2).mean())                      # about -16 LUFS for this kind of material
    pk = np.abs(mix).max(1); lim = .88; gn = np.minimum(1, lim / np.maximum(pk, 1e-9)); gn = gaussian_filter1d(-np.maximum.accumulate(-gn[::-1])[::-1] if False else gn, .004 * SR)
    mix = mix * st(np.minimum(gn, 1)); mix = np.tanh(mix * .9) / .9; mix *= min(1, .891 / np.abs(mix).max())
    if HIVE:                                                    # fixed gain; normalise() only if that ever leaves the delivery window
        fixed = mix * 10 ** (HIVE_DB / 20); I, tp = measure(fixed); print('fixed gain %.3f dB: %.2f LUFS, true peak %.2f dBTP' % (HIVE_DB, I, tp)); mix = fixed if abs(I + 16) <= .8 and tp <= -2.6 else normalise(mix)
    else: mix = normalise(mix)
    for k, x in stems.items(): print('%-7s rms %.4f' % (k, np.sqrt(((x * st(FADE))[core] ** 2).mean())))
    if HIVE:
        for nm, a, b in (('walk on the board', T_TOUCH + .5, T_G[0]), ('guard', T_G[0], T_G[1]), ('inside', T_IN + 1, T_IN + 3.5), ('hop', HOP0 + 2 / 30., HOP0 + 28 / 30.)):
            s = (t > a) & (t < b); print('%-18s final-mix rms %.2f dBFS' % (nm, 20 * np.log10(np.sqrt((mix[s] ** 2).mean()) + 1e-9)), '  '.join('%s %.1f' % (k, 20 * np.log10(np.sqrt(((x * st(FADE))[s] ** 2).mean()) + 1e-9)) for k, x in stems.items()))
    print('peak %.3f (%.2f dBFS)  rms %.2f dBFS  dur %.3f s' % (np.abs(mix).max(), 20 * np.log10(np.abs(mix).max()), 20 * np.log10(np.sqrt((mix[core] ** 2).mean())), len(mix) / SR))
    y = (np.clip(mix, -1, 1) * 8388607 + rng(1).triangular(-1, 0, 1, mix.shape)).round().astype('<i4'); b = y.reshape(-1).view(np.uint8).reshape(-1, 4)[:, :3].tobytes()
    w = wave.open(out, 'wb'); w.setnchannels(2); w.setsampwidth(3); w.setframerate(SR); w.writeframes(b); w.close()


