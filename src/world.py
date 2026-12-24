"""Shared layout of the bee film. Units: metres, z up, ground at z = 0. Every script (venv Python and Blender) imports this; numpy only."""
import numpy as np

FPS, NF = 30, 180                    # 6 seconds
W, H = 960, 540                      # test resolution (16:9)
SEED = 7

def unit(v): v = np.asarray(v, float); return v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-12)

# ---------------------------------------------------------------- the hero flower: an ox-eye daisy the bee lands on
HERO_C = np.array([0.0, 0.0, 0.42])                 # centre of the yellow disc (top of the dome)
HERO_N = unit((-0.40, 0.05, 0.92))                  # disc faces the approaching bee (it comes from -x)
HERO_T = unit(np.array([1., 0, 0]) - HERO_N * HERO_N[0])     # tangent on the disc, pointing "away" from the bee's approach side
HERO_S = np.cross(HERO_N, HERO_T)                   # second tangent (bee's left when standing)
DISC_R, DISC_DOME = 0.011, 0.0025                   # disc radius; dome height at centre (falls to 0 at the rim)
PETAL_L, PETAL_W, N_PETALS = 0.024, 0.0045, 21      # white ray petals
STEM_BASE = np.array([0.035, 0.012, 0.0])           # where the hero stem leaves the ground

# ---------------------------------------------------------------- other flowers placed by hand (centre, normal): passed close in flight, or near the hero
FLYBY = [((-2.18, 0.66, 0.60), (-.30, .20, .93)),
         ((-1.02, -0.02, 0.50), (-.35, -.10, .93))]
NEAR_HERO = [((0.18, 0.12, 0.38), (-.2, .1, .97)), ((0.05, -0.20, 0.44), (-.3, -.2, .93)), ((0.26, -0.06, 0.33), (-.1, 0, 1.)),
             ((-0.12, 0.22, 0.36), (-.4, .3, .87)), ((0.40, 0.25, 0.40), (-.3, .1, .95))]

# ---------------------------------------------------------------- the flight, coarse (film.py refines it; use these only for layout before track.npz exists)
PATH_KEYS = [(0.0, (-3.2, 0.9, 0.85)), (0.8, (-2.3, 0.55, 0.70)), (1.6, (-1.4, 0.15, 0.62)), (2.4, (-0.62, -0.12, 0.57)),
             (3.05, tuple(HERO_C + HERO_N * .075)), (4.30, tuple(HERO_C + HERO_N * .0025 - HERO_T * .007)),
             (5.15, tuple(HERO_C + HERO_N * .0025 - HERO_T * .003)), (5.70, tuple(HERO_C + HERO_N * .12 + np.array([.10, .05, .05]))), (6.5, (1.0, 0.7, 0.95))]
CLEAR_R = 0.05                       # no random plant may come closer than this to the eye path (except the hand-placed flowers)

# ---------------------------------------------------------------- meadow and light
MEADOW = 12.0                        # half-size of the detailed meadow square, centred on the origin; beyond it a coarser field to the horizon
SUN_AZ, SUN_EL = np.radians(150.), np.radians(17.)  # late afternoon, front-side light on the hero disc (it faces -x); was 60 deg (side-back) before the preview review
def sun_vec(): return np.array([np.cos(SUN_EL) * np.cos(SUN_AZ), np.cos(SUN_EL) * np.sin(SUN_AZ), np.sin(SUN_EL)])

# ---------------------------------------------------------------- camera (the bee's eye)
FISHEYE_FOV = np.radians(130.)       # equisolid fisheye
CLIP_START = 0.0003
