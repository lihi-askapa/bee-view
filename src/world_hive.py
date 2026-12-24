"""Shared contract of part 3, "Into the hive" (BEE_SEG=hive). The whole film becomes 750 frames (25.0 s): 0..478 are reused as rendered
(0..179 from the 6 s film, 180..478 from the long film), 479..749 are rendered with this scene (479 again: its motion blur reaches toward 480).
Owners (one writer per file):
  WP-A  film_hive.py (build/track_hive.npz), walk.py, the BEE_SEG=hive branches of legs/antennae/body in bee_scene.py
  WP-B  hive_close.py: the entrance close up (landing board, reducer, slot), the open bottom of box 0, its inner walls, the floor under the frames
  WP-C  hive_inside.py: frames, combs, cells and their contents, the detailed bee model, guard bees, bees on the combs, interior light
  WP-D  post.py, audio.py, qc.py, make-hive.ps1
Every number here is in metres and seconds unless it says otherwise. Change one only together with every user of it (tell the orchestrator).
HIVE-LOCAL frame (as bee_scene.hive()): u = out of the entrance (HIVE_FWD), v = 90 deg counter-clockwise from u, z = world z (absolute height).
world = C0 + Rh @ (u, v, z) with C0 = (HIVE_C x, HIVE_C y, 0) and Rh = rotation about z by HIVE_AZ (use to_world / to_local below)."""
import numpy as np
import world_long as WL

# ---------------------------------------------------------------- frames
NH = 750                                   # rows of build/track_hive.npz = scene frames 0..749 (25.0 s at 30 fps)
OLD_N = 479                                # frames 0..478 are reused (never rendered again); 479 is rendered again with this scene
TRACK_HIVE = 'track_hive.npz'              # in build/; rows 0..479 equal track_long.npz row for row (every key; 'fade' and 'seg' excepted)
# story windows (scene frames, inclusive). WP-A may move a boundary by up to +-12 frames if the motion needs it, and must then update this file.
F_APPROACH = (480, 539)                    # from 1.06 m out (row 479) down to the landing board: braking, legs out
F_TOUCH = 540                              # first frame with feet on the board
F_WALK = (540, 609)                        # walking on the board toward the slot; a guard meets her (antennae touch) about 568..592
F_GUARD = (568, 592)
F_SLOT = (610, 639)                        # through the slot: the outside light falls away, the eye adapts (ev ramps up)
F_INSIDE = (640, 749)                      # walking in under the combs, the view tilts up into the alley v = 0 between combs 4 and 5 (0-based: the middle pair); fade out at the end
F_FADE_OUT = (734, 749)                    # 'fade' ramps 1 -> 0 here (post.py applies it); rows 0..11 keep the 6 s film's fade-in

# ---------------------------------------------------------------- the hive as built by bee_scene.hive() (WL numbers; do not change)
HD, HW = WL.HIVE_DEPTH / 2, WL.HIVE_WIDTH / 2          # 0.255, 0.205: half depth (along u) and half width (along v), outer
FLOOR_Z = WL.HIVE_STAND + 0.020            # 0.370: top of the bottom board = landing board top (the board spans u -0.255..0.335)
BOARD_U1 = HD + WL.LANDING_BOARD           # 0.335: front edge of the landing board
RAIL_H = 0.022                             # bottom rails / entrance reducer height: the space under the frames is z 0.370..0.392
REDUCER_U = (HD - 0.020, HD)               # 0.235..0.255: the reducer's thickness along u
SLOT_W, SLOT_H = 0.090, 0.010              # the slot: v -0.045..0.045, z 0.370..0.380
BOX0_Z = (FLOOR_Z + RAIL_H, FLOOR_Z + RAIL_H + 0.24)   # 0.392..0.632: the lower deep box (solid in BEE_SEG=new; WP-B opens it)
WALL = 0.019                               # box wall thickness: inner cavity u -0.236..0.236, v -0.186..0.186
INNER_U, INNER_V = HD - WALL, HW - WALL
# frames hang front-to-back (along u, "cold way"): from the slot the bee looks down the alleys between the combs
N_FRAMES = 10
FRAME_V = (np.arange(N_FRAMES) - 4.5) * 0.035          # frame centres along v: -0.1575 .. 0.1575 (35 mm spacing)
COMB_T = 0.025                             # comb thickness incl. cappings: faces at FRAME_V +- 0.0125, so the alley between combs 4 and 5 (v = 0) is 10 mm
BOTTOM_BAR_Z = BOX0_Z[0] + 0.002           # 0.394: underside of the frames' bottom bars (bee space of ~24 mm above the floor)
TOP_BAR_Z = BOX0_Z[1] - 0.008              # 0.624: top of the top bars (they rest in rabbets in the front and back walls)
CELL = 0.0054                              # worker cell width across flats

# ---------------------------------------------------------------- the bee's way (hive-local u, v, z of the EYE); WP-A flies/walks exactly through these
EYE_H = 0.0030                             # eye height above the surface she stands on, walking
WAY = {                                     # frame: (u, v, z)
    479: None,                              # = track_long row 479 (about u 1.222, v 0.348, z 0.612; 1.055 m from the slot, 20 deg off axis)
    540: (0.312, 0.006, FLOOR_Z + EYE_H),   # touchdown, 5.7 cm in front of the reducer, facing the slot
    580: (0.284, 0.002, FLOOR_Z + EYE_H),   # the guard stands in front of her here (its head about 9 mm ahead, u ~0.275)
    609: (0.262, 0.000, FLOOR_Z + EYE_H),   # at the mouth of the slot
    639: (0.226, 0.000, FLOOR_Z + EYE_H),   # just inside (past the reducer)
    749: (0.130, 0.000, FLOOR_Z + EYE_H),   # under the combs, about 10 cm in; looking up into the alley v = 0 (pitch up to ~50 deg)
}
GUARD_AT = (0.275, 0.000, FLOOR_Z)        # where the guard's head is during F_GUARD (it walks out of the slot before, back in after)
INSIDE_EV = 5.0                            # stops added to row 479's 'ev' once fully inside (eye adaptation, ramped over F_SLOT .. +30 frames);
                                           # WP-C lights the interior so that it reads well (comb mid-tones at ~0.18 after the view transform) at that ev

# ---------------------------------------------------------------- test-still cameras for WP-B / WP-C before track_hive.npz exists (eye, look-at; hive-local)
SHOTS = {
    'board': ((0.300, 0.004, FLOOR_Z + EYE_H), (0.250, 0.0, FLOOR_Z + 0.004)),       # on the board, looking at the slot
    'slot': ((0.250, 0.0, FLOOR_Z + EYE_H), (0.150, 0.0, FLOOR_Z + 0.010)),           # in the slot, looking in
    'alley': ((0.150, 0.0, FLOOR_Z + EYE_H), (0.080, 0.0, BOX0_Z[0] + 0.060)),        # inside, looking up the alley between combs 4 and 5
    'far479': (None, None),                                                             # = track row 479 (the join: must look like the long film's r0478/r0479)
}

def Rh():
    a = np.radians(WL.HIVE_AZ); return np.array([[np.cos(a), -np.sin(a), 0.], [np.sin(a), np.cos(a), 0.], [0., 0., 1.]])
C0 = np.array([WL.HIVE_C[0], WL.HIVE_C[1], 0.])
def to_world(p): return C0 + np.asarray(p, float) @ Rh().T
def to_local(p): return (np.asarray(p, float) - C0) @ Rh()
