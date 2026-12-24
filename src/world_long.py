"""Shared constants of the long film, option 1 "The way home" (PLAN-long.md B.1, A.3). world.py stays as it is: the 6 s film's frames are reused.
Owners: the scene extras (bee_scene.py, BEE_SEG=new) build the hive to these numbers; film_long.py flies to them; audio.py places the hive hum here.
Change a number only together with every user of it."""
import numpy as np

NL = 480                                   # rows of build/track_long.npz = scene frames 0..479 (16.0 s at 30 fps); 0..179 are the frozen old rows
OLD_N = 180                                # frames 0..179 are reused from the 6 s render, never re-rendered
TRACK_LONG = 'track_long.npz'              # in build/

HIVE_C = np.array([-9.7, -8.7, 0.0])       # hive centre on the ground (m); free zone, shadow included (A.3)
HIVE_AZ = 42.0                             # the entrance faces this azimuth (deg from +x, counter-clockwise): toward the daisy patch
HIVE_STAND = 0.35                          # top of the stand (m)
HIVE_DEPTH = 0.51                          # box length along the facing direction (m); the entrance is on a short side
HIVE_WIDTH = 0.41                          # box width across it (m)
_f = np.array([np.cos(np.radians(HIVE_AZ)), np.sin(np.radians(HIVE_AZ)), 0.0])
HIVE_FWD = _f                              # unit vector out of the entrance
ENTRANCE = HIVE_C + _f * (HIVE_DEPTH / 2) + np.array([0, 0, HIVE_STAND + 0.025])   # centre of the entrance slot (m)
LANDING_BOARD = 0.08                       # landing board sticks out this far in front of the entrance (m)
