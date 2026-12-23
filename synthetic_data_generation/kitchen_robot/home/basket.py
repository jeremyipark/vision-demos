"""The second laundry scene: a towel has just landed on the stack; the robot folds the next one, adds it, and puts the whole stack in the empty basket.

The folding itself is the one from motion.py, a little faster. Everything simulate.py reads from motion.py is here too, under the same names.
"""
import numpy as np
from .motion import *
from . import motion as M

def at(t): return 2.0 + (t - 3.40) * .92                          # time in motion.py -> time here
FOLD1, FOLD2, CARRY, PAT, HOLD = (tuple(at(t) for t in v) for v in (M.FOLD1, M.FOLD2, M.CARRY, M.PAT, M.HOLD)); FOLDED = at(M.FOLDED)
GRAB, LET = 11.55, 14.60                                          # both hands squeeze the stack between these times
BASKET, SIZE, HEIGHT = (-.735, .195), (.262, .205), .12           # centre, half size at the rim
X, Y = STACK_AT[0] - .022, .228; HALF = .172                      # the middle of the real stack, and half its length

def early(s):                                                     # letting go of the towel before
    x, out = (.030, -.10) if s > 0 else (.325, .43); z = STACK_H * 2 / 3
    return [(0, "table", (x + DX, YM, .024 + z), *side(s), .012, "line"), (.35, "table", (x + DX, YM, .024 + z), *side(s), UP, "line"), (.65, "table", (out + DX, YM, .08 + z), *side(s), UP, "line")]

def carry(h):
    s = -1 if h == "R" else 1; d, o = (-s * .22, 0, -.97), (1, 0, 0); p = lambda x, y, out, z: (x + s * (HALF + out), y, z); bx, by = BASKET
    return [(11.28, "table", p(X, Y, .035, .080), d, o, SHUT, "line"), (GRAB, "table", p(X, Y, .004, .075), d, o, SHUT, "line"), (12.0, "table", p(X, Y, .004, .215), d, o, SHUT, "line"),
            (13.80, "table", p(bx, by, .004, .275), d, o, SHUT, .05), (14.50, "table", p(bx, by, .004, .086), d, o, SHUT, "line"), (LET, "table", p(bx, by, .004, .086), d, o, SHUT, "line"), (14.78, "table", p(bx, by, .016, .092), d, o, SHUT, "line"),
            (15.15, "table", p(bx, by, .06, .30), d, o, SHUT, "line"), (15.85, *REST[h], "line"), (17, *REST[h], "line")]

KEYS = {h: early(s) + [(at(k[0]), *k[1:]) for k in M.KEYS[h] if 3.3 < k[0] < 13.1] + carry(h) for h, s in (("R", 1), ("L", -1))}
BODY = [(0, .62, .70, 0, 5), (.35, .62, .70, 0, 5), (1.75, .0, .70, 0, 6)] + [(at(k[0]), *k[1:]) for k in M.BODY if 3.3 < k[0] < 12.6] + [(11.55, .68, .70, 0, 6), (12.0, .68, .70, 0, 4), (13.80, -.64, .70, 0, 5), (14.60, -.64, .70, 0, 7), (15.2, -.64, .70, 0, 3), (15.9, -.62, .84, 0, 0), (17, -.62, .84, 0, 0)]


def _look(tl, t): return gaze(t, [(0, 0, (tl.hand(t, "R")[0] + tl.hand(t, "L")[0]) / 2), (15.05, .6, (-.55, -1.95, 1.68))])      # its hands, then the camera


basket = Timeline(KEYS, BODY, (1.0, 4.0, 7.3, 10.75, 12.9, 15.25), _look, 15.4, {"R": TOP + HEIGHT + .085, "L": TOP + .085 + STACK_H + .03}); hand = basket.hand


def stack(t):
    """-> how far the stack has moved."""
    mid = lambda t: (hand(t, "R")[0] + hand(t, "L")[0]) / 2
    return mid(min(t, LET)) - mid(GRAB) if t > GRAB else np.zeros(3)
