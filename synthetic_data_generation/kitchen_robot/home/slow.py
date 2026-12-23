"""The laundry through the robot's own eyes: it folds one towel, slowly, and puts it on the stack. Nothing else happens.

The moves are those of motion.py at the pace of a real robot, without the pat. Everything simulate.py reads from motion.py is here too, under the same names.
"""
import math
import numpy as np
from .motion import *

STACK_AT = (.715, .232); DX = STACK_AT[0] - .185                  # closer than in the other scenes, so the robot rolls less
FOLD1, FOLD2, CARRY = (.68, 4.22), (5.86, 8.80), (10.86, 13.55)   # the grippers hold the towel between these times
HOLD = PAT = (99, 99); FOLDED = 10.6
THINGS = (("plate", -.10, -.315, .100, .021), ("bowl", .085, -.315, .062, .058), ("glass", .185, -.375, .033, .11), ("orange mug", -.37, -.335, .045, .092), ("cream mug", .35, -.335, .045, .092), ("fruit", -.68, -.10, .115, .15))      # x, y, radius, height
PITCH, LENS = 54, 14                                                        # its camera looks this far down (degrees; lens in mm), however much it leans

def hand_keys(h):
    """The pace is that of the arms in the FineART clips: 0.2-0.25 m/s on average while moving, about 0.35-0.6 at the peak of a reach, slow near contact."""
    s = -1 if h == "R" else 1; x = s * .295; g = (0, 1, 0); land = Y2 - .006
    first = [(0, "table", (x, Y1, .075), Fa, g, UP, "line"), (.50, "table", (x, Y1, .010), Fa, g, UP, "line"), (.76, "table", (x, Y1, .010), Fa, g, SHUT, "line"),
             (3.65, "table", (x, land, .05), Fb, g, SHUT, .17), (4.10, "table", (x, land, .018), Fb, g, SHUT, "line"), (4.36, "table", (x, land, .020), Fb, g, UP, "line"), (4.80, "table", (s * .30, Y2, .10), DOWN, (.5, .8, 0), UP, "line")]
    if h == "R":
        d, e, o = (-.22, 0, -.97), (.28, 0, -.96), (1, 0, 0)
        second = [(5.38, "table", (-.312, YM, .05), d, o, UP, .02), (5.70, "table", (-.312, YM, .014), d, o, UP, "line"), (5.94, "table", (-.312, YM, .014), d, o, SHUT, "line"),
                  (8.20, "table", (.290, YM, .07), e, o, SHUT, .17), (8.68, "table", (.290, YM, .034), e, o, SHUT, "line"), (8.92, "table", (.290, YM, .036), e, o, UP, "line")]
    else: second = [(6.3, "table", (.40, YM + .03, .19), (0, -.2, -.97), g, .012, .02), (8.9, "table", (.42, YM + .03, .19), (0, -.2, -.97), g, .012, "line")]      # it waits
    out, x = (-.045, .030) if h == "R" else (.40, .325); d = side(-s); z = .024 + STACK_H
    return first + second + [(10.15, "table", (out, YM, .06), *d, UP, .07 if h == "R" else .01), (10.68, "table", (x, YM, .020), *d, UP, "line"), (10.95, "table", (x, YM, .020), *d, .012, "line"),
                             (13.35, "table", (x + DX, YM, z), *d, .012, .10), (13.68, "table", (x + DX, YM, z), *d, UP, "line"), (14.35, "table", (x + s * .08 + DX, YM, z + .04), *d, UP, "line"), (15.2, "table", (x + s * .11 + DX, YM + .03, z + .07), *d, UP, "line")]

KEYS = {h: hand_keys(h) for h in "RL"}
BODY = [(0, 0, .70, 0, 12), (.45, 0, .70, 0, 13), (.80, 0, .70, 0, 13), (4.0, 0, .70, 0, 3), (5.6, 0, .70, 0, 5), (8.9, .06, .70, 0, 5), (10.95, .10, .70, 0, 5), (13.35, .54, .70, 0, 5), (15.2, .54, .70, 0, 4)]


def _look(tl, t):
    """Straight ahead and down: the neck makes up for the lean, so the picture stays calm."""
    R, p = tl.torso(t); a = math.radians(PITCH) - math.atan(.55) - tl.body(t)[3]; a /= .80; return p + R @ (np.array([0, -.01, 1.45]) + 2 * np.array([0, -math.cos(a), -math.sin(a)]))


slow = Timeline(KEYS, BODY, (3.0, 8.0, 12.6), _look, 99, {"R": TOP + .085, "L": TOP + .085 + STACK_H + .10}); slow.square = lambda t: 0.0; slow.lens = LENS; hand = slow.hand
