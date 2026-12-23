"""The laundry choreography, and the Timeline class every scene uses. The cloth solver and the robot both read it, so they agree.

Metres and seconds. The robot faces -y (the camera). "R" is its right hand (-x, left in the picture), "L" its left hand.
Hand keys: time, space, fingertip position, pointing direction, jaw direction, jaw opening, path.
Positions in "table" space are measured from the island top; "body" space moves with the robot; "world" is from the floor.
"""
import math
import numpy as np

TOP = .92                                                         # island height
TOWEL = (.66, .54); TOWEL_AT = (0.0, .09)                         # size and centre: y runs from -.18 to .36
STACK_AT = (.76, .232); STACK_H = .096                            # three folded towels are already there
FOLD1, FOLD2, CARRY = (3.75, 5.95), (7.0, 8.95), (11.0, 12.75)    # the grippers hold the towel between these times
FOLDED = 10.8                                                     # the towel is finished
PAT = (9.68, 10.25)                                               # both hands press the finished towel flat
HOLD = (6.95, 7.5)                                                # the left hand presses the towel down meanwhile
DOWN, OUT = (0, 0, -1), .10
UP, SHUT = .030, .0035                                            # half jaw opening

REST = {"R": ("body", (-.25, -.36, 1.03), (.10, -.75, -.65), (1, 0, 0), .012), "L": ("body", (.25, -.36, 1.03), (-.10, -.75, -.65), (1, 0, 0), .012)}
def rest(t, h): return (t, *REST[h], "line")
Y1, Y2 = -.165, .345                                              # far edge -> near edge
YM = .232                                                         # middle of the half-folded towel
DX = STACK_AT[0] - .185                                           # how far the finished towel travels
Fa, Fb = (0, -.28, -.96), (0, .22, -.97)
def side(s): return (s * .85, 0, -.53), (.53 * s, 0, .85)

KEYS = {
 "R": [rest(0, "R"), rest(2.5, "R"),
       (3.40, "table", (-.275, Y1, .045), Fa, (0, 1, 0), UP, .10), (3.62, "table", (-.275, Y1, .010), Fa, (0, 1, 0), UP, "line"), (3.80, "table", (-.275, Y1, .010), Fa, (0, 1, 0), SHUT, "line"),
       (5.50, "table", (-.275, Y2 - .02, .05), Fb, (0, 1, 0), SHUT, .17), (5.82, "table", (-.275, Y2 - .02, .020), Fb, (0, 1, 0), SHUT, "line"), (6.05, "table", (-.275, Y2 - .02, .022), Fb, (0, 1, 0), UP, "line"), (6.25, "table", (-.29, Y2, .10), DOWN, (.5, .8, 0), UP, "line"),
       (6.72, "table", (-.312, YM, .05), (-.22, 0, -.97), (1, 0, 0), UP, .03), (6.88, "table", (-.312, YM, .014), (-.22, 0, -.97), (1, 0, 0), UP, "line"), (7.05, "table", (-.312, YM, .014), (-.22, 0, -.97), (1, 0, 0), SHUT, "line"),
       (8.50, "table", (.283, YM, .07), (.28, 0, -.96), (1, 0, 0), SHUT, .17), (8.82, "table", (.278, YM, .036), (.28, 0, -.96), (1, 0, 0), SHUT, "line"), (9.05, "table", (.278, YM, .038), (.28, 0, -.96), (1, 0, 0), UP, "line"),
       (9.60, "table", (.10, YM, .10), (0, -.15, -.98), (0, 1, 0), SHUT, .06), (9.80, "table", (.10, YM, .029), (0, -.15, -.98), (0, 1, 0), SHUT, "line"), (10.15, "table", (.03, YM, .029), (0, -.15, -.98), (0, 1, 0), SHUT, "line"),
       (10.60, "table", (-.09, YM, .05), *side(1), UP, .07), (10.85, "table", (.030, YM, .020), *side(1), UP, "line"), (11.05, "table", (.030, YM, .020), *side(1), .012, "line"),
       (12.55, "table", (.030 + DX, YM, .024 + STACK_H), *side(1), .012, .12), (12.80, "table", (.030 + DX, YM, .024 + STACK_H), *side(1), UP, "line"), (13.05, "table", (-.10 + DX, YM, .07 + STACK_H), *side(1), UP, "line"),
       (13.70, "body", (-.40, -.24, 1.46), (-.18, -.12, .97), (1, 0, 0), .026, .0), (15.1, "body", (-.40, -.24, 1.46), (-.18, -.12, .97), (1, 0, 0), .026, "line")],
 "L": [rest(0, "L"), rest(2.5, "L"),
       (3.40, "table", (.275, Y1, .045), Fa, (0, 1, 0), UP, .10), (3.62, "table", (.275, Y1, .010), Fa, (0, 1, 0), UP, "line"), (3.80, "table", (.275, Y1, .010), Fa, (0, 1, 0), SHUT, "line"),
       (5.50, "table", (.275, Y2 - .02, .05), Fb, (0, 1, 0), SHUT, .17), (5.82, "table", (.275, Y2 - .02, .020), Fb, (0, 1, 0), SHUT, "line"), (6.05, "table", (.275, Y2 - .02, .022), Fb, (0, 1, 0), UP, "line"), (6.25, "table", (.29, Y2, .10), DOWN, (.5, .8, 0), UP, "line"),
       (6.72, "table", (.19, YM, .06), (.15, 0, -.98), (0, 1, 0), SHUT, .02), (6.92, "table", (.19, YM, .019), (.15, 0, -.98), (0, 1, 0), SHUT, "line"), (7.5, "table", (.19, YM, .019), (.15, 0, -.98), (0, 1, 0), SHUT, "line"),
       (7.95, "table", (.43, YM + .06, .17), (.0, -.2, -.97), (0, 1, 0), SHUT, .03), (9.10, "table", (.43, YM + .06, .17), (.0, -.2, -.97), (0, 1, 0), SHUT, "line"),
       (9.60, "table", (.25, YM, .10), (0, -.15, -.98), (0, 1, 0), SHUT, .03), (9.80, "table", (.25, YM, .029), (0, -.15, -.98), (0, 1, 0), SHUT, "line"), (10.15, "table", (.30, YM, .029), (0, -.15, -.98), (0, 1, 0), SHUT, "line"),
       (10.60, "table", (.44, YM, .05), *side(-1), UP, .07), (10.85, "table", (.325, YM, .020), *side(-1), UP, "line"), (11.05, "table", (.325, YM, .020), *side(-1), .012, "line"),
       (12.55, "table", (.325 + DX, YM, .024 + STACK_H), *side(-1), .012, .12), (12.80, "table", (.325 + DX, YM, .024 + STACK_H), *side(-1), UP, "line"), (13.05, "table", (.43 + DX, YM, .07 + STACK_H), *side(-1), UP, "line"),
       (13.75, *REST["L"], .05), (15.1, *REST["L"], "line")],
}
# time: x, y, heading (degrees, 0 = facing the camera), lean (degrees, forward)
BODY = [(0, -2.35, .80, 78, 3), (.15, -2.32, .80, 78, 4), (2.05, -.12, .73, 28, 0), (2.65, 0, .70, 0, 0), (3.40, 0, .70, 0, 13), (3.80, 0, .70, 0, 13), (5.75, 0, .70, 0, 2), (6.8, 0, .70, 0, 5),
        (9.0, .06, .70, 0, 5), (10.9, .12, .70, 0, 5), (12.55, .62, .70, 0, 5), (12.95, .62, .70, 0, 4), (14.0, .08, .70, 0, 0), (15.1, .08, .70, 0, 0)]
BLINKS = (1.1, 4.7, 8.4, 11.6, 13.35)


def ease(s): s = np.clip(s, 0, 1); return s * s * s * (s * (6 * s - 15) + 10)
def unit(v): v = np.asarray(v, float); return v / np.linalg.norm(v)
def rz(a): c, s = math.cos(a), math.sin(a); return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
def rx(a): c, s = math.cos(a), math.sin(a); return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


HIP = np.array([0, 0, .34])


class Timeline:
    """Where everything is at time t. look(self, t) returns what the head looks at; happy is when the robot perks up for the camera."""
    def __init__(self, keys, path, blinks, look, happy, elbow, wave=False):
        from scipy.interpolate import PchipInterpolator
        k = np.array(path, float); self.keys, self.blinks, self._look, self.happy, self.elbow, self.wave = keys, blinks, look, happy, elbow, wave; self.path = PchipInterpolator(k[:, 0], k[:, 1:])      # smooth, never overshoots

    def body(self, t):
        """-> x, y, heading, lean."""
        x, y, h, l = self.path(t); return float(x), float(y), math.radians(h), math.radians(l)

    def torso(self, t):
        """-> rotation, position of the upper body."""
        x, y, h, l = self.body(t); R = rz(h) @ rx(l); hop = .010 * math.sin(math.pi * np.clip((t - self.happy - .2) / .45, 0, 1)); return R, np.array([x, y, hop]) + HIP - R @ HIP

    def hand(self, t, h):
        """-> fingertip position (world), pointing direction, jaw direction, half opening."""
        K = self.keys[h]; i = max(0, min(len(K) - 2, sum(k[0] <= t for k in K) - 1)); a, b = K[i], K[i + 1]; u = (t - a[0]) / (b[0] - a[0]); s = float(ease(u)); R, p0 = self.torso(t)
        def world(k):
            p, d, o = np.array(k[2], float), unit(k[3]), unit(k[4])
            return (R @ p + p0, R @ d, R @ o) if k[1] == "body" else (p + (0, 0, TOP if k[1] == "table" else 0), d, o)
        (pa, da, oa), (pb, db, ob) = world(a), world(b); path = b[6]; p = pa + (pb - pa) * s
        if path != "line": p[2] += path * math.sin(math.pi * s)
        if oa @ ob < 0: oa = -oa
        d = unit(da + (db - da) * s); o = oa + (ob - oa) * s
        if self.wave and h == "R" and t > 13.6:
            w = .30 * math.sin(2 * math.pi * 1.7 * (t - 13.7)) * float(ease((t - 13.65) / .25)); y = R @ np.array([0, 1., 0]); c, s_ = math.cos(w), math.sin(w)
            rot = lambda v: v * c + np.cross(y, v) * s_ + y * (y @ v) * (1 - c); d2 = rot(d); p = p + .17 * (d2 - d); d, o = d2, rot(o)
        o = unit(o - d * (o @ d)); return p, d, o, a[5] + (b[5] - a[5]) * float(ease(u))

    def look(self, t): return self._look(self, t)
    def eyes(self, t): return 1 - .92 * max(max(0, 1 - abs(t - b) / .10) for b in self.blinks)


def gaze(t, stops):
    """Blend between things to look at: [(time the glance starts, seconds it takes, point)]."""
    v = np.array(stops[0][2], float)
    for t0, dur, p in stops[1:]: v = v + (np.asarray(p) - v) * float(ease((t - t0) / dur))
    return v


def _look(tl, t):
    R, p = tl.torso(t); return gaze(t, [(0, 0, p + R @ np.array([0, -2., 1.25])), (1.9, .9, (tl.hand(t, "R")[0] + tl.hand(t, "L")[0]) / 2), (12.95, .6, (-1.12, -2.10, 1.62))])


laundry = Timeline(KEYS, BODY, BLINKS, _look, 13.3, {"R": TOP + .085, "L": TOP + .085 + STACK_H + .03}, wave=True)
hand = laundry.hand
