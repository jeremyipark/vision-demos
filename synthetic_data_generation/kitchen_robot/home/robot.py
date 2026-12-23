"""The home robot: a white, rounded body on a wheeled base, two arms with parallel grippers, two dots and a smile."""
import math
import bpy
import numpy as np
from mathutils import Matrix
from . import motion as M
from .materials import mat
from .mesh import Builder, add_mesh

UPPER, FORE, HAND = .40, .385, .165                               # shoulder-elbow, elbow-wrist, wrist-fingertip
SHOULDER = np.array([.225, -.02, 1.165]); NECK = np.array([0, -.01, 1.285]); HEAD = (.205, .165, .155); P = 2.7


def grid(name, rings, mats, coll, closed_u=True):
    """Smooth surface through rings of points (all the same length)."""
    r, n = len(rings), len(rings[0]); f = [(i * n + k, i * n + (k + 1) % n, (i + 1) * n + (k + 1) % n, (i + 1) * n + k) for i in range(r - 1) for k in range(n)]
    return add_mesh(name, np.concatenate(rings), f, mats, coll)


def lathe(name, prof, m, coll, n=72, steps=10, sx=1.0, sy=1.0):
    """Smooth surface of revolution through (radius, height) points."""
    from scipy.interpolate import PchipInterpolator
    p = np.array(prof, float); t = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]; q = PchipInterpolator(t, p)(np.linspace(0, t[-1], steps * len(p))); a = np.arange(n) * 2 * math.pi / n
    return grid(name, [np.c_[r * np.cos(a) * sx, r * np.sin(a) * sy, np.full(n, z)] for r, z in q], [m], coll)


def on_head(x, z, out=0.0):
    """Point on the front of the head shell."""
    a, b, c = HEAD; y = -b * max(0, 1 - abs(x / a) ** P - abs(z / c) ** P) ** (1 / P); return np.array([x, y - out, z])


class Robot:
    def __init__(self, colors, coll, timeline):
        self.c = coll; self.tl = timeline; w = mat("robot shell", colors["shell"], .28, coat=.5, sss=.05); j = mat("robot joints", colors["joints"], .38); g = mat("gripper", colors["gripper"], .55); k = mat("robot face", colors["face"], .38); pad = mat("gripper pads", (.10, .10, .11), .85); self.m = w, j, g, k, pad
        B = self.base = self.empty("base"); tor = self.torso = self.empty("torso"); hd = self.head = self.empty("head")
        self.put(lathe("base shell", [(.001, .215), (.12, .213), (.205, .195), (.248, .150), (.255, .105), (.250, .070), (.235, .058), (.001, .058)], w, coll), B)
        self.put(lathe("base skirt", [(.236, .066), (.232, .045), (.001, .045)], j, coll), B); self.put(lathe("base ring", [(.2545, .100), (.2575, .104), (.2575, .110), (.2545, .114)], j, coll), B)
        for i, (x, y) in enumerate(((-.15, -.13), (.15, -.13), (-.15, .13), (.15, .13))):
            o = Builder(f"wheel {i + 1}", coll).lathe([(.0, -.018), (.040, -.018), (.045, -.012), (.045, .012), (.040, .018), (.0, .018)], (x, y, .045), "x", g).done(); self.put(o, B)
        self.put(lathe("body", [(.115, .19), (.140, .26), (.158, .40), (.172, .58), (.186, .78), (.197, .95), (.196, 1.08), (.170, 1.19), (.110, 1.255), (.060, 1.270), (.001, 1.272)], w, coll, sy=.86), tor)
        self.put(lathe("neck", [(.062, 1.24), (.056, 1.27), (.054, 1.34), (.054, 1.40)], j, coll), tor)
        for s in (-1, 1): self.put(Builder("shoulder", coll).ball(SHOULDER * (s * .93, 1, 1), .066, j, 40).done(), tor)
        # head: a rounded box, local origin at its middle
        a = np.arange(96) * 2 * math.pi / 96; e = 2 / P; pw = lambda v: np.sign(v) * np.abs(v) ** e; rings = []
        for ph in np.linspace(-math.pi / 2 + 1e-3, math.pi / 2 - 1e-3, 56): rings.append(np.c_[HEAD[0] * pw(np.cos(ph)) * pw(np.cos(a)), HEAD[1] * pw(np.cos(ph)) * pw(np.sin(a)), np.full(96, HEAD[2] * pw(np.sin(ph)))])
        o = grid("head shell", rings, [w], coll); s_ = o.modifiers.new("smooth", "SUBSURF"); s_.levels = s_.render_levels = 1; self.put(o, hd)
        for s in (-1, 1): self.put(Builder("ear", coll).lathe([(.0, .012), (.034, .012), (.040, .006), (.040, -.02)], (s * .203, 0, 0), (s, 0, 0), j, 48).done(), hd)
        self.eyes = []
        for s in (-1, 1):
            o = Builder("eye", coll).ball((0, 0, 0), (.0215, .007, .0255), k, 40).done(); o.parent = hd; o.location = on_head(s * .078, .022, -.001); self.eyes.append(o)
        xs = np.linspace(-.044, .044, 25); self.put(Builder("smile", coll).tube([on_head(x, -.052 + .021 * (abs(x) / .044) ** 2, .0005) for x in xs], [.0045 * max(.55, min(1, (1.0 - abs(i / 12 - 1)) * 6)) for i in range(25)], k, 12).done(), hd)
        self.arm = {}
        for h, s in (("R", -1), ("L", 1)):
            up, fo, ha = (self.empty(f"{h} {n}") for n in ("upper arm", "forearm", "hand")); r0 = .060
            self.put(lathe("upper arm", [(.001, -.052), (.040, -.042), (r0, -.005), (.058, .10), (.051, .26), (.047, .335), (.036, .345), (.001, .346)], w, coll, 48), up); self.put(Builder("elbow", coll).ball((0, 0, UPPER), .050, j, 36).done(), up)
            self.put(lathe("forearm", [(.001, .038), (.034, .040), (.047, .050), (.051, .12), (.046, .24), (.040, .330), (.032, .338), (.001, .339)], w, coll, 48), fo); self.put(Builder("wrist", coll).ball((0, 0, FORE), .036, j, 32).done(), fo)
            b = Builder("palm", coll); b.lathe([(.0, .0), (.030, .0), (.031, .035), (.0, .035)], (0, 0, .012), "z", j, 40); o = b.done(); self.put(o, ha)
            o = Builder("palm shell", coll).box((-.052, -.040, .040), (.052, .040, .086), w).done(); self.bevel(o, .016, 5); self.put(o, ha)
            fs = []
            for q in (-1, 1):
                x = lambda v: q * v; b = Builder("finger", coll); y0, y1 = -.032, .032
                v = [(x(0), y0, .080), (x(.017), y0, .080), (x(.017), y1, .080), (x(0), y1, .080), (x(.0005), y0 - .004, HAND + .003), (x(.006), y0 - .004, HAND + .003), (x(.006), y1 + .004, HAND + .003), (x(.0005), y1 + .004, HAND + .003)]
                f = [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]; o = b.mesh(v, f if q > 0 else [t[::-1] for t in f], g).done(); self.bevel(o, .0022, 3); o.parent = ha; fs.append((o, q))
            self.arm[h] = (s, up, fo, ha, fs)

    def empty(self, n): o = bpy.data.objects.new(n, None); self.c.objects.link(o); o.rotation_mode = "QUATERNION"; return o
    def put(self, o, parent): o.parent = parent; return o
    def bevel(self, o, w, n): b = o.modifiers.new("round", "BEVEL"); b.width, b.segments, b.limit_method = w, n, "ANGLE"; o.data.polygons.foreach_set("use_smooth", [True] * len(o.data.polygons)); o.data.set_sharp_from_angle(angle=math.radians(50))

    @staticmethod
    def frame(z, x):
        """Rotation whose columns are x, y, z: z along the part, x as close as possible to the given direction."""
        z = M.unit(z); x = M.unit(x - z * (x @ z)); return np.c_[x, np.cross(z, x), z]

    def pose(self, t):
        """All part transforms at time t: {object: (rotation, position)} plus eye and finger values."""
        x, y, h, _ = self.tl.body(t); R, p = self.tl.torso(t); out = {self.base: (M.rz(h), np.array([x, y, 0])), self.torso: (R, p)}
        neck = R @ (NECK + (0, 0, .165)) + p; v = self.tl.look(t) - neck; f = R.T @ M.unit(v); yaw = np.clip(math.atan2(f[0], -f[1]), -1.1, 1.1) * .85; pitch = np.clip(math.asin(np.clip(f[2], -1, 1)), -.55, .35) * .80
        tilt = .13 * float(M.ease((t - self.tl.happy) / .5)) + .035 * math.sin(t * 1.3); H = R @ M.rz(yaw) @ M.rx(-pitch) @ np.array([[math.cos(tilt), 0, math.sin(tilt)], [0, 1, 0], [-math.sin(tilt), 0, math.cos(tilt)]]); out[self.head] = (H, neck)
        reach = {}
        for n, (s, up, fo, ha, fs) in self.arm.items():
            tip, d, o, gap = self.tl.hand(t, n); W = tip - d * HAND; S = R @ (SHOULDER * (s, 1, 1)) + p; D = W - S; L = np.linalg.norm(D); reach[n] = L / (UPPER + FORE); L = min(L, (UPPER + FORE) * .999); u = M.unit(D)
            c = (UPPER ** 2 + L ** 2 - FORE ** 2) / (2 * UPPER * L)
            for k in np.linspace(0, 1, 201):                      # swing the elbow up just enough to clear the island
                pole = R @ np.array([s * .85, .35 - .15 * k, -.45 + 1.5 * k]); pole = M.unit(pole - u * (pole @ u)); E = S + u * UPPER * c + pole * UPPER * math.sqrt(max(0, 1 - c * c))
                if E[2] > self.tl.elbow[n]: break
            W2 = S + u * L
            out[up] = (self.frame(E - S, pole), S); out[fo] = (self.frame(W2 - E, pole), E); out[ha] = (self.frame(d, o), W2); out[n] = gap
        return out, reach

    def animate(self, fps, n):
        last = {}; worst = 0
        for f in range(1, n + 1):
            t = (f - 1) / fps; out, reach = self.pose(t); worst = max(worst, *reach.values())
            for o, v in out.items():
                if isinstance(o, str): continue
                q = Matrix(v[0].tolist()).to_quaternion()
                if o in last and last[o].dot(q) < 0: q.negate()
                last[o] = q; o.rotation_quaternion = q; o.location = v[1]; o.keyframe_insert("location", frame=f); o.keyframe_insert("rotation_quaternion", frame=f)
            for e in self.eyes: e.scale = (1, 1, self.tl.eyes(t)); e.keyframe_insert("scale", frame=f)
            for h in "RL":
                for o, q in self.arm[h][4]: o.location = (q * out[h], 0, 0); o.keyframe_insert("location", frame=f)
        return worst
