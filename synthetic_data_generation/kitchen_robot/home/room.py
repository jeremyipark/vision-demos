"""The kitchen: island with a butcher-block top in front, cabinets, sink, stove and fridge behind. Metres, floor at z = 0.

The tabletop things (orange plate, teal bowl and glass, gold spoon, mugs, toaster, plant) echo the FineART robot clips.
"""
import math
from types import SimpleNamespace
import bpy
import numpy as np
from mathutils import Vector
from . import basket, slow
from .materials import boards, mat, terry, tiles
from .mesh import Builder, add_mesh, collection
from .motion import STACK_AT, STACK_H, TOP

BACK, LEFT, RIGHT, CEIL = 2.05, -3.0, 2.75, 2.65                  # walls
FRONT = BACK - .62                                                # cabinet fronts


def rounded(o, w=.004, n=3, angle=40):
    b = o.modifiers.new("round", "BEVEL"); b.width, b.segments, b.limit_method, b.angle_limit = w, n, "ANGLE", math.radians(angle); o.data.polygons.foreach_set("use_smooth", [True] * len(o.data.polygons)); o.data.set_sharp_from_angle(angle=math.radians(35)); return o


def area(name, loc, at, size, power, color, coll, shape="RECTANGLE"):
    l = bpy.data.lights.new(name, "AREA"); l.shape = shape; l.size, l.size_y = size; l.energy = power; l.color = color; o = bpy.data.objects.new(name, l); o.location = loc; o.rotation_euler = (Vector(at) - Vector(loc)).to_track_quat("-Z", "Y").to_euler(); coll.objects.link(o); o.visible_camera = False; return o


def door(b, x0, x1, z0, z1, y, m, handle, brass, drawer=False):
    """Shaker door on the plane y (facing -y)."""
    g = .003; x0, x1, z0, z1 = x0 + g, x1 - g, z0 + g, z1 - g; r = .055 if not drawer else .035
    b.box((x0, y - .012, z0), (x1, y, z1), m)
    for lo, hi in (((x0, z0), (x0 + r, z1)), ((x1 - r, z0), (x1, z1)), ((x0 + r, z0), (x1 - r, z0 + r)), ((x0 + r, z1 - r), (x1 - r, z1))): b.box((lo[0], y - .021, lo[1]), (hi[0], y - .012, hi[1]), m)
    if handle == "h": c = (x0 + x1) / 2; zc = (z0 + z1) / 2 if drawer else z1 - .03; pts = [(c - .06, y - .020, zc), (c - .06, y - .046, zc), (c + .06, y - .046, zc), (c + .06, y - .020, zc)]
    else: c = x1 - .028 if handle == "r" else x0 + .028; zc = z1 - .16 if z0 < 1 else z0 + .16; pts = [(c, y - .020, zc - .06), (c, y - .046, zc - .06), (c, y - .046, zc + .06), (c, y - .020, zc + .06)]
    for p, q in zip(pts, pts[1:]): b.tube([p, q], .0048, brass, 10)


def bowl(b, at, r, h, m, wall=.006, foot=.45):
    t = np.linspace(0, 1, 9); out = [(r * (foot + (1 - foot) * math.sin(u * math.pi / 2)), h * (1 - math.cos(u * math.pi / 2)) if foot < .9 else h * u) for u in t]; inn = [(max(.001, a - wall), z + wall * (1 - u)) for (a, z), u in zip(out, t)][::-1]
    b.lathe([(.001, 0)] + out + inn + [(.001, wall)], at, "z", m, 64)


def mug(b, x, y, z, m, turn=0.0, r=.040, h=.092):
    b.lathe([(.001, 0), (r * .9, 0), (r, .008), (r, h), (r - .004, h), (r - .004, .008), (.001, .006)], (x, y, z), "z", m, 48); a = np.linspace(-1.25, 1.25, 14); c, s = math.cos(turn), math.sin(turn)
    b.tube([(x + c * (r - .004 + .030 * math.cos(v)), y + s * (r - .004 + .030 * math.cos(v)), z + h * .52 + .030 * math.sin(v)) for v in a], .0055, m, 10)


def plant(coll, x, y, z, m_leaf, m_stem, m_pot, m_soil, seed=3, n=150, h=.30):
    rng = np.random.default_rng(seed); b = Builder("plant pot", coll); b.lathe([(.001, 0), (.052, 0), (.068, .115), (.072, .118), (.072, .128), (.062, .128), (.060, .108), (.001, .106)], (x, y, z), "z", m_pot, 48); b.lathe([(.001, .110), (.061, .108)], (x, y, z), "z", m_soil, 32); b.done(); b = Builder("plant", coll); u = np.linspace(0, 1, 7)
    for i in range(13):
        a = i * 2.4 + rng.uniform(-.3, .3); lean = rng.uniform(.02, .17); H = h * rng.uniform(.55, 1); st = np.c_[x + math.cos(a) * lean * u ** 1.6, y + math.sin(a) * lean * u ** 1.6, z + .10 + H * u]; b.tube(st, np.linspace(.0032, .0014, 7), m_stem, 6)
        for k in range(n // 13):
            q = rng.uniform(.25, 1); p = np.array([np.interp(q, u, st[:, j]) for j in range(3)]); d = rng.normal(0, 1, 3); d[2] = abs(d[2]) * .4 + .1; d /= np.linalg.norm(d); L = rng.uniform(.035, .062); w = L * .30; s = np.cross(d, (0, 0, 1)); s /= np.linalg.norm(s); up = np.cross(s, d); v = []
            for q, ww in ((0, .1), (.25, .8), (.5, 1), (.75, .7), (1, .03)): c = p + d * L * q - np.array([0, 0, .25 * L * q * q]); v += [c - s * w * ww + up * .15 * w * ww, c, c + s * w * ww + up * .15 * w * ww]
            b.mesh(v, [(3 * i + j, 3 * i + j + 1, 3 * i + j + 4, 3 * i + j + 3) for i in range(4) for j in (0, 1)], m_leaf, True)
    b.done()


def apple(b, x, y, z, m, stem, r=.036):
    t = np.linspace(.02, math.pi - .02, 22); b.mesh([(x + R * math.cos(a), y + R * math.sin(a), z + Z) for R, Z in ((r * math.sin(v) * (1 + .10 * math.cos(v)), r * (.92 * math.cos(v) - .22 * math.exp(-(v / .35) ** 2) + .12 * math.exp(-((math.pi - v) / .35) ** 2)) + r * .86) for v in t) for a in np.arange(32) * 2 * math.pi / 32], [(i * 32 + (k + 1) % 32, i * 32 + k, (i + 1) * 32 + k, (i + 1) * 32 + (k + 1) % 32) for i in range(21) for k in range(32)], m, True); b.tube([(x, y, z + r * 1.5), (x + .004, y, z + r * 2.05)], .0016, stem, 6)


def cloth(name, verts, shape, rest, m, coll, thick=.005):
    """A sheet of cloth from the solver, thickened and smoothed."""
    nx, ny = shape; I = np.arange(nx * ny).reshape(nx, ny); q = np.stack([I[:-1, :-1], I[1:, :-1], I[1:, 1:], I[:-1, 1:]], -1).reshape(-1, 4); o = add_mesh(name, verts, q, [m], coll, uv=(rest - rest.min(0))[q.ravel()])
    k = o.modifiers.new("smooth", "SMOOTH"); k.iterations = 3; k.factor = .5; s = o.modifiers.new("thick", "SOLIDIFY"); s.thickness = thick; s.offset = 0; s.use_even_offset = False; d = o.modifiers.new("subdivide", "SUBSURF"); d.levels = 1; d.render_levels = 1; return o


def build(cfg, data, scene="laundry"):
    sink = -.92
    c = collection("kitchen"); wall = mat("wall", (.66, .60, .51), .9, bump=(60, .08, .002)); white = mat("white paint", (.78, .77, .74), .6); sage = mat("cabinet", tuple(cfg["cabinets"]), .42, bump=(120, .03, .001)); brass = mat("brass", (.70, .48, .20), .28, 1.0); steel = mat("steel", (.56, .57, .58), .30, 1.0); black = mat("black", (.014, .014, .016), .30, coat=.3); quartz = mat("quartz", (.74, .73, .70), .22, coat=.3)
    island = boards("butcher block", (.64, .40, .20), (.36, .185, .075), 18, 3, .35, .36, (1.15, 1.15), coat=.15); floor = boards("oak floor", (.40, .255, .14), (.23, .135, .068), 8, 1, .75, .42, (1.5, 1.5)); tile = tiles("backsplash", (.60, .53, .43), (.42, .37, .30)); stem = mat("stem", (.09, .06, .03), .8)
    orange, teal, glass_t, gold = mat("orange plate", (.62, .125, .035), .35, coat=.3), mat("teal bowl", (.025, .20, .19), .35, coat=.3), mat("teal glass", (.62, .93, .94), .03, glass=1.0), mat("gold spoon", (.83, .55, .22), .22, 1.0); cream = mat("cream ceramic", (.72, .66, .55), .3, coat=.4); red = mat("apple", (.33, .018, .014), .25, coat=.4); leaf = mat("leaf", (.045, .13, .028), .45); soil = mat("soil", (.03, .02, .012), .95); wicker = boards("wicker", (.42, .27, .135), (.24, .135, .06), 60, 40, .5, .75, (.4, .4)); mat_ = boards("placemat", (.44, .42, .38), (.32, .30, .27), 90, 60, .4, .85, (.3, .3))
    # shell of the room; open towards the camera
    b = Builder("floor", c).box((LEFT - .5, -6, -.05), (RIGHT + 1, BACK, 0), floor).done(); Builder("ceiling", c).box((LEFT, -4.5, CEIL), (RIGHT, BACK, CEIL + .05), white).done()
    wx0, wx1, wz0, wz1 = -1.72, -.72, 1.12, 2.12; b = Builder("back wall", c)                       # window over the sink
    for lo, hi in (((LEFT, 0), (wx0, CEIL)), ((wx1, 0), (RIGHT, CEIL)), ((wx0, 0), (wx1, wz0)), ((wx0, wz1), (wx1, CEIL))): b.box((lo[0], BACK, lo[1]), (hi[0], BACK + .12, hi[1]), wall)
    b.done(); Builder("right wall", c).box((RIGHT, -4.5, 0), (RIGHT + .1, BACK, CEIL), wall).done()
    b = Builder("left wall", c); b.box((LEFT - .1, 1.3, 0), (LEFT, BACK, CEIL), wall).box((LEFT - .1, -4.5, 0), (LEFT, -.1, CEIL), wall).box((LEFT - .1, -.1, 2.15), (LEFT, 1.3, CEIL), wall).done()   # doorway the robot came through
    b = Builder("backsplash", c); b.box((-2.1, BACK - .008, .92), (wx0 - .05, BACK, 1.46), tile).box((wx1 + .05, BACK - .008, .92), (1.62, BACK, 1.60), tile).box((wx0 - .05, BACK - .008, .92), (wx1 + .05, BACK, wz0 - .04), tile).done()
    b = Builder("window frame", c); f, e = .045, .003              # e: the frame covers the edge of the hole
    for lo, hi in (((wx0 - f, wz0 - f), (wx1 + f, wz0 + e)), ((wx0 - f, wz1 - e), (wx1 + f, wz1 + f)), ((wx0 - f, wz0), (wx0 + e, wz1)), ((wx1 - e, wz0), (wx1 + f, wz1)), (((wx0 + wx1) / 2 - .014, wz0), ((wx0 + wx1) / 2 + .014, wz1)), ((wx0, 1.60), (wx1, 1.625))): b.box((lo[0], BACK - .02, lo[1]), (hi[0], BACK + .05, hi[1]), white)
    b.box((wx0 - .06, BACK - .05, wz0 - .055), (wx1 + .06, BACK + .02, wz0 - .03), white); rounded(b.done())
    n = 256; y, x = np.mgrid[0:n, 0:n] / n; from .materials import noise, save; t = np.clip((y - .42) * 6 + (noise(n, 5, 5) - .5) * 3.2, 0, 1)[..., None]; img = np.array((.10, .17, .05)) * (.4 + 1.3 * noise(n, 20, 4))[..., None] * (t) + np.array((.60, .74, .90)) * (1 - t)
    out = mat("outside", (.5, .6, .7), 1, tex=save("outside", img), size=(3.0, 2.2)); nt = out.node_tree; p = nt.nodes["Principled BSDF"]; nt.links.new(next(q for q in nt.nodes if q.type == "TEX_IMAGE").outputs[0], p.inputs["Emission Color"]); p.inputs["Emission Strength"].default_value = 2.4; Builder("outside", c).mesh([(-3.4, BACK + .9, .6), (1.0, BACK + .9, .6), (1.0, BACK + .9, 2.8), (-3.4, BACK + .9, 2.8)], [(0, 1, 2, 3)], out).done()
    # back run
    b = Builder("lower cabinets", c); xs = np.linspace(-2.1, .62, 6)
    b.box((-2.1, FRONT + .02, .10), (.62, BACK, .885), sage)
    b.box((1.40, FRONT + .02, .10), (1.62, BACK, .885), sage).box((-2.1, FRONT + .07, 0), (1.62, BACK, .10), black)
    for i, (x0, x1) in enumerate(zip(xs, xs[1:])):
        if i in (2, 4):
            for z0, z1 in ((.10, .37), (.37, .64), (.64, .885)): door(b, x0, x1, z0, z1, FRONT + .02, sage, "h", brass, True)
        else: door(b, x0, x1, .10, .885, FRONT + .02, sage, "r" if i % 2 == 0 else "l", brass)
    door(b, 1.40, 1.62, .10, .885, FRONT + .02, sage, "l", brass); rounded(b.done(), .002, 2)
    b = Builder("counter", c); b.box((-2.12, FRONT - .02, .885), (-1.52, BACK, .92), quartz).box((sink, FRONT - .02, .885), (.625, BACK, .92), quartz).box((-1.52, FRONT - .02, .885), (sink, FRONT + .10, .92), quartz).box((-1.52, BACK - .12, .885), (sink, BACK, .92), quartz).box((1.395, FRONT - .02, .885), (1.63, BACK, .92), quartz); rounded(b.done(), .003)
    b = Builder("sink", c); e = .001                               # the walls sit just behind the counter's edge
    b.box((-1.53, FRONT + .09, .70), (sink + .01, BACK - .11, .71), steel).box((-1.53, FRONT + .09, .70), (-1.52 - e, BACK - .11, .915), steel).box((sink + e, FRONT + .09, .70), (sink + .01, BACK - .11, .915), steel).box((-1.53, BACK - .12 + e, .70), (sink + .01, BACK - .11, .915), steel); a = np.linspace(0, math.pi, 16)
    b.tube([(-1.22, BACK - .07, .92), (-1.22, BACK - .07, 1.18)] + [(-1.22, BACK - .07 - .085 * (1 - math.cos(v)), 1.18 + .085 * math.sin(v)) for v in a] + [(-1.22, BACK - .24, 1.13)], .011, brass, 16); b.lathe([(.024, 0), (.024, .02), (.012, .024)], (-1.22, BACK - .07, .92), "z", brass, 32).tube([(-1.12, BACK - .07, .92), (-1.12, BACK - .07, .97), (-1.07, BACK - .09, .985)], .008, brass, 12); b.done()
    b = Builder("upper cabinets", c); b.box((-.60, BACK - .34, 1.47), (.60, BACK, 2.30), sage); xs = np.linspace(-.60, .60, 4)
    for i, (x0, x1) in enumerate(zip(xs, xs[1:])): door(b, x0, x1, 1.47, 2.30, BACK - .34, sage, "l" if i % 2 else "r", brass)
    b.box((-.63, BACK - .37, 2.30), (.63, BACK, 2.36), sage); rounded(b.done(), .002, 2)
    b = Builder("stove", c); b.box((.63, FRONT, .02), (1.39, BACK, .915), steel).box((.68, FRONT - .012, .22), (1.34, FRONT, .70), black).box((.63, FRONT - .02, .775), (1.39, FRONT, .90), steel).box((.63, FRONT, .915), (1.39, BACK - .02, .925), black).tube([(.70, FRONT - .05, .735), (1.32, FRONT - .05, .735)], .010, steel, 14)
    for x in np.linspace(.73, 1.29, 5): b.lathe([(.021, 0), (.018, .028), (.001, .029)], (x, FRONT - .02, .838), (0, -1, 0), black, 28)
    for x in (.82, 1.20):
        for y in (FRONT + .17, FRONT + .44):
            b.lathe([(.05, 0), (.05, .012), (.001, .013)], (x, y, .925), "z", black, 32)
            for k in range(4): v = k * math.pi / 2 + .785; b.beam((x + .03 * math.cos(v), y + .03 * math.sin(v), .950), (x + .13 * math.cos(v), y + .13 * math.sin(v), .950), .012, .012, black)
    rounded(b.done(), .003, 2)
    b = Builder("range hood", c); z = [1.62, 1.70, 1.92, CEIL]; w = [(.38, .48), (.38, .48), (.16, .28), (.16, .28)]; v = [q for (hw, d), h in zip(w, z) for q in ((1.01 - hw, BACK - d, h), (1.01 + hw, BACK - d, h), (1.01 + hw, BACK, h), (1.01 - hw, BACK, h))]; b.mesh(v, [(0, 3, 2, 1)] + [(4 * i + k, 4 * i + (k + 1) % 4, 4 * i + 4 + (k + 1) % 4, 4 * i + 4 + k) for i in range(3) for k in range(4)], white); rounded(b.done(), .006)
    b = Builder("pot", c); b.lathe([(.001, 0), (.10, 0), (.105, .01), (.105, .12), (.100, .12), (.100, .01), (.001, .01)], (1.20, FRONT + .44, .957), "z", teal, 56).lathe([(.108, .12), (.100, .135), (.02, .155), (.012, .16), (.018, .18), (.001, .185)], (1.20, FRONT + .44, .957), "z", teal, 56); b.done()
    b = Builder("fridge", c); b.box((1.68, FRONT - .06, .04), (2.60, BACK, 1.84), steel).box((1.685, FRONT - .10, .72), (2.137, FRONT - .06, 1.835), steel).box((2.143, FRONT - .10, .72), (2.595, FRONT - .06, 1.835), steel).box((1.685, FRONT - .10, .05), (2.595, FRONT - .06, .71), steel)
    for x in (2.09, 2.19): b.tube([(x, FRONT - .145, .90), (x, FRONT - .145, 1.65)], .011, steel, 14)
    b.tube([(1.85, FRONT - .145, .62), (2.43, FRONT - .145, .62)], .011, steel, 14).box((1.64, FRONT - .05, 0), (1.68, BACK, 2.36), sage).box((2.60, FRONT - .05, 0), (2.64, BACK, 2.36), sage).box((1.681, FRONT - .049, 1.90), (2.599, BACK, 2.359), sage); door(b, 1.68, 2.14, 1.90, 2.33, FRONT - .05, sage, "h", brass, True); door(b, 2.14, 2.60, 1.90, 2.33, FRONT - .05, sage, "h", brass, True); rounded(b.done(), .005)
    # back counter
    b = Builder("toaster", c); b.box((-.10, BACK - .33, .93), (.18, BACK - .16, 1.10), black); rounded(b.done(), .025, 6); b = Builder("toaster top", c); b.box((-.06, BACK - .30, 1.095), (.14, BACK - .19, 1.103), steel).box((-.04, BACK - .275, 1.10), (.12, BACK - .255, 1.1045), black).box((-.04, BACK - .235, 1.10), (.12, BACK - .215, 1.1045), black); rounded(b.done(), .002)
    b = Builder("cutting boards", c); b.beam((-.50, BACK - .03, .925), (-.50, BACK - .012, 1.27), .24, .018, island, up=(0, 1, 0)).beam((-.40, BACK - .062, .925), (-.40, BACK - .036, 1.19), .20, .018, wicker, up=(0, 1, 0)); rounded(b.done(), .006)
    b = Builder("jars", c)
    for x, h in ((.30, .20), (.41, .16), (.51, .125)): b.lathe([(.001, 0), (.046, 0), (.048, .006), (.048, h), (.044, h + .006), (.001, h + .006)], (x, BACK - .15, .92), "z", cream, 48).lathe([(.047, h + .006), (.047, h + .022), (.001, h + .024)], (x, BACK - .15, .92), "z", island, 48)
    b.done(); b = Builder("fruit bowl", c); bowl(b, (-.30, BACK - .32, .92), .12, .075, cream)
    for x, y, h in ((-.34, -.30, .02), (-.26, -.30, .02), (-.30, -.37, .022), (-.30, -.31, .068)): apple(b, x, BACK + y, .92 + h, red, stem)
    b.done(); plant(c, -1.95, BACK - .18, .92, leaf, stem, cream, soil, 5, 130, .24)
    # island
    b = Builder("island", c); b.box((-.94, -.24, .10), (.94, .34, .875), sage).box((-.90, -.20, 0), (.90, .28, .10), black); xs = np.linspace(-.94, .94, 5)
    for x0, x1 in zip(xs, xs[1:]): door(b, x0, x1, .10, .875, -.24, sage, "none", white) if 0 else b.box((x0 + .05, -.249, .16), (x1 - .05, -.24, .82), sage)
    rounded(b.done(), .003, 2); b = Builder("island top", c); b.box((-1.02, -.44, .875), (1.02, .42, TOP), island); rounded(b.done(), .006, 4)
    if scene != "basket": plant(c, .72 if scene == "slow" else .90, -.28, TOP, leaf, stem, cream, soil, 3, 170, .25)
    laundry(c, cfg, data, SimpleNamespace(orange=orange, teal=teal, glass=glass_t, gold=gold, cream=cream, wicker=wicker, mat=mat_, red=red, stem=stem), scene)
    # lamps and daylight
    lamp = mat("lamp glow", (1.0, .78, .52), .5, emit=6)
    for x in (-.52, .52): b = Builder("pendant", c); b.tube([(x, .05, CEIL), (x, .05, 2.20)], .003, black, 8).lathe([(.018, .20), (.030, .19), (.115, .02), (.118, 0), (.112, 0), (.028, .175), (.001, .18)], (x, .05, 2.02), "z", brass, 48).ball((x, .05, 2.075), .032, lamp, 24); b.done(); area("pendant light", (x, .05, 2.04), (x, .05, 0), (.16, .16), 9, (1, .80, .58), c, "ELLIPSE")
    area("window light", (-1.22, BACK - .02, 1.65), (-.6, 0, .6), (.95, .95), 26, (.86, .93, 1), c); area("daylight left", (LEFT + .3, -2.6, 1.9), (.1, .5, .9), (2.2, 1.9), 95, (1, .965, .91), c); area("fill right", (2.5, -3.2, 2.2), (.2, .5, 1.0), (2.2, 1.6), 30, (1, .95, .90), c); area("ceiling bounce", (0, -.6, CEIL - .03), (0, -.6, 0), (3.6, 2.6), 32, (1, .96, .90), c)


def laundry(c, cfg, data, m, scene):
    """The laundry scene's things on the island: a place setting, mugs, the basket and the folded towels."""
    orange, teal, glass_t, gold, cream, wicker, mat_ = m.orange, m.teal, m.glass, m.gold, m.cream, m.wicker, m.mat; second = scene == "basket"; at = slow.STACK_AT if scene == "slow" else STACK_AT
    if scene == "slow": in_view(c, m); return folded(c, cfg, data, at)
    b = Builder("place setting", c); px, py = -.60, -.27; b.box((px - .20, py - .125, TOP), (px + .20, py + .125, TOP + .003), mat_); bowl(b, (px - .06, py, TOP + .003), .105, .018, orange, .005, .62); bowl(b, (px + .10, py + .02, TOP + .003), .062, .055, teal); b.done()
    b = Builder("spoon", c); sx = px + .178; b.tube([(sx, py - .07, TOP + .007), (sx, py + .03, TOP + .010), (sx, py + .055, TOP + .007)], [.0030, .0024, .003], gold, 10).ball((sx, py + .075, TOP + .008), (.015, .022, .004), gold, 24); b.done()
    b = Builder("glass", c); b.lathe([(.001, 0), (.026, 0), (.033, .11), (.0305, .11), (.0245, .006), (.001, .006)], (px + .02, py + .165, TOP), "z", glass_t, 40); b.done(); b = Builder("mugs", c); mug(b, -.86, -.13, TOP, orange, 2.4); b.done(); b = Builder("mug", c); mug(b, .52, -.30, TOP, cream, .4); b.done()
    # basket of laundry waiting to be folded
    (bx, by), (hx, hy), tall = (basket.BASKET, basket.SIZE, basket.HEIGHT) if second else ((-.80, .20), (.155, .120), .19); b = Builder("laundry basket", c); a = np.arange(96) * 2 * math.pi / 96; pw = lambda v: np.sign(v) * np.abs(v) ** .62; rng = np.arange(96)
    rows = np.linspace(0, tall, round(tall * 74) + 1)
    for i, z in enumerate(rows): s = .86 + .16 * (z / tall); k = .0022 * np.cos(rng * math.pi / 2 + i * math.pi); b.tube(np.c_[bx + (hx * s + k) * pw(np.cos(a)), by + (hy * s + k) * pw(np.sin(a)), np.full(96, TOP + .006 + z)], .0074 if i < len(rows) - 1 else .0095, wicker, 8, closed=True)
    b.box((bx - .774 * hx, by - .792 * hy, TOP + .002), (bx + .774 * hx, by + .792 * hy, TOP + .01), wicker); b.done()
    heap = [terry("laundry 1", (.50, .17, .09)), terry("laundry 2", (.66, .62, .54)), terry("laundry 3", (.10, .23, .36), (.72, .68, .60))]
    for i in range(0 if second else 3): v = data[f"heap{i}"] * (.82, .82, 1) + (bx, by, TOP + .012 - .02); cloth(f"laundry {i + 1}", v, data[f"heap{i}_shape"], data[f"heap{i}_rest"], heap[i], c)
    folded(c, cfg, data, at)


def in_view(c, m):
    """The robot's view: the same tableware, in a row on the far side of the towel."""
    at = {k: (x, y) for k, x, y, _, _ in slow.THINGS}; b = Builder("place setting", c); b.box((-.225, -.428, TOP), (.245, -.202, TOP + .003), m.mat); bowl(b, (*at["plate"], TOP + .003), .100, .018, m.orange, .005, .62); bowl(b, (*at["bowl"], TOP + .003), .062, .055, m.teal); b.done()
    b = Builder("spoon", c); sx = .185; b.tube([(sx, -.325, TOP + .007), (sx, -.255, TOP + .010), (sx, -.235, TOP + .007)], [.0030, .0024, .003], m.gold, 10).ball((sx, -.220, TOP + .008), (.013, .018, .004), m.gold, 24); b.done()
    b = Builder("glass", c); b.lathe([(.001, 0), (.026, 0), (.033, .11), (.0305, .11), (.0245, .006), (.001, .006)], (*at["glass"], TOP + .003), "z", m.glass, 40); b.done(); b = Builder("mugs", c); mug(b, *at["orange mug"], TOP, m.orange, 2.6); b.done(); b = Builder("mug", c); mug(b, *at["cream mug"], TOP, m.cream, .5); b.done()
    b = Builder("apples", c); x, y = at["fruit"]; bowl(b, (x, y, TOP), .115, .07, m.cream)
    for i, j, h in ((-.045, .02, .02), (.045, .025, .02), (0, -.05, .022), (0, .01, .066)): apple(b, x + i, y + j, TOP + h, m.red, m.stem)
    b.done()


def folded(c, cfg, data, at):
    # the towels that are already folded: copies of the simulated result
    F = data["folded"].copy(); lo = F.min(0); size = np.ptp(F, 0); mid = lo + size / 2; one = STACK_H / len(cfg["stack"])
    for i, col in enumerate(cfg["stack"]): v = (F - mid) * (1, 1, one / np.percentile(F[:, 2] - lo[2], 97) * .98); v[:, 2] += -v[:, 2].min() + i * one; v = v * ((-1, 1, 1) if i == 1 else (1, 1, 1)) * (.98 + .02 * (i == 0), 1, 1) + (at[0] + (.004, -.005, .002)[i], at[1] + (0, .004, -.003)[i], TOP); cloth(f"folded towel {i + 1}", v, data["shape"], data["rest"], terry(f"towel {i + 1}", tuple(col)), c)
