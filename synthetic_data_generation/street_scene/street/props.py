"""Street furniture: lamps, signals, trees, hydrant, bins, signs, steam."""
import math, random
import bpy
import numpy as np
from . import materials as M
from .mesh import Builder, text


def lamp(coll, x, side, on, iron, glow):
    """side=+1 far kerb, -1 near kerb; the arm reaches over the road."""
    y = side * 6.0
    b = Builder("street lamp")
    b.lathe([(.17, 0), (.17, .5), (.11, .62), (.085, .8)], (x, y, .15), "z", iron, 16)
    b.tube((x, y, .8), (x, y, 7.6), .085, iron, .055, 12)
    pts = [(x, y - side * 2.1 * t, 7.6 + .75 * math.sin(t * math.pi / 2)) for t in np.linspace(0, 1, 9)]
    for a, c in zip(pts, pts[1:]):
        b.tube(a, c, .04, iron, n=8)
    e = pts[-1]
    b.box(x - .14, x + .14, e[1] - .38, e[1] + .38, e[2] - .05, e[2] + .06, iron)
    b.box(x - .10, x + .10, e[1] - .30, e[1] + .30, e[2] - .065, e[2] - .05, glow, (38 * on, 27 * on, 15 * on))
    b.build(coll)
    if on:
        l = bpy.data.lights.new("street lamp", "SPOT"); l.energy, l.color, l.spot_size, l.spot_blend, l.shadow_soft_size = 1500 * on, (1, .70, .40), math.radians(150), .8, .22
        o = bpy.data.objects.new("street lamp light", l); o.location = (x, e[1], e[2] - .1); coll.objects.link(o)


def signal(coll, x, side, iron, glow, tint, green=True):
    y = side * 6.1
    b = Builder("traffic signal")
    b.tube((x, y, .15), (x, y, 6.2), .10, iron, .07, 12)
    b.tube((x, y, 5.7), (x, y - side * 5.2, 6.1), .06, iron, .04, 10)
    for yy, zz in ((y - side * 5.0, 5.55), (y - side * 2.6, 5.4), (y - side * .28, 3.4)):
        b.box(x - .16, x + .10, yy - .17, yy + .17, zz - .5, zz + .5, tint, (.42, .27, .02))
        for i, c in enumerate(((3.0, .05, .03), (3.0, 1.4, .05), (.05, 3.4, 1.6))):
            lit = (i == 2) if green else (i == 0)
            z = zz + .32 - i * .32
            b.lathe([(.001, -.01), (.10, 0)], (x - .17, yy, z), "x", glow, 16)
            for q in range(1, 17):
                b.c[-q] = tuple(v * 1.1 for v in c) if lit else tuple(v * .012 for v in c)
            for a in np.linspace(0, math.pi, 7)[:-1]:          # visor
                a2 = a + math.pi / 6
                p = lambda t, xx: (xx, yy + .115 * math.cos(t), z + .115 * math.sin(t))
                b.poly([p(a, x - .16), p(a2, x - .16), p(a2, x - .34), p(a, x - .34)], iron)
    b.build(coll)


def tree(coll, x, y, h, seed, bark, leaf, density=1.0):
    r = np.random.default_rng(seed)
    wood = Builder("trunk"); fol = Builder("leaves")
    def grow(p, d, L, rad, lvl):
        n = 4
        for i in range(n):
            d = d + r.normal(0, .10 + .03 * lvl, 3) + np.array([0, 0, .05]); d /= np.linalg.norm(d)
            q = p + d * L / n
            r1 = rad * (1 - .09)
            wood.tube(p, q, rad, bark, r1, 8 if lvl < 2 else 5, caps=False)
            p, rad = q, r1
            if lvl >= 3:
                for _ in range(int(9 * density)):
                    c = p + r.normal(0, .20, 3)
                    u = r.normal(size=3); u /= np.linalg.norm(u)
                    v = np.cross(u, r.normal(size=3)); v /= np.linalg.norm(v)
                    s = r.uniform(.045, .085)
                    g = r.random()
                    col = (.050 + .11 * g ** 3, .085 + .035 * g, .018) if g < .85 else (.26, .13, .02)
                    fol.poly([tuple(c - u * s), tuple(c - v * s * .55), tuple(c + u * s), tuple(c + v * s * .55)], leaf, col)
        if lvl < 4:
            for _ in range(3 if lvl else 4):
                nd = d + r.normal(0, .62, 3); nd[2] = abs(nd[2]) * .7 + .18; nd /= np.linalg.norm(nd)
                grow(p, nd, L * r.uniform(.62, .82), rad * .62, lvl + 1)
    grow(np.zeros(3), np.array([.02, .0, 1.0]), h * .40, .105, 0)
    a, c = wood.build(coll), fol.build(coll)
    for o in (a, c):
        o.location = (x, y, .15)
    # tree pit
    b = Builder("tree pit"); soil = M.simple("soil", (.022, .016, .011), .9, bump=1.0, scale=20)
    b.box(x - .75, x + .75, y - .6, y + .6, .13, .165, soil)
    b.build(coll)
    return [a, c]


def small_props(coll, iron, tint, glow, r):
    b = Builder("street furniture")
    # hydrant
    x, y = 6.4, 6.05
    red = (.42, .035, .02)
    b.lathe([(.16, 0), (.16, .05), (.105, .07), (.105, .52), (.14, .54), (.14, .58), (.11, .62), (.085, .72), (.03, .78), (.03, .83), (.001, .83)], (x, y, .15), "z", tint, 20)
    for q in range(1, 10 * 20 + 1): b.c[-q] = red
    b.tube((x - .2, y, .57), (x + .2, y, .57), .05, tint, col=red); b.tube((x, y, .52), (x, y - .2, .52), .065, tint, col=red)
    # wire litter basket
    x, y = 9.6, 6.1
    for i in range(26):
        a = 2 * math.pi * i / 26
        b.tube((x + .24 * math.cos(a), y + .24 * math.sin(a), .17), (x + .31 * math.cos(a), y + .31 * math.sin(a), 1.0), .007, iron, n=4)
    for z, rr in ((.18, .24), (.55, .275), (.98, .31)):
        b.lathe([(rr, 0), (rr + .012, .012), (rr, .03)], (x, y, z), "z", iron, 26)
    b.lathe([(.22, .0), (.26, .55), (.12, .66), (.001, .63)], (x, y, .18), "z", tint, 18)
    for q in range(1, 3 * 18 + 1): b.c[-q] = (.05, .05, .055)
    # newspaper boxes
    for x, c in ((17.2, (.35, .02, .02)), (17.8, (.02, .08, .30)), (18.4, (.45, .30, .02))):
        b.box(x - .23, x + .23, 5.85, 6.25, .45, 1.25, tint, c); b.box(x - .18, x + .18, 5.84, 5.85, .75, 1.18, tint, (.12, .12, .12))
        b.box(x - .05, x + .05, 6.0, 6.1, .15, .45, tint, (.05, .05, .05)); b.box(x - .2, x + .2, 5.9, 6.2, .15, .18, tint, (.05, .05, .05))
    # parking signs
    for x, s in ((3.6, 1), (22.0, 1), (11.0, -1), (28.5, -1)):
        y = s * 5.9
        b.tube((x, y, .15), (x, y, 2.9), .028, iron, n=8)
        b.box(x - .16, x + .16, y - s * .045, y - s * .03, 2.25, 2.8, tint, (.62, .62, .60)); b.box(x - .13, x + .13, y - s * .050, y - s * .044, 2.52, 2.72, tint, (.50, .03, .03))
        for q in range(3):
            b.box(x - .12, x + .12, y - s * .050, y - s * .044, 2.30 + q * .06, 2.325 + q * .06, tint, (.45, .03, .03))
    # bike rack loops
    for i in range(3):
        x = 12.6 + i * .9
        pts = [(x, 6.1 + .32 * math.cos(t), .15 + (.55 if 0 < t < math.pi else 0) + .32 * math.sin(t)) for t in np.linspace(0, math.pi, 10)]
        pts = [(x, 6.42, .15)] + pts + [(x, 5.78, .15)]
        for a, c in zip(pts, pts[1:]): b.tube(a, c, .024, iron, n=8)
    b.build(coll)
    # rubbish bags
    bag = M.simple("rubbish bag", (.010, .010, .012), .22, coat=.3, bump=1.0, scale=9)
    import bmesh
    from mathutils import noise, Vector
    for i, (x, y, s) in enumerate([(14.9, 8.2, .36), (15.5, 8.35, .33), (15.2, 7.8, .30), (24.3, 6.2, .36), (24.9, 6.3, .30), (24.6, 6.7, .33)]):
        me = bpy.data.meshes.new("bag"); bm = bmesh.new(); bmesh.ops.create_icosphere(bm, subdivisions=5, radius=s)
        for v in bm.verts:
            n = v.co.normalized()
            v.co += n * s * (.30 * noise.noise(n * 2.0 + Vector((i * 7, 0, 0))) + .13 * abs(noise.noise(n * 7 + Vector((0, i * 5, 0)))))
            v.co.z = max(v.co.z * .85, -s * .55)
            if n.z > .88: v.co.z += s * .35 * (n.z - .88) / .12
        for f in bm.faces: f.smooth = True
        bm.to_mesh(me); bm.free(); me.materials.append(bag)
        o = bpy.data.objects.new("rubbish bag", me); o.location = (x, y, .15 + s * .5); o.rotation_euler = (0, 0, i * 1.3); coll.objects.link(o)


def steam(coll, x, y, cam, fps, frames, strength):
    """A soft plume from a manhole: one card facing the camera, noise drifting upward."""
    m = M.Mat("steam"); p = m.obj()
    t = m.n("Value", out=0); nd = t.node
    nd.outputs[0].default_value = 0; nd.outputs[0].keyframe_insert("default_value", frame=1)
    nd.outputs[0].default_value = frames / fps; nd.outputs[0].keyframe_insert("default_value", frame=frames + 1)
    for layer in m.nt.animation_data.action.layers:
        for strip in layer.strips:
            for bag in strip.channelbags:
                for fc in bag.fcurves:
                    for k in fc.keyframe_points: k.interpolation = "LINEAR"
    s = m.n("SeparateXYZ", {0: p}, out=None)
    q = m.n("CombineXYZ", {0: s.outputs[0], 1: m.math("MULTIPLY", t, .16), 2: m.math("SUBTRACT", s.outputs[2], m.math("MULTIPLY", t, .85))})
    n = m.noise(q, 1.7, 5, .6)
    w = m.math("ADD", .18, m.math("MULTIPLY", s.outputs[2], .26))
    fade = m.math("MULTIPLY", m.ramp(m.math("DIVIDE", m.math("ABSOLUTE", s.outputs[0]), w), .0, 1.0, 1, 0), m.math("MULTIPLY", m.ramp(s.outputs[2], .0, .3), m.ramp(s.outputs[2], .8, 3.2, 1, 0)))
    a = m.math("MULTIPLY", m.math("MULTIPLY", m.ramp(n, .38, .72), fade), strength)
    mat = m.done(m.n("MixShader", {0: a, 1: m.n("BsdfTransparent"), 2: m.n("BsdfTranslucent", {"Color": (.9, .9, .92)})}))
    b = Builder("steam"); b.poly([(-1.3, 0, 0), (1.3, 0, 0), (1.3, 0, 3.3), (-1.3, 0, 3.3)], mat); o = b.build(coll)
    o.location = (x, y, .03); o.rotation_euler = (0, 0, math.atan2(y - cam[1], x - cam[0]) - math.pi / 2)
    o.visible_shadow = False
    return o
