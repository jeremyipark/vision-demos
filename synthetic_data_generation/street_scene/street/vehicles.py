"""Cars and a bus, modelled in code. Local frame: +x is forward, z=0 is the road."""
import math
import bpy
from . import car_body, materials as M
from .mesh import Builder, text

R = 0.335                     # wheel radius
AX = (1.42, -1.38)            # axles


class Kit:
    def __init__(self, lights):
        self.lights = lights
        self.glass = M.window_glass("car glass", .30, 0.0)
        self.rubber = M.simple("tyre", (.014, .014, .015), .75, bump=.3, scale=60)
        self.black = M.simple("black plastic", (.012, .012, .013), .55)
        self.rim = M.simple("alloy", (.50, .50, .52), .25, 1.0)
        self.chrome = M.simple("chrome", (.7, .7, .72), .08, 1.0)
        self.tint = M.tinted("vehicle parts")
        self.glow = M.tinted("vehicle lights", emit=1.0)
        self.skin = M.simple("driver", (.10, .065, .05), .7)


def wheel(k, coll, parent, x, y, r=R, w=.215, spokes=5):
    b = Builder("wheel")
    s = 1 if y > 0 else -1
    h = w / 2
    b.lathe([(r * .66, -h * .9), (r * .80, -h), (r * .95, -h * .92), (r, -h * .7), (r, h * .7), (r * .95, h * .92), (r * .80, h), (r * .66, h * .9)], (0, 0, 0), "y", k.rubber, 48)
    o = s * h
    b.lathe([(r * .69, o * .95), (r * .66, o * .86), (r * .62, o * .3), (r * .60, -o * .8)], (0, 0, 0), "y", k.rim, 48)
    b.lathe([(r * .60, o * .05), (.02, o * .05)], (0, 0, 0), "y", k.black, 32)
    b.lathe([(r * .46, o * .18), (.05, o * .2)], (0, 0, 0), "y", k.chrome, 32)
    b.lathe([(r * .17, o * .78), (r * .14, o * .9), (.001, o * .92)], (0, 0, 0), "y", k.rim, 24)
    for i in range(spokes):
        for da in (-.13, .13):
            a = 2 * math.pi * i / spokes
            u, v = (math.cos(a), math.sin(a)), (-math.sin(a), math.cos(a))
            pt = lambda rr, t, yy: (rr * u[0] + t * v[0], yy, rr * u[1] + t * v[1])
            ti, to = da * r * .35, da * r * 1.15
            q = [pt(r * .12, ti - .016, o * .84), pt(r * .12, ti + .016, o * .84), pt(r * .67, to + .013, o * .88), pt(r * .67, to - .013, o * .88)]
            q2 = [(p[0], p[1] - s * .035, p[2]) for p in q]
            b.poly(q, k.rim); b.poly(q2, k.rim)
            for j in range(4):
                b.poly([q[j], q[(j + 1) % 4], q2[(j + 1) % 4], q2[j]], k.rim)
    ob = b.build(coll, fix_normals=True)
    ob.location = (x, y, r); ob.parent = parent
    return ob


def spot(name, loc, aim, power, color, coll, parent, deg=60, blend=.6, size=.08):
    from mathutils import Vector
    l = bpy.data.lights.new(name, "SPOT"); l.energy, l.color, l.spot_size, l.spot_blend, l.shadow_soft_size = power, color, math.radians(deg), blend, size
    o = bpy.data.objects.new(name, l); o.location = loc
    o.rotation_euler = Vector(aim).to_track_quat("-Z", "Y").to_euler(); o.parent = parent
    coll.objects.link(o)
    return o


def car(kind, name, color, k, coll, taxi=False, moving=True):
    root = bpy.data.objects.new(name, None); coll.objects.link(root)
    on = k.lights if moving else 0.0
    shell, sp = car_body.body(kind, color, on, taxi, coll); shell.parent = root
    r, L = sp["r"], sp["L"]; up = 0.0 if kind == "sedan" else .20; roof = max(z for _, z in sp["top"])
    b = Builder("car parts"); T = k.tint
    # wheel wells, floor, seats, dash, steering wheel, driver
    for ax in sp["ax"]:
        for s in (-1, 1):
            b.lathe([(r + .052, s * .90 if kind == "sedan" else s * .93), (r + .052, s * .56), (.001, s * .56)], (ax, 0, r), "y", k.black, 40)
    b.box(-1.62, 1.05, -.72, .72, .30 + up, .36 + up, k.black); b.box(.62, 1.12, -.72, .72, .62 + up, .90 + up, k.black)
    for x in (.02, -.92):
        for y in (-.37, .37):
            b.box(x - .28, x + .25, y - .25, y + .25, .42 + up, .60 + up, T, (.045, .042, .04)); b.box(x - .38, x - .24, y - .24, y + .24, .52 + up, 1.08 + up, T, (.045, .042, .04)); b.box(x - .38, x - .29, y - .12, y + .12, 1.11 + up, 1.27 + up, T, (.045, .042, .04))
    b.lathe([(.185, -.012), (.20, 0), (.185, .012), (.17, 0), (.185, -.012)], (.50, .37, .93 + up), "x", k.black, 28)
    if moving:
        b.lathe([(.001, .13), (.07, .11), (.10, .03), (.095, -.05), (.06, -.12), (.05, -.2)], (-.08, .37, 1.16 + up), "z", k.skin, 16)
        b.lathe([(.06, .0), (.2, -.06), (.23, -.2), (.2, -.5)], (-.12, .37, .99 + up), "z", T, 16)
        for s in (.20, .54): b.tube((-.05, s, .84 + up), (.46, .37 + (s - .37) * .8, .96 + up), .04, T, col=(.05, .05, .06))
    paint = M.simple("mirror paint", color, .3, .35 if not taxi else 0, coat=1.0)
    zb = sp["belt"][3][1]
    for s in (-1, 1):
        yy = sp["w"][3][1]
        b.box(.74, .82, *sorted((s * (yy - .06), s * (yy + .07))), zb + .045, zb + .075, k.black)
        b.lathe([(.001, .10), (.045, .088), (.064, .045), (.070, -.01), (.068, -.04), (.062, -.04), (.058, -.03), (.001, -.03)], (.76, s * (yy + .135), zb + .11), "x", paint, 24)
        for hx in (sp["doors"][1] + .17, sp["doors"][2] + .22):               # door handles
            b.box(hx - .085, hx + .085, *sorted((s * (yy - .02), s * (yy + .022))), zb - .125, zb - .10, k.chrome if kind == "sedan" else k.black)
        if kind == "suv":
            b.tube((-1.75, s * .60, roof - .005), (.10, s * .60, roof + .015), .018, k.black)
    zp = sp["tail"][0] - .17
    b.box(-L - .020, -L + .05, -.26, .26, zp, zp + .11, T, (.60, .58, .52)); b.box(L - .05, L + .018, -.26, .26, .445 + up * .7, .55 + up * .7, T, (.60, .58, .52))
    b.lathe([(.001, .07), (.022, .05), (.035, 0)], (-1.05, 0, roof - .055), "z", k.black, 10)
    if taxi:
        b.box(-.30, -.02, -.34, .34, roof + .012, roof + .175, k.glow, tuple(v * (3.0 * on + .25) for v in (1.0, .72, .25))); b.box(-.33, .01, -.36, .36, roof - .02, roof + .014, k.black)
    parts = b.build(coll, fix_normals=True); parts.parent = root
    F = "/System/Library/Fonts/Supplemental/Arial Bold.ttf"
    if taxi:
        blk = M.simple("taxi lettering", (.01, .01, .01), .5)
        for x, rz in ((-.018, math.pi / 2), (-.302, -math.pi / 2)):
            t = text("TAXI", .16, blk, (x, 0, roof + .094), (math.pi / 2, 0, rz), coll, F, .004); t.parent = root
    ink = M.simple("plate lettering", (.015, .02, .08), .5)
    for x, z, rz in ((-L - .0215, zp + .055, -math.pi / 2), (L + .0195, .498 + up * .7, math.pi / 2)):
        t = text("7TX 2C6" if taxi else "SYN 026" if kind == "sedan" else "SYN 514", .088, ink, (x, 0, z), (math.pi / 2, 0, rz), coll, F, .0005); t.parent = root
    wheels = [wheel(k, coll, root, a, s * (sp["w"][3][1] - .115), r, .225, 5 if kind == "sedan" else 6) for a in sp["ax"] for s in (-1, 1)]
    if on > .3:
        for s in (-1, 1):
            spot("headlight", (L + .05, s * .57, sum(sp["lamp"]) / 2), (1, s * .03, -.075), 420 * on, (1, .91, .78), coll, root, 62)
            spot("tail glow", (-L - .07, s * .58, sum(sp["tail"]) / 2), (-1, 0, -.35), 9 * on, (1, .03, .02), coll, root, 150, 1.0, .1)
    return root, wheels, L


def bus(name, color, k, coll):
    root = bpy.data.objects.new(name, None); coll.objects.link(root)
    on = k.lights
    white = M.simple("bus white", (.52, .53, .54), .3, coat=.8, vary=.15)
    stripe = M.simple("bus colour", color, .3, coat=.8)
    L, W, H = 6.0, 1.27, 3.12
    def shell(nm, x0, x1, z0, z1, mat, bev):
        b = Builder(nm); b.box(x0, x1, -W, W, z0, z1, mat); o = b.build(coll, True)
        m = o.modifiers.new("b", "BEVEL"); m.width, m.segments = bev, 5
        for p in o.data.polygons: p.use_smooth = True
        o.modifiers.new("n", "WEIGHTED_NORMAL"); o.parent = root
        return o
    body = shell("bus lower", -L, L, .30, 1.28, white, .10)
    shell("bus roof", -L, L, 2.56, H, white, .14)
    shell("bus roof unit", -4.6, -1.2, H - .05, H + .24, white, .10).scale = (1, .75, 1)
    b = Builder("bus parts")
    for s in (-1, 1):
        b.box(-L + .12, L - .12, s * (W + .004) - .003, s * (W + .004) + .003, .82, 1.12, stripe)
        b.box(-L + .12, L - .12, s * (W + .004) - .003, s * (W + .004) + .003, .70, .75, stripe)
        n = 8; x0, x1 = -L + .55, L - .25
        for i in range(n):
            a, c = x0 + (x1 - x0) * i / n, x0 + (x1 - x0) * (i + 1) / n
            b.poly([(a, s * (W - .015), 1.27), (c, s * (W - .015), 1.27), (c, s * (W - .015), 2.58), (a, s * (W - .015), 2.58)], k.glass2)
            b.box(a - .045, a + .045, s * W - .04, s * W + .002, 1.27, 2.58, k.black)
            b.box(a, c, s * W - .035, s * W + .001, 2.14, 2.17, k.black)
        b.box(-L, -L + .55, s * W - .03, s * W - .002, 1.27, 2.58, white)
        b.box(L - .25, L - .02, s * W - .06, s * W - .004, 1.27, 2.58, k.black)
    for x in (-L + .02, L - .06):
        for s in (-1, 1):
            b.box(x, x + .06, s * (W - .09), s * (W - .01), 1.25, 2.58, k.black)
    # front: windscreen, destination board, lamps; rear: engine door
    b.poly([(L - .03, -W + .06, 1.10), (L - .03, W - .06, 1.10), (L - .06, W - .06, 2.60), (L - .06, -W + .06, 2.60)], k.glass2)
    b.box(L - .04, L - .01, -.02, .02, 1.1, 2.6, k.black)
    b.box(L - .01, L + .012, -W + .16, W - .16, 2.64, 2.97, k.black)
    b.box(L - .05, L + .05, -W + .05, W - .05, .32, .56, k.black)
    for s in (-1, 1):
        b.lathe([(.001, .02), (.10, .015), (.115, 0)], (L + .005, s * .95, .76), "x", k.glow, 20)
        b.box(L, L + .012, s * .95 - .15, s * .95 + .15, .62, .90, k.black)
        b.box(-L - .012, -L, s * 1.05 - .09, s * 1.05 + .09, .75, 1.15, k.glow, (2.4 * on ** 1.7 + .10, .03 * on + .006, .02 * on + .005))
        b.tube((L - .1, s * (W - .05), 2.75), (L + .32, s * (W + .12), 2.60), .02, k.black)
        b.box(L + .26, L + .36, s * (W + .12) - .10, s * (W + .12) + .10, 2.12, 2.60, k.black)
    b.box(-L - .01, -L, -.95, .95, 1.30, 2.45, k.black)
    for i in range(12):
        b.box(-L - .02, -L - .01, -.85, .85, 1.35 + i * .085, 1.39 + i * .085, k.tint, (.06, .06, .06))
    # lit cabin: ceiling strips, seats, poles, a few riders
    import random
    r = random.Random(3)
    b.box(-L + .1, L - .1, -W + .06, W - .06, .84, .88, k.tint, (.09, .09, .10))
    b.box(-L + .1, L - .1, -W + .06, W - .06, 2.56, 2.58, k.tint, (.55, .55, .53))
    for s in (-1, 1):
        b.box(-L + .4, L - 1.4, s * .62 - .07, s * .62 + .07, 2.50, 2.55, k.glow, (9 * on, 8.6 * on, 7.4 * on))
        for i in range(10):
            x = -4.9 + i * .98
            b.box(x - .22, x + .22, s * .80 - .38, s * .80 + .38, 1.22, 1.30, k.tint, (.02, .06, .20))
            b.box(x - .27, x - .20, s * .80 - .38, s * .80 + .38, 1.28, 1.88, k.tint, (.02, .06, .20))
            b.tube((x - .2, s * .42, .88), (x - .2, s * .42, 2.56), .017, k.glow, col=(.7, .5, .05))
            if r.random() < .45:
                yy = s * (.80 + r.choice((-.18, .18)))
                c = [r.uniform(.02, .3) for _ in range(3)]
                b.lathe([(.001, .13), (.08, .10), (.10, .02), (.09, -.07), (.05, -.13), (.06, -.17), (.20, -.23), (.23, -.4), (.21, -.75)], (x, yy, 2.02), "z", k.tint, 14)
                n = len(b.c)
                for q in range(n - 8 * 14, n):
                    b.c[q] = (.12, .075, .055) if q < n - 4 * 14 else c
    parts = b.build(coll, True); parts.parent = root
    # headlight colour
    led = M.emission("destination LEDs", (1.0, .38, .03), 7 * on + .2)
    t = text("27  HARBOR ST", .27, led, (L + .016, 0, 2.80), (math.pi / 2, 0, math.pi / 2), coll, "/System/Library/Fonts/Supplemental/Arial Bold.ttf", .001); t.parent = root
    wheels = []
    for x in (3.3, -3.0):
        for s in (-1, 1):
            a = Builder("arch"); a.lathe([(.001, 0), (.60, 0)], (x, s * (W + .006), .50), "y", k.black, 40); o = a.build(coll); o.parent = root
            wheels.append(wheel(k, coll, root, x, s * (W - .10), .48, .28, 8))
    if on:
        for s in (-1, 1):
            spot("headlight", (L + .06, s * .95, .78), (1, 0, -.08), 520 * on, (1, .93, .82), coll, root, 65)
            l = bpy.data.lights.new("cabin", "AREA"); l.shape = "RECTANGLE"; l.size, l.size_y, l.energy, l.color = 9.5, .8, 60 * on, (1, .95, .84)
            o = bpy.data.objects.new("cabin", l); o.location = (-.3, s * .5, 2.48); o.parent = root; coll.objects.link(o)
            lens = Builder("lamp"); lens.lathe([(.001, .03), (.09, .025), (.10, 0)], (L + .012, s * .95, .76), "x", k.glow, 20)
            lens.c = [(40 * on, 37 * on, 32 * on)] * len(lens.c); o = lens.build(coll); o.parent = root
    return root, wheels, L + .1
