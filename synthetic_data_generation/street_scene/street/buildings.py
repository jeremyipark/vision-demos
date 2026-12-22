"""Facade generator. Local frame: the front wall is the plane y=0 facing -y, x runs along it."""
import random
from . import materials as M
from .mesh import Builder, text

FONTS = "/System/Library/Fonts/Supplemental/"
SHOPS = [("LUCKY CORNER DELI", (.74, .60, .36), (0.02, 0.16, 0.07), "Arial Bold.ttf"),
         ("NOODLE HOUSE", (.62, .13, .07), (0.05, 0.012, 0.012), "Impact.ttf"),
         ("MAPLE ST. BOOKS", (.72, .64, .48), (0.015, 0.03, 0.07), "Georgia Bold.ttf"),
         ("LAUNDROMAT", (.66, .70, .72), (0.03, 0.05, 0.08), "Arial Black.ttf"),
         ("ORBIT COFFEE", (.74, .63, .46), (0.03, 0.022, 0.018), "Futura.ttc"),
         ("PHARMACY", (.66, .70, .66), (0.012, 0.085, 0.045), "Arial Bold.ttf"),
         ("GOLDEN WOK", (.70, .47, .13), (0.18, 0.012, 0.012), "Impact.ttf"),
         ("HARDWARE", (.72, .68, .60), (0.02, 0.06, 0.14), "Arial Black.ttf")]


class Kit:
    """Shared materials."""
    def __init__(self, lit, sign_light=.6):
        self.sign_light = sign_light
        self.walls = [M.brick("brick red", (0.23, 0.062, 0.038), (0.13, 0.036, 0.026)),
                      M.brick("brick tan", (0.34, 0.235, 0.15), (0.23, 0.155, 0.10)),
                      M.stone("limestone", (0.40, 0.37, 0.32)),
                      M.brick("brick brown", (0.115, 0.058, 0.040), (0.070, 0.038, 0.030)),
                      M.stone("brownstone", (0.17, 0.085, 0.058)),
                      M.brick("brick white", (0.50, 0.47, 0.43), (0.38, 0.36, 0.33))]
        self.trim = [M.stone("trim pale", (0.42, 0.39, 0.34), False), M.stone("trim dark", (0.10, 0.09, 0.085), False)]
        self.frame = [M.simple("frame black", (0.015, 0.015, 0.017), 0.4), M.simple("frame white", (0.42, 0.41, 0.38), 0.5)]
        self.iron = M.simple("fire escape iron", (0.018, 0.018, 0.020), 0.45, 0.3, bump=0.3)
        self.glass, self.room = M.window_glass(), M.interior()
        self.shop_glass = M.window_glass("shop glass", 0.94, 0.008)
        self.tint = M.tinted()
        self.glow = M.tinted("lit panel", emit=1.0)
        self.metal = M.simple("galvanised", (0.32, 0.33, 0.34), 0.42, 0.8, vary=0.3)
        self.lit = lit


def window(b, k, r, x0, x1, z0, z1, frame, recess=0.20, detail=True):
    # reveal (sides of the hole), sash, glass, room
    y = recess
    f = 0.055
    b.box(x0, x0 + f, y - 0.05, y + 0.03, z0, z1, frame); b.box(x1 - f, x1, y - 0.05, y + 0.03, z0, z1, frame)
    b.box(x0, x1, y - 0.05, y + 0.03, z0, z0 + f, frame); b.box(x0, x1, y - 0.05, y + 0.03, z1 - f, z1, frame)
    if detail:
        zm = (z0 + z1) / 2
        b.box(x0, x1, y - 0.06, y + 0.03, zm - 0.025, zm + 0.025, frame)
    b.poly([(x0, y, z0), (x1, y, z0), (x1, y, z1), (x0, y, z1)], k.glass)
    # always draw every number, so turning lights on or off never changes anything else
    on, e = r.random() < k.lit, r.uniform(0.35, 1.9)
    c = r.choice([(1.0, 0.62, 0.30), (1.0, 0.70, 0.40), (1.0, 0.55, 0.22), (0.85, 0.90, 1.0), (1.0, 0.78, 0.52)])
    c = tuple(e * v for v in c) if on else (0, 0, 0)
    yb = y + r.uniform(0.12, 0.5)
    b.poly([(x0 - .3, yb, z0 - .2), (x1 + .3, yb, z0 - .2), (x1 + .3, yb, z1 + .2), (x0 - .3, yb, z1 + .2)], k.room, c)
    blind, drop = r.random() < 0.55, r.uniform(0.15, 0.75)
    if blind:                     # roller blind pulled part of the way down
        zb = z1 - drop * (z1 - z0)
        t = tuple(0.25 * v + 0.05 for v in c) if on else (0.10, 0.095, 0.085)
        b.poly([(x0 + f, y + 0.05, zb), (x1 - f, y + 0.05, zb), (x1 - f, y + 0.05, z1), (x0 + f, y + 0.05, z1)], k.glow if on else k.tint, t)


def shopfront(b, k, r, x0, x1, h, shop, coll, place, dim=1.0):
    name, glow, board, font = shop
    fr = k.frame[0]
    y = 0.35
    door = r.choice([x0 + 0.5, x1 - 1.7])
    # columns, bulkhead, sign board
    for xa in (x0, x1 - 0.3):
        b.box(xa, xa + 0.3, 0, 0.5, 0, h, k.trim[1])
    b.box(x0, x1, -0.06, 0.5, 2.95, h, k.tint, board)
    b.box(x0, x1, -0.12, 0.5, h - 0.08, h + 0.10, k.trim[1])
    b.box(x0, x1, -0.10, 0.02, 2.90, 2.96, k.metal)
    segs = [(x0 + 0.3, door), (door + 1.2, x1 - 0.3)]
    for a, c in segs:
        if c - a < 0.3:
            continue
        b.box(a, c, y - 0.1, y + 0.08, 0, 0.5, k.tint, tuple(v * 0.8 for v in board))
        n = max(1, round((c - a) / 1.7))
        for i in range(n + 1):
            xm = a + (c - a) * i / n
            b.box(xm - 0.035, xm + 0.035, y - 0.06, y + 0.06, 0.5, 2.95, fr)
        b.box(a, c, y - 0.05, y + 0.05, 2.35, 2.41, fr)
        b.poly([(a, y, 0.5), (c, y, 0.5), (c, y, 2.95), (a, y, 2.95)], k.shop_glass)
    # door
    b.box(door, door + 0.08, y - .04, y + .06, 0, 2.95, fr); b.box(door + 1.12, door + 1.2, y - .04, y + .06, 0, 2.95, fr)
    b.box(door, door + 1.2, y - .04, y + .06, 2.2, 2.3, fr); b.box(door, door + 1.2, y - .04, y + .06, 0, .25, fr)
    b.poly([(door, y, 0.2), (door + 1.2, y, 0.2), (door + 1.2, y, 2.95), (door, y, 2.95)], k.shop_glass)
    b.tube((door + 1.02, y - 0.1, 0.9), (door + 1.02, y - 0.1, 1.4), 0.015, k.metal)
    # room: floor, walls, ceiling panels, shelves full of stock
    D = 5.0
    wall = r.choice([(0.55, 0.50, 0.42), (0.45, 0.46, 0.44), (0.5, 0.36, 0.24)])
    b.poly([(x0, y, .02), (x1, y, .02), (x1, D, .02), (x0, D, .02)], k.tint, (0.20, 0.17, 0.14))
    b.poly([(x0, D, 0), (x1, D, 0), (x1, D, 3), (x0, D, 3)], k.tint, wall)
    for xa in (x0 + 0.02, x1 - 0.02):
        b.poly([(xa, y, 0), (xa, D, 0), (xa, D, 3), (xa, y, 3)], k.tint, wall)
    b.poly([(x0, y, 2.94), (x1, y, 2.94), (x1, D, 2.94), (x0, D, 2.94)], k.tint, (0.5, 0.5, 0.48))
    warm = r.choice([(1.0, 0.72, 0.42), (1.0, 0.80, 0.56), (0.92, 0.95, 1.0)])
    e = 9.0 * dim
    xx = x0 + 0.8
    while xx < x1 - 1.0:
        for yy in (1.0, 2.9):
            b.box(xx, xx + 1.1, yy, yy + 0.28, 2.86, 2.92, k.glow, tuple(v * e for v in warm))
        xx += 2.0
    stock(b, k, r, name, x0, x1, D, e, warm)
    sign = M.sign_letters("sign " + name, glow, k.sign_light)
    size = min(0.62, 1.45 * (x1 - x0 - 1.2) / len(name))
    text(name, size, sign, *place((x0 + x1) / 2, -0.10, (2.95 + h) / 2 - 0.02), coll, FONTS + font)
    if r.random() < 0.6:           # awning
        n = 10; dpt, zt, zb = 1.15, 2.92, 2.42
        a, c = x0 + 0.35, x1 - 0.35
        stripe = r.random() < 0.5
        for i in range(n * 2):
            xa, xc = a + (c - a) * i / (2 * n), a + (c - a) * (i + 1) / (2 * n)
            col = tuple(min(0.7, v * 2.2 + 0.02) for v in board) if (i % 2 or not stripe) else (0.5, 0.47, 0.42)
            b.poly([(xa, -0.06, zt), (xc, -0.06, zt), (xc, -dpt, zb), (xa, -dpt, zb)], k.tint, col)
            b.poly([(xa, -dpt, zb), (xc, -dpt, zb), (xc, -dpt, zb - 0.2), (xa, -dpt, zb - 0.2)], k.tint, col)


MUTED = [(.42, .36, .27), (.30, .06, .04), (.05, .10, .16), (.45, .40, .32), (.10, .17, .09), (.40, .24, .06), (.16, .15, .14), (.50, .48, .44), (.20, .09, .05)]


def stock(b, k, r, name, x0, x1, D, e, warm):
    """What each kind of shop has inside."""
    t = k.tint
    if name == "LAUNDROMAT":                  # a wall of machines, a folding table
        for row, z in ((0, .1), (1, 1.05)):
            x = x0 + .5
            while x < x1 - 1.2:
                b.box(x, x + .82, 2.9, 3.6, z, z + .9, t, (.52, .53, .54))
                b.lathe([(.27, 0), (.27, -.05), (.21, -.05), (.20, 0)], (x + .41, 2.9, z + .42), "y", k.metal, 24)
                b.lathe([(.20, -.012), (.001, -.012)], (x + .41, 2.9, z + .42), "y", t, 24)
                b.box(x + .08, x + .74, 2.89, 2.9, z + .74, z + .85, t, (.05, .09, .16))
                x += .86
        b.box(x0 + 1.5, x1 - 2.2, 1.3, 1.9, .82, .87, t, (.45, .42, .36))
        for x in (x0 + 1.6, x1 - 2.4): b.box(x, x + .08, 1.35, 1.85, 0, .82, k.metal)
    elif name in ("ORBIT COFFEE", "NOODLE HOUSE", "GOLDEN WOK"):      # tables, pendants, counter
        x = x0 + 1.1
        while x < x1 - 1.0:
            for y in (1.0, 2.4):
                b.lathe([(.001, .74), (.36, .74), (.36, .70), (.03, .69), (.03, .04), (.22, .02), (.22, 0)], (x, y, 0), "z", t, 20)
                for q in range(1, 6 * 20 + 1): b.c[-q] = (.16, .085, .04)
                for sx in (-.55, .55):
                    b.box(x + sx - .19, x + sx + .19, y - .19, y + .19, .43, .47, t, (.05, .035, .025))
                    b.box(x + sx * 1.32 - .02, x + sx * 1.32 + .02, y - .19, y + .19, .47, .92, t, (.05, .035, .025))
                    for lx in (-.17, .17): b.box(x + sx + lx - .015, x + sx + lx + .015, y - .17, y - .14, 0, .43, t, (.03, .03, .03))
                b.tube((x, y, 2.15), (x, y, 2.94), .008, k.iron, n=4)
                b.lathe([(.03, .24), (.16, .02), (.17, 0)], (x, y, 1.95), "z", k.iron, 16)
                b.lathe([(.001, -.05), (.06, -.02), (.05, .04), (.001, .06)], (x, y, 1.99), "z", k.glow, 10)
                for q in range(1, 31): b.c[-q] = tuple(2.2 * e * v for v in (1.0, .62, .30))
            x += 1.9
        b.box(x0 + .8, x1 - 1.4, 3.9, 4.4, 0, 1.1, t, (.12, .06, .03)); b.box(x0 + .75, x1 - 1.35, 3.85, 4.45, 1.1, 1.15, t, (.4, .36, .30))
        for i in range(3):                    # menu boards
            xx = x0 + 1.2 + i * 1.6
            if xx + 1.3 < x1: b.box(xx, xx + 1.3, D - .06, D - .02, 1.75, 2.55, t, (.03, .03, .03)); [b.box(xx + .1, xx + 1.0 - .1 * (q % 3), D - .07, D - .06, 1.85 + q * .1, 1.88 + q * .1, t, (.5, .47, .4)) for q in range(6)]
    else:                                      # shelves
        books = "BOOKS" in name
        for yy in (1.7, 3.2, D - .5):
            xx = x0 + .6
            while xx < x1 - 1.1:
                if r.random() < .8:
                    b.box(xx - .02, xx + 1.02, yy + .36, yy + .40, 0, 2.0, t, (.16, .10, .06))
                    for zz in (.15, .52, .89, 1.26, 1.63):
                        b.box(xx, xx + 1.0, yy, yy + .38, zz - .03, zz, t, (.22, .15, .09) if books else (.40, .40, .38))
                        px = xx + .02
                        while px < xx + .92:
                            base = r.choice(MUTED); n = 1 if books else r.randint(2, 5)
                            w, h = (r.uniform(.022, .05), r.uniform(.20, .30)) if books else (r.uniform(.06, .11), r.uniform(.12, .27))
                            for _ in range(n):         # facings of the same product
                                if px + w > xx + .98: break
                                g = r.uniform(.75, 1.15)
                                b.box(px, px + w, yy + .03, yy + .28, zz, zz + h, t, tuple(v * g for v in base))
                                px += w + (.003 if books else .012)
                            if r.random() < .12: px += .12
                xx += 1.3


def fire_escape(b, k, x0, x1, floors, z_of):
    iron = k.iron
    d = 1.05
    for i, z in enumerate(z_of):
        zf = z - 0.12
        for j in range(12):          # slatted platform
            yy = -0.05 - j * (d - 0.05) / 11
            b.box(x0, x1, yy - 0.025, yy + 0.01, zf, zf + 0.03, iron)
        b.box(x0, x1, -d - .02, -d + .02, zf - 0.05, zf + 0.04, iron)
        for xx in (x0, x1):
            b.box(xx - 0.02, xx + 0.02, -d, 0, zf - 0.05, zf + 0.04, iron)
            b.tube((xx, -d, zf), (xx, 0, zf - 0.8), 0.018, iron, n=6)
            b.box(xx - .015, xx + .015, -d, 0, zf + 0.92, zf + 0.96, iron)
        b.box(x0, x1, -d - .015, -d + .015, zf + 0.92, zf + 0.96, iron)
        b.box(x0, x1, -d - .012, -d + .012, zf + 0.48, zf + 0.50, iron)
        n = int((x1 - x0) / 0.13)
        for j in range(n + 1):
            xx = x0 + (x1 - x0) * j / n
            b.box(xx - 0.008, xx + 0.008, -d - .008, -d + .008, zf, zf + 0.94, iron)
        if i + 1 < len(z_of):        # stair up to the next one
            z2 = z_of[i + 1] - 0.12
            a, c = (x0 + 0.5, x1 - 0.7) if i % 2 == 0 else (x1 - 0.5, x0 + 0.7)
            for yy in (-0.42, -0.90):
                b.tube((a, yy, zf), (c, yy, z2), 0.022, iron, n=6)
            for j in range(1, 11):
                t = j / 11
                xx, zz = a + (c - a) * t, zf + (z2 - zf) * t
                b.box(xx - 0.1, xx + 0.1, -0.9, -0.42, zz - 0.01, zz + 0.01, iron)
    # drop ladder
    zf = z_of[0] - 0.12
    for xx in (x1 - 0.5, x1 - 0.1):
        b.tube((xx, -d + .1, zf - 1.6), (xx, -d + .1, zf + 0.9), 0.018, iron, n=6)
    for j in range(8):
        b.tube((x1 - 0.5, -d + .1, zf - 1.5 + j * .3), (x1 - .1, -d + .1, zf - 1.5 + j * .3), 0.012, iron, n=5)


def building(idx, seed, k, width, floors, xf, place, coll, shop=None, escapes=True, detail=True, dim=1.0):
    b = Builder(f"building {idx:02d}", xf)
    r = random.Random(f"{seed}-{idx}")            # each building has its own stream: neighbours never affect it
    wall = k.walls[idx % len(k.walls)]
    trim = k.trim[0] if r.random() < 0.65 else k.trim[1]
    frame = r.choice(k.frame)
    g, fh, depth = 3.9, r.uniform(3.1, 3.5), 12.0
    H = g + floors * fh + 0.9
    if shop:
        shopfront(b, k, r, 0, width, g, shop, coll, place, dim)
    else:
        b.box(0, width, 0, 0.5, 0, g, k.trim[1])
        for i in range(int(width // 3)):
            xx = 0.8 + i * 3
            window(b, k, r, xx, xx + 1.6, 0.9, 3.1, frame, -0.03, False)
    bays = max(2, round(width / r.uniform(2.0, 2.6)))
    pitch = width / bays
    ww = min(1.25, pitch * 0.55)
    wh = 1.85
    T = 0.36
    # piers and spandrels leave real holes for the windows
    edges = [0.0]
    for i in range(bays):
        c = (i + 0.5) * pitch
        edges += [c - ww / 2, c + ww / 2]
    edges.append(width)
    for i in range(0, len(edges), 2):
        b.box(edges[i], edges[i + 1], 0, T, g, H, wall)
    z_of = []
    ac = M.simple
    for fl in range(floors):
        z0 = g + fl * fh + 0.75
        z_of.append(z0 - 0.35)
        for i in range(bays):
            a, c = edges[2 * i + 1], edges[2 * i + 2]
            zlow = g if fl == 0 else z0 - fh + wh
            b.box(a, c, 0, T, zlow, z0, wall)
            if fl == floors - 1:
                b.box(a, c, 0, T, z0 + wh, H, wall)
            window(b, k, r, a, c, z0, z0 + wh, frame, detail=detail)
            b.box(a - 0.10, c + 0.10, -0.09, 0.1, z0 - 0.11, z0, trim)
            b.box(a - 0.12, c + 0.12, -0.045, 0.05, z0 + wh, z0 + wh + 0.22, trim)
            if detail and r.random() < 0.16:       # window air conditioner
                m = (a + c) / 2
                b.box(m - .32, m + .32, -0.33, 0.2, z0, z0 + .42, k.tint, (0.36, 0.35, 0.32))
                for q in range(6):
                    b.box(m - .28, m + .28, -0.345, -0.33, z0 + .06 + q * .055, z0 + .08 + q * .055, k.tint, (0.05, 0.05, 0.05))
    b.box(0, width, -0.07, 0.05, g + 0.12, g + 0.34, trim)
    # cornice with brackets
    b.box(-0.02, width + .02, -0.45, T, H - 0.28, H, trim)
    b.box(0, width, -0.25, T, H - 0.55, H - 0.28, trim)
    n = int(width / 0.55)
    for i in range(n + 1):
        xx = i * (width - 0.14) / n
        b.box(xx, xx + 0.14, -0.40, 0, H - 0.55, H - 0.28, trim)
    # body, roof, side walls
    b.box(0, 0.05, 0.05, depth, 0, H - .3, wall); b.box(width - 0.05, width, 0.05, depth, 0, H - .3, wall)
    b.box(0, width, depth - .05, depth, 0, H - .3, wall); b.box(0, width, 0.3, depth, H - .35, H - .3, k.trim[1])
    if escapes and floors >= 3 and bays >= 3 and r.random() < 0.7:
        s = r.randrange(0, bays - 1)
        fire_escape(b, k, edges[2 * s + 1] - 0.25, edges[2 * s + 4] + 0.25, floors, z_of)
    b.build(coll)
    return H
