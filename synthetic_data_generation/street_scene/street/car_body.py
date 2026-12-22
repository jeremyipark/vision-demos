"""Car bodies from side-view curves. Each body is a dense surface; windows, wheel arches, lamps and panel gaps are cut
in the shader from exact coordinates, so their edges stay sharp at any distance."""
import math
import bpy
import numpy as np
from . import materials as M

def pchip(pts):
    x, y = np.array(pts, float).T; h = np.diff(x); d = np.diff(y) / h; m = np.zeros_like(y); m[0], m[-1] = d[0], d[-1]
    for i in range(1, len(x) - 1):
        if d[i - 1] * d[i] > 0:
            a, b = 2 * h[i] + h[i - 1], h[i] + 2 * h[i - 1]; m[i] = (a + b) / (a / d[i - 1] + b / d[i])
    def f(q):
        q = np.clip(q, x[0], x[-1]); i = np.clip(np.searchsorted(x, q) - 1, 0, len(x) - 2); t = (q - x[i]) / h[i]
        return (2*t**3-3*t**2+1)*y[i] + (t**3-2*t**2+t)*h[i]*m[i] + (-2*t**3+3*t**2)*y[i+1] + (t**3-t**2)*h[i]*m[i+1]
    return f

# top = centre-line silhouette, belt = shoulder line, w = half width, bot = underside. x: rear -> front, metres.
SPECS = {
    "sedan": dict(L=2.36, ax=(1.42, -1.40), r=.335,
        top=[(-2.36,.99),(-2.2,1.05),(-1.90,1.085),(-1.72,1.115),(-1.35,1.255),(-.95,1.385),(-.5,1.445),(0,1.455),(.32,1.425),(.55,1.355),(.9,1.18),(1.18,1.035),(1.3,1.005),(1.7,.955),(2.05,.875),(2.25,.80),(2.36,.75)],
        belt=[(-2.36,.90),(-1.9,.965),(-1.2,.965),(0,.935),(1.1,.90),(1.7,.865),(2.1,.79),(2.36,.67)],
        w=[(-2.36,.82),(-2.0,.885),(-1.4,.915),(0,.905),(1.4,.915),(1.95,.89),(2.36,.81)],
        glass=(-1.50, 1.02), slant=.75, pillars=(-.30, -1.12), wind=(.50, 1.20), back=(-1.74, -1.02), doors=(.98, -.28, -1.18), lamp=(.635, .735), tail=(.76, .90)),
    "suv": dict(L=2.36, ax=(1.42, -1.38), r=.375,
        top=[(-2.36,1.12),(-2.30,1.25),(-2.18,1.44),(-2.0,1.62),(-1.8,1.685),(-1.0,1.735),(0,1.735),(.35,1.69),(.60,1.60),(.95,1.38),(1.24,1.20),(1.36,1.165),(1.75,1.12),(2.1,1.04),(2.28,.96),(2.36,.90)],
        belt=[(-2.36,1.04),(-1.9,1.10),(-1.0,1.08),(0,1.055),(1.1,1.03),(1.8,1.0),(2.15,.92),(2.36,.80)],
        w=[(-2.36,.86),(-2.0,.92),(-1.4,.95),(0,.935),(1.4,.95),(1.95,.925),(2.36,.85)],
        glass=(-2.02, 1.06), slant=.35, pillars=(-.30, -1.18), wind=(.55, 1.26), back=(-2.31, -2.03), doors=(1.0, -.28, -1.16), lamp=(.78, .885), tail=(.88, 1.10)),
}


def surface(sp):
    L = sp["L"]; top, belt, wid = (pchip(sp[k]) for k in ("top", "belt", "w"))
    D = .20                                             # depth of the rounded nose and tail
    e = D * (1 - np.cos(np.linspace(0, math.pi / 2, 22)))
    xs = np.concatenate([-L + e, np.linspace(-L + D, L - D, 190)[1:-1], (L - e)[::-1]])
    nl, nt = 34, 40
    V, A = [], []
    for x in xs:
        d = min(x + L, L - x)
        s = (1 - (1 - min(1, d / D)) ** 3.4) ** (1 / 3.4) if d < D else 1.0
        s = max(s, .02)
        zt, zb, W = float(top(x)), float(belt(x)), float(wid(x)); h = zt - zb
        z0 = .215 + .09 * max(0, (abs(x) - 1.75) / .6) ** 1.5 + (.05 if sp["r"] > .36 else 0)
        c = np.clip((h - .13) / .28, 0, 1); c = c * c * (3 - 2 * c)
        half = []
        for i in range(nl):                             # flank: rocker tuck, soft hollow, crisp shoulder
            t = i / (nl - 1); z = z0 + (zb - z0) * t
            y = W * (1 - .085 * (1 - t) ** 4 - .012 * math.exp(-((t - .52) / .16) ** 2) + .006 * math.exp(-((t - .80) / .05) ** 2) - .035 * max(0, (t - .86) / .14) ** 2)
            for a in sp["ax"]:                          # flared arches
                r = math.hypot(x - a, z - sp["r"]); y += .020 * math.exp(-((r - sp["r"] - .07) / .055) ** 2) * (z > .2)
            half.append((y, z))
        ys = half[-1][0]
        n = 2.5 + 2.3 * c
        for i in range(1, nt + 1):                      # roof or bonnet: superellipse, sides leaning in over the cabin
            q = i / nt * math.pi / 2; t = math.sin(q) ** (2 / n)
            half.append((ys * max(0, math.cos(q)) ** (2 / n) * (1 - .245 * c * t) - .012 * c * (i < 3), zb + h * t))
        zc = .50 if sp["r"] < .36 else .62
        ring = [(0, z0)] + [(f * half[0][0], z0) for f in (.35, .7, .93)] + half
        full = ring + [(-y, z) for y, z in ring[-2:0:-1]]
        for y, z in full:
            y2, z2 = y * (.55 + .45 * s) if s < 1 else y, zc + (z - zc) * s
            bow = (y2 / W) ** 2 * (.17 * max(0, (x - 1.2) / 1.16) ** 2 if x > 0 else -.10 * max(0, (-x - 1.4) / .96) ** 2)
            V.append((x - bow, y2 * (1 if s < 1 else 1), z2)); A.append((x, z2 - zt, z2 - zb))
    m = len(full); F = [(i * m + j, i * m + (j + 1) % m, (i + 1) * m + (j + 1) % m, (i + 1) * m + j) for i in range(len(xs) - 1) for j in range(m)]
    F += [tuple(range(m))[::-1], tuple(range((len(xs) - 1) * m, len(xs) * m))]
    return V, F, np.array(A, np.float32)


def shader(sp, color, lights, taxi):
    m = M.Mat("car body"); p = m.obj(); s = m.n("SeparateXYZ", {0: p}, out=None); x, y0, z = s.outputs; y = m.math("ABSOLUTE", y0)
    at = m.n("SeparateXYZ", {0: m.n("Attribute", attribute_name="station", out=1)}, out=None); sx, zt, zb = at.outputs
    ma = m.math
    AND = lambda *k: _f(m, "MULTIPLY", k); OR = lambda *k: _f(m, "MAXIMUM", k)
    gt = lambda a, b: ma("GREATER_THAN", a, b); lt = lambda a, b: ma("LESS_THAN", a, b)
    near = lambda a, v, w: lt(ma("ABSOLUTE", ma("SUBTRACT", a, v)), w)
    btw = lambda a, lo, hi: AND(gt(a, lo), lt(a, hi))
    NOT = lambda a: ma("SUBTRACT", 1.0, a)
    g0, g1 = sp["glass"]; w0, w1 = sp["wind"]; b0, b1 = sp["back"]; L, r = sp["L"], sp["r"]
    side = gt(y, .52)
    lean = ma("SUBTRACT", sx, ma("MULTIPLY", zb, sp["slant"]))                  # slanted rear edge of the side glass
    def sidewin(g): return AND(side, gt(zb, .022 - g), lt(zt, -.088 + g), gt(lean, g0 - g), lt(sx, g1 + g))
    y2 = ma("MULTIPLY", y, y)
    fx, bx = ma("ADD", sx, ma("MULTIPLY", y2, .10)), ma("SUBTRACT", sx, ma("MULTIPLY", y2, .10))
    def screen(a, c, lo, hi, g): return AND(btw(a, lo - g, hi + g), gt(zt, c - g))
    def ends(g): return OR(screen(fx, -.050, w0, w1, g), screen(bx, -.050, b0, b1, g))
    glass0 = OR(sidewin(0.0), ends(0.0)); rim = AND(OR(sidewin(.016), ends(.020)), NOT(glass0))
    posts = AND(sidewin(0.0), OR(near(sx, sp["pillars"][0], .042), near(sx, sp["pillars"][1], .020)))
    glass = AND(glass0, NOT(posts))
    chrome_line = AND(side, btw(zb, .001, .010), gt(lean, g0 - .01), lt(sx, g1 + .02))
    arch = [ma("SQRT", ma("ADD", ma("POWER", ma("ABSOLUTE", ma("SUBTRACT", x, a)), 2.0), ma("POWER", ma("ABSOLUTE", ma("SUBTRACT", z, r)), 2.0))) for a in sp["ax"]]
    hole = AND(gt(y, .45), OR(*[lt(q, r + .050) for q in arch])); lip = AND(gt(y, .45), OR(*[lt(q, r + (.085 if r > .36 else .058)) for q in arch]))
    # panel gaps
    d0, d1, d2 = sp["doors"]; bot = .36 if r < .36 else .44
    gaps = OR(AND(side, OR(near(sx, d0, .0035), near(sx, d1, .0035), AND(near(sx, d2, .0035), gt(z, r + .42))), gt(z, bot), lt(zb, .012)), AND(side, near(z, bot, .0035), btw(sx, d2 + .2, d0)),
              AND(near(ma("ADD", y, ma("MULTIPLY", sx, .06)), .80, .0035), btw(sx, w1 + .03, L - .20), gt(zb, -.03)), AND(near(sx, L - .19, .0035), lt(y, .70), gt(zb, .0)),
              AND(near(y, .68, .0035), lt(sx, b0 if r < .36 else -2.2), gt(z, .66)), AND(near(z, .655, .0035), lt(x, -2.05), lt(y, .68)),
              AND(near(z, sp["lamp"][0] - .045, .003), gt(sx, 1.95), gt(y, .45)), AND(near(z, sp["tail"][0] - .05, .003), lt(sx, -1.95), gt(y, .68)))
    # lamps: slim units that wrap round the corners
    l0, l1 = sp["lamp"]; t0, t1 = sp["tail"]
    sl = ma("SUBTRACT", z, ma("MULTIPLY", ma("SUBTRACT", y, .40), .10))
    head = AND(gt(sx, 1.93), gt(y, .40), btw(sl, l0, l1 - .02)); mid = (l0 + l1) / 2 - .01
    beam = AND(head, OR(*[lt(ma("ADD", ma("POWER", ma("ABSOLUTE", ma("SUBTRACT", y, c)), 2.0), ma("POWER", ma("ABSOLUTE", ma("SUBTRACT", sl, mid)), 2.0)), .030 ** 2) for c in (.52, .62)]))
    drl = AND(head, lt(sl, l0 + .014))
    tail = AND(lt(sx, -2.02), gt(y, .36), btw(z, t0, t1)); hot = AND(tail, OR(near(z, t0 + .022, .008), near(z, t1 - .022, .008), near(y, .385, .008)))
    rev = AND(tail, btw(y, .42, .50), near(z, (t0 + t1) / 2, .018))
    bar = AND(lt(sx, -2.1), lt(y, .36), near(z, (t0 + t1) / 2, .006))
    # grille, lower intake, bumper plastics
    gz = l0 - .04
    grille = AND(gt(sx, 2.1), lt(y, .37), btw(z, gz - .11, l1 - .035)); intake = AND(gt(sx, 2.0), lt(y, .60), btw(z, .335, .43)); fog = AND(gt(sx, 1.95), btw(y, .64, .78), btw(z, .36, .45))
    slats = AND(grille, gt(ma("SINE", ma("MULTIPLY", z, 260.0)), .55)); frame = AND(gt(sx, 2.1), lt(y, .385), btw(z, gz - .122, l1 - .023), NOT(grille))
    low = OR(lt(z, .275 if r < .36 else .40), AND(lt(sx, -1.9), lt(z, .43 if r < .36 else .56), lt(y, .74)))
    if r > .36: low = OR(low, AND(lip, NOT(hole)))
    fuel = AND(gt(y0, .6), near(ma("SQRT", ma("ADD", ma("POWER", ma("ABSOLUTE", ma("ADD", sx, 1.72)), 2.0), ma("POWER", ma("ABSOLUTE", ma("SUBTRACT", z, sp["belt"][1][1] - .14)), 2.0))), .075, .003))
    gaps = OR(gaps, fuel); plastic = OR(grille, intake, fog, low, rim, posts)
    # paint: flakes under clear coat, road film low down
    film = ma("MULTIPLY", m.ramp(z, .72, .25), m.ramp(m.noise(p, 6, 6), .35, .8, .08, .42))
    lw = m.n("LayerWeight", {"Blend": .35}, out=1)
    col = m.mix(lw, color, tuple(v * .45 for v in color)); col = m.mix(film, col, (.05, .046, .04))
    if taxi:
        chk = m.n("TexChecker", {"Vector": m.n("CombineXYZ", {0: x, 1: z, 2: .3}), "Color1": (.015,) * 3, "Color2": (.7,) * 3, "Scale": 14.0})
        col = m.mix(AND(side, btw(z, .714, .786), btw(sx, d2, d0)), col, chk)
    for mask, c in ((plastic, (.011,) * 3), (OR(slats, frame, chrome_line), (.55, .55, .57)), (tail, (.17, .003, .003)), (head, (.10, .105, .115)), (beam, (.8, .8, .8)), (gaps, (.002,) * 3)): col = m.mix(mask, col, c)
    shiny = OR(slats, frame, chrome_line, beam)
    metal = ma("MAXIMUM", shiny, ma("MULTIPLY", NOT(OR(plastic, tail, head, gaps)), .0 if taxi else .35))
    rough = ma("ADD", ma("ADD", .30, ma("MULTIPLY", film, .5)), ma("SUBTRACT", ma("MULTIPLY", OR(low, intake, fog), .30), ma("MULTIPLY", OR(posts, rim, tail, head, shiny), .20)))
    e = m.mix(tail, (0, 0, 0), (1, .012, .008)); e = m.mix(OR(beam, drl), e, (1, .94, .85)); e = m.mix(bar, e, (1, .012, .008))
    tl = .6 * lights ** 1.7                 # tail lights: barely lit by day, softer at night
    es = _f(m, "ADD", (ma("MULTIPLY", tail, .5 * lights), ma("MULTIPLY", hot, 9.0 * tl), ma("MULTIPLY", bar, 5.0 * tl), ma("MULTIPLY", beam, 90.0 * lights), ma("MULTIPLY", drl, 14.0 * max(lights, .25))))
    coat = NOT(OR(low, intake, fog, grille, gaps, rim))
    peel = m.bump(m.noise(p, 55, 2), .010, .004); nrm = m.bump(NOT(gaps), .6, .004, peel)
    paint = m.pbr(color=col, rough=rough, metal=metal, coat=coat, coat_rough=.02, emit=e, emit_s=es, normal=nrm)
    dark = m.n("BsdfDiffuse", {"Color": (.016, .016, .018)})
    body = m.n("MixShader", {0: m.n("NewGeometry", out="Backfacing"), 1: paint, 2: dark})
    gl = m.n("MixShader", {0: ma("ADD", m.n("Fresnel", {"IOR": 1.55}), .03, clamp=True), 1: m.n("BsdfTransparent", {"Color": (.36, .38, .38)}), 2: m.n("BsdfAnisotropic", {"Color": (1, 1, 1), "Roughness": .0})})
    out = m.n("MixShader", {0: glass, 1: body, 2: gl}); out = m.n("MixShader", {0: hole, 1: out, 2: m.n("BsdfTransparent")})
    return m.done(out)


def _f(m, op, k):
    r = k[0]
    for q in k[1:]: r = m.math(op, r, q)
    return r


def body(kind, color, lights, taxi, coll):
    sp = SPECS[kind]; V, F, A = surface(sp)
    me = bpy.data.meshes.new("body"); me.from_pydata(V, [], F); me.update()
    at = me.attributes.new("station", "FLOAT_VECTOR", "POINT"); at.data.foreach_set("vector", A.ravel())
    me.polygons.foreach_set("use_smooth", [True] * len(F))
    import bmesh
    bm = bmesh.new(); bm.from_mesh(me); bmesh.ops.recalc_face_normals(bm, faces=bm.faces); bm.to_mesh(me); bm.free()
    me.materials.append(shader(sp, color, lights, taxi))
    o = bpy.data.objects.new("body", me); coll.objects.link(o)
    return o, sp
