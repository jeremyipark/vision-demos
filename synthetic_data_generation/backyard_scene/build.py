"""Build the yard from scene.json. Used by render.py; run it alone to write data/backyard.blend for the Blender editor.

The camera sits under the eave of a house in the North Carolina Piedmont and never moves. x is right, y is away from the house.
"""
import math, pathlib, sys
import bpy
import numpy as np
from mathutils import Vector

HERE = pathlib.Path(__file__).parent
sys.path.insert(0, str(HERE))
from build_config import load_config
from yard import materials as M, plants as G
from yard.deer import Doe
from yard.gait import Performance
from yard.mesh import collection, mesh, obj, scatter, tubes

SPREAD = 27                                                 # planting covers the view of a lens this wide, so zooming in keeps the same yard
EDGE = 17.5                                                 # the lawn ends and the wood begins, metres from the house


def ground(x, y):
    """Gentle rolls, and a slight rise toward the trees."""
    x, y = np.asarray(x, float), np.asarray(y, float); up = np.clip(y - 9, 0, None)
    return .055 * np.sin(.33 * x + .8) * np.sin(.27 * y) + .03 * np.sin(.8 * x + .5 * y) + .0035 * up ** 1.7


def sun_dir(cfg):
    a, e = math.radians(cfg["sun"]["azimuth_deg"]), math.radians(cfg["sun"]["elevation_deg"]); return Vector((math.cos(e) * math.cos(a), math.cos(e) * math.sin(a), math.sin(e)))


def light(cfg):
    sc = bpy.context.scene; d = sun_dir(cfg); l = bpy.data.lights.new("sun", "SUN"); l.energy, l.angle, l.color = 5.2, math.radians(.6), (1, .90, .74); o = bpy.data.objects.new("sun", l); o.rotation_euler = d.to_track_quat("Z", "Y").to_euler(); sc.collection.objects.link(o)
    w = bpy.data.worlds.new("sky"); sc.world = w; w.use_nodes = True; nt = w.node_tree; nt.nodes.clear()
    class W(M.Mat):
        def __init__(s): s.nt = nt; s.out = nt.nodes.new("ShaderNodeOutputWorld")
    m = W(); p = m.n("TexCoord", out="Generated"); x, y, z = (m.n("SeparateXYZ", {0: p}, out=i) for i in range(3)); zz = m.math("MAXIMUM", z, .08)
    c = m.mix(m.ramp(z, 0, .6), (.62, .74, .92), (.16, .32, .70)); q = m.n("CombineXYZ", {0: m.math("DIVIDE", x, zz), 1: m.math("DIVIDE", y, zz), 2: 2.0}); c = m.mix(m.ramp(m.noise(q, .7, 8, .6), .50, .72, 0, .85), c, (1.15, 1.15, 1.15))
    nt.links.new(m.n("Background", {"Color": c, "Strength": 1.35}), m.out.inputs[0])


def plant(name, parts, mats):
    """(wood, leaves[, flowers]) -> meshes"""
    out = []
    for i, (p, mt) in enumerate(zip(parts, mats)):
        if p is None: continue
        v, f, c = p; out.append(mesh(f"{name} {i}", v, f, mt, uv=c if c.shape[1] == 2 else None, tint=c if c.shape[1] == 3 else None, smooth=c.shape[1] == 2))
    return out


def terrain(coll):
    x, y = np.meshgrid(np.linspace(-70, 70, 281), np.concatenate([np.linspace(-15, 30, 181), np.linspace(31, 110, 60)]), indexing="xy"); v = np.stack([x.ravel(), y.ravel(), ground(x, y).ravel()], 1); a, b = x.shape; i, j = np.meshgrid(np.arange(a - 1), np.arange(b - 1), indexing="ij"); q = i * b + j
    obj(mesh("ground", v, np.stack([q, q + 1, q + b + 1, q + b], -1).reshape(-1, 4), M.soil(EDGE)), coll)


wavy = lambda x: EDGE + .9 * np.sin(.45 * x + 1) + .5 * np.sin(1.1 * x)
flat = lambda x, y, r: np.stack([-0 * x + np.arctan2(ground(x, y + .3) - ground(x, y - .3), .6), -np.arctan2(ground(x + .3, y) - ground(x - .3, y), .6), r], 1)
def in_view(x, y, lens, pad=1.6): return np.abs(x) < y * (18 / lens) + pad


def lawn(cfg, coll, g):
    lens = SPREAD; mat = M.grass(); s = .5; X, Y = np.meshgrid(np.arange(-20, 20, s), np.arange(2.2, 21, s)); x, y = X.ravel(), Y.ravel(); k = in_view(x, y, lens) & (y < wavy(x) + .3)
    for bx, by, br in BEDS: k &= np.hypot(x - bx, (y - by)) > br + .12
    x, y = x[k], y[k]; tiles = [[mesh(f"grass {i}", *(lambda t: (t[0], t[1]))(G.lawn(i, s, 1500)), mat, tint=G.lawn(i, s, 1500)[2])] for i in range(8)]; n = len(x)
    # breeze: whole half-metre tiles lean by a degree or two, which reads as blades moving
    scatter("lawn", tiles, np.stack([x, y, ground(x, y)], 1), flat(x, y, g.integers(0, 4, n) * math.pi / 2), g.uniform(.97, 1.12, n), g.integers(0, 8, n), coll, .10 * cfg["breeze"])
    lf = M.leaf("clover", .3, .6); r = 60; x, y = g.uniform(-9, 9, r), g.uniform(4, 16, r); k = in_view(x, y, lens); x, y = x[k], y[k]; cl = [plant(f"clover {i}", [G.clover(i)], [lf]) for i in range(4)]; scatter("clover", cl, np.stack([x, y, ground(x, y)], 1), flat(x, y, g.uniform(0, 6, len(x))), np.ones(len(x)), g.integers(0, 4, len(x)), coll)


BEDS = [(-5.6, 13.2, 1.35), (6.6, 12.6, 1.55)]              # mulch rings: crape myrtle on the left, pines and azaleas on the right


def beds(coll, g, leaf, petal, smooth, cfg):
    mulch = M.simple("mulch", (.070, .032, .018), .9, .5, 9, 1.0); br = cfg["breeze"]
    for x0, y0, R in BEDS:
        a, r = np.meshgrid(np.linspace(0, 2 * np.pi, 49), np.linspace(0, 1, 9), indexing="ij"); wob = 1 + .06 * np.sin(3 * a + x0); x, y = x0 + R * r * wob * np.cos(a), y0 + R * r * wob * np.sin(a); z = ground(x, y) + .07 * (1 - r ** 4) + .012; i, j = np.meshgrid(np.arange(48), np.arange(8), indexing="ij"); q = i * 9 + j
        obj(mesh("mulch", np.stack([x, y, z], -1).reshape(-1, 3), np.stack([q, q + 1, q + 10, q + 9], -1).reshape(-1, 4), mulch), coll)
        n = 2600; b, c = g.uniform(0, 6.28, n), R * np.sqrt(g.random(n)) * .99; x, y = x0 + c * np.cos(b), y0 + c * np.sin(b); d = np.c_[g.normal(0, 1, (n, 2)), g.normal(0, .25, n)]; v, f, t = G.blades(np.stack([x, y, ground(x, y) + .09 - .06 * (c / R) ** 4], 1), d, np.array([0, 0, 1.]) + g.normal(0, .4, (n, 3)), g.uniform(.03, .08, n), .25, np.array([.105, .046, .024]) * g.uniform(.4, 1.6, (n, 1)), .1, 0); obj(mesh("mulch chips", v, f, leaf["dry"], tint=t, smooth=False), coll)
    def one(name, parts, x, y, s=1.0): scatter(name, [plant(name, parts, (smooth, leaf["green"], petal))], [(x, y, float(ground(x, y)) + .05)], [(0, 0, g.uniform(0, 6))], [s], [0], coll, .05 * br)
    one("crape myrtle", G.crape_myrtle(5), *BEDS[0][:2])
    for i, (x, y, s, c) in enumerate([(5.55, 11.9, .95, (.70, .10, .26)), (6.5, 11.45, .8, (.72, .60, .62)), (7.5, 12.0, 1.0, (.70, .10, .26)), (-6.5, 12.6, .62, (.72, .60, .62)), (-4.8, 12.5, .55, (.70, .10, .26))]): one(f"azalea {i}", G.shrub(20 + i, bloom=c, blooms=[90, 120, 70, 90, 80][i]), x, y, s)


def woods(cfg, coll, g, leaf, barks):
    lens, br = SPREAD, cfg["breeze"]; B = lambda n, k, mt="green", **q: plant(n, G.broadleaf(**q), (barks[k], leaf[mt]))
    hard = [B("oak a", "oak", seed=1, H=16, r=.24, crown=3.6), B("oak b", "oak", seed=2, H=18, r=.27, crown=5.5, limbs=28, reach=(2.6, 4.8)), B("maple", "oak", seed=3, H=14, r=.17, crown=2.6, limbs=28, reach=(1.9, 3.4), kind="maple", leaf=.115), B("sweetgum", "oak", seed=4, H=15, r=.16, crown=3.0, limbs=30, reach=(1.7, 3.0), kind="maple", leaf=.11)]
    small = [B("dogwood", "smooth", seed=11, H=4.6, r=.05, crown=.9, limbs=20, reach=(1.1, 2.0), twigs=8, shoots=5, leaves=11, leaf=.095, kind="maple", lean=.05), B("sapling", "smooth", seed=12, H=6.5, r=.06, crown=1.2, limbs=24, reach=(1.2, 2.2), twigs=8, shoots=5, leaves=11, leaf=.10, kind="oak", lean=.04), B("holly", "smooth", seed=13, H=3.6, r=.05, crown=.25, limbs=30, reach=(.7, 1.2), twigs=8, shoots=5, leaves=13, leaf=.065, kind="holly", lean=.03), B("beech", "smooth", seed=14, H=5.5, r=.05, crown=.6, limbs=24, reach=(1.2, 2.1), twigs=9, shoots=5, leaves=12, leaf=.085, kind="maple", lean=.04)]
    pines = [plant(f"pine {i}", G.pine(30 + i, 21 + i, .17 + .02 * i), (barks["pine"], leaf["green"])) for i in range(3)]
    def put(name, sets, n, y0, y1, gap, lo, hi, sway, p=None, taken=[], sink=0.0):
        P, ix = [], []; tries = 0
        while len(P) < n and tries < n * 60:
            tries += 1; y = y0 + (y1 - y0) * g.random() ** 1.35; x = g.uniform(-1, 1) * (y * 18 / lens + 5); y += wavy(x) - EDGE
            if any((x - a) ** 2 + (y - b) ** 2 < gap ** 2 for a, b in P) or any((x - a) ** 2 + (y - b) ** 2 < .7 for a, b in taken): continue
            P.append((x, y)); ix.append(g.choice(len(sets), p=p))
        P = np.array(P); taken.extend(map(tuple, P)); m = len(P); scatter(name, sets, np.c_[P, ground(P[:, 0], P[:, 1]) - .05 - sink], np.c_[np.zeros((m, 2)), g.uniform(0, 6.28, m)], g.uniform(lo, hi, m), ix, coll, sway * br)
    put("pines", pines, 26, EDGE + .8, 46, 2.2, .85, 1.15, .012); put("hardwoods", hard, 80, EDGE + 1.8, 60, 2.5, .85, 1.2, .025); put("understory", small, 105, EDGE + .7, 40, 1.15, .55, 1.25, .06, [.34, .18, .20, .28])
    put("back wall", small, 260, 27, 75, 1.2, .9, 1.9, 0)
    bush = [plant(f"edge bush {i}", G.shrub(40 + i, .62, .75, k, 5000, l)[:2], (barks["smooth"], leaf["green"])) for i, (k, l) in enumerate((("maple", .075), ("holly", .06), ("oak", .085)))]; put("edge bushes", bush, 42, EDGE + .5, 26, .9, .5, 1.35, .05)
    # in the yard: two pines in the right-hand bed; an oak beside the house, out of the picture, that dapples the lawn
    for i, (x, y, s) in enumerate([(6.1, 13.0, .95), (7.4, 13.3, 1.1)]): scatter(f"yard pine {i}", [pines[i]], [(x, y, float(ground(x, y)))], [(0, 0, i * 2.0)], [s], [0], coll, .010 * br)
    for i, (x, y, s, k) in enumerate([(-10.5, -1.0, .8, 0), (-6.0, -6.5, .85, 1)]): scatter(f"shade oak {i}", [hard[k]], [(x, y, 0)], [(0, 0, i)], [s], [0], coll, .03 * br)
    # floor of the wood
    n = 420; x, y = g.uniform(-1, 1, n), EDGE - .2 + 15 * g.random(n) ** 1.6; x = x * (y * 18 / lens + 2); y = y + wavy(x) - EDGE; fl = [plant(f"litter {i}", [G.loose_leaves(i)], [leaf["dry"]]) for i in range(5)]; scatter("leaf litter", fl, np.stack([x, y, ground(x, y)], 1), flat(x, y, g.uniform(0, 6, n)), g.uniform(.9, 1.3, n), g.integers(0, 5, n), coll)
    n = 330; x = g.uniform(-15, 15, n); y = wavy(x) + g.normal(.25, .35, n); tf = [plant(f"tuft {i}", [G.tuft(i)], [leaf["green"]]) for i in range(5)]; scatter("long grass", tf, np.stack([x, y, ground(x, y)], 1), flat(x, y, g.uniform(0, 6, n)), g.uniform(.6, 1.2, n), g.integers(0, 5, n), coll, .25 * br)
    n = 90; x = g.uniform(-17, 17, n); y = wavy(x) + .5 + 6 * g.random(n) ** 1.5; fe = [plant(f"fern {i}", [G.fern(i)], [leaf["green"]]) for i in range(4)]; scatter("ferns", fe, np.stack([x, y, ground(x, y)], 1), flat(x, y, g.uniform(0, 6, n)), g.uniform(.7, 1.4, n), g.integers(0, 4, n), coll, .12 * br)


def box(b, x0, x1, y0, y1, z0, z1): return np.array([(x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0), (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)], float), np.array([(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)])


def furniture(coll, g):
    """A split-rail fence along part of the back, two Adirondack chairs, a birdhouse."""
    rail = M.timber("weathered rail", (.085, .070, .056), (.205, .178, .148)); fy = lambda x: EDGE - 1.5 + .25 * np.sin(.5 * x); posts = np.arange(-13.6, -1.0, 2.4)
    for i, x in enumerate(posts):
        z = float(ground(x, fy(x))); v, f, u = tubes([(np.array([(x, fy(x), z - .1), (x + .01, fy(x), z + .6), (x, fy(x) + .01, z + 1.12)]), np.array([.075, .070, .066])), (np.array([(x, fy(x), z + 1.118), (x, fy(x), z + 1.125)]), np.array([.066, .001]))], 7); obj(mesh("post", v, f, rail, smooth=False), coll)
        if i + 1 < len(posts):
            x1 = posts[i + 1]; z1 = float(ground(x1, fy(x1)))
            for h in (.42, .86):
                t = np.linspace(-.04, 1.04, 6); p = np.stack([x + (x1 - x) * t, fy(x) + (fy(x1) - fy(x)) * t + g.normal(0, .008, 6), z + (z1 - z) * t + h + g.normal(0, .012, 6)], 1); v, f, u = tubes([(p, np.array([.030, .048, .053, .052, .047, .030]) * g.uniform(.9, 1.1))], 5); obj(mesh("rail", v, f, rail, smooth=False), coll)
    paint = M.timber("chair paint", (.045, .115, .150), (.085, .185, .225))
    def chair(x, y, a):
        V, F, base = [], [], 0; c, s = math.cos(a), math.sin(a)
        def slab(size, at, tip=0.0):                          # box of (w, d, h), tilted back by tip, front faces -y
            nonlocal base; v, f = box(None, -size[0] / 2, size[0] / 2, -size[1] / 2, size[1] / 2, -size[2] / 2, size[2] / 2); ct, st = math.cos(tip), math.sin(tip); v = v @ np.array([[1, 0, 0], [0, ct, st], [0, -st, ct]]) + at; V.append(v); F.append(f + base); base += 8
        for i in range(5): slab((.52, .085, .02), (0, -.25 + .098 * i, .36 - .024 * i), -.24)
        for i in range(6): k = (i - 2.5) / 2.5; slab((.080, .02, .82 - .13 * k * k), (.090 * (i - 2.5), .33, .62 - .06 * k * k), -.42)
        for sd in (-1, 1): slab((.13, .72, .022), (sd * .33, -.02, .56)); slab((.03, .09, .56), (sd * .29, -.28, .28)); slab((.03, .85, .10), (sd * .27, .12, .22), -.28); slab((.03, .07, .50), (sd * .30, .28, .31))
        v = np.concatenate(V); v = np.stack([x + c * v[:, 0] - s * v[:, 1], y + s * v[:, 0] + c * v[:, 1], v[:, 2] + float(ground(x, y))], 1); o = obj(mesh("Adirondack chair", v, np.concatenate(F), paint, smooth=False), coll); md = o.modifiers.new("b", "BEVEL"); md.width, md.segments = .006, 2
    chair(2.2, 14.4, -.38); chair(3.45, 14.55, .30)
    x, y = -1.6, 15.2; z = float(ground(x, y)); v, f, u = tubes([(np.array([(x, y, z - .1), (x, y, z + .9), (x, y, z + 1.75)]), np.array([.035, .035, .035]))], 8); obj(mesh("birdhouse pole", v, f, rail), coll)
    v, f = box(None, x - .09, x + .09, y - .08, y + .08, z + 1.75, z + 2.0); obj(mesh("birdhouse", v, f, M.simple("cedar", (.34, .175, .085), .75, .3, 8), smooth=False), coll)
    roof = M.simple("tin roof", (.30, .055, .040), .45); v = np.array([(x - .14, y - .13, z + 1.97), (x, y - .13, z + 2.12), (x + .14, y - .13, z + 1.97), (x - .14, y + .13, z + 1.97), (x, y + .13, z + 2.12), (x + .14, y + .13, z + 1.97)]); obj(mesh("birdhouse roof", v, np.array([(0, 1, 4, 3), (1, 2, 5, 4)]), roof, smooth=False), coll)
    a = np.linspace(0, 6.28, 17)[:-1]; obj(mesh("birdhouse hole", np.stack([x + .022 * np.cos(a), 0 * a + y - .082, z + 1.89 + .022 * np.sin(a)], 1), np.arange(16)[None], M.simple("dark", (.004, .003, .003))), coll)


class Deer:
    """Moves the doe by hand every frame, with velocities so Cycles can blur her."""
    def __init__(s, cfg, coll):
        s.fps = cfg["fps"]; s.P = Performance(cfg["deer"], cfg["seconds"]); D = s.D = Doe(); D.plan(s.P, ground); s.parts = []
        for name, v, f, c, w, m in (("doe skin", D.skin_v, D.skin_q, D.skin_c, D.skin_w, M.coat()), ("doe fur", D.fur_v, D.fur_f, D.fur_c, D.fur_w, M.fur()), ("doe eyes", D.eye_v, D.eye_f, None, D.eye_w, M.eye())):
            o = obj(mesh(name, v, f, m, tint=c), coll); o.data.attributes.new("velocity", "FLOAT_VECTOR", "POINT"); s.parts.append((o, v, w))

    def time(s, frame): return (frame - 1) / s.fps

    def set(s, frame):
        t = s.time(frame); x = s.P.pos(t)[0]; seen = abs(x) < 9; dt = .25 / s.fps
        for o, *_ in s.parts: o.hide_render = o.hide_viewport = not seen
        if not seen: return False
        A, B = s.D.matrices(s.P, t, ground), s.D.matrices(s.P, t + dt, ground)
        for o, v, w in s.parts:
            a = s.D.deform(A, v, w); me = o.data; me.vertices.foreach_set("co", a.astype(np.float32).ravel()); me.attributes["velocity"].data.foreach_set("vector", ((s.D.deform(B, v, w) - a) / dt).astype(np.float32).ravel()); me.update()
        return True


def camera(cfg):
    c = cfg["camera"]; cam = bpy.data.cameras.new("eave cam"); cam.lens, cam.sensor_width = c["lens_mm"], 36; o = bpy.data.objects.new("eave cam", cam); o.location = c["location"]; o.rotation_euler = (Vector(c["look_at"]) - Vector(c["location"])).to_track_quat("-Z", "Y").to_euler(); bpy.context.scene.collection.objects.link(o); bpy.context.scene.camera = o


def build(cfg):
    bpy.ops.wm.read_factory_settings(use_empty=True); sc = bpy.context.scene; sc.render.fps, sc.frame_start, sc.frame_end = cfg["fps"], 1, int(cfg["fps"] * cfg["seconds"]); g = np.random.default_rng(cfg["seed"])
    light(cfg); camera(cfg); leaf = dict(green=M.leaf("leaves"), dry=M.leaf("dry leaves", .12, .7, .3, 1.2)); petal = M.leaf("petals", .35, .55, .15, 1.2); barks = {k: M.bark(k) for k in ("oak", "pine", "smooth")}
    terrain(collection("Ground")); lawn(cfg, collection("Lawn"), g); beds(collection("Beds"), g, leaf, petal, barks["smooth"], cfg); woods(cfg, collection("Woods"), g, leaf, barks); furniture(collection("Yard furniture"), g); deer = Deer(cfg, collection("Doe")); settings(cfg); return deer


def settings(cfg):
    sc = bpy.context.scene; r = sc.render; r.engine = "CYCLES"; pr = bpy.context.preferences.addons["cycles"].preferences; pr.compute_device_type = "METAL"; pr.get_devices()
    for d in pr.devices: d.use = d.type == "METAL"
    cy = sc.cycles; cy.device = "GPU"; cy.samples, cy.use_adaptive_sampling, cy.adaptive_threshold = cfg["samples"], True, .03; cy.use_denoising, cy.denoiser = True, "OPENIMAGEDENOISE"
    try: cy.denoising_use_gpu = True
    except Exception: pass
    cy.max_bounces, cy.diffuse_bounces, cy.glossy_bounces, cy.transmission_bounces, cy.transparent_max_bounces = 6, 3, 2, 4, 4; cy.sample_clamp_indirect = 5.0; cy.caustics_reflective = cy.caustics_refractive = False
    cy.seed = 0                                             # fixed: the camera never moves, so what stands still does not flicker
    r.resolution_x, r.resolution_y = cfg["resolution"]; r.use_motion_blur, r.motion_blur_shutter = True, .35; r.use_persistent_data = True
    # frames are saved as linear light; post.py adds glow, exposure, tone curve and sensor noise without a new render
    f = r.image_settings
    if hasattr(f, "media_type"): f.media_type = "IMAGE"
    f.file_format, f.color_mode, f.color_depth, f.exr_codec = "OPEN_EXR", "RGB", "16", "DWAA"


if __name__ == "__main__":
    a = sys.argv[1:]; d = build(load_config(a)); d.set(int(12 * d.fps)); (HERE / "data").mkdir(exist_ok=True); bpy.ops.wm.save_as_mainfile(filepath=str(HERE / "data" / "backyard.blend")); print("wrote data/backyard.blend")
