"""Build the street from scene.json. Used by render.py; run it alone to write street.blend for the Blender editor.

  python build.py                      # -> data/street.blend
  python build.py --set time_of_day=night vehicles.0.color=[0.02,0.05,0.4]
"""
import math, pathlib, random, sys
import bpy
from mathutils import Vector

HERE = pathlib.Path(__file__).parent
sys.path.insert(0, str(HERE))
from build_config import EV, load_config
from street import buildings as B, materials as M, props as P, vehicles as V
from street.mesh import Builder, collection

LANE_Y = {"near": -1.95, "far": 1.95}
START_X = {"near": -14.0, "far": 125.0}

#            sky top, sky horizon, strength, lamps, windows lit x, vehicle lights, shop light, haze colour
LOOKS = {
    "dusk":  dict(top=(.085, .155, .32), low=(.46, .38, .40), sky=1.5, lamps=1.0, lit=1.0, cars=1.0, shop=1.0, sign=.75, haze=(.20, .22, .30)),
    "night": dict(top=(.004, .007, .018), low=(.045, .032, .030), sky=.5, lamps=1.5, lit=.9, cars=1.0, shop=1.1, sign=.55, haze=(.020, .018, .022)),
    "snow":  dict(top=(.50, .54, .60), low=(.62, .65, .70), sky=1.0, lamps=.55, lit=.8, cars=.6, shop=.9, sign=.35, haze=(.50, .53, .58)),
    "day":   dict(top=(.30, .42, .62), low=(.85, .88, .92), sky=1.6, lamps=0.0, lit=.18, cars=.25, shop=.55, sign=0.0, haze=(.62, .67, .74)),
}


def world(look):
    w = bpy.data.worlds.new("sky"); bpy.context.scene.world = w; w.use_nodes = True
    nt = w.node_tree; nt.nodes.clear()
    class W(M.Mat):
        def __init__(s): s.nt = nt; s.out = nt.nodes.new("ShaderNodeOutputWorld")
    m = W(); p = m.n("TexCoord", out="Generated")
    z = m.n("SeparateXYZ", {0: p}, out=2)
    c = m.mix(m.ramp(z, -.02, .55), look["low"], look["top"])
    cl = m.ramp(m.noise(m.scale(p, (1, 1, 3.5)), 2.2, 8, .58), .46, .72, 0, .6)
    c = m.mix(cl, c, tuple(.55 * a + .25 * b for a, b in zip(look["low"], look["top"])))
    nt.links.new(m.n("Background", {"Color": c, "Strength": look["sky"]}), m.out.inputs[0])


def ground(coll, wet):
    b = Builder("road"); b.poly([(-60, -5.5, 0), (240, -5.5, 0), (240, 5.5, 0), (-60, 5.5, 0)], M.asphalt(wet))
    b.poly([(34, -90, -.002), (45, -90, -.002), (45, 90, -.002), (34, 90, -.002)], b.mats[0]); b.build(coll)
    walk, kerb = M.sidewalk(wet), M.simple("kerb", (.27, .26, .24), .55 - .25 * wet, bump=.4, vary=.45)
    b = Builder("sidewalks")
    for s in (-1, 1):
        for x0, x1 in ((-60, 34), (45, 240)):
            y0, y1 = sorted((s * 5.65, s * 9.4)); b.box(x0, x1, y0, y1, -.1, .15, walk)
            y0, y1 = sorted((s * 5.5, s * 5.65)); b.box(x0, x1, y0, y1, -.1, .155, kerb)
    b.build(coll)
    white, yellow = M.paint_marking(), M.paint_marking((.62, .36, .03), "yellow road paint")
    b = Builder("road markings"); q = lambda x0, x1, y0, y1, m: b.poly([(x0, y0, .004), (x1, y0, .004), (x1, y1, .004), (x0, y1, .004)], m)
    for x0, x1 in ((-60, 30), (49, 240)):
        q(x0, x1, -.17, -.06, yellow); q(x0, x1, .06, .17, yellow)
        for s in (-1, 1): q(x0, x1, s * 3.75 - .05, s * 3.75 + .05, white)
    for x in (31.2, 46.0):
        for i in range(12): q(x, x + 2.2, -5.1 + i * .9, -4.65 + i * .9, white)
    q(29.6, 30.0, -3.7, -.2, white); q(49.2, 49.6, .2, 3.7, white)
    b.build(coll)
    iron = M.simple("cast iron", (.035, .034, .034), .4, .6, bump=1.0, scale=55)
    b = Builder("manholes")
    for x, y in ((7.6, -.9), (19.0, 1.2), (-3.0, 3.0)):
        b.lathe([(.001, .006), (.30, .006), (.31, .003), (.36, .003), (.37, .007), (.40, .006)], (x, y, 0), "z", iron, 40)
    for x in (12.4, 30.0): b.box(x, x + .9, 5.1, 5.48, -.02, .006, iron)
    b.build(coll)


def city(cfg, look, coll):
    r = random.Random(cfg["seed"]); st = cfg["street"]
    k = B.Kit(st["lit_windows"] * look["lit"], look["sign"])
    idx = 0
    shops = B.SHOPS[:]
    for side in (1, -1):
        for x0, xend in ((-34, 34), (45, 190)):
            x = x0
            while x < xend - 4:
                w = min(r.uniform(7.0, 11.5), xend - x)
                if xend - x - w < 5: w = xend - x
                far = x > 60
                floors = r.randint(4, 6) if x < 34 else r.randint(5, 9) if x < 75 else r.randint(8, 20)
                if side > 0:
                    xf = lambda p, x=x: (x + p[0], 9.2 + p[1], p[2])
                    place = lambda a, y, z, x=x: ((x + a, 9.2 + y, z), (math.pi / 2, 0, 0))
                else:
                    xf = lambda p, x=x, w=w: (x + w - p[0], -9.2 - p[1], p[2])
                    place = lambda a, y, z, x=x, w=w: ((x + w - a, -9.2 - y, z), (math.pi / 2, 0, math.pi))
                shop = shops[idx % len(shops)] if x < 90 else None
                B.building(idx, cfg["seed"], k, w, floors, xf, place, coll, shop, st["fire_escapes"] and not far, not far, look["shop"])
                if shop and look["shop"] and -8 < x < 60:       # light spilling onto the pavement
                    l = bpy.data.lights.new("shop spill", "AREA"); l.shape = "RECTANGLE"; l.size, l.size_y = w * .75, 1.9
                    l.energy, l.color = 95 * look["shop"], (1, .74, .46)
                    o = bpy.data.objects.new("shop spill", l); y = side * 9.0
                    o.location = (x + w / 2, y, 1.75); o.rotation_euler = Vector((0, -side, -.35)).to_track_quat("-Z", "Y").to_euler(); o.visible_camera = False; o.visible_glossy = False
                    coll.objects.link(o)
                x += w; idx += 1
    # towers closing the view
    for i, (x, y, w, fl) in enumerate([(196, -14, 15, 30), (196, 2, 16, 22), (150, 26, 20, 34), (120, -40, 18, 38), (205, 20, 18, 40)]):
        xf = lambda p, x=x, y=y: (x + p[1], y + 0 - p[0] + 8, p[2])
        B.building(100 + i, cfg["seed"], k, w, fl, xf, None, coll, None, False, False)
    return k


def animate(root, wheels, v, half, fps, frames):
    """Straight line at constant speed; the nose reaches the picture edge at enter_s."""
    d = 1 if v["lane"] == "near" else -1
    y = LANE_Y[v["lane"]]
    x_in = v["_x_enter"]
    root.rotation_euler = (0, 0, 0 if d > 0 else math.pi)
    t0, t1 = 0.0, frames / fps
    for t in (t0, t1):
        root.location = (x_in + d * (v["speed_mps"] * (t - v["enter_s"]) - half), y, 0)
        root.keyframe_insert("location", frame=1 + t * fps)
        for w in wheels:
            w.rotation_euler = (0, v["speed_mps"] * t / w.location.z, 0); w.keyframe_insert("rotation_euler", frame=1 + t * fps)
    linear(root, *wheels)


def linear(*objects):
    """Constant speed: Blender eases between keys unless told otherwise."""
    for o in objects:
        for layer in o.animation_data.action.layers:
            for strip in layer.strips:
                for bag in strip.channelbags:
                    for fc in bag.fcurves:
                        for k in fc.keyframe_points: k.interpolation = "LINEAR"


def camera(cfg):
    c = cfg["camera"]; cam = bpy.data.cameras.new("static cam"); cam.lens = c["lens_mm"]; cam.sensor_width = 36
    o = bpy.data.objects.new("static cam", cam); o.location = c["location"]
    o.rotation_euler = (Vector(c["look_at"]) - Vector(c["location"])).to_track_quat("-Z", "Y").to_euler()
    bpy.context.scene.collection.objects.link(o); bpy.context.scene.camera = o
    cam.dof.use_dof = True; cam.dof.focus_distance = 16; cam.dof.aperture_fstop = 5.6
    return o


def x_enter(cam, cfg, lane):
    """x where a vehicle in this lane first touches the picture."""
    from bpy_extras.object_utils import world_to_camera_view as w2c
    bpy.context.view_layer.update()
    if lane == "far":
        return 88.0                     # far-lane traffic comes out of the haze down the street
    for i in range(600):
        x = -14 + i * .05
        q = max((w2c(bpy.context.scene, cam, Vector((x, LANE_Y[lane] + dy, z))) for dy in (-.9, .9) for z in (.3, 1.0)), key=lambda q: q.x if q.z > 0 else -9)
        if q.z > 0 and q.x > 0:
            return x
    return -8.0


def build(cfg):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    look = LOOKS[cfg["time_of_day"]]
    fps, frames = cfg["fps"], int(cfg["fps"] * cfg["seconds"])
    sc.render.fps, sc.frame_start, sc.frame_end = fps, 1, frames
    M.SNOW = cfg["time_of_day"] == "snow"
    world(look)
    ground(collection("Road"), cfg["wetness"])
    kit = city(cfg, look, collection("Buildings"))
    cam = camera(cfg)
    st = cfg["street"]
    pc = collection("Street furniture")
    iron = M.simple("painted steel", (.030, .036, .034), .42, .4, bump=.2)
    if st["street_lamps"]:
        for x, s in ((-6, 1), (17, 1), (28, -1), (52, 1), (64, -1), (80, 1), (100, -1), (120, 1)):
            P.lamp(pc, x, s, look["lamps"], iron, kit.glow)
    P.signal(pc, 45.6, 1, iron, kit.glow, kit.tint); P.signal(pc, 33.2, -1, iron, kit.glow, kit.tint)
    if st["trash"]:
        P.small_props(pc, iron, kit.tint, kit.glow, random.Random(1))
    if st["trees"]:
        tc = collection("Trees"); bark = M.simple("bark", (.060, .046, .036), .85, bump=1.0, scale=30, vary=.5); leaf = M.leaves()
        for i, (x, y, h) in enumerate([(11.2, 6.4, 6.2), (21.6, 6.4, 6.8), (30.5, 6.4, 6.0), (18.0, -6.4, 6.4), (56, 6.4, 7), (70, 6.4, 7), (60, -6.4, 7)]):
            for o in P.tree(tc, x, y, h, 11 + i, bark, leaf, 1.0 if x < 40 else .5):
                for f in range(1, frames + 13, 12):              # breeze
                    t = f / fps
                    o.rotation_euler = (.006 * math.sin(1.1 * t + i) + .004 * math.sin(2.7 * t + 2 * i), .006 * math.sin(.9 * t + 1.7 * i) + .003 * math.sin(3.1 * t), 0)
                    o.keyframe_insert("rotation_euler", frame=f)
    if cfg["haze"]:
        hc = collection("Haze")
        for x in (32, 50, 72, 100, 135, 175):
            b = Builder("haze"); b.poly([(x, -60, 0), (x, 60, 0), (x, 60, 110), (x, -60, 110)], M.haze_card(look["haze"], .26 * cfg["haze"])); o = b.build(hc)
            o.visible_shadow = o.visible_diffuse = o.visible_glossy = False
    if cfg["wetness"] > .3 and cfg["time_of_day"] in ("dusk", "night"):
        P.steam(pc, 19.0, 1.2, cfg["camera"]["location"], fps, frames, .5)
    vk = V.Kit(look["cars"]); vk.glass2 = M.window_glass("bus glass", .62, 0.0)
    moving = []
    for v in cfg["vehicles"]:
        c = collection("Vehicle: " + v["name"])
        root, wheels, half = V.bus(v["name"], v["color"], vk, c) if v["type"] == "bus" else V.car("suv" if v["type"] == "suv" else "sedan", v["name"], v["color"], vk, c, v["type"] == "taxi")
        v["_x_enter"] = x_enter(cam, cfg, v["lane"])
        animate(root, wheels, v, half, fps, frames)
        moving.append((v["name"], c))
    r = random.Random(5)
    for i in range(st["parked_cars"]):
        c = collection(f"Parked car {i}")
        root, _, _ = V.car(r.choice(["sedan", "suv"]), "parked", r.choice([(.03, .03, .035), (.35, .36, .37), (.02, .04, .12), (.5, .5, .5)]), vk, c, moving=False)
        root.location = (4 + i * 5.9, 4.55, 0); root.rotation_euler = (0, 0, math.pi)
    if cfg["time_of_day"] == "day":
        l = bpy.data.lights.new("sun", "SUN"); l.energy, l.angle, l.color = 5.0, math.radians(.6), (1, .90, .76)
        o = bpy.data.objects.new("sun", l); o.rotation_euler = Vector((.62, .30, -1.0)).to_track_quat("-Z", "Y").to_euler(); sc.collection.objects.link(o)
    render_settings(cfg, look)
    return moving


def render_settings(cfg, look):
    sc = bpy.context.scene; r = sc.render
    r.engine = "CYCLES"
    pr = bpy.context.preferences.addons["cycles"].preferences; pr.compute_device_type = "METAL"; pr.get_devices()
    for d in pr.devices: d.use = d.type == "METAL"
    cy = sc.cycles; cy.device = "GPU"
    cy.samples, cy.use_adaptive_sampling, cy.adaptive_threshold = cfg["samples"], True, .03
    cy.use_denoising, cy.denoiser = True, "OPENIMAGEDENOISE"
    try: cy.denoising_use_gpu = True
    except Exception: pass
    cy.max_bounces, cy.diffuse_bounces, cy.glossy_bounces, cy.transmission_bounces, cy.transparent_max_bounces = 6, 2, 3, 2, 24
    cy.sample_clamp_indirect, cy.sample_clamp_direct = 4.0, 0.0
    cy.caustics_reflective = cy.caustics_refractive = False
    cy.seed = 0                       # a fixed seed: the camera never moves, so nothing static flickers
    r.resolution_x, r.resolution_y = cfg["resolution"]; r.resolution_percentage = 100
    r.use_motion_blur, r.motion_blur_shutter = True, .3
    r.use_persistent_data = True
    sc.view_settings.view_transform = "AgX"
    sc.view_settings.look = "AgX - Medium High Contrast"
    sc.view_settings.exposure = EV[cfg["time_of_day"]] + cfg["exposure"]
    # Frames are saved unfinished: linear light in RGB, distance from the camera in metres in alpha. Glow, exposure,
    # tone curve and weather are added by post.py, so changing them needs no new render.
    bpy.context.view_layer.use_pass_z = True
    f = r.image_settings
    if hasattr(f, "media_type"): f.media_type = "IMAGE"
    f.file_format, f.color_mode, f.color_depth, f.exr_codec = "OPEN_EXR", "RGBA", "16", "DWAA"
    ng = bpy.data.node_groups.new("pack depth", "CompositorNodeTree"); sc.compositing_node_group = ng
    ng.interface.new_socket("Image", in_out="OUTPUT", socket_type="NodeSocketColor")
    rl, out = ng.nodes.new("CompositorNodeRLayers"), ng.nodes.new("NodeGroupOutput")
    near, pack = ng.nodes.new("ShaderNodeMath"), ng.nodes.new("CompositorNodeSetAlpha")
    near.operation = "MINIMUM"; near.inputs[1].default_value = 1000.0                  # the sky is 1e10 m, too big for half floats
    pack.inputs["Type"].default_value = "Replace Alpha"
    ng.links.new(rl.outputs["Depth"], near.inputs[0])
    ng.links.new(rl.outputs["Image"], pack.inputs["Image"])
    ng.links.new(near.outputs[0], pack.inputs["Alpha"])
    ng.links.new(pack.outputs[0], out.inputs[0])


if __name__ == "__main__":
    a = sys.argv[1:]
    cfg = load_config(a[a.index("--set") + 1:] if "--set" in a else [])
    build(cfg)
    bpy.ops.wm.save_as_mainfile(filepath=str(HERE / "data" / "street.blend"))
    print("wrote data/street.blend")
