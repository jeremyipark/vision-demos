"""Build the whole scene: kitchen + robot + choreography + simulated towel.

  python build.py laundry    # -> data/laundry.blend, to open in the Blender app
  python build.py basket     # or slow
"""
import json, math, pathlib, struct, sys
import bpy
import numpy as np
from mathutils import Vector
HERE = pathlib.Path(__file__).parent; sys.path.insert(0, str(HERE))
from home import basket, materials, motion as M, room, slow
from home.materials import terry
from home.mesh import collection
from home.robot import Robot


def load_config(over=()):
    cfg = json.loads((HERE / "config.json").read_text())
    for kv in over:                                               # robot.shell=[0.9,0.6,0.6]
        k, v = kv.split("=", 1); d = cfg; *ks, last = k.split(".")
        for x in ks: d = d[x]
        try: d[last] = json.loads(v)
        except json.JSONDecodeError: d[last] = v
    return cfg


def camera(cfg, robot, name, n):
    sc = bpy.context.scene; v = cfg["cameras"][name]; cd = bpy.data.cameras.new(name); o = bpy.data.objects.new(f"camera {name}", cd); sc.collection.objects.link(o); cd.lens = getattr(robot.tl, "lens", v["lens_mm"]) if name == "robot" else v["lens_mm"]; cd.clip_start = .02; sc.camera = o; o.rotation_mode = "QUATERNION"
    if name == "robot":                                           # what the robot sees, from between its eyes; always level, even when it tilts its head
        for f in range(1, n + 1):
            sc.frame_set(f); m = robot.head.matrix_world; d = m.to_3x3() @ Vector((0, -1, -.55)).normalized(); side = robot.tl.square((f - 1) / cfg["fps"]) if hasattr(robot.tl, "square") else math.atan2(d.x, -d.y); r = math.hypot(d.x, d.y)
            o.location = m @ Vector((0, -.19, .02)); o.rotation_quaternion = Vector((math.sin(side) * r, -math.cos(side) * r, d.z)).to_track_quat("-Z", "Y"); o.keyframe_insert("location", frame=f); o.keyframe_insert("rotation_quaternion", frame=f)
        return
    lerp = lambda a, b, s: Vector(a) + (Vector(b) - Vector(a)) * s
    for f in range(1, n + 1):
        t = (f - 1) / cfg["fps"]
        if "stops" in v: k = v["stops"]; i = max(0, min(len(k) - 2, sum(x[0] <= t for x in k) - 1)); (a, *u), (b, *w) = k[i], k[i + 1]          # [time, from, look at]
        else: (a, b), u, w = v.get("move", (0, 6.5)), (v["from"], v["look_from"]), (v["to"], v["look_to"])
        s = float(M.ease((t - a) / (b - a))); p, q = lerp(u[0], w[0], s), lerp(u[1], w[1], s); o.location = p; o.rotation_quaternion = (q - p).to_track_quat("-Z", "Y"); o.keyframe_insert("location", frame=f); o.keyframe_insert("rotation_quaternion", frame=f)


def towel(cfg, data, n):
    X = data["towel"][:n] + np.float32((0, 0, M.TOP)); o = room.cloth("towel", X[0], data["shape"], data["rest"], terry("towel", tuple(cfg["towel"]), (.74, .70, .62)), collection("laundry"))
    with open(HERE / "data/towel.pc2", "wb") as h: h.write(struct.pack("<12siiffi", b"POINTCACHE2\0", 1, X.shape[1], 1.0, 1.0, len(X))); h.write(X.astype("<f4").tobytes())
    c = o.modifiers.new("simulated", "MESH_CACHE"); c.cache_format = "PC2"; c.filepath = str(HERE / "data/towel.pc2"); c.frame_start = 1; o.modifiers.move(len(o.modifiers) - 1, 0)


def build(cfg, view=None, scene="laundry"):
    bpy.ops.wm.read_factory_settings(use_empty=True); sc = bpy.context.scene; n = int(cfg["fps"] * cfg["scenes"][scene].get("seconds", cfg["seconds"])); sc.render.fps, sc.frame_start, sc.frame_end = cfg["fps"], 1, n; materials.TEX = HERE / "data/textures" / scene; data = dict(np.load(HERE / ("data/cloth.npz" if scene == "laundry" else f"data/cloth_{scene}.npz")))
    room.build(cfg, data, scene); r = Robot(cfg["robot"], collection("robot"), {"laundry": M.laundry, "basket": basket.basket, "slow": slow.slow}[scene]); worst = r.animate(cfg["fps"], n); camera(cfg, r, view or cfg["scenes"][scene]["camera"], n)
    towel(cfg, data, n)
    if scene == "basket":                                         # the stack moves as one piece
        for o in (bpy.data.objects[f"folded towel {i + 1}"] for i in range(len(cfg["stack"]))):
            for f in range(1, n + 1): o.location = basket.stack((f - 1) / cfg["fps"]); o.keyframe_insert("location", frame=f)
    w = bpy.data.worlds.new("world"); sc.world = w; w.use_nodes = True; b = w.node_tree.nodes["Background"]; b.inputs[0].default_value = (.82, .88, 1, 1); b.inputs[1].default_value = .30
    print(f"arm reach at most {worst * 100:.0f}% of its length", flush=True); return r


def quality(cfg, percent=100, cpu=False):
    sc = bpy.context.scene; r, cy = sc.render, sc.cycles; r.engine = "CYCLES"; r.resolution_x, r.resolution_y = cfg["resolution"]; r.resolution_percentage = percent; cy.device = "CPU" if cpu else "GPU"
    if not cpu:
        p = bpy.context.preferences.addons["cycles"].preferences; p.compute_device_type = "METAL"; p.get_devices()
        for d in p.devices: d.use = d.type == "METAL"
    cy.samples = cfg["samples"]; cy.use_adaptive_sampling = True; cy.adaptive_threshold = .02; cy.use_denoising = True; cy.denoiser = "OPENIMAGEDENOISE"; cy.denoising_use_gpu = not cpu; cy.seed = 0; cy.use_animated_seed = True
    cy.max_bounces, cy.diffuse_bounces, cy.glossy_bounces, cy.transmission_bounces = 6, 4, 3, 4; cy.caustics_reflective = cy.caustics_refractive = False; cy.sample_clamp_indirect = 4; r.use_persistent_data = True; r.use_motion_blur = True; r.motion_blur_shutter = .4
    sc.view_settings.view_transform = "AgX"; sc.view_settings.look = "AgX - High Contrast"; sc.view_settings.exposure = cfg["exposure"]


if __name__ == "__main__":
    scene = (sys.argv + ["laundry"])[1]; cfg = load_config(sys.argv[2:]); build(cfg, None, scene); quality(cfg); bpy.ops.file.pack_all(); bpy.ops.wm.save_as_mainfile(filepath=str(HERE / f"data/{scene}.blend")); print(f"data/{scene}.blend")
