"""Render frames with Cycles. Frames are unfinished EXRs (linear light); post.py turns them into pictures.

  python render.py --stills 1,170,420 --percent 60 --samples 24     # quick look -> data/stills/ (finished PNGs)
  python render.py                                                  # every frame -> data/exr/ (resumable)
  python render.py --part 1/2 & python render.py --part 2/2         # the same, shared by two processes
"""
import argparse, os, time
import bpy
import post
from build import HERE, build, load_config

ap = argparse.ArgumentParser(); ap.add_argument("--stills"); ap.add_argument("--percent", type=int, default=100); ap.add_argument("--samples", type=int); ap.add_argument("--tag", default="still"); ap.add_argument("--part", default="1/1", help="2/3 = the second of three processes sharing the work"); ap.add_argument("--set", nargs="*", default=[])
a = ap.parse_args(); cfg = load_config(a.set)
if a.samples: cfg["samples"] = a.samples
if a.stills: post.ensure_lut()                      # before build(): making it resets Blender
t = time.time(); deer = build(cfg); print(f"built in {time.time() - t:.1f}s", flush=True)
sc = bpy.context.scene; sc.render.resolution_percentage = a.percent; out = HERE / "data" / ("stills" if a.stills else "exr"); out.mkdir(parents=True, exist_ok=True)
for f in [int(f) for f in a.stills.split(",")] if a.stills else range(int(a.part.split("/")[0]), sc.frame_end + 1, int(a.part.split("/")[1])):
    p = out / (f"{a.tag}_{f:04d}.exr" if a.stills else f"{f:04d}.exr")
    if not a.stills and p.exists(): continue
    t = time.time(); deer.set(f); sc.frame_set(f); tmp = str(p).replace(".exr", ".part.exr"); sc.render.filepath = tmp; bpy.ops.render.render(write_still=True); os.replace(tmp, p)
    if a.stills: post.still(p, cfg)
    print(f"frame {f} {time.time() - t:.1f}s", flush=True)
