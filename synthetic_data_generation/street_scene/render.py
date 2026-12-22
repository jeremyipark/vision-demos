"""Render frames with Cycles. Frames are unfinished EXRs (linear light + depth); post.py turns them into pictures.

  python render.py --stills 1,170,420 --percent 60 --samples 24     # quick look -> data/stills/ (finished PNGs)
  python render.py                                                  # every frame -> data/frames/ (resumable)
  python render.py --scene night                                    # -> data/scenes/night/exr/
  python render.py --stills 200 --tag night --set time_of_day=night
"""
import argparse, os, pathlib, sys, time
import bpy
import post
from build import HERE, build, load_config
from build_config import load_scenes, scene_overrides

ap = argparse.ArgumentParser()
ap.add_argument("--stills"); ap.add_argument("--percent", type=int, default=100); ap.add_argument("--samples", type=int)
ap.add_argument("--tag", default=""); ap.add_argument("--scene", help="a condition from scenes.json; frames go to data/scenes/<name>/exr"); ap.add_argument("--set", nargs="*", default=[])
a = ap.parse_args()
cfg = load_config((scene_overrides(a.scene) if a.scene else []) + a.set)
if a.samples: cfg["samples"] = a.samples
falling = next((s["falling"] for s in load_scenes()["scenes"] if s["name"] == a.scene), None)
if a.stills: post.ensure_lut()                      # before build(): making it resets Blender
t = time.time(); build(cfg); print(f"built in {time.time() - t:.1f}s", flush=True)
sc = bpy.context.scene; sc.render.resolution_percentage = a.percent
out = HERE / "data" / ("stills" if a.stills else f"scenes/{a.scene}/exr" if a.scene else "frames"); out.mkdir(parents=True, exist_ok=True)
frames = [int(f) for f in a.stills.split(",")] if a.stills else range(1, sc.frame_end + 1)
for f in frames:
    p = out / (f"{a.tag or 'still'}_{f:04d}.exr" if a.stills else f"{f:04d}.exr")
    if not a.stills and p.exists(): continue
    t = time.time(); sc.frame_set(f)
    tmp = str(p).replace(".exr", ".part.exr"); sc.render.filepath = tmp
    bpy.ops.render.render(write_still=True); os.replace(tmp, p)
    if a.stills: post.still(p, cfg, falling)
    print(f"frame {f} {time.time() - t:.1f}s", flush=True)
