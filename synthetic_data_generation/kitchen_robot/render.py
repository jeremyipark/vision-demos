"""Render with Cycles.

  python render.py --stills 40,120 --percent 50          # quick look -> data/stills/
  python render.py --stills 120 --camera face,robot
  python render.py                                       # every frame, resumable -> data/frames/, then data/kitchen_robot.mp4
  python render.py --scene basket                        # -> data/laundry_basket.mp4
  python render.py --scene slow                          # the robot's view -> data/laundry_robot.mp4
  python render.py --set towel=[0.6,0.2,0.1]
"""
import argparse, os, subprocess, time
import bpy
from build import HERE, build, load_config, quality

ap = argparse.ArgumentParser(); ap.add_argument("--scene", default="laundry", choices=("laundry", "basket", "slow")); ap.add_argument("--stills"); ap.add_argument("--percent", type=int, default=100); ap.add_argument("--samples", type=int); ap.add_argument("--camera"); ap.add_argument("--cpu", action="store_true"); ap.add_argument("--name"); ap.add_argument("--set", nargs="*", default=[]); a = ap.parse_args()
cfg = load_config(a.set); cfg["samples"] = a.samples or cfg["samples"]; main = cfg["scenes"][a.scene]
for cam in (a.camera or main["camera"]).split(","):
    t = time.time(); build(cfg, cam, a.scene); quality(cfg, a.percent, a.cpu); print(f"built in {time.time() - t:.0f}s", flush=True); sc = bpy.context.scene; name = a.name or (main["name"] if cam == main["camera"] else f"{main['name']}_{cam}")
    out = HERE / "data" / ("stills" if a.stills else f"frames/{name}"); out.mkdir(parents=True, exist_ok=True); sc.render.image_settings.file_format = "PNG"
    for f in [int(x) for x in a.stills.split(",")] if a.stills else range(1, sc.frame_end + 1):
        p = out / (f"{a.scene}_{cam}_{f:04d}.png" if a.stills else f"{f:04d}.png")
        if not a.stills and p.exists(): continue
        t = time.time(); sc.frame_set(f); tmp = p.with_name("part_" + p.name); sc.render.filepath = str(tmp); bpy.ops.render.render(write_still=True); os.replace(tmp, p); print(f"{cam} frame {f} {time.time() - t:.1f}s", flush=True)
    if not a.stills: subprocess.run(["ffmpeg", "-v", "error", "-y", "-framerate", str(cfg["fps"]), "-i", str(out / "%04d.png"), "-vf", "scale=out_color_matrix=bt709:out_range=tv", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-c:v", "libx264", "-crf", "16", "-preset", "slow", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(HERE / f"data/{name}.mp4")], check=True); print(f"data/{name}.mp4")
