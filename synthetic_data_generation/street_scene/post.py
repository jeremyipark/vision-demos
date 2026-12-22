"""Finish the rendered frames: lens glow, exposure, tone curve, falling rain or snow, softness, vignette, sensor noise.
data/scenes/<name>/exr/*.exr -> data/scenes/<name>/video/*.jpg (what Gemma sees) and results/<name>.mp4

None of this needs a new render. Each EXR holds linear light in RGB and the distance from the camera in alpha.

  python post.py day dusk night snow
  python post.py night --set glow=0.05 exposure=-0.3
"""
import argparse, multiprocessing, os, pathlib, subprocess, sys
import cv2
import numpy as np
from build_config import EV, HERE, load_config, load_scenes, scene_overrides

GLOW_FROM = 3.0                     # linear brightness above which light spills
LUT_LO, LUT_HI = -14.0, 8.0         # must match lut.py


def read(path):
    """-> linear RGB (h, w, 3) and depth in metres (h, w)."""
    import bpy                                                       # OpenCV's wheel has no EXR support; Blender's library does
    img = bpy.data.images.load(str(path)); img.alpha_mode = "CHANNEL_PACKED"      # alpha is depth here, keep colour as stored
    (w, h), x = img.size, np.empty(img.size[0] * img.size[1] * 4, np.float32)
    img.pixels.foreach_get(x); bpy.data.images.remove(img)
    x = x.reshape(h, w, 4)[::-1]                                     # bottom row first in Blender
    return np.nan_to_num(x[..., :3]).clip(0, 4000), x[..., 3]


def glow(rgb, strength):
    """Bright lights bleed into their surroundings: blur what is over the threshold at several widths and add it back."""
    lum = rgb.max(2, keepdims=True)
    hot = rgb * (np.maximum(lum - GLOW_FROM, 0) / np.maximum(lum, 1e-6))
    if strength <= 0 or not hot.any(): return rgb
    h, w = lum.shape[:2]; level, total, n = hot, np.zeros_like(hot), 0
    while n < 6 and min(level.shape[:2]) > 8:
        level = cv2.GaussianBlur(cv2.resize(level, None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA), (0, 0), 1.0)
        total += cv2.resize(level, (w, h), interpolation=cv2.INTER_LINEAR); n += 1
    return rgb + strength * total


def ensure_lut():
    if not (HERE / "data" / "agx_lut.npy").exists():
        (HERE / "data").mkdir(exist_ok=True)
        subprocess.run([sys.executable, str(HERE / "lut.py")], check=True, cwd=HERE)


def tone(rgb, lut):
    """Trilinear lookup in the AgX table -> 0..1 display values."""
    n = lut.shape[0]
    p = (np.log2(np.maximum(rgb, 2.0 ** LUT_LO)) - LUT_LO) * ((n - 1) / (LUT_HI - LUT_LO))
    p = np.minimum(p, n - 1.001); i = p.astype(np.int32); f = p - i
    base = i[..., 0] * n * n + i[..., 1] * n + i[..., 2]; flat = lut.reshape(-1, 3); out = 0
    for dr in (0, 1):
        for dg in (0, 1):
            for db in (0, 1):
                w = (f[..., 0] if dr else 1 - f[..., 0]) * (f[..., 1] if dg else 1 - f[..., 1]) * (f[..., 2] if db else 1 - f[..., 2])
                out = out + w[..., None] * flat[base + dr * n * n + dg * n + db]
    return out


class Falling:
    """Drops or flakes in the air in front of the camera, drawn as short streaks in perspective and hidden behind anything nearer."""
    SLICES = 12

    def __init__(self, kind, w, h, fps, lens_mm=26):
        r = np.random.default_rng(4); self.kind, self.w, self.h, self.fps = kind, w, h, fps
        n = 2600 if kind == "snow" else 1700
        self.d = r.uniform(1.6, 26, n); self.f = w * lens_mm / 36
        self.x, self.y = r.uniform(-1, 1, n), r.uniform(0, 1, n)
        self.v = r.uniform(1.0, 1.7, n) if kind == "snow" else r.uniform(7, 9, n)          # m/s
        self.ph, self.sz = r.uniform(0, 6.28, n), r.uniform(.6, 1.3, n)
        edges = np.geomspace(1.6, 26.001, self.SLICES + 1)
        self.slice = np.searchsorted(edges, self.d, side="right") - 1
        self.slice_d = np.sqrt(edges[:-1] * edges[1:])

    def draw(self, img, i, depth):
        t = i / self.fps; s = 8
        ov = np.zeros((self.SLICES, self.h, self.w), np.float32)
        px = self.f / self.d                                                                # pixels per metre
        span = self.h / px + 1.0
        for k in range(len(self.d)):
            wind = (.5 if self.kind == "snow" else .9) * t + (.10 * np.sin(1.7 * t + self.ph[k]) if self.kind == "snow" else 0)
            half = self.w / px[k] / 2 + .5
            X = ((self.x[k] * half + wind + half) % (2 * half)) - half
            Y = (self.y[k] * span[k] + self.v[k] * t) % span[k]
            x, y = self.w / 2 + X * px[k], Y * px[k] - .5 * px[k]
            L = self.v[k] * .3 / self.fps * px[k]
            size = .008 * self.sz[k] * px[k] if self.kind == "snow" else .0022 * px[k]
            a = min(1, size) * (.75 if self.kind == "snow" else .20) * min(1, 9 / self.d[k] + .35)
            if a < .02: continue
            th = max(1, int(round(size)))
            cv2.line(ov[self.slice[k]], (int(x * s), int(y * s)), (int((x + L * .1) * s), int((y + L) * s)), float(a), th, cv2.LINE_AA, 3)
        total = np.zeros((self.h, self.w), np.float32)
        for layer, d in zip(ov, self.slice_d):
            np.maximum(total, layer * np.clip((depth - d) / .5 + .5, 0, 1), out=total)
        total = cv2.GaussianBlur(total, (0, 0), .7)[..., None]
        tone_ = np.array([235, 232, 228], np.float32) if self.kind == "snow" else np.array([205, 195, 185], np.float32)     # BGR
        return img * (1 - total) + tone_ * total


class Finisher:
    """Everything that turns one EXR into one picture, for one set of settings."""
    def __init__(self, cfg, falling):
        self.gain = 2.0 ** (EV[cfg["time_of_day"]] + cfg["exposure"]); self.glow = cfg["glow"]
        self.kind, self.fps, self.lens = falling, cfg["fps"], cfg["camera"]["lens_mm"]
        self.lut = np.load(HERE / "data" / "agx_lut.npy"); self.fall = None

    def __call__(self, path, i):
        """-> 8-bit BGR. Frame number i sets the weather's time and the noise, so any frame can be redone on its own."""
        rgb, depth = read(path); h, w = depth.shape
        f = tone(glow(rgb, self.glow) * self.gain, self.lut)[..., ::-1] * 255
        if self.kind:
            if self.fall is None or (self.fall.w, self.fall.h) != (w, h): self.fall = Falling(self.kind, w, h, self.fps, self.lens)
            f = self.fall.draw(f, i, depth)
        yy, xx = np.mgrid[0:h, 0:w]; vig = 1 - .22 * (((xx - w / 2) / (w / 2)) ** 2 + ((yy - h / 2) / (h / 2)) ** 2)[..., None] / 2
        f = cv2.GaussianBlur(f.astype(np.float32), (0, 0), .5) * vig; lum = f.mean(2, keepdims=True) / 255
        rng = np.random.default_rng(i)
        fine = rng.normal(0, 1, (h, w, 1)).astype(np.float32); chroma = cv2.resize(rng.normal(0, 1, (h // 2, w // 2, 3)).astype(np.float32), (w, h))
        return np.clip(f + (fine * 2.4 + chroma * 1.4) * (1.15 - .7 * lum) + .5, 0, 255).astype(np.uint8)


def still(exr, cfg, falling):
    """One finished PNG beside the EXR, for a quick look."""
    ensure_lut(); exr = pathlib.Path(exr)
    out = exr.with_suffix(".png"); cv2.imwrite(str(out), Finisher(cfg, falling)(exr, int(exr.stem.rsplit("_", 1)[-1])))
    return out


def _start(cfg, falling):
    global _finish
    cv2.setNumThreads(1); _finish = Finisher(cfg, falling)


def _job(path):
    return _finish(path, int(path.stem))


def run(sc, sets):
    d = HERE / "data" / "scenes" / sc["name"]; src = sorted(p for p in (d / "exr").glob("*.exr") if ".part" not in p.name)
    if not src: raise SystemExit(f"no frames in {d / 'exr'}: run python render.py --scene {sc['name']}")
    cfg = load_config(scene_overrides(sc["name"]) + sets)
    want = int(cfg["fps"] * cfg["seconds"])
    if len(src) != want: print(f"warning: {sc['name']} has {len(src)} of {want} frames")
    out = d / "video"; out.mkdir(parents=True, exist_ok=True); (HERE / "results").mkdir(exist_ok=True)
    mp4, ff = HERE / "results" / f"{sc['name']}.mp4", None
    # this process must not import bpy before starting the workers, or they cannot import it themselves
    with multiprocessing.get_context("spawn").Pool(max(1, (os.cpu_count() or 4) - 2), _start, (cfg, sc["falling"])) as pool:
        for p, f in zip(src, pool.imap(_job, src, chunksize=4)):
            if ff is None:
                ff = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{f.shape[1]}x{f.shape[0]}", "-r", str(cfg["fps"]), "-i", "-",
                                       "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "19", "-movflags", "+faststart", str(mp4)], stdin=subprocess.PIPE)
            cv2.imwrite(str(out / (p.stem + ".jpg")), f, [cv2.IMWRITE_JPEG_QUALITY, 95]); ff.stdin.write(f.tobytes())
    ff.stdin.close()
    if ff.wait(): raise SystemExit(f"ffmpeg failed on {mp4}")
    print(sc["name"], len(src), "frames ->", mp4.name)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("scenes", nargs="*"); ap.add_argument("--set", nargs="*", default=[])
    a = ap.parse_args(); ensure_lut()
    for sc in load_scenes()["scenes"]:
        if not a.scenes or sc["name"] in a.scenes: run(sc, a.set)
