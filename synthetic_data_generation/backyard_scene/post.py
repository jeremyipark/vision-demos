"""Finish the rendered frames: lens glow, exposure, tone curve, softness, vignette, sensor noise.
data/exr/*.exr -> data/video/*.jpg (what Gemma sees) and results/backyard.mp4. None of this needs a new render.

  python post.py [glow=0.05 exposure=-0.3]
"""
import multiprocessing, os, pathlib, subprocess, sys
import cv2
import numpy as np
from build_config import HERE, load_config

EXPOSURE, GLOW_FROM, LUT_LO, LUT_HI = 1.10, 3.0, -14.0, 8.0          # table range must match lut.py


def read(path):
    import bpy                                                       # OpenCV's wheel has no EXR support; Blender's library does
    img = bpy.data.images.load(str(path)); (w, h), x = img.size, np.empty(img.size[0] * img.size[1] * 4, np.float32); img.pixels.foreach_get(x); bpy.data.images.remove(img)
    return np.nan_to_num(x.reshape(h, w, 4)[::-1][..., :3]).clip(0, 4000)


def glow(rgb, strength):
    """Bright light bleeds into its surroundings: blur what is over the threshold at several widths and add it back."""
    lum = rgb.max(2, keepdims=True); hot = rgb * (np.maximum(lum - GLOW_FROM, 0) / np.maximum(lum, 1e-6))
    if strength <= 0 or not hot.any(): return rgb
    h, w = lum.shape[:2]; level, total, n = hot, np.zeros_like(hot), 0
    while n < 6 and min(level.shape[:2]) > 8: level = cv2.GaussianBlur(cv2.resize(level, None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA), (0, 0), 1.0); total += cv2.resize(level, (w, h), interpolation=cv2.INTER_LINEAR); n += 1
    return rgb + strength * total


def ensure_lut():
    if not (HERE / "data" / "agx_lut.npy").exists(): (HERE / "data").mkdir(exist_ok=True); subprocess.run([sys.executable, str(HERE / "lut.py")], check=True, cwd=HERE)


def tone(rgb, lut):
    """Trilinear lookup in Blender's AgX table -> 0..1 display values."""
    n = lut.shape[0]; p = (np.log2(np.maximum(rgb, 2.0 ** LUT_LO)) - LUT_LO) * ((n - 1) / (LUT_HI - LUT_LO)); p = np.minimum(p, n - 1.001); i = p.astype(np.int32); f = p - i; base = i[..., 0] * n * n + i[..., 1] * n + i[..., 2]; flat = lut.reshape(-1, 3); out = 0
    for dr in (0, 1):
        for dg in (0, 1):
            for db in (0, 1): out = out + ((f[..., 0] if dr else 1 - f[..., 0]) * (f[..., 1] if dg else 1 - f[..., 1]) * (f[..., 2] if db else 1 - f[..., 2]))[..., None] * flat[base + dr * n * n + dg * n + db]
    return out


class Finisher:
    def __init__(s, cfg): s.gain, s.glow, s.lut = 2.0 ** (EXPOSURE + cfg["exposure"]), cfg["glow"], np.load(HERE / "data" / "agx_lut.npy")

    def __call__(s, path, i):
        """-> 8-bit BGR. The frame number seeds the noise, so any frame can be redone on its own."""
        f = tone(glow(read(path), s.glow) * s.gain, s.lut)[..., ::-1] * 255; h, w = f.shape[:2]; grey = f.mean(2, keepdims=True); f = grey + (f - grey) * 1.12
        yy, xx = np.mgrid[0:h, 0:w]; vig = 1 - .16 * (((xx - w / 2) / (w / 2)) ** 2 + ((yy - h / 2) / (h / 2)) ** 2)[..., None] / 2; f = cv2.GaussianBlur(f.astype(np.float32), (0, 0), .45) * vig; lum = f.mean(2, keepdims=True) / 255; r = np.random.default_rng(i)
        return np.clip(f + (r.normal(0, 1, (h, w, 1)) * 1.6 + cv2.resize(r.normal(0, 1, (h // 2, w // 2, 3)).astype(np.float32), (w, h)) * .9) * (1.15 - .7 * lum) + .5, 0, 255).astype(np.uint8)


def still(exr, cfg):
    ensure_lut(); exr = pathlib.Path(exr); cv2.imwrite(str(exr.with_suffix(".png")), Finisher(cfg)(exr, int(exr.stem.rsplit("_", 1)[-1])))


def _start(cfg):
    global _finish
    cv2.setNumThreads(1); _finish = Finisher(cfg)


def _job(path): return _finish(path, int(path.stem))


def main():
    # this process must not import bpy before starting the workers, or they cannot import it themselves
    ensure_lut(); cfg = load_config(sys.argv[1:]); src = sorted(p for p in (HERE / "data" / "exr").glob("*.exr") if ".part" not in p.name); want = int(cfg["fps"] * cfg["seconds"])
    if len(src) != want: print(f"warning: {len(src)} of {want} frames")
    first, last = (round(v * cfg["fps"]) for v in cfg["show_s"])                # the video shows only this part; every frame still goes to data/video
    out = HERE / "data" / "video"; out.mkdir(parents=True, exist_ok=True); (HERE / "results").mkdir(exist_ok=True); mp4, ff = HERE / "results" / "backyard.mp4", None
    with multiprocessing.get_context("spawn").Pool(max(1, (os.cpu_count() or 4) - 2), _start, (cfg,)) as pool:
        for i, (p, f) in enumerate(zip(src, pool.imap(_job, src, chunksize=4))):
            if ff is None: ff = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{f.shape[1]}x{f.shape[0]}", "-r", str(cfg["fps"]), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "17", "-movflags", "+faststart", str(mp4)], stdin=subprocess.PIPE)
            cv2.imwrite(str(out / (p.stem + ".jpg")), f, [cv2.IMWRITE_JPEG_QUALITY, 95])
            if first <= i < last: ff.stdin.write(f.tobytes())
    ff.stdin.close()
    if ff.wait(): raise SystemExit("ffmpeg failed")
    print(len(src), "frames,", last - first, "of them ->", mp4.name)


if __name__ == "__main__": main()
