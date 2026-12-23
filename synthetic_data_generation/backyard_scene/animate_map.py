"""The yard and, below it, every frame's embedding as it arrives -> results/backyard_embedding_map.mp4 (1440x1440, the yard at its native 1280x720).

One dot = one frame, 2D PCA. Colour = whether the doe is really in view, from the 3D scene; Gemma never sees it.

  python animate_map.py [--stills 60,300]     # every frame has a dot, the moment it is shown
  python animate_map.py --live                # the run logged by live.py: a dot appears when its embedding arrived
"""
import subprocess, sys
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from common import *
from publish import publish

S, TILE, PANEL, SS = 1440, (80, 112, 1280, 720), (277, 892, 1163, 1384), 2   # the map is centred under the yard, halfway between full width and square
CREDIT = (("LI", "Jeremy Park, PhD"), ("X", "@jeremyparkphd"))
font = lambda sz, bold=False: ImageFont.truetype("/System/Library/Fonts/HelveticaNeue.ttc", sz, index=1 if bold else 0)


def main():
    X, _, y, _ = load(); n = len(X); live = np.load(HERE / "data" / "live.npz") if "--live" in sys.argv else None; Q, e, L = pca(X, X if live is None else live["X"]); print("PCA variance shown:", e.round(3)); vid = frames(); b = PANEL; w, h = b[2] - b[0] - 2, b[3] - b[1] - 2; pad = 40; lo, hi = np.minimum(Q.min(0), L.min(0)), np.maximum(Q.max(0), L.max(0))     # the layout is fixed by the offline run
    P = np.stack([pad + (L[:, 0] - lo[0]) / (hi[0] - lo[0]) * (w - 2 * pad), h - pad - (L[:, 1] - lo[1]) / (hi[1] - lo[1]) * (h - 2 * pad)], 1)
    still = [int(v) for v in sys.argv[sys.argv.index("--stills") + 1].split(",")] if "--stills" in sys.argv else None; out = HERE / "results" / ("backyard_embedding_map.mp4" if live is None else "backyard_embedding_map_live.mp4")
    ff = None if still else subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{S}x{S}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "17", "-movflags", "+faststart", str(out)], stdin=subprocess.PIPE)
    x, right = TILE[0], TILE[0] + TILE[2]; base = Image.new("RGB", (S, S)); d = ImageDraw.Draw(base); d.text((x, 16), "Detecting scene changes using EmbeddingGemma 2", font=font(44, True), fill=(255, 255, 255)); d.text((x, 72), "Synthetic scene created with Opus 5.6 + Blender", font=font(24), fill=(160, 160, 160)); d.text((x, 868), "Frame embeddings" + (" (live using VLM Run)" if live is not None else ""), font=font(27, True), fill=(225, 225, 225), anchor="lm"); d.rectangle([b[0], b[1], b[2] - 1, b[3]], outline=(60, 60, 60)); F = font(27, True); wide = max(124, 30 + max(d.textlength(name, font=F) for name, _, _ in LEVELS)); side = round((b[2] + right - wide) / 2)      # the LIVE badge and the legend sit centred between the map and the right edge of the yard
    for j, (name, _, c) in enumerate(LEVELS): q = b[1] + 92 + 46 * j; d.ellipse([side, q - 9, side + 18, q + 9], fill=c); d.text((side + 30, q), name, font=F, fill=c, anchor="lm")
    f = font(24); d.text((x, S - 20), "1 dot = 1 frame, 2D PCA" if live is None else "1 dot = 1 embedded frame, 2D PCA", font=f, fill=(150, 150, 150), anchor="ls"); f = font(26, True)
    for a, v in reversed(CREDIT): d.text((right, S - 20), v, font=f, fill=(210, 210, 210), anchor="rs"); k = d.textlength(v, font=f); d.text((right - k, S - 20), a + ": ", font=f, fill=(130, 130, 130), anchor="rs"); right -= k + d.textlength(a + ": ", font=f) + 26
    lay = Image.new("RGB", (w * SS, h * SS)); D = ImageDraw.Draw(lay)
    first, last = (round(v * FPS) for v in CFG["show_s"])                    # the videos show only this part; the embeddings and charts use every frame
    of = np.arange(n) if live is None else live["k"]; when = of / FPS if live is None else live["recv"]; now = None; dots = list(range(len(of)))        # those from before the video starts are on the map from its first frame
    for i in range(first, min(last, n)):
        while dots and when[dots[0]] <= i / FPS + 1e-6: now = dots.pop(0); q, r = P[now] * SS, 5.5 * SS; D.ellipse([q[0] - r, q[1] - r, q[0] + r, q[1] + r], fill=tuple(int(v * .8) for v in LEVELS[y[of[now]]][2]))
        if still and i not in still: continue
        img = base.copy(); d = ImageDraw.Draw(img); x0, y0, tw, th = TILE; pic = Image.open(vid[i]); assert pic.size == (tw, th); img.paste(pic, (x0, y0))
        if y[i]: d.rectangle([x0 - 5, y0 - 5, x0 + tw + 4, y0 + th + 4], outline=LEVELS[y[i]][2], width=5)
        img.paste(lay.resize((w, h), Image.LANCZOS), (b[0] + 1, b[1] + 1))
        if now is not None: q = P[now] + np.array(b[:2]) + 1; d.ellipse([q[0] - 14, q[1] - 14, q[0] + 14, q[1] + 14], fill=(0, 0, 0), outline=(255, 255, 255), width=3); d.ellipse([q[0] - 8, q[1] - 8, q[0] + 8, q[1] + 8], fill=LEVELS[y[of[now]]][2])
        if live is not None: u = side; d.rounded_rectangle([u, b[1], u + 124, b[1] + 48], radius=11, fill=(220, 38, 38)); a = .675 + .325 * np.cos(2 * np.pi * (i - first) / FPS / 1.6); white = lambda v: tuple(round(c + v * (255 - c)) for c in (220, 38, 38)); d.ellipse([u + 12, b[1] + 12, u + 36, b[1] + 36], fill=white(.35 * a)); d.ellipse([u + 16, b[1] + 16, u + 32, b[1] + 32], fill=white(a)); d.text((u + 43, b[1] + 25), "LIVE", font=font(27, True), fill=(255, 255, 255), anchor="lm")
        if still: (HERE / "data" / "stills").mkdir(exist_ok=True); img.save(HERE / "data" / "stills" / f"map_{i:04d}.png")
        else: ff.stdin.write(img.tobytes())
    if ff: ff.stdin.close(); assert ff.wait() == 0; print("wrote", out.name); publish("deer")


if __name__ == "__main__":
    main()
