"""Empty street to heavy traffic in four conditions -> results/traffic_embedding_map.mp4 (1080x1080).

Top: the same camera and the same traffic in each weather, in sync. Bottom: every frame's embedding, 2D PCA.
Colour = how many vehicles are in view. A vehicle only starts adding dots once one is past an invisible line on the road.

  python animate_map.py [--stills 60,130]
"""
import subprocess, sys
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from common import *
from publish import publish

S, TW, TH, GAP, X0, Y0 = 1080, 512, 288, 8, 24, 92
PANEL = (24, 736, 1056, 1032)
CREDIT = (("LI", "Jeremy Park, PhD"), ("X", "@jeremyparkphd")); SS = 2
font = lambda sz, bold=False: ImageFont.truetype("/System/Library/Fonts/HelveticaNeue.ttc", sz, index=1 if bold else 0)


def pca(X, keep):
    mu = X[keep].mean(0); U, s, V = np.linalg.svd(X[keep] - mu, full_matrices=False); return (X - mu) @ V[:2].T, (s ** 2 / (s ** 2).sum())[:2]


def fit(Q, box, keep, pad=(30, 30)):
    lo, hi = Q[keep].min(0), Q[keep].max(0); w, h = box[2] - box[0] - pad[0] - 30, box[3] - box[1] - 2 * pad[1]
    return np.stack([pad[0] + (Q[:, 0] - lo[0]) / (hi[0] - lo[0]) * w, pad[1] + h - (Q[:, 1] - lo[1]) / (hi[1] - lo[1]) * h], 1)


def main():
    X, B = load(); names = list(X); n = min(map(len, X.values())); m = len(names); tr = Truth(n); e = tr.empty; add = e | tr.past; T = np.tile(add, m); who = tr.level + 1        # 0 = nothing past the line
    raw, e1 = pca(np.concatenate([X[s][:n] for s in names]), T)
    print("PCA variance shown:", e1.round(3))
    P = fit(raw, PANEL, T, (122, 30)).reshape(m, n, 2)                            # room for the scene names on the left
    vid = [sorted((HERE / "data" / "scenes" / s / "video").glob("*.jpg"))[:n] for s in names]
    col = [LEVELS[w - 1][3] if w else EMPTY for w in who]; F = dict(t=font(34, True), s=font(18), l=font(18, True), tile=font(18, True), h=font(19, True))
    still = [int(v) for v in sys.argv[sys.argv.index("--stills") + 1].split(",")] if "--stills" in sys.argv else None
    out = HERE / "results" / "traffic_embedding_map.mp4"
    ff = None if still else subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{S}x{S}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-movflags", "+faststart", str(out)], stdin=subprocess.PIPE)
    base = Image.new("RGB", (S, S)); d = ImageDraw.Draw(base)
    d.text((24, 16), "Detecting scene changes using EmbeddingGemma 2", font=F["t"], fill=(255, 255, 255)); d.text((24, 60), "Synthetic scenes created with Opus 5.6 + Blender", font=F["s"], fill=(150, 150, 150))
    b = PANEL; d.text((b[0], 702), "Frame embeddings", font=F["h"], fill=(225, 225, 225)); d.rectangle([b[0], b[1] - 4, b[2], b[3]], outline=(48, 48, 48))
    q = b[2]                                                                     # colour key, on the same row as the map's title
    for name, c in reversed([("Empty", EMPTY)] + [(l[0], l[3]) for l in LEVELS]):
        d.text((q, 702), name, font=F["l"], fill=c, anchor="ra"); q -= d.textlength(name, font=F["l"]) + 20
        d.ellipse([q, 706, q + 12, 718], fill=c); q -= 20
    d.text((24, S - 16), "1 dot = 1 frame, 2D PCA. Distant cars add no dots.", font=F["s"], fill=(150, 150, 150), anchor="ls"); right = S - 24
    for a, b in reversed(CREDIT):
        d.text((right, S - 16), b, font=F["s"], fill=(180, 180, 180), anchor="rs"); w = d.textlength(b, font=F["s"]); d.text((right - w, S - 16), a + ": ", font=F["s"], fill=(120, 120, 120), anchor="rs"); right -= w + d.textlength(a + ": ", font=F["s"]) + 18
    b = PANEL; lay = Image.new("RGB", ((b[2] - b[0] - 2) * SS, (b[3] - b[1] - 2) * SS)); D = ImageDraw.Draw(lay)
    for i in range(n):
        for s in range(m) if add[i] else ():
            q = P[s, i] * SS; r = 2.9 * SS; D.ellipse([q[0] - r, q[1] - r, q[0] + r, q[1] + r], fill=tuple(int(v * (.85 if who[i] else .6)) for v in col[i]))
        if still and i not in still: continue
        img = base.copy(); d = ImageDraw.Draw(img)
        for s in range(m):
            x, y = X0 + (s % 2) * (TW + GAP), Y0 + (s // 2) * (TH + GAP); img.paste(Image.open(vid[s][i]).resize((TW, TH), Image.LANCZOS), (x, y))
            t = SCENES[s]["title"]; d.rectangle([x, y, x + 16 + d.textlength(t, font=F["tile"]), y + 28], fill=(0, 0, 0)); d.text((x + 8, y + 4), t, font=F["tile"], fill=(255, 255, 255))
            if who[i]: d.rectangle([x, y, x + TW - 1, y + TH - 1], outline=col[i], width=3)
        img.paste(lay.resize((b[2] - b[0] - 2, b[3] - b[1] - 2), Image.LANCZOS), (b[0] + 1, b[1] + 1)); o = np.array(b[:2]) + 1
        for s in range(m):
            if add[i]: q = P[s, i] + o; d.ellipse([q[0] - 6, q[1] - 6, q[0] + 6, q[1] + 6], fill=col[i], outline=(255, 255, 255), width=2)
            t = SCENES[s]["title"]; w = d.textlength(t, font=F["l"]); at = (P[s][e][:, 0].min() + o[0] - 10 - w, np.median(P[s][e][:, 1]) + o[1] - 11)
            d.text((float(np.clip(at[0], b[0] + 5, b[2] - w - 5)), float(np.clip(at[1], b[1] + 2, b[3] - 25))), t, font=F["l"], fill=(235, 235, 235), stroke_width=3, stroke_fill=(0, 0, 0))
        if still: img.save(HERE / "data" / "stills" / f"wm_{i:04d}.png")
        else: ff.stdin.write(img.tobytes())
    if ff: ff.stdin.close(); assert ff.wait() == 0; print("wrote", out); publish("traffic")


if __name__ == "__main__":
    main()
