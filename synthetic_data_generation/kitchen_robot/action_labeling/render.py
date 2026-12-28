"""Draw the labeled video: masks, the current action and the Action Timeline.

  python render.py                      # -> data/laundry_robot_action_labels.mp4
  python render.py --stills 48,132      # only these frames, side by side -> data/stills.png

The layout follows https://github.com/jeremyipark/auto-labeling-demos (robotics_action_labeling).
"""
import argparse, json, subprocess
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import cv2
import numpy as np
import segment
from common import ACTIONS, CLIP, DATA, MASKS, OTHER, STEPS, active_step, read
from PIL import Image, ImageDraw, ImageFont

TITLE = "Synthetic Data + Action Labeling"
SUBTITLE = "Created with Opus 5.6 + Blender, auto-labeled with SAM 3.1 + Qwen 4"
HEADING, LABELED_BY = "Action Timeline", "(labeled by Qwen 4)"
CREDIT = (("LI: ", "Jeremy Park, PhD"), ("X: ", "@jeremyparkphd"))              # bottom right; () for none
COLORS = {"robotic arm": (59, 130, 246), "stack of towels": (236, 72, 153), "towel": (168, 85, 247), "plant": (34, 197, 94), "plate": (245, 158, 11),
          "bowl": (13, 148, 136), "cup": (239, 68, 68), "apples": (249, 115, 22), "spoon": (234, 190, 20)}                # RGB, as in ../segment.py
SIZE, VW, VH, TOP, ALPHA = 1080, 1024, 576, 177, .42
X0, X1, ROW, ROW_H = 28, SIZE - 28, 839, 100                  # the timeline
WHITE = (255, 255, 255, 255)


def font(size, bold=True):
    try:
        return ImageFont.truetype("/System/Library/Fonts/Avenir Next.ttc", size, index=0 if bold else 5)
    except OSError:
        return ImageFont.load_default(size)


def pill(d, x, y, text, f, fill, pad, radius):
    l, t, r, b = d.textbbox((0, 0), text, font=f)
    w, h = r - l + 2 * pad[0], b - t + 2 * pad[1]
    d.rounded_rectangle((x, y, x + w, y + h), radius=radius, fill=fill)
    d.text((x + pad[0] - l, y + pad[1] - t), text, font=f, fill=(255, 255, 255))
    return w


def draw_masks(img, masks):
    """Colored fill and outline on each object, without name tags."""
    out = cv2.resize(img, (VW, VH), interpolation=cv2.INTER_CUBIC)
    over, outlines = out.copy(), []
    for name, m in masks:
        m, bgr = cv2.resize(np.unpackbits(m, axis=1).astype(np.float32), (VW, VH), interpolation=cv2.INTER_LINEAR) > .5, COLORS[name][::-1]
        if m.any():
            over[m] = bgr
            outlines.append((bgr, cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]))
    out = cv2.addWeighted(over, ALPHA, out, 1 - ALPHA, 0)
    for c, cn in outlines:
        cv2.drawContours(out, cn, -1, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.drawContours(out, cn, -1, c, 1, cv2.LINE_AA)
    return out


def block_name(layer, d, text, x0, x1):
    """The action's name on its block, smaller or upright when the block is narrow."""
    w = x1 - x0
    for size in (18, 15, 13):
        f = font(size)
        l, t, r, b = d.textbbox((0, 0), text, font=f)
        if r - l <= w - 6:
            return d.text((x0 + (w - (r - l)) // 2 - l, ROW + (ROW_H - (b - t)) // 2 - t), text, font=f, fill=WHITE)
    f = font(15)
    l, t, r, b = d.textbbox((0, 0), text, font=f)
    tile = Image.new("RGBA", (r - l + 2, b - t + 2), (255, 255, 255, 0))
    ImageDraw.Draw(tile).text((1 - l, 1 - t), text, font=f, fill=WHITE)
    tile = tile.rotate(90, expand=True)
    layer.alpha_composite(tile, (x0 + (w - tile.width) // 2, ROW + (ROW_H - tile.height) // 2))


def page(video, t, dur, steps):
    canvas = Image.new("RGBA", (SIZE, SIZE), (0, 0, 0, 255))
    layer = Image.new("RGBA", (SIZE, SIZE), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    d.text((SIZE // 2, 81), TITLE, font=font(52), fill=WHITE, anchor="ms")
    d.text((SIZE // 2, 133), SUBTITLE, font=font(27, False), fill=(190, 196, 206, 255), anchor="ms")

    vx = (SIZE - VW) // 2
    canvas.paste(Image.fromarray(video[..., ::-1]), (vx, TOP))
    d.rectangle((vx, TOP, vx + VW, TOP + VH), outline=(42, 46, 58, 255), width=1)
    cur = active_step(steps, t)
    color = ACTIONS.get(cur["action"], OTHER) if cur else OTHER
    target = cur["object"] if cur and cur["object"] != "none" else ""
    if cur:
        x, y = vx + 20, TOP + VH - 86
        w = pill(d, x, y, cur["action"], font(38), color + (245,), (24, 12), 14)
        if target:
            pill(d, x + w + 12, y + 1, target, font(36, False), (16, 18, 24, 225), (22, 12), 14)

    at = lambda s: X0 + int(round(s / dur * (X1 - X0)))
    d.text((X0, ROW - 26), HEADING, font=font(24), fill=WHITE, anchor="ls")
    d.text((X0 + d.textlength(HEADING + " ", font=font(24)), ROW - 26), LABELED_BY, font=font(20, False), fill=(190, 196, 208, 255), anchor="ls")
    d.text((X1, ROW - 26), f"{t:04.1f}s / {dur:.3g}s", font=font(20, False), fill=(190, 196, 208, 255), anchor="rs")
    f = font(17, False)
    for s in range(0, int(dur) + 1, 2):                       # the seconds, under the blocks
        x, w = at(s), d.textlength(f"{s}s", font=f)
        d.line([(x, ROW + ROW_H + 5), (x, ROW + ROW_H + 12)], fill=(90, 96, 112, 255), width=1)
        d.text((min(max(X0, x - w / 2), X1 - w), ROW + ROW_H + 32), f"{s}s", font=f, fill=(160, 166, 180, 255), anchor="ls")
    d.rounded_rectangle((X0, ROW, X1, ROW + ROW_H), radius=10, fill=(24, 26, 34, 255))
    for s in steps:
        a, b = at(s["start_s"]), at(s["end_s"])
        if b - a < 3:
            continue
        box = (a + 1, ROW + 2, max(a + 2, b - 1), ROW + ROW_H - 2)
        d.rounded_rectangle(box, radius=8, fill=ACTIONS.get(s["action"], OTHER) + (255 if s is cur else 205,))
        if s is cur:
            d.rounded_rectangle(box, radius=8, outline=WHITE, width=2)
        block_name(layer, d, s["action"], box[0], box[2])
    x = at(t)
    d.line([(x, ROW - 6), (x, ROW + ROW_H + 6)], fill=WHITE, width=2)
    d.polygon([(x - 6, ROW - 12), (x + 6, ROW - 12), (x, ROW - 4)], fill=WHITE)

    f = font(19, False)
    x = X1
    for who, name in reversed(CREDIT):
        for text, c in ((name, (180, 180, 180, 255)), (who, (120, 120, 120, 255))):
            d.text((x, 1035), text, font=f, fill=c, anchor="rs")
            x -= d.textlength(text, font=f)
        x -= 22
    return np.asarray(Image.alpha_composite(canvas, layer).convert("RGB"))


def draw(job, dur, steps):
    t, img, masks = job
    return page(draw_masks(img, masks), t, dur, steps)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", type=Path, default=CLIP)
    ap.add_argument("--stills")
    ap.add_argument("--out", type=Path, default=DATA / "laundry_robot_action_labels.mp4")
    a = ap.parse_args()
    for f in (MASKS, STEPS):
        if not f.exists():
            raise SystemExit(f"{f} not found; run segment.py and label.py first")
    frames, fps = read(a.video)
    masks, _ = segment.load(MASKS, len(frames))
    jobs = [(i / fps, img, m) for i, (img, m) in enumerate(zip(frames, masks))]
    paint = partial(draw, dur=len(frames) / fps, steps=json.loads(STEPS.read_text())["steps"])
    if a.stills:
        Image.fromarray(np.hstack([paint(jobs[int(i)]) for i in a.stills.split(",")])).save(DATA / "stills.png")
        raise SystemExit
    color = ["-vf", "scale=out_color_matrix=bt709:out_range=tv", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709"]
    ff = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{SIZE}x{SIZE}", "-r", str(fps), "-i", "-", *color,
                           "-c:v", "libx264", "-crf", "16", "-preset", "medium", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(a.out)], stdin=subprocess.PIPE)
    with ProcessPoolExecutor(4) as pool:
        for im in pool.map(paint, jobs, chunksize=4):
            ff.stdin.write(im.tobytes())
    ff.stdin.close()
    if ff.wait():
        raise SystemExit("ffmpeg failed")
    print(a.out)
