"""16:9 image to share: hip angle against power for every rep, with p-values and stills.

    python power_share.py --li "Your Name" --x @handle     # after main.py

Left: every rep, with the trend line through the middle of the plot. Right: six factors
with p-values (bar = strength of the link, white = p < 0.05), above the strongest rep at
the bottom and top. Writes power_share.png into a new data/output/social_<timestamp>/. The numbers come from
power_stats.py, whose plot is the full check.
"""

from __future__ import annotations

import argparse
import sys

import cv2
import numpy as np

import config as cfg
import power_stats
from average_form import load_clip
from compare_sets import TILE, TILE_H, _rgb2bgr, build_tiles, crop_boxes
from main import find_clips, set_number
from src import biomech as bio, social
from src.panel import _draw_credit, _face, _rgb, _text, credit_lines
from src.text import resolve_font

W, H = 1920, 1080
LEFT, TOP, BOTTOM, GAP = 56, 172, 1000, 16
PLOT_R = 1130                   # the scatter's right edge
THUMB_H = 400
THUMB_W = round(THUMB_H * TILE / TILE_H)
BG, FG, MUTED = "#14161a", "#f2f4f7", "#8b9199"          # black, white and gray; color is in the stills
DOT, GRID, WEAK = "#6b7280", "#2a2e35", "#4b515b"
NAMES = {"hip_ext_vel_dps": "Hip speed", "hip_bottom_deg": "Hip angle at bottom", "knee_ext_vel_dps": "Knee speed",
         "number": "Rep number", "trunk_bottom_deg": "Torso lean", "hip_top_deg": "Hip angle at top",
         "knee_top_deg": "Knee angle at top"}


def best_rep_thumbs(rows, sets, y):
    """(bottom, top) stills of the strongest rep in the set with the highest average power."""
    best_set = max(np.unique(sets), key=lambda s: y[sets == s].mean())
    clips = {set_number(c): c for c in find_clips([cfg.INPUT])}
    clip = load_clip(clips[best_set]) if best_set in clips else None
    if clip is None:
        return None
    mech = bio.analyze(clip["analysis"], clip["by_index"], clip["n_frames"], aspect=clip["aspect"],
                       scale=clip["scale"], mass_kg=cfg.KETTLEBELL_WEIGHT_KG, cfg=cfg)
    rep = max(mech.reps, key=lambda r: r.peak_power_w)
    bot = rep.bottom_frame                  # the bell's highest point in the second after the bottom:
    cy = np.asarray(clip["track"].per_frame_cy, float)[bot:bot + int(1.2 * clip["fps"])]
    top = bot + int(np.nanargmin(cy))       # (image y: smaller = higher)
    tiles = build_tiles(clip, mech, crop_boxes([clip])[0], {bot, top}, label_scale=1.0)
    read = lambda k: cv2.resize(cv2.imdecode(np.frombuffer(tiles[k], np.uint8), cv2.IMREAD_COLOR),
                                (THUMB_W, THUMB_H), interpolation=cv2.INTER_AREA)
    return read(bot), read(top)


def base(thumbs, rows, sets, font):
    img = np.zeros((H, W, 3), np.uint8)
    img[:] = _rgb2bgr(BG)
    for i, t in enumerate(thumbs):
        x = W - LEFT - THUMB_W if i else W - LEFT - 2 * THUMB_W - GAP
        img[BOTTOM - THUMB_H:BOTTOM, x:x + THUMB_W] = t
    _text(img, [("What affects kettlebell swing power?", (LEFT, 78), 68, _rgb(FG), "lm")], font)
    cfg.CREDIT_COLOR, cfg.CREDIT_LABEL_COLOR = _rgb2bgr(FG), _rgb2bgr(MUTED)     # light on dark
    _draw_credit(img, font, cfg=cfg, scale=1.4, footer=44 if credit_lines(cfg) else 0)
    return img


def draw_factors(img, stats, font):
    """Six factors, stacked: name, a bar for the strength of the link (|r|), p."""
    keep = {s[0] for s in sorted(stats, key=lambda s: s[3])[:6]}
    top6 = [s for s in stats if s[0] in keep]
    x0, x1 = W - LEFT - 2 * THUMB_W - GAP, W - LEFT
    bx0, bx1, step = x0 + 322, x1 - 112, 58
    texts = [("p-value", (x1, TOP + 16), 28, _rgb(MUTED), "rm")]
    for i, (key, _, r, p) in enumerate(top6):
        yy, sig = TOP + 70 + i * step, p < 0.05
        ink = _rgb(FG if sig else MUTED)
        x = int(bx0 + (bx1 - bx0) * abs(r) / abs(top6[0][2]))
        cv2.rectangle(img, (bx0, yy - 13), (x, yy + 13), _rgb2bgr(FG if sig else WEAK), -1)
        texts += [(NAMES[key], (x0, yy), 30, ink, "lm"),
                  (f"{p:.2f}" if p >= 0.01 else "<0.01", (x1, yy), 32, ink, "rm")]
    _text(img, texts, font)


def draw_scatter(img, rows, y, sets, font):
    """Every rep. The angle axis runs backwards, so deeper is to the right. Both axes are
    centered on the average rep, which the trend line always passes through."""
    x = np.array([r["hip_bottom_deg"] for r in rows], float)
    gx0, gx1, gy0, gy1 = LEFT + 84, PLOT_R, TOP + 44, BOTTOM - 84
    span = lambda v: (v.mean() - np.abs(v - v.mean()).max() * 1.08, v.mean() + np.abs(v - v.mean()).max() * 1.08)
    (xlo, xhi), (ylo, yhi) = span(x), span(y)
    X = lambda v: int(gx1 - (v - xlo) / (xhi - xlo) * (gx1 - gx0))
    Y = lambda v: int(gy1 - (v - ylo) / (yhi - ylo) * (gy1 - gy0))
    texts = []
    for v in np.arange(np.ceil(ylo / 100) * 100, yhi + 1, 100):
        cv2.line(img, (gx0, Y(v)), (gx1, Y(v)), _rgb2bgr(GRID), 2)
        texts.append((f"{v:.0f}", (gx0 - 14, Y(v)), 26, _rgb(MUTED), "rm"))
    for v in np.arange(np.ceil(xlo / 5) * 5, xhi + 0.1, 5):
        texts.append((f"{v:.0f}\u00b0", (X(v), gy1 + 28), 26, _rgb(MUTED), "mm"))
    m, c = np.polyfit(x, y, 1)
    print(f"  slope: {-m:.1f} W per degree deeper, r = {np.corrcoef(-x, y)[0, 1]:.2f}")
    ends = [(X(v), Y(m * v + c)) for v in (x.max(), x.min())]
    cv2.line(img, *ends, _rgb2bgr(FG), 7, cv2.LINE_AA)
    for xi, yi in zip(x, y):
        cv2.circle(img, (X(xi), Y(yi)), 12, _rgb2bgr(BG), -1, cv2.LINE_AA)
        cv2.circle(img, (X(xi), Y(yi)), 10, _rgb2bgr(DOT), -1, cv2.LINE_AA)
    texts += [("Power (W)", (LEFT, TOP + 16), 30, _rgb(FG), "lm"),
              (f"{len(rows)} reps, {len(np.unique(sets))} sets, {cfg.KETTLEBELL_WEIGHT_LB:g} lbs", (gx1, TOP + 16), 28, _rgb(MUTED), "rm"),
              ("Hip angle at bottom", (gx0, gy1 + 72), 30, _rgb(FG), "lm"),
              ("deeper", (gx1 - 62, gy1 + 72), 28, _rgb(MUTED), "rm")]
    ya = gy1 + 74
    cv2.line(img, (gx1 - 48, ya), (gx1 - 10, ya), _rgb2bgr(MUTED), 4, cv2.LINE_AA)
    cv2.fillConvexPoly(img, np.array([(gx1, ya), (gx1 - 16, ya - 11), (gx1 - 16, ya + 11)], np.int32),
                       _rgb2bgr(MUTED), cv2.LINE_AA)
    _text(img, texts, font)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    for flag in ("--li", "--x", "--ig"):
        ap.add_argument(flag, metavar="TEXT")
    args = ap.parse_args(argv)
    handles = [(k, v) for k, v in (("LI", args.li), ("X", args.x), ("IG", args.ig)) if v]
    if handles:
        cfg.CREDIT = handles
    data = power_stats.load()
    if data is None:
        return 1
    rows, sets, y, stats = data
    stills = best_rep_thumbs(rows, sets, y)
    if stills is None:
        print("No cached results for the strongest set. Run `python main.py` first.")
        return 1
    font = resolve_font(cfg.PANEL_FONT, cfg.PANEL_FONT_INDEX)
    out = social.new_folder(cfg.OUTPUT_DIR, cfg.RUN_STAMP_FORMAT)
    img = base(stills, rows, sets, font)
    draw_factors(img, stats, font)
    draw_scatter(img, rows, y, sets, font)
    cv2.imwrite(str(out / "power_share.png"), img)
    print(f"  -> {out / 'power_share.png'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
