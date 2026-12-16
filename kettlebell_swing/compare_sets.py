"""Two sets side by side, rep for rep in sync, same athlete height and floor line.

    python compare_sets.py 2 9 --outro 20     # after main.py; cached results only

--outro adds the takeaway: each set's most powerful rep replayed. It pauses at the
bottom, where the footage fades out to leave just the hip angle, and at the top.
Also saves a thumbnail of the last rep at the top. Both go into a new
data/output/social_<timestamp>/ (see src/social.py), the newest of which holds everything to post.

Each rep is retimed (a few %) so backswing, top and backswing land on the same
frames in both columns, as in the summary video. Under each set: peak bell
power per rep (dots on one shared scale) and hip angle at the bottom,
filled in as each rep peaks. The more powerful set is green and the other orange; inside a
set, the weaker reps are a softer tint, so color compares these reps only; it is not a form grade.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
from rich.console import Console

import config as cfg
import hinge_power
import power_stats
from average_form import cycles, load_clip
from main import find_clips, set_number
from src import biomech as bio, social, video
from src.comet import Comet
from src.panel import _draw_credit, _rgb, _text, credit_lines
from src.render import _draw_kettlebell
from src.text import resolve_font
from src.thumbs import annotate, draw_near_side

console = Console()
W, H = 1440, 1440
MARGIN, GAP = 24, 24
TILE, TILE_H = (W - 2 * MARGIN - GAP) // 2, 870     # each video's width and height
LABEL_H = 28                               # top margin above the video
TITLE_H = 84                               # title strip under the video
BG = "#14161a"
FG, MUTED, BAND = "#f2f4f7", "#8b9199", "#1d2026"
GOOD, BAD = "#51cf66", "#ff9a3d"            # the more powerful set, the other set
SOFTEST = 0.45                             # a set's weakest rep is this far from its color toward white
P_LO, P_HI = 1000.0, 1500.0                # shared peak-power scale (W); widened to fit the reps
HOLD_S = 2.8
SLIDE_AT, SLIDE_S = 0.8, 0.8               # outro: when the two best reps slide together, how long
BLACKOUT, FADE_S = 0.12, 0.35              # footage brightness behind the hip angle; fade time
LABEL_SCALE = 0.6           # size of the hip angle number on the footage


def _rgb2bgr(hexcolor: str):
    return _rgb(hexcolor)[::-1]


HEADROOM = 0.19       # of the crop height, above the highest thing in the clip (head, bell)
FEET_ROOM = 0.06


def crop_geometry(clip: dict) -> tuple[float, float, float, float]:
    """(athlete_px, top_px, bottom_px, wide_px): standing height and extent, source pixels."""
    Hv, Wv = clip["export_hw"]
    norm = clip["norm"]
    ys, xs = norm[..., 1][np.isfinite(norm[..., 1])], norm[..., 0][np.isfinite(norm[..., 0])]
    lo, hi = np.percentile(ys, [0.5, 99.5]) * Hv
    wide = (np.percentile(xs, 99.5) - np.percentile(xs, 0.5)) * Wv
    return clip["scale"].span_norm * Hv, lo, hi, wide


def hinge_diagram(tile: np.ndarray, pts: np.ndarray, deg: float, color, font) -> np.ndarray:
    """The footage near black, with only shoulder-hip-knee-ankle and the hip angle filled in."""
    img = (tile * BLACKOUT).astype(np.uint8)
    sh, hip, kn, _ = pts
    a1, a2 = (np.degrees(np.arctan2(*(p - hip)[::-1])) for p in (sh, kn))
    d = (a2 - a1 + 180) % 360 - 180
    lo, hi = sorted((a1, a1 + d))
    ctr, r = tuple(int(round(v)) for v in hip), int(0.8 * np.linalg.norm(kn - hip))
    over = img.copy()
    cv2.ellipse(over, ctr, (r, r), 0, lo, hi, color, -1, cv2.LINE_AA)
    img = cv2.addWeighted(over, 0.6, img, 0.4, 0)
    cv2.ellipse(img, ctr, (r, r), 0, lo, hi, color, 5, cv2.LINE_AA)
    line = [tuple(int(round(v)) for v in p) for p in pts]
    for a, b in zip(line, line[1:]):
        cv2.line(img, a, b, (255, 255, 255), 8, cv2.LINE_AA)
    for p in line:
        cv2.circle(img, p, 9, (255, 255, 255), -1, cv2.LINE_AA)
    mid = np.radians((lo + hi) / 2)         # number just outside the open side of the angle
    x, y = hip + (r + 95 * LABEL_SCALE + 8) * np.array([np.cos(mid), np.sin(mid)])
    _text(img, [(f"{deg:.0f}\u00b0", (x, y), int(92 * LABEL_SCALE), color[::-1], "mm")], font)
    return img


def crop_boxes(clips: list[dict]) -> list[tuple[int, int, int, int]]:
    """(x0, y0, w, h) per clip: the athlete stands equally tall in each, feet on the same line."""
    geo = [(*crop_geometry(c), *c["export_hw"]) for c in clips]
    aspect = TILE / TILE_H
    want = max(max((hi - lo) / (1 - HEADROOM - FEET_ROOM), wide * 1.25 / aspect) / ph
               for ph, lo, hi, wide, _, _ in geo)
    mult = min(want, *(min(Hv, Wv / aspect) / ph for ph, _, _, _, Hv, Wv in geo))   # stay inside every frame
    hs = [mult * g[0] for g in geo]
    # feet line, as a fraction of the crop: as close to FEET_ROOM as the footage allows in all clips
    lo_f = max((g[2] - g[4] + h) / h for g, h in zip(geo, hs))
    hi_f = min(g[2] / h for g, h in zip(geo, hs))
    feet = min(max(1 - FEET_ROOM, lo_f), hi_f)
    out = []
    for c, (_, _, hi, _, Hv, Wv), h in zip(clips, geo, hs):
        w = h * aspect
        x0 = np.clip(c["crop"][0] * Wv - w / 2, 0, Wv - w)
        y0 = np.clip(hi - feet * h, 0, Hv - h)
        out.append(tuple(int(v) for v in (x0, y0, w, h)))
    return out


def build_tiles(clip: dict, mech, box: tuple, needed: set[int], callouts: dict | None = None,
                font=None, label_scale: float = LABEL_SCALE) -> dict:
    """Annotated, cropped tile (JPEG bytes) for each needed source frame. Frames in
    `callouts` ({frame: (kind, label, bgr)}) are also stored with a callout, under ("c", frame):
    kind "hip" is the hip angle on black (label = degrees), "pow" tags the bell."""
    callouts = callouts or {}
    cap = cv2.VideoCapture(str(clip["video"]))
    Wv, Hv = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    x0, y0, cw, ch = box
    s = Wv / 720
    stroke, radius = max(1, round(cfg.LINE_THICKNESS * s)), max(1, round(cfg.POINT_RADIUS * s))
    comet = Comet(width=max(1, round(cfg.BAR_TRAIL_WIDTH * s)), taper=cfg.BAR_TRAIL_TAPER,
                  opacity=cfg.BAR_TRAIL_OPACITY, fade=cfg.BAR_TRAIL_FADE, glow=cfg.BAR_TRAIL_GLOW,
                  glow_opacity=cfg.BAR_TRAIL_GLOW_OPACITY, softness=cfg.BAR_TRAIL_SOFTNESS)
    lo, hi = min(needed), max(needed)
    cap.set(cv2.CAP_PROP_POS_FRAMES, lo)
    out = {}
    for j in range(lo, hi + 1):
        ok, fr = cap.read()
        if not ok:
            break
        if j not in needed:
            continue
        clean = fr[y0:y0 + ch, x0:x0 + cw].copy() if callouts.get(j, ("",))[0] == "hip" else None
        _draw_kettlebell(fr, clip["track"], j, cfg=cfg, stroke=stroke, fps=mech.fps, comet=comet)
        persons = clip["by_index"].get(j) or []
        if clean is not None:           # skeleton but no number: what the hip angle fades from
            plain = fr.copy()
            if persons:
                draw_near_side(plain, persons[0], mech.angles.side, Wv, Hv, stroke=stroke, radius=radius)
            plain = cv2.resize(plain[y0:y0 + ch, x0:x0 + cw], (TILE, TILE_H), interpolation=cv2.INTER_AREA)
            out[("fade", j)] = cv2.imencode(".jpg", plain, [cv2.IMWRITE_JPEG_QUALITY, 94])[1].tobytes()
        if persons and np.isfinite(mech.angles.hip_deg[j]):
            annotate(fr, persons[0], mech, j, Wv, Hv, stroke=stroke, radius=radius, knee=False,
                     label=label_scale)
        tile = cv2.resize(fr[y0:y0 + ch, x0:x0 + cw], (TILE, TILE_H), interpolation=cv2.INTER_AREA)
        out[j] = cv2.imencode(".jpg", tile, [cv2.IMWRITE_JPEG_QUALITY, 94])[1].tobytes()
        if j in callouts:
            kind, label, col = callouts[j]
            to_tile = lambda k: (clip["norm"][j, k] * [Wv, Hv] - [x0, y0]) * TILE / cw
            if kind == "hip":
                near = 1 if mech.angles.side == "right" else 0
                t2 = hinge_diagram(cv2.resize(clean, (TILE, TILE_H), interpolation=cv2.INTER_AREA),
                                   np.array([to_tile(k + near) for k in (5, 11, 13, 15)]), label, col, font)
            else:
                t2 = tile.copy()
                tx, ty = (int(v) for v in to_tile(17))
                cv2.circle(t2, (tx, ty), 70, col, 6, cv2.LINE_AA)
                w_ = len(label) * 22 + 36
                lx = TILE - w_ - 14         # to the right, clear of head and bell
                ly = int(np.clip(ty + 110, 12, TILE_H - 220))
                cv2.rectangle(t2, (lx, ly), (lx + w_, ly + 62), (20, 22, 26), -1)
                cv2.rectangle(t2, (lx, ly), (lx + w_, ly + 62), col, 3)
                _text(t2, [(label, (lx + w_ // 2, ly + 33), 32, (242, 244, 247), "mm")], font)
                cv2.line(t2, (lx + w_ // 2, ly), (tx, ty + 70), col, 3, cv2.LINE_AA)
            out[("c", j)] = cv2.imencode(".jpg", t2, [cv2.IMWRITE_JPEG_QUALITY, 94])[1].tobytes()
    cap.release()
    return out


def src_frame(cyc: tuple[int, int, int], i: int, n_up: int, n_down: int) -> int:
    s0, t0, e0 = cyc
    return int(round(s0 + (t0 - s0) * i / n_up if i < n_up else t0 + (e0 - t0) * (i - n_up) / n_down))


def out_index(cyc, frame: int, n_up: int, n_down: int) -> float:
    s0, t0, e0 = cyc
    return (frame - s0) / max(t0 - s0, 1) * n_up if frame <= t0 else n_up + (frame - t0) / max(e0 - t0, 1) * n_down


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("sets", nargs=2, type=int, metavar="SET")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--thumb-only", action="store_true", help="write just the thumbnail, for trying out the layout")
    ap.add_argument("--outro", type=float, default=0.0, metavar="SEC",
                    help="after the last rep: the bell goes down, then the takeaway is spotlighted")
    credit = ap.add_argument_group("credit")
    credit.add_argument("--li", metavar="TEXT")
    credit.add_argument("--x", metavar="HANDLE")
    credit.add_argument("--ig", metavar="HANDLE")
    args = ap.parse_args(argv)

    handles = [(k, v) for k, v in (("LI", args.li), ("X", args.x), ("IG", args.ig)) if v]
    if handles:
        cfg.CREDIT = handles
    all_sets, _ = hinge_power.collect(cfg.OUTPUT_DIR)
    clips = {set_number(c): c for c in find_clips([cfg.INPUT])}
    cols = []
    for n in args.sets:
        data = load_clip(clips[n]) if n in clips else None
        if data is None or n not in {s["set"] for s in all_sets}:
            console.print(f"[red]Set {n}: no results.[/] Run `python main.py` first.")
            return 1
        mech = bio.analyze(data["analysis"], data["by_index"], data["n_frames"],
                           aspect=data["aspect"], scale=data["scale"],
                           mass_kg=cfg.KETTLEBELL_WEIGHT_KG, cfg=cfg)
        cyc = {c["rep"]: (c["start"], c["top"], c["end"]) for c in cycles(data)}
        reps = {r.number: r for r in mech.reps}
        cols.append({"set": n, "data": data, "mech": mech, "cyc": cyc, "reps": reps,
                     "up": np.mean([c[1] - c[0] for c in cyc.values()]) / data["fps"],
                     "down": np.mean([c[2] - c[1] for c in cyc.values()]) / data["fps"]})
        console.print(f"  set {n}: {len(cyc)} cycles, {len(reps)} reps with metrics")
    fps = cols[0]["data"]["fps"]
    rep_nums = sorted(set.intersection(*[set(c["cyc"]) & set(c["reps"]) for c in cols]))
    n_up = int(round(np.mean([c["up"] for c in cols]) * fps))
    n_down = int(round(np.mean([c["down"] for c in cols]) * fps))
    per = n_up + n_down
    n_rep = len(rep_nums)
    for c in cols:
        c["rn_idx"] = {rn: n for n, rn in enumerate(rep_nums)}
    n_main = n_rep * per
    font = resolve_font(cfg.PANEL_FONT, cfg.PANEL_FONT_INDEX)
    avgs = [np.mean([cc["reps"][rn].peak_power_w for rn in rep_nums]) for cc in cols]
    best_ci = int(np.argmax(avgs))
    # "Most / Least powerful set" only when that holds across every set, not just these two
    others = [np.mean([r["peak_power_w"] for r in s["reps"]]) for s in all_sets
              if s["set"] not in args.sets and s["reps"]]
    ranks = [("Most powerful set" if all(avgs[ci] >= o for o in others) else "More powerful")
             if ci == best_ci else
             ("Least powerful set" if all(avgs[ci] <= o for o in others) else "Less powerful")
             for ci in range(len(cols))]
    shown = [cc["reps"][rn] for cc in cols for rn in rep_nums]
    p_lo, p_hi = (min(P_LO, *(r.peak_power_w for r in shown)), max(P_HI, *(r.peak_power_w for r in shown)))
    pick = {ci: max(rep_nums, key=lambda rn: cols[ci]["reps"][rn].peak_power_w) for ci in range(len(cols))}

    # outro: replay each set's best rep, pausing on the hip angle and on peak power, then loop it
    for ci, c in enumerate(cols):
        s0, t0, e0 = c["cyc"][pick[ci]]
        r = c["reps"][pick[ci]]
        c["bot"] = int(np.clip(r.bottom_frame, s0, t0 - 2))
        cy = np.asarray(c["data"]["track"].per_frame_cy, float)[s0:e0 + 1]       # image y: smaller = higher
        c["pk"] = int(np.clip(s0 + int(np.nanargmin(cy)), c["bot"] + 1, e0 - 1))    # the bell's apex
    ub = float(np.mean([out_index(c["cyc"][pick[i]], c["bot"], n_up, n_down) for i, c in enumerate(cols)])) / per
    up = float(np.mean([out_index(c["cyc"][pick[i]], c["pk"], n_up, n_down) for i, c in enumerate(cols)])) / per
    ub = min(ub, up - 0.06)
    plan = []                           # (u along the best rep 0..1, phase)
    if args.outro:
        slow = 0.7
        hold_hip, hold_pow = int(3.8 * fps), int(2.8 * fps)
        seg = lambda u0, u1, ph: plan.extend((u0 + (u1 - u0) * n / max(4, round(abs(u1 - u0) * per / slow)), ph)
                                              for n in range(max(4, round(abs(u1 - u0) * per / slow))))
        seg(0.0, ub, "hip"); plan += [(ub, "hip")] * hold_hip
        seg(ub, up, "pow"); plan += [(up, "pow")] * hold_pow
        seg(up, 1.0, "loop")
        loops = max(2, round((args.outro * fps - n_main - len(plan)) / per))
        plan += [(n / per, "loop") for _ in range(loops) for n in range(per)]
    else:
        plan = [(1.0, "loop")] * int(HOLD_S * fps)
    n_out = n_main + len(plan)
    starts = {"hip": 0, "pow": next((n for n, (u, ph) in enumerate(plan) if ph == "pow" and u == up), 0),
              "loop": next(n for n, (_, ph) in enumerate(plan) if ph == "loop")}
    hip_hold = [n_main + n for n, (u, ph) in enumerate(plan) if ph == "hip" and u == ub]
    console.print(f"  outro: {len(plan) / fps:.1f} s, total {n_out / fps:.1f} s  (hip pause at u={ub:.2f}, peak pause at u={up:.2f})")

    def outro_src(ci: int, u: float) -> int:
        s0, t0, e0 = cols[ci]["cyc"][pick[ci]]
        return int(round(np.interp(u, [0, ub, up, 1], [s0, cols[ci]["bot"], cols[ci]["pk"], e0])))

    for c, box in zip(cols, crop_boxes([c["data"] for c in cols])):
        c["box"] = box
        tall = c["data"]["scale"].span_norm * c["data"]["export_hw"][0] * TILE_H / box[3]
        console.print(f"  set {c['set']}: crop {box[2]}x{box[3]} at {box[0]},{box[1]}, athlete {tall:.0f}px tall")
    for ci, c in enumerate(cols):
        needed = set()
        for k, rn in enumerate(rep_nums):
            for i in range(per):
                needed.add(src_frame(c["cyc"][rn], i, n_up, n_down))
        needed |= {outro_src(ci, u) for u, _ in plan}
        r = c["reps"][pick[ci]]
        colr = _rgb2bgr(GOOD if ci == best_ci else BAD)
        callouts = {c["bot"]: ("hip", r.hip_bottom_deg, colr),
                    c["pk"]: ("pow", f"POWER  {r.peak_power_w:.0f} W", colr)}
        c["tiles"] = build_tiles(c["data"], c["mech"], c["box"], needed, callouts, font)
        console.print(f"  set {c['set']}: {len(c['tiles'])} tiles")

    py = LABEL_H + TILE_H + TITLE_H + 6
    lab_w = 195
    col_w = (TILE - lab_w) / max(n_rep, 1)
    r_num = py                              # "Rep  1 2 3 4 5"
    r_fold = py + 30                        # hip angle numbers first, then power
    r_pow, h_pow = r_fold + 70, 282
    yd = lambda v, lo, hi, top, h: top + h - 20 - (np.clip(v, lo, hi) - lo) / (hi - lo) * (h - 92)

    base = np.zeros((H, W, 3), np.uint8)
    base[:] = _rgb2bgr(BG)
    _draw_credit(base, font, cfg=cfg, scale=1.4, footer=44 if credit_lines(cfg) else 0)

    dst = args.out or (social.new_folder(cfg.OUTPUT_DIR, cfg.RUN_STAMP_FORMAT)
                       / (f"compare_set{args.sets[0]:02d}_vs_set{args.sets[1]:02d}"
                          + ("_takeaway" if args.outro else "") + ".mp4"))
    dst.parent.mkdir(parents=True, exist_ok=True)
    raw = dst.with_name("_raw_" + dst.name)
    writer = cv2.VideoWriter(str(raw), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))

    bottom = H - 52
    best, other = (cols[ci]["reps"][pick[ci]] for ci in (best_ci, 1 - best_ci))
    # the pills between the two reps say how the right-hand rep differs from the left-hand one, in
    # words, since a bare "+7" reads as good when a bigger hip angle is a shallower hinge
    left, right = (cols[ci]["reps"][pick[ci]] for ci in (0, 1))
    d_hip = round(right.hip_bottom_deg) - round(left.hip_bottom_deg)
    d_pow = round(right.peak_power_w) - round(left.peak_power_w)
    gaps = {"hip": f"{abs(d_hip)}\u00b0 " + ("less deep" if d_hip > 0 else "deeper") if d_hip else "same depth",
            "pow": f"{abs(d_pow)} W " + ("more" if d_pow > 0 else "less") if d_pow else "same power"}
    # only claim it when every set together backs it, and these two reps show it
    stats = power_stats.load() if args.outro else None
    takeaway = "Correlation between hip angle and power" if (
        stats and power_stats.deeper_is_stronger(stats[-1])
        and best.hip_bottom_deg < other.hip_bottom_deg
        and best.peak_power_w > other.peak_power_w) else ""
    CARD_W, CARD_X = 290, (452, 988)                    # the two reps, either side of the pills
    PILL_W, PILL_H, PILL_BG = 300, 68, "#2b313a"
    y_head, y_val, y_cap = py + 34, {"hip": py + 144, "pow": py + 254}, py + 364     # evenly spaced

    def tint(r, ci, higher_is_better, value):
        """The set owns the hue (green for the more powerful set, orange for the other); inside a
        set, the strongest rep is full color and weaker reps are a softer tint of the same hue."""
        vals = [value(c) for c in (cols[ci]["reps"][rn] for rn in rep_nums)]
        lo, hi = min(vals), max(vals)
        t = (value(r) - lo) / (hi - lo) if hi != lo else 0.0
        t = t if not higher_is_better else 1 - t              # 0 = this set's best rep, 1 = its weakest
        base, white = _rgb(GOOD if ci == best_ci else BAD), _rgb(FG)
        return tuple(int(round(b_ + (w_ - b_) * t * SOFTEST)) for b_, w_ in zip(base, white))

    set_of = lambda r: next(i for i, c in enumerate(cols) if any(r is q for q in c["reps"].values()))
    hip_color = lambda r: tint(r, set_of(r), False, lambda q: q.hip_bottom_deg)    # smaller angle = deeper hinge
    pow_color = lambda r: tint(r, set_of(r), True, lambda q: q.peak_power_w)

    def ease(x):
        x = float(np.clip(x, 0, 1))
        return x * x * (3 - 2 * x)

    def mix(hexcolor, a):           # fade a color in from the background
        return tuple(int(b + (c_ - b) * a) for c_, b in zip(_rgb(hexcolor), _rgb(BG)))

    def face_off(img, t, since):
        """Fade the chart out while each set's best rep slides to the middle and grows.
        ``since``: seconds since each row's pause began (None = not yet)."""
        p = ease((t - SLIDE_AT) / SLIDE_S)
        if p <= 0:
            return
        lerp = lambda a, b: a + (b - a) * p
        region = img[py:bottom]
        col_x = [MARGIN + ci * (TILE + GAP) + lab_w + c["rn_idx"][pick[ci]] * col_w for ci, c in enumerate(cols)]
        for x in col_x:                                 # these two move, so lift them off the chart
            region[:, int(x):int(x + col_w)] = _rgb2bgr(BG)
        a_out = ease((t - SLIDE_AT) / (0.6 * SLIDE_S))
        region[:] = (region * (1 - a_out) + np.array(_rgb2bgr(BG)) * a_out).astype(np.uint8)
        a_in = ease((t - SLIDE_AT - 0.6 * SLIDE_S) / 0.4)
        glow = {k: ease(since[k] / 0.4) if since[k] is not None else 0.0 for k in since}
        texts = [("Peak power (W)", (280, y_val["pow"]), 32, mix(MUTED, a_in), "rm"),
                 ("Hip angle", (280, y_val["hip"]), 32, mix(MUTED, a_in), "rm")]
        moving = []
        for ci, c in enumerate(cols):
            rr, tint = c["reps"][pick[ci]], GOOD if ci == best_ci else BAD
            cx0, cx1 = col_x[ci] + col_w / 2, CARD_X[ci]
            cx_, hw = lerp(cx0, cx1), lerp(col_w, CARD_W) / 2
            box = ((int(cx_ - hw), py + 4), (int(cx_ + hw), int(lerp(bottom, py + 322))))
            cv2.rectangle(img, *box, _rgb2bgr(BG), -1)      # invisible: keeps the fading chart off the numbers
            texts.append((f"SET {c['set']}  REP {pick[ci]}", (cx_, y_head), 30, mix(tint, a_in), "mm"))
            for k, label, y0_, px0, color in (
                    ("pow", f"{rr.peak_power_w:.0f}",
                     yd(rr.peak_power_w, p_lo, p_hi, r_pow, h_pow) - 44, 33, pow_color(rr)),
                    ("hip", f"{rr.hip_bottom_deg:.0f}\u00b0", r_fold + 44, 46, hip_color(rr))):
                lit = lerp(1.0, 0.35 + 0.65 * glow[k])  # the row being talked about is the bright one
                end = _rgb(tint)                        # head to head, each number takes its set's color
                shade = tuple(int(b + (lerp(c_, e_) - b) * lit) for c_, e_, b in zip(color, end, _rgb(BG)))
                moving.append((label, (cx_, lerp(y0_, y_val[k])), int(lerp(px0, 72)), shade, "mm"))
        texts += moving
        for k, label in gaps.items():
            a = a_in * glow[k]
            if a <= 0:
                continue
            yc, rad, fill = y_val[k], PILL_H // 2, mix(PILL_BG, a)[::-1]
            xa, xb = W // 2 - PILL_W // 2 + rad, W // 2 + PILL_W // 2 - rad
            cv2.rectangle(img, (xa, yc - rad), (xb, yc + rad), fill, -1)
            for xc in (xa, xb):
                cv2.circle(img, (xc, yc), rad, fill, -1, cv2.LINE_AA)
            c_ = tuple(int(b + (t_ - b) * a) for t_, b in zip(_rgb(FG), fill[::-1]))
            texts.append((label, (W // 2, yc), 36, c_, "mm"))
        if since["loop"] is not None and takeaway:
            texts.append((takeaway, (W // 2, y_cap), 38, mix(FG, ease(since["loop"] / 0.4)), "mm"))
        # labels wait for the chart to clear, or they'd show as dark letters on top of it
        _text(img, texts if a_in > 0 else moving, font)

    for f in range(n_out):
        img = base.copy()
        k, i = divmod(f, per)
        done = k >= n_rep
        if done:
            k, i = n_rep - 1, per - 1
        texts = []
        for ci, c in enumerate(cols):
            x0 = MARGIN + ci * (TILE + GAP)
            cyc = c["cyc"][rep_nums[k]]
            key = None
            if f < n_main:
                j = src_frame(cyc, i, n_up, n_down)
            else:
                u, ph = plan[f - n_main]
                j = outro_src(ci, u)
                if ph in ("hip", "pow") and j in (c["bot"], c["pk"]) and (u == ub or u == up):
                    key = ("c", j)
            tile = cv2.imdecode(np.frombuffer(c["tiles"][key or j], np.uint8), cv2.IMREAD_COLOR)
            if key and f in hip_hold:       # fade the footage out, and back in at the end
                a = min(1.0, (f - hip_hold[0] + 1) / (FADE_S * fps), (hip_hold[-1] - f + 1) / (FADE_S * fps))
                live = cv2.imdecode(np.frombuffer(c["tiles"][("fade", j)], np.uint8), cv2.IMREAD_COLOR)
                tile = cv2.addWeighted(tile, a, live, 1 - a, 0)
            img[LABEL_H:LABEL_H + TILE_H, x0:x0 + TILE] = tile
            if f >= n_main:     # which rep is replaying, in the corner of the video
                rc = _rgb2bgr(GOOD if ci == best_ci else BAD)
                bx0, by0 = x0 + TILE - 200, LABEL_H + TILE_H - 80
                cv2.rectangle(img, (bx0, by0), (x0 + TILE - 16, LABEL_H + TILE_H - 16), (20, 22, 26), -1)
                cv2.rectangle(img, (bx0, by0), (x0 + TILE - 16, LABEL_H + TILE_H - 16), rc, 3)
                texts.append((f"REP {pick[ci]}", (bx0 + 92, by0 + 33), 38, _rgb(FG), "mm"))
                if plan[f - n_main][1] == "loop":     # looping: just the loop icon above the rep tag
                    ic, R = (x0 + TILE - 16 - 27, by0 - 42), 22       # right edge in line with the tag
                    th = np.deg2rad(325)
                    P = np.array([ic[0] + R * np.cos(th), ic[1] + R * np.sin(th)])
                    tan = np.array([-np.sin(th), np.cos(th)])          # direction of travel at the end
                    nor = np.array([np.cos(th), np.sin(th)])
                    for col_, th_, grow in (((20, 22, 26), 11, 5), ((242, 244, 247), 5, 0)):
                        cv2.ellipse(img, ic, (R, R), 0, 35, 325, col_, th_, cv2.LINE_AA)
                        t2_ = np.array([P + tan * (16 + grow), P + nor * (10 + grow), P - nor * (10 + grow)], np.int32)
                        cv2.fillConvexPoly(img, t2_, col_, cv2.LINE_AA)
            rank = ranks[ci]
            ty = LABEL_H + TILE_H + 46
            texts.append((f"SET {c['set']}", (x0 + 2, ty), 64, _rgb(FG), "lm"))
            texts.append((rank, (x0 + 250, ty + 4), 40, _rgb(GOOD if ci == best_ci else BAD), "lm"))
            if not done:        # current-rep band
                bx = int(x0 + lab_w + k * col_w)
                cv2.rectangle(img, (bx, py), (int(bx + col_w), H - 52), _rgb2bgr(BAND), -1)
            texts += [
                ("Rep", (x0, r_num + 14), 24, _rgb(MUTED), "lm"),
                ("Hip angle", (x0, r_fold + 44), 28, _rgb(MUTED), "lm"),
                ("Peak power", (x0, r_pow + h_pow // 2 - 16), 28, _rgb(MUTED), "lm"),
                ("(W)", (x0, r_pow + h_pow // 2 + 16), 24, _rgb(MUTED), "lm"),
            ]
            for kk, rn in enumerate(rep_nums):
                cxm = x0 + lab_w + (kk + 0.5) * col_w
                texts.append((f"{kk + 1}", (cxm, r_num + 14), 26, _rgb(MUTED), "mm"))
                r = c["reps"][rn]
                revealed = done or kk < k or (
                    kk == k and i >= out_index(c["cyc"][rn], r.peak_power_frame, n_up, n_down))
                if not revealed:
                    cv2.circle(img, (int(cxm), int(yd((p_lo + p_hi) / 2, p_lo, p_hi, r_pow, h_pow))), 4,
                               _rgb2bgr("#3a3f47"), -1, cv2.LINE_AA)
                    continue
                texts.append((f"{r.hip_bottom_deg:.0f}\u00b0", (cxm, r_fold + 44), 46, hip_color(r), "mm"))
                yp = int(yd(r.peak_power_w, p_lo, p_hi, r_pow, h_pow))
                cv2.circle(img, (int(cxm), yp), 15, pow_color(r)[::-1], -1, cv2.LINE_AA)
                texts.append((f"{r.peak_power_w:.0f}", (cxm, yp - 44), 33, pow_color(r), "mm"))
        _text(img, texts, font)
        if args.outro and f >= n_main:
            n = f - n_main
            since = {k: (n - start) / fps if n >= start else None for k, start in starts.items()}
            face_off(img, n / fps, since)
        writer.write(img)
        if f == n_main - per + n_up:        # the last rep, bell at the top
            cv2.imwrite(str(dst.with_name(dst.stem + "_thumbnail.jpg")), img,
                        [cv2.IMWRITE_JPEG_QUALITY, 90])
            if args.thumb_only:
                break
    writer.release()
    video.encode_h264(raw, dst, crf=cfg.OUTPUT_CRF)
    raw.unlink(missing_ok=True)
    console.print(f"  -> {dst}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
