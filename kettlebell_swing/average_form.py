"""The average swing: every rep from every set, aligned at the top and averaged.

    python average_form.py --name Sam      # after main.py; uses its cache only
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from rich.console import Console

import config as cfg
from main import find_clips, set_number
from src import kettlebell as kb_mod, pose, reps as reps_mod, scale as scale_mod, video
from src.comet import Comet
from src.panel import _draw_credit, _rgb, _text, credit_lines
from src.skeleton import FACE_KPTS, SIDE_COLORS, SKELETON
from src.text import resolve_font

console = Console()

PHASE_SAMPLES = 60          # per half-cycle while averaging
REP_OUTLIER_MADS = 3.0      # drop a rep this many MADs worse than the typical rep
POINT_KEEP_FRACTION = 0.8   # per joint & phase: average the closest 80% of reps
LOOPS = 4                   # cycles in the exported animation
SIZE = 1080
BELL = 17                   # index of the kettlebell in the stacked arrays
BELL_RADIUS_M = 0.09        # the demo's 24 kg cast bell, ~18 cm across
HEAD_RADIUS_M = 0.11


# ── load one clip from cache ─────────────────────────────────────────────────

def load_clip(clip: Path) -> dict | None:
    src_info = video.probe_source(clip)
    tonemap, _ = video.tonemap_filter(src_info, mode=cfg.TONEMAP, algorithm=cfg.TONEMAP_ALGORITHM)
    mp4 = video.cache_path(clip, cfg.CACHE_DIR, target_height=cfg.INFERENCE_HEIGHT,
                           trim_seconds=cfg.TRIM_SECONDS, crf=cfg.CONVERT_CRF,
                           tonemap=tonemap if cfg.TONEMAP_INFERENCE else None)
    if not mp4.is_file():
        return None
    info = video.inspect(mp4)
    _, extra = pose.build_request(
        mp4, every_frame=cfg.EVERY_FRAME, fps=info.fps, n_frames=info.n_frames,
        video_fps=cfg.VIDEO_FPS, video_max_frames=cfg.VIDEO_MAX_FRAMES, precision=cfg.PRECISION)
    cached = pose.load_cache(pose.cache_path(mp4, cfg.CACHE_DIR, model=cfg.POSE_MODEL,
                                             extra_body=extra))
    if cached is None:
        return None
    frames, _ = pose.unwrap(cached[0])
    pose.dedupe(frames, max_persons=cfg.MAX_PERSONS, iou=cfg.PERSON_IOU_THRESHOLD)
    by_index = {f["index"]: f["persons"] for f in frames}

    plan = kb_mod.segment_plan(info.n_frames, cfg.KETTLEBELL_TRACK_STRIDE,
                               max_frames=cfg.KETTLEBELL_TRACK_MAX_FRAMES)
    settings = {"stride": cfg.KETTLEBELL_TRACK_STRIDE,
                "max_frames": cfg.KETTLEBELL_TRACK_MAX_FRAMES, "segments": len(plan),
                "track_fps": round(info.fps / max(cfg.KETTLEBELL_TRACK_STRIDE, 1), 4)}
    kb_cached = kb_mod.load_cache(kb_mod.cache_path(
        mp4, cfg.CACHE_DIR, model=cfg.KETTLEBELL_MODEL, prompt=cfg.KETTLEBELL_PROMPT,
        settings=settings))
    if kb_cached is None:
        return None
    aspect = info.width / info.height
    track = kb_mod.select(kb_cached[0], info.n_frames, min_score=cfg.KETTLEBELL_MIN_SCORE,
                          min_area_fraction=cfg.KETTLEBELL_MIN_AREA_FRACTION,
                          size_tolerance=cfg.KETTLEBELL_SIZE_TOLERANCE, by_index=by_index,
                          aspect=aspect, fuse_cfg=cfg)
    scale = scale_mod.estimate(by_index, person_height_m=cfg.PERSON_HEIGHT_M,
                               frame_height_px=info.height, min_score=cfg.SCALE_MIN_SCORE,
                               upright_percentile=cfg.SCALE_UPRIGHT_PERCENTILE,
                               eye_to_ankle=cfg.EYE_TO_ANKLE_FRACTION)
    analysis = reps_mod.analyze(track, by_index, info.n_frames, info.fps, width=info.width,
                                height=info.height, scale=scale, cfg=cfg)

    # every frame → (18, 2) in meters, image-y down; NaN where unseen
    m_per_norm = scale.person_height_m / scale.height_norm
    pts = np.full((info.n_frames, 18, 2), np.nan)
    for i in range(info.n_frames):
        persons = by_index.get(i) or []
        if persons:
            k = np.asarray(persons[0].get("kpts_xy") or [], float)
            s = np.asarray(persons[0].get("kpts_score") or [], float)
            if len(k) >= 17:
                good = (s[:17] >= 0.3) & ~np.all(k[:17] == 0, axis=1)
                pts[i, :17][good] = k[:17][good]
    pts[:, BELL, 0], pts[:, BELL, 1] = track.per_frame_cx, track.per_frame_cy
    norm = pts.copy()                       # image-normalized, for the tile overlays
    pts[..., 0] *= aspect
    pts *= m_per_norm
    # square crop on the athlete + bell (normalized coords; side as a fraction of height)
    xs = np.concatenate([np.asarray([
        k for i in range(info.n_frames) for k in _good_xy(by_index.get(i), 0)]),
        track.per_frame_cx[np.isfinite(track.per_frame_cx)]])
    ys = np.concatenate([np.asarray([
        k for i in range(info.n_frames) for k in _good_xy(by_index.get(i), 1)]),
        track.per_frame_cy[np.isfinite(track.per_frame_cy)]])
    (x_lo, x_hi), (y_lo, y_hi) = np.percentile(xs, [1, 99]), np.percentile(ys, [1, 99])
    side = max((x_hi - x_lo) * aspect, y_hi - y_lo) * 1.15
    # the tone-mapped export copy if main.py made one, else the inference copy
    export = video.cache_path(clip, cfg.CACHE_DIR, target_height=cfg.EXPORT_HEIGHT,
                              trim_seconds=cfg.TRIM_SECONDS, crf=cfg.CONVERT_CRF, tonemap=tonemap)
    return {"clip": clip, "set": set_number(clip), "fps": info.fps, "pts": pts,
            "reps": analysis.reps, "video": export if export.is_file() else mp4,
            "crop": ((x_lo + x_hi) / 2, (y_lo + y_hi) / 2, side), "norm": norm,
            "bell_r": BELL_RADIUS_M / m_per_norm,
            # for compare_sets.py: the per-frame objects behind the above
            "by_index": by_index, "track": track, "analysis": analysis, "scale": scale,
            "aspect": aspect, "n_frames": info.n_frames, "export_hw": (info.height, info.width)}


def _good_xy(persons, axis: int) -> list[float]:
    if not persons:
        return []
    k = np.asarray(persons[0].get("kpts_xy") or [], float)
    sc = np.asarray(persons[0].get("kpts_score") or [], float)
    if len(k) < 17:
        return []
    good = (sc[:17] >= 0.3) & ~np.all(k[:17] == 0, axis=1)
    return list(k[:17][good, axis])


# ── cycles ───────────────────────────────────────────────────────────────────

def _resample(seg: np.ndarray, n: int) -> np.ndarray:
    """(T, J, 2) → (n, J, 2), linear, NaN-aware per joint (gaps interpolated)."""
    t_src = np.linspace(0, 1, len(seg))
    t_dst = np.linspace(0, 1, n)
    out = np.full((n,) + seg.shape[1:], np.nan)
    for j in range(seg.shape[1]):
        for k in range(2):
            col = seg[:, j, k]
            ok = np.isfinite(col)
            if ok.sum() >= max(3, len(col) // 3):
                out[:, j, k] = np.interp(t_dst, t_src[ok], col[ok])
    return out


def cycles(clip: dict) -> list[dict]:
    """One per rep: backswing → top → backswing (backswing = bell furthest back)."""
    pts, reps = clip["pts"], clip["reps"]
    if not reps:
        return []
    # facing: the bell at the top is in front of the hips
    tops = [r.top_frame for r in reps]
    hips = np.nanmean(pts[tops][:, [11, 12], 0], axis=1)
    facing = 1.0 if np.nanmedian(pts[tops, BELL, 0] - hips) >= 0 else -1.0
    forward = pts[:, BELL, 0] * facing
    gaps = np.diff(tops)
    window = int(0.8 * np.median(gaps)) if len(gaps) else int(1.0 * clip["fps"])

    def most_behind(a: int, b: int) -> int | None:
        a, b = max(a, 0), min(b, len(forward))
        seg = forward[a:b]
        return a + int(np.nanargmin(seg)) if b - a > 2 and np.isfinite(seg).any() else None

    out = []
    for a in reps:
        t = a.top_frame
        s, e = most_behind(t - window, t), most_behind(t + 1, t + window + 1)
        if s is None or e is None or not (s < t < e):
            continue
        seg = pts[s:e + 1].copy()
        feet = np.nanmean(seg[:, [15, 16]], axis=(0, 1))   # feet stay planted
        if not np.isfinite(feet).all():
            continue
        seg -= feet
        seg[..., 0] *= facing
        up = _resample(seg[:t - s + 1], PHASE_SAMPLES)
        down = _resample(seg[t - s:], PHASE_SAMPLES)
        out.append({"set": clip["set"], "rep": a.number, "fps": clip["fps"],
                    "pts": np.concatenate([up, down[1:]]),
                    "up_s": (t - s) / clip["fps"], "down_s": (e - t) / clip["fps"],
                    "start": s, "top": t, "end": e,
                    "peak_mps": a.peak_velocity_mps})
    return out


def robust_average(stack: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(R, P, J, 2) → average (P, J, 2) and keep mask. Drops outlier reps, then
    averages the closest POINT_KEEP_FRACTION per joint and phase."""
    med = np.nanmedian(stack, axis=0)
    err = np.sqrt(np.nanmean(np.sum((stack - med) ** 2, axis=-1), axis=(1, 2)))
    mad = 1.4826 * np.nanmedian(np.abs(err - np.nanmedian(err)))
    keep = err <= np.nanmedian(err) + REP_OUTLIER_MADS * max(mad, 1e-6)
    kept = stack[keep]
    med = np.nanmedian(kept, axis=0)
    d = np.linalg.norm(kept - med, axis=-1)                        # (R, P, J)
    cut = np.nanquantile(d, POINT_KEEP_FRACTION, axis=0)
    w = (d <= cut) & np.isfinite(d)
    avg = np.nansum(np.where(w[..., None], kept, 0), axis=0) / np.maximum(
        w.sum(axis=0)[..., None], 1)
    avg[w.sum(axis=0) == 0] = np.nan
    return avg, keep


def _smooth_cyclic(x: np.ndarray, k: int = 7) -> np.ndarray:
    """Moving average along axis 0, wrapping (the cycle ends where it starts)."""
    pad = np.concatenate([x[-k:], x, x[:k]])
    ker = np.ones(2 * k + 1) / (2 * k + 1)
    out = np.empty_like(x)
    for idx in np.ndindex(x.shape[1:]):
        out[(slice(None),) + idx] = np.convolve(pad[(slice(None),) + idx], ker, "valid")
    return out


# ── render ───────────────────────────────────────────────────────────────────

HEAD_COLOR = (255, 255, 255)
BELL_FILL = (30, 30, 30)              # dark body; the outline is cfg.KETTLEBELL_COLOR
SOCIAL_W, SOCIAL_H = 1080, 1350       # 4:5
SOCIAL_SPEED = 1.0
SOCIAL_SECONDS = 15.0                 # rounded to whole swings for a seamless loop
GRID_COLS, GRID_ROWS = 5, 2


def _capsule(mask, pa, pb, ra: float, rb: float) -> None:
    """Tapered band from pa to pb with round ends (no gaps at bent joints)."""
    pa, pb = np.asarray(pa, float), np.asarray(pb, float)
    cv2.circle(mask, tuple(int(v) for v in pa), int(ra), 255, -1, cv2.LINE_AA)
    cv2.circle(mask, tuple(int(v) for v in pb), int(rb), 255, -1, cv2.LINE_AA)
    d = pb - pa
    L = np.hypot(*d)
    if L < 1:
        return
    nrm = np.array([-d[1], d[0]]) / L
    poly = np.array([pa + nrm * ra, pb + nrm * rb, pb - nrm * rb, pa - nrm * ra])
    cv2.fillConvexPoly(mask, poly.round().astype(np.int32), 255, cv2.LINE_AA)


class Stage:
    """The average swing drawn into one rectangle of a canvas, frame by frame."""

    def __init__(self, avg, ghosts, *, up_s, down_s, fps, box, speed=1.0, scale=1.0, pad=0.25):
        P = PHASE_SAMPLES
        n_up = max(2, round(up_s * fps / speed))
        n_down = max(2, round(down_s * fps / speed))

        def timeline(x):  # phase grid → output frames for one cycle
            up = _resample(x[:P], n_up + 1)[:-1]
            down = _resample(x[P - 1:], n_down + 1)[:-1]
            return np.concatenate([up, down])

        self.n_up, self.n_down = n_up, n_down
        self.cyc = timeline(avg)
        self.ghost_cyc = np.stack([timeline(g) for g in ghosts])
        self.n = len(self.cyc)
        x0, y0, w, h = box
        self.box = box
        allp = np.concatenate([self.cyc.reshape(-1, 2), self.ghost_cyc.reshape(-1, 2)])
        allp = allp[np.isfinite(allp).all(axis=1)]
        lo = np.percentile(allp, 1, axis=0) - pad
        hi = np.percentile(allp, 99, axis=0) + pad
        self.ppm = float(np.min(np.array([w * 0.9, h - 20]) / (hi - lo)))
        self.center_w = (lo + hi) / 2
        self.center_px = np.array([x0 + w / 2, y0 + h / 2])
        self.s = scale
        self.th = max(2, int(6 * scale))
        self.edges = [(a, b, side) for a, b, side in SKELETON
                      if a not in FACE_KPTS and b not in FACE_KPTS]
        self.path_px = [tuple(self.to_px(p)) for p in self.cyc[:, BELL]]
        self.comet = Comet(width=max(1, round(cfg.BAR_TRAIL_WIDTH * scale)),
                           taper=cfg.BAR_TRAIL_TAPER, opacity=cfg.BAR_TRAIL_OPACITY,
                           fade=cfg.BAR_TRAIL_FADE, glow=cfg.BAR_TRAIL_GLOW,
                           glow_opacity=cfg.BAR_TRAIL_GLOW_OPACITY,
                           softness=cfg.BAR_TRAIL_SOFTNESS)
        self.trail_n = int(cfg.BAR_PATH_SECONDS * fps / speed)
        # spread across reps, per joint & output frame: robust σ (1.4826·MAD), one radius
        med = np.nanmedian(self.ghost_cyc, axis=0)
        sig = 1.4826 * np.nanmedian(np.abs(self.ghost_cyc - med), axis=0)    # (n, J, 2)
        self.sigma_px = _smooth_cyclic(np.sqrt(np.nanmean(sig ** 2, axis=-1)), k=4) * self.ppm

    def to_px(self, p):
        return (self.center_px + (p - self.center_w) * self.ppm).round().astype(int)

    def draw_static(self, img) -> None:
        s = self.s
        cv2.polylines(img, [np.array(self.path_px, np.int32).reshape(-1, 1, 2)], True,
                      tuple(int(v * 0.45) for v in cfg.KETTLEBELL_COLOR), max(1, int(2 * s)),
                      cv2.LINE_AA)
        x0, _, w, _ = self.box
        fy = self.to_px(np.array([0, 0]))[1] + int(10 * s)
        cv2.line(img, (x0 + int(w * 0.08), fy), (x0 + int(w * 0.92), fy), (45, 45, 45), 2,
                 cv2.LINE_AA)

    def draw(self, img, f: int) -> np.ndarray:
        i, s, th, n = f % self.n, self.s, self.th, self.n
        to_px = self.to_px
        H, W = img.shape[:2]

        # spread across reps: a ±1σ band around each bone, tinted like the bone
        p, r = self.cyc[i], self.sigma_px[i]
        for k_sig, alpha in ((1.0, 0.28),):
            masks = {}
            for u, v, side in self.edges:
                if not (np.isfinite(p[[u, v]]).all() and np.isfinite(r[[u, v]]).all()):
                    continue
                m = masks.setdefault(side, np.zeros((H, W), np.uint8))
                _capsule(m, to_px(p[u]), to_px(p[v]), k_sig * r[u] + th / 2,
                         k_sig * r[v] + th / 2)
            for side, m in masks.items():
                color = cfg.KETTLEBELL_COLOR if side == "bell" else SIDE_COLORS[side]
                ys, xs = np.nonzero(m)
                if not len(ys):
                    continue
                y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
                roi = img[y0:y1, x0:x1].astype(np.float32)
                w = (m[y0:y1, x0:x1].astype(np.float32) / 255.0 * alpha)[..., None]
                img[y0:y1, x0:x1] = (roi + w * (np.array(color, np.float32) - roi)) \
                    .clip(0, 255).astype(np.uint8)

        # trailing bell path (comet), wrapping across the loop
        idx = [(i - k) % n for k in range(min(self.trail_n, n - 1), -1, -1)]
        self.comet.draw(img, [([self.path_px[j] for j in idx], cfg.BAR_TRAIL_COLOR)])

        p = self.cyc[i]
        wr = np.nanmean(p[[9, 10]], axis=0)
        if np.isfinite(wr).all() and np.isfinite(p[BELL]).all():
            cv2.line(img, tuple(to_px(wr)), tuple(to_px(p[BELL])), (120, 120, 120), th // 2,
                     cv2.LINE_AA)
        for a, b, side in self.edges:
            if np.isfinite(p[[a, b]]).all():
                cv2.line(img, tuple(to_px(p[a])), tuple(to_px(p[b])), SIDE_COLORS[side], th,
                         cv2.LINE_AA)
        for j in range(17):
            if j not in FACE_KPTS and np.isfinite(p[j]).all():
                cv2.circle(img, tuple(to_px(p[j])), max(3, int(7 * s)), (255, 255, 255), -1,
                           cv2.LINE_AA)
        head = np.nanmean(p[[0, 3, 4]], axis=0)
        if np.isfinite(head).all():
            cv2.circle(img, tuple(to_px(head)), int(HEAD_RADIUS_M * self.ppm), HEAD_COLOR, th,
                       cv2.LINE_AA)
        if np.isfinite(p[BELL]).all():
            c, r = tuple(to_px(p[BELL])), int(BELL_RADIUS_M * self.ppm)
            cv2.circle(img, c, r, BELL_FILL, -1, cv2.LINE_AA)
            cv2.circle(img, c, r, cfg.KETTLEBELL_COLOR, max(2, th // 2), cv2.LINE_AA)
        return img


def render(avg: np.ndarray, ghosts: np.ndarray, *, up_s: float, down_s: float, fps: float,
           title_lines: list[str], dst: Path) -> None:
    """Square, real time, LOOPS cycles."""
    s = SIZE / 1280
    header, footer = int(0.15 * SIZE), int(0.07 * SIZE)
    stage = Stage(avg, ghosts, up_s=up_s, down_s=down_s, fps=fps, scale=s,
                  box=(0, header, SIZE, SIZE - header - footer))
    font = resolve_font(cfg.PANEL_FONT, cfg.PANEL_FONT_INDEX)
    base = np.zeros((SIZE, SIZE, 3), np.uint8)
    _text(base, [
        (title_lines[0], (int(40 * s), int(36 * s)), int(46 * s), _rgb("#f2f4f7"), "lt"),
        (title_lines[1], (int(40 * s), int(96 * s)), int(22 * s), _rgb("#8b9199"), "lt"),
    ], font)
    stage.draw_static(base)
    _draw_credit(base, font, cfg=cfg, scale=s, footer=footer if credit_lines(cfg) else 0)
    writer = cv2.VideoWriter(str(dst), cv2.VideoWriter_fourcc(*"mp4v"), fps, (SIZE, SIZE))
    for f in range(stage.n * LOOPS):
        writer.write(stage.draw(base.copy(), f))
    writer.release()


# ── social cut: average on top, every set playing underneath ─────────────────

def _thumb_frames(clip: dict, cell: int, fps: float, n_out: int, speed: float,
                  n_up: int = 0, n_down: int = 0) -> list:
    """n_out looping frames of the clip, cropped on the athlete, from first to last
    backswing. Each rep is retimed (by a few %) onto the average's n_up/n_down cycle
    so every tile stays in sync with it."""
    cap = cv2.VideoCapture(str(clip["video"]))
    src_fps = cap.get(cv2.CAP_PROP_FPS) or clip["fps"]
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    n_src = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    reps = clip["reps"]
    if "window" in clip:
        a, b = clip["window"][0], min(n_src, clip["window"][1])
    else:
        a = max(0, int(reps[0].top_frame - 1.3 * src_fps)) if reps else 0
        b = min(n_src, int(reps[-1].top_frame + 1.6 * src_fps)) if reps else n_src
    cx, cy, side = clip["crop"]
    side_px = int(min(side * H, H, W))
    x0 = int(np.clip(cx * W - side_px / 2, 0, W - side_px))
    y0 = int(np.clip(cy * H - side_px / 2, 0, H - side_px))
    cap.set(cv2.CAP_PROP_POS_FRAMES, a)
    norm = clip["norm"]
    to_px = lambda q: (int(round(q[0] * W - x0)), int(round(q[1] * H - y0)))
    th = max(2, side_px // 110)
    bell_r = int(clip["bell_r"] * H)
    edges = [(u, v, sd) for u, v, sd in SKELETON if u not in FACE_KPTS and v not in FACE_KPTS]
    comet = Comet(width=max(2, side_px // 90), taper=cfg.BAR_TRAIL_TAPER,
                  opacity=cfg.BAR_TRAIL_OPACITY, fade=cfg.BAR_TRAIL_FADE,
                  glow=cfg.BAR_TRAIL_GLOW, glow_opacity=cfg.BAR_TRAIL_GLOW_OPACITY,
                  softness=cfg.BAR_TRAIL_SOFTNESS)
    trail_n = int(cfg.BAR_PATH_SECONDS * src_fps)
    frames = []
    for j in range(a, b):
        ok, fr = cap.read()
        if not ok:
            break
        crop = np.ascontiguousarray(fr[y0:y0 + side_px, x0:x0 + side_px])
        if j < len(norm):
            p = norm[j]
            trail = [to_px(q) for q in norm[max(a, j - trail_n):j + 1, BELL]
                     if np.isfinite(q).all()]
            if len(trail) > 1:
                comet.draw(crop, [(trail, cfg.BAR_TRAIL_COLOR)])
            for u, v, sd in edges:
                if np.isfinite(p[[u, v]]).all():
                    cv2.line(crop, to_px(p[u]), to_px(p[v]), SIDE_COLORS[sd], th, cv2.LINE_AA)
            for k in range(17):
                if k not in FACE_KPTS and np.isfinite(p[k]).all():
                    cv2.circle(crop, to_px(p[k]), th + 1, (255, 255, 255), -1, cv2.LINE_AA)
            if np.isfinite(p[BELL]).all():
                cv2.circle(crop, to_px(p[BELL]), bell_r, cfg.KETTLEBELL_COLOR, th, cv2.LINE_AA)
        frames.append(cv2.resize(crop, (cell, cell), interpolation=cv2.INTER_AREA))
    cap.release()
    span = len(frames)
    cf = clip.get("cycle_frames")
    if cf and n_up and n_down:
        per = n_up + n_down
        out = []
        for f in range(n_out):
            k, i = divmod(f % (per * len(cf)), per)
            s0, t0, e0 = cf[k]
            src = (s0 + (t0 - s0) * i / n_up if i < n_up
                   else t0 + (e0 - t0) * (i - n_up) / n_down)
            out.append(frames[int(np.clip(round(src) - a, 0, span - 1))])
        return out
    return [frames[int(f * speed * src_fps / fps) % span] for f in range(n_out)]


def render_social(avg: np.ndarray, ghosts: np.ndarray, clips: list[dict], *, up_s: float,
                  down_s: float, fps: float, title_lines: list[str], dst: Path) -> None:
    W, H = SOCIAL_W, SOCIAL_H
    s = W / 1280
    font = resolve_font(cfg.PANEL_FONT, cfg.PANEL_FONT_INDEX)
    footer = int(0.055 * H)
    margin, gap = int(24 * s * 1.185), int(8 * s * 1.185)
    cell = (W - 2 * margin - (GRID_COLS - 1) * gap) // GRID_COLS
    grid_h = GRID_ROWS * cell + (GRID_ROWS - 1) * gap
    grid_y = H - footer - grid_h
    header = int(150 * s)
    stage = Stage(avg, ghosts, up_s=up_s, down_s=down_s, fps=fps, speed=SOCIAL_SPEED, scale=s, pad=0.08,
                  box=(0, header, W, grid_y - header - int(10 * s)))

    base = np.zeros((H, W, 3), np.uint8)
    _text(base, [
        (title_lines[0], (int(40 * s), int(36 * s)), int(50 * s), _rgb("#f2f4f7"), "lt"),
        (title_lines[1], (int(40 * s), int(100 * s)), int(24 * s), _rgb("#8b9199"), "lt"),
    ], font)
    stage.draw_static(base)
    _draw_credit(base, font, cfg=cfg, scale=s, footer=footer if credit_lines(cfg) else 0)

    # whole swings, so the video loops seamlessly when a feed autoplays it on repeat
    per = stage.n_up + stage.n_down
    n_out = max(1, round(SOCIAL_SECONDS * fps / per)) * per
    cells = []
    for k, clip in enumerate(sorted(clips, key=lambda c: c["set"])[:GRID_COLS * GRID_ROWS]):
        r, c = divmod(k, GRID_COLS)
        x, y = margin + c * (cell + gap), grid_y + r * (cell + gap)
        console.print(f"  thumb set {clip['set']} ({len(clip['reps'])} reps)")
        cells.append((x, y, clip, _thumb_frames(clip, cell, fps, n_out, SOCIAL_SPEED,
                                                 stage.n_up, stage.n_down)))
    label_px = max(12, int(24 * s))

    writer = cv2.VideoWriter(str(dst), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    for f in range(n_out):
        img = stage.draw(base.copy(), f)
        labels = []
        for x, y, clip, frames in cells:
            img[y:y + cell, x:x + cell] = frames[f]
            strip = img[y + cell - int(label_px * 1.7):y + cell, x:x + cell]
            strip[:] = (strip * 0.4).astype(np.uint8)
            labels.append((f"Set {clip['set']}", (x + int(9 * s), y + cell - int(7 * s)),
                           label_px, _rgb("#e6e8eb"), "lb"))
        _text(img, labels, font)
        writer.write(img)
    writer.release()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Average kettlebell-swing form across sets.")
    parser.add_argument("inputs", nargs="*", type=Path)
    parser.add_argument("--name", metavar="NAME",
                        help="title the social cut \"NAME's avg kettlebell swing\"")
    credit = parser.add_argument_group("credit")
    credit.add_argument("--li", metavar="TEXT")
    credit.add_argument("--x", metavar="HANDLE")
    credit.add_argument("--ig", metavar="HANDLE")
    credit.add_argument("--no-credit", action="store_true")
    args = parser.parse_args(argv)
    at = lambda h: h if h.startswith("@") else f"@{h}"
    handles = [(label, value) for label, value in
               (("LI", args.li), ("X", args.x and at(args.x)),
                ("IG", args.ig and at(args.ig))) if value]
    if args.no_credit:
        cfg.CREDIT = []
    elif handles:
        cfg.CREDIT = handles
    clips = find_clips(args.inputs or [cfg.INPUT])

    all_cycles, loaded = [], []
    for clip in clips:
        data = load_clip(clip)
        if data is None:
            console.print(f"  [yellow]skip[/] {clip.name}: no cached poses/track (run main.py)")
            continue
        loaded.append(data)
        cs = cycles(data)
        if cs:   # tiles play backswing → … → backswing, the phase the average starts at
            data["window"] = (cs[0]["start"], cs[-1]["end"])
            data["cycle_frames"] = [(c["start"], c["top"], c["end"]) for c in cs]
        console.print(f"  {clip.name}: {len(data['reps'])} reps → {len(cs)} full cycles")
        all_cycles += cs
    if len(all_cycles) < 3:
        console.print("[red]Not enough cycles.[/]")
        return 1

    stack = np.stack([c["pts"] for c in all_cycles])
    avg, keep = robust_average(stack)
    avg = _smooth_cyclic(avg)
    kept = [c for c, k in zip(all_cycles, keep) if k]
    dropped = [c for c, k in zip(all_cycles, keep) if not k]
    up_s = float(np.median([c["up_s"] for c in kept]))
    down_s = float(np.median([c["down_s"] for c in kept]))
    fps = float(np.median([c["fps"] for c in kept]))
    n_sets = len({c["set"] for c in kept})
    peaks = [c["peak_mps"] for c in kept if np.isfinite(c["peak_mps"])]
    console.print(f"  {len(all_cycles)} cycles, kept {len(kept)}, dropped {len(dropped)}: "
                  + ", ".join(f"set{c['set']} rep{c['rep']}" for c in dropped))

    stamp = datetime.now().strftime(cfg.RUN_STAMP_FORMAT)
    out_dir = cfg.OUTPUT_DIR / f"average_form_{stamp}"
    out_dir.mkdir(parents=True)
    raw = out_dir / "_raw.mp4"
    weight = f"{cfg.KETTLEBELL_WEIGHT_LB:g} lb"
    title = ["Average kettlebell swing",
             f"{len(kept)} of {len(all_cycles)} reps from {n_sets} sets  ·  {len(dropped)} "
             f"outlier{'' if len(dropped) == 1 else 's'} removed  ·  "
             f"{weight}  ·  {up_s + down_s:.2f}s per swing  ·  mean peak "
             f"{np.mean(peaks):.2f} m/s"]
    render(avg, stack[keep], up_s=up_s, down_s=down_s, fps=fps, title_lines=title, dst=raw)
    out = out_dir / f"average_form_{stamp}.mp4"
    video.encode_h264(raw, out, crf=cfg.OUTPUT_CRF)
    raw.unlink(missing_ok=True)

    social = out_dir / f"average_form_social_{stamp}.mp4"
    social_title = [f"{args.name}'s avg kettlebell swing" if args.name else "Avg kettlebell swing",
                    f"across {n_sets} sets  ·  {cfg.KETTLEBELL_WEIGHT_LB:g} lbs  ·  "
                    f"avg peak velocity: {np.mean(peaks):.2f} m/s"]
    render_social(avg, stack[keep], loaded, up_s=up_s, down_s=down_s, fps=fps,
                  title_lines=social_title, dst=raw)
    video.encode_h264(raw, social, crf=cfg.OUTPUT_CRF)
    raw.unlink(missing_ok=True)

    from src.sets_plot import timing_sets_plot, timing_social_plot, velocity_social_plot
    timing = timing_sets_plot(all_cycles, out_dir / "timing.png", fps=fps)
    timing_social_plot(all_cycles, out_dir / "timing_social.png",
                       name=args.name)
    velocity_social_plot(all_cycles, out_dir / "velocity_social.png",
                       name=args.name)
    if timing:
        console.print(f"  timing -> [bold]{timing.relative_to(cfg.PROJECT_DIR)}[/]")
    swing_s = np.array([c["up_s"] + c["down_s"] for c in all_cycles])

    (out_dir / "average_form.json").write_text(json.dumps({
        "stamp": stamp, "cycles": len(all_cycles), "kept": len(kept),
        "dropped": [{"set": c["set"], "rep": c["rep"]} for c in dropped],
        "up_seconds": round(up_s, 3), "down_seconds": round(down_s, 3), "fps": fps,
        "mean_peak_velocity_mps": round(float(np.mean(peaks)), 3),
        "swing_seconds": {"n": int(len(swing_s)), "mean": round(float(swing_s.mean()), 3),
                          "sd": round(float(swing_s.std(ddof=1)), 3)},
        "joints": [*__import__("src.skeleton", fromlist=["KPT_NAMES"]).KPT_NAMES, "kettlebell"],
        "frame": "meters, origin = mean ankle midpoint, x forward, y down",
        "phase": f"{PHASE_SAMPLES} samples backswing→top, {PHASE_SAMPLES - 1} top→backswing",
        "average": [[[None if not np.isfinite(v) else round(float(v), 4) for v in j]
                     for j in p] for p in avg],
    }, indent=1))
    console.print(f"  video -> [bold]{out.relative_to(cfg.PROJECT_DIR)}[/]")
    console.print(f"  social -> [bold]{social.relative_to(cfg.PROJECT_DIR)}[/]")
    return 0


if __name__ == "__main__":
    sys.exit(main())
