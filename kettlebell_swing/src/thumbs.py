"""Two annotated stills from a set's output video: the deepest hinge and the lockout.

Each shows the skeleton and bell already drawn in the video, plus the hip angle
(shoulder–hip–knee) and knee angle (hip–knee–ankle) as shaded wedges with degrees.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from .panel import _face, _text
from .skeleton import KPT_NAMES
from .text import resolve_font

_I = {n: i for i, n in enumerate(KPT_NAMES)}
HIP_BGR, KNEE_BGR = (247, 244, 242), (12, 89, 232)     # off-white (the panel text color) / orange


def _xy(person, side, joint, w, h):
    x, y = person["kpts_xy"][_I[f"{side}_{joint}"]]
    return np.array([x * w, y * h], float)


SIDE_BGR = {"left": (255, 200, 0), "right": (0, 140, 255)}      # as in skeleton.py


def _wedge(img, c, a, b, color, deg, r, *, label_dir: int, through: int, ui: float = 1.0,
           label: float = 1.0):
    """Shaded wedge between rays c→a and c→b, with the degree label always on one side.

    ``through`` (+1 right / −1 left) is the side of the body the wedge opens toward,
    ``label_dir`` the side the label sits on, so neither flips from rep to rep.
    """
    a1 = np.degrees(np.arctan2(*(a - c)[::-1]))
    a2 = np.degrees(np.arctan2(*(b - c)[::-1]))
    d = (a2 - a1 + 180) % 360 - 180
    if deg > 150 and np.cos(np.radians(a1 + d / 2)) * through < 0:
        d -= 360 * np.sign(d)                 # near-straight: draw the arc on the chosen side
    lo, hi = sorted((a1, a1 + d))
    ctr = tuple(int(v) for v in c)
    over = img.copy()
    cv2.ellipse(over, ctr, (r, r), 0, lo, hi, color, -1, cv2.LINE_AA)
    cv2.addWeighted(over, 0.45, img, 0.55, 0, img)
    cv2.ellipse(img, ctr, (r, r), 0, lo, hi, color, max(2, int(5 * ui)), cv2.LINE_AA)

    _angle_label(img, f"{deg:.0f}\u00b0", c[0] + label_dir * (r + 24 * ui), c[1],
                 "l" if label_dir > 0 else "r", int(84 * ui * label))


def _angle_label(img, text: str, x: float, y: float, side: str, px: int) -> None:
    """White digits with a black outline, so they read on any background."""
    font = resolve_font()
    border = max(2, round(px * 0.09))
    if font is None:
        _text(img, [(text, (x, y), px, (255, 255, 255), side + "m")], None)
        return
    from PIL import Image, ImageDraw
    h, w = img.shape[:2]                # only touch the patch around the label
    x0, x1 = int(np.clip(x - 4 * px, 0, w)), int(np.clip(x + 4 * px, 0, w))
    y0, y1 = int(np.clip(y - px, 0, h)), int(np.clip(y + px, 0, h))
    if x1 <= x0 or y1 <= y0:
        return
    pil = Image.fromarray(img[y0:y1, x0:x1, ::-1].copy())
    ImageDraw.Draw(pil).text((x - x0, y - y0), text, font=_face(font[0], font[1], px), fill=(255, 255, 255),
                             anchor=side + "m", stroke_width=border, stroke_fill=(0, 0, 0))
    img[y0:y1, x0:x1] = np.array(pil)[..., ::-1]


def draw_near_side(img, person, side, w, h, *, stroke: int, radius: int) -> None:
    """Only the body side nearest the camera: arm, torso and leg."""
    pts = {j: _xy(person, side, j, w, h) for j in ("shoulder", "elbow", "wrist", "hip", "knee", "ankle")}
    color = SIDE_BGR[side]
    for a, b in (("shoulder", "elbow"), ("elbow", "wrist"), ("shoulder", "hip"),
                 ("hip", "knee"), ("knee", "ankle")):
        cv2.line(img, tuple(int(v) for v in pts[a]), tuple(int(v) for v in pts[b]), color, stroke, cv2.LINE_AA)
    for p in pts.values():
        cv2.circle(img, tuple(int(v) for v in p), radius, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(img, tuple(int(v) for v in p), radius, color, max(1, stroke // 2), cv2.LINE_AA)


def annotate(img, person, mech, frame: int, w: int, h: int, *, stroke: int, radius: int,
             ui: float = 1.0, knee: bool = True, label: float = 1.0) -> None:
    """Near-side skeleton + hip wedge (label in front) + optional knee wedge (label behind).
    `label` scales only the numbers."""
    side, face = mech.angles.side, mech.angles.facing
    draw_near_side(img, person, side, w, h, stroke=stroke, radius=radius)
    sh, hip, kn, an = (_xy(person, side, j, w, h) for j in ("shoulder", "hip", "knee", "ankle"))
    r = int(0.075 * h * ui)
    _wedge(img, hip, sh, kn, HIP_BGR, mech.angles.hip_deg[frame], r, label_dir=face, through=face, ui=ui, label=label)
    if knee:
        _wedge(img, kn, hip, an, KNEE_BGR, mech.angles.knee_deg[frame], r, label_dir=-face, through=-face, ui=ui, label=label)


def _crop_box(person, track, frame, w, h, aspect=3 / 2):
    pts = [np.array(k) * [w, h] for k in person["kpts_xy"] if tuple(k) != (0, 0)]
    if track is not None and frame < len(track.per_frame_cx) and np.isfinite(track.per_frame_cx[frame]):
        pts.append(np.array([track.per_frame_cx[frame] * w, track.per_frame_cy[frame] * h]))
    pts = np.array(pts)
    x0, y0 = pts.min(0)
    x1, y1 = pts.max(0)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    bw, bh = (x1 - x0) * 1.3, (y1 - y0) * 1.25
    bw, bh = max(bw, bh * aspect), max(bh, bw / aspect)
    bw = min(bw, w)
    bh = min(bw / aspect, h)
    x0 = int(np.clip(cx - bw / 2, 0, w - bw))
    y0 = int(np.clip(cy - bh / 2, 0, h - bh))
    return x0, y0, int(bw), int(bh)


def save(video: Path, by_index, track, mech, run_dir: Path, *, width: int, height: int, cfg):
    """Pick this set's deepest hinge (skipping rep 1, which starts from rest)."""
    cands = [r for r in mech.reps if r.number > 1] or mech.reps
    if not cands:
        return None
    rep = min(cands, key=lambda r: r.hip_bottom_deg)
    from .comet import Comet
    from .render import _draw_kettlebell
    scale = width / 720
    stroke = max(1, round(cfg.LINE_THICKNESS * scale))
    radius = max(1, round(cfg.POINT_RADIUS * scale))
    comet = Comet(width=max(1, round(cfg.BAR_TRAIL_WIDTH * scale)), taper=cfg.BAR_TRAIL_TAPER,
                  opacity=cfg.BAR_TRAIL_OPACITY, fade=cfg.BAR_TRAIL_FADE, glow=cfg.BAR_TRAIL_GLOW,
                  glow_opacity=cfg.BAR_TRAIL_GLOW_OPACITY, softness=cfg.BAR_TRAIL_SOFTNESS)
    cap = cv2.VideoCapture(str(video))
    out = {}
    for name, frame in (("hinge_bottom", rep.bottom_frame), ("lockout", rep.top_frame)):
        persons = by_index.get(frame) or []
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame)
        ok, img = cap.read()
        if not ok or not persons:
            cap.release()
            return None
        img = img[:height].copy()
        p = persons[0]
        _draw_kettlebell(img, track, frame, cfg=cfg, stroke=stroke, fps=mech.fps, comet=comet)
        x0, y0, bw, bh = _crop_box(p, track, frame, width, height)
        annotate(img, p, mech, frame, width, height, stroke=stroke, radius=radius,
                 ui=max(1.0, bw / 792))
        crop = img[y0:y0 + bh, x0:x0 + bw]
        path = run_dir / f"thumb_{name}.jpg"
        cv2.imwrite(str(path), crop, [cv2.IMWRITE_JPEG_QUALITY, 92])
        out[name] = path.name
    cap.release()
    return {**out, "rep": rep.number, "bottom_frame": rep.bottom_frame, "top_frame": rep.top_frame,
            "hip_bottom_deg": rep.hip_bottom_deg, "knee_bottom_deg": rep.knee_bottom_deg,
            "hip_top_deg": rep.hip_top_deg, "knee_top_deg": rep.knee_top_deg}
