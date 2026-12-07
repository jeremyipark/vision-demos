"""The export video: the clip with the skeleton, a faint plate mask and a measuring tape; the panel below."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from rich.progress import BarColumn, Progress, TaskProgressColumn, TextColumn, TimeElapsedColumn

from .panel import Panel, _text, credit_lines
from .skeleton import draw_person, visible_parts
from .video import VideoInfo

_PROGRESS_COLUMNS = (
    TextColumn("[cyan]rendering[/]"),
    BarColumn(),
    TaskProgressColumn(),
    TextColumn("{task.completed}/{task.total} frames"),
    TimeElapsedColumn(),
)


def _person_at(by_index: dict, i: int, hold: int):
    """This frame's athlete, or the last one seen within *hold* frames."""
    for j in range(i, max(-1, i - hold - 1), -1):
        persons = by_index.get(j)
        if persons:
            return persons[0]
    return None


def _cut_off(person: dict, min_score: float) -> bool:
    """The body runs off the frame's left or right side and ViTPose is guessing the rest."""
    x, _, w, _ = person.get("bbox_xywh") or (0.5, 0, 0, 0)
    scores = [float(v) for v in person.get("kpts_score") or [] if v is not None]
    on_edge = x <= 0.005 or x + w >= 0.995
    return on_edge and bool(scores) and sum(scores) / len(scores) < min_score


def _pill(frame, text: str, center, *, px: int, fill, text_rgb, font, anchor_bottom=False) -> None:
    """A rounded label: *fill* is BGR. ``anchor_bottom`` puts its bottom edge at *center*'s y."""
    from .panel import _face

    if font is not None:
        face = _face(font[0], font[1], px)
        x0, y0, x1, y1 = face.getbbox(text)
        tw, th = x1 - x0, y1 - y0
    else:
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, px / 34, 2)
    padx, pady = int(px * 0.55), int(px * 0.35)
    cx, cy = center
    if anchor_bottom:
        cy -= th // 2 + pady
    box = (cx - tw // 2 - padx, cy - th // 2 - pady, cx + tw // 2 + padx, cy + th // 2 + pady)
    r = (box[3] - box[1]) // 2
    cv2.rectangle(frame, (box[0] + r, box[1]), (box[2] - r, box[3]), fill, -1, cv2.LINE_AA)
    cv2.circle(frame, (box[0] + r, box[1] + r), r, fill, -1, cv2.LINE_AA)
    cv2.circle(frame, (box[2] - r, box[1] + r), r, fill, -1, cv2.LINE_AA)
    _text(frame, [(text, (cx, cy), px, text_rgb, "mm")], font)


def _tape_row(jump) -> float:
    """The tape's row, between the start's and the landing's, so it is drawn flat."""
    return (jump.start_uv[1] + jump.end_uv[1]) / 2


def _tape_u(jump, x_m: float) -> float:
    """Normalized column of floor X *x_m* on the flat tape, from the start feet to the landing heel."""
    span = jump.end_m - jump.start_m
    f = 0.0 if abs(span) < 1e-9 else float(np.clip((x_m - jump.start_m) / span, 0, 1))
    return jump.start_uv[0] + (jump.end_uv[0] - jump.start_uv[0]) * f


def _draw_tape(frame, jump, *, reach_m: float, landed: bool, thick: int, font,
               scale: float, color) -> None:
    """A flat tape from the start to *reach_m*, a vertical line at each end, labelled once landed."""
    h, w = frame.shape[:2]
    y = int(round(_tape_row(jump) * h))
    a = (int(round(_tape_u(jump, jump.start_m) * w)), y)
    b = (int(round(_tape_u(jump, reach_m) * w)), y)
    tall = int(18 * scale)
    strokes = [(a, b)] + [((x, y - tall), (x, y + tall))
                          for (x, _), show in ((a, True), (b, landed)) if show]
    # A thin dark edge under it so it reads on a light floor.
    for width, c in ((thick + 2, (25, 25, 25)), (thick, color)):
        for p, q in strokes:
            cv2.line(frame, p, q, c, width, cv2.LINE_AA)
    if landed:
        _pill(frame, f"{jump.distance:.2f} m", ((a[0] + b[0]) // 2, y + int(48 * scale)),
              px=int(32 * scale), fill=color, text_rgb=(20, 22, 26), font=font)


class _PlateMask:
    """The plate tinted and outlined, as in the SAM demos; antialiased, drawn in its box only."""

    def __init__(self, plate, w: int, h: int, cfg):
        pad = cfg.PLATE_EDGE_PX * 2
        pts = plate.ref.outline * [w, h]
        self.x0, self.y0 = [max(0, int(v) - pad) for v in pts.min(axis=0)]
        x1, y1 = [int(v) + pad for v in pts.max(axis=0)]
        self.x1, self.y1 = min(w, x1), min(h, y1)
        poly = [np.round((pts - [self.x0, self.y0]) * 16).astype(np.int32)]   # 4 bits of subpixel
        size = (self.y1 - self.y0, self.x1 - self.x0)
        fill, edge = np.zeros(size, np.uint8), np.zeros(size, np.uint8)
        cv2.fillPoly(fill, poly, 255, cv2.LINE_AA, shift=4)
        cv2.polylines(edge, poly, True, 255, max(1, round(cfg.PLATE_EDGE_PX * w / 1080)),
                      cv2.LINE_AA, shift=4)
        color = np.array(cfg.PLATE_MASK_COLOR, np.float32)
        self.fill = (fill / 255 * cfg.PLATE_MASK_ALPHA)[..., None]
        self.edge = (edge / 255 * cfg.PLATE_EDGE_ALPHA)[..., None]
        self.edge_color = color * cfg.PLATE_EDGE_SHADE
        self.color = color

    def draw(self, frame) -> None:
        roi = frame[self.y0:self.y1, self.x0:self.x1].astype(np.float32)
        roi = roi * (1 - self.fill) + self.color * self.fill
        roi = roi * (1 - self.edge) + self.edge_color * self.edge
        frame[self.y0:self.y1, self.x0:self.x1] = roi.clip(0, 255).astype(np.uint8)


def highlight_spans(analysis, n_frames: int, *, before: float, after: float,
                    exit_hold: float) -> list[tuple[int, int]]:
    """``[(first, end_exclusive), ...]``: each jump from *before* s ahead of its takeoff to
    *exit_hold* s after the athlete leaves the frame, at most *after* s past the landing."""
    fps, s = analysis.fps, analysis.series
    seen = np.isfinite(s.hip_u) | np.isfinite(s.lank_u) | np.isfinite(s.rank_u)
    spans = []
    for j in analysis.jumps:
        end = min(n_frames, j.landing_frame + int(after * fps))
        gone = next((k for k in range(j.landing_frame, end) if not seen[k:k + 3].any()), None)
        if gone is not None:
            end = min(end, gone + int(exit_hold * fps))
        spans.append((max(0, j.takeoff_frame - int(before * fps)), end))
    for k in range(len(spans) - 1):
        if spans[k][1] > spans[k + 1][0]:
            spans[k] = (spans[k][0], spans[k + 1][0])
    return spans


def render(info: VideoInfo, *, by_index, analysis, ground, plate, n_frames: int, dst: Path,
           cfg, console, spans=None) -> dict:
    """Write the overlaid clip with its panel below. *spans* keeps only those frames; None, all."""
    if cfg.EXPORT_SQUARE and cfg.EXPORT_HEIGHT:
        panel_h = info.width - info.height
        if panel_h < 120:
            raise RuntimeError(f"The clip is {info.width}x{info.height}: too tall to leave room "
                               "for the panel in a square. Film landscape, side-on, or set "
                               "EXPORT_SQUARE = False in config.py.")
    else:
        panel_h = int(round(info.height * 0.55 / 2)) * 2
    footer = int(round(cfg.CREDIT_FOOTER * info.width / 1280 / 2)) * 2 if credit_lines(cfg) else 0
    if not (cfg.EXPORT_SQUARE and cfg.EXPORT_HEIGHT):
        panel_h += footer
    panel = Panel(analysis, info.width, panel_h, cfg=cfg, footer=footer)
    out_h = info.height + panel_h

    edges, points = visible_parts(cfg.DRAW_FACE)
    scale = info.width / 720
    thickness = max(1, round(cfg.LINE_THICKNESS * scale))
    radius = max(1, round(cfg.POINT_RADIUS * scale))
    hold = int(round(cfg.TAPE_SECONDS * analysis.fps))
    ank_u = analysis.series.ank_u
    plate_mask = _PlateMask(plate, info.width, info.height, cfg)

    cap = cv2.VideoCapture(str(info.path))
    writer = cv2.VideoWriter(str(dst), cv2.VideoWriter_fourcc(*"mp4v"), info.fps, (info.width, out_h))
    if not writer.isOpened():
        cap.release()
        raise RuntimeError(f"OpenCV could not open a writer for {dst}")

    limit = min(info.n_frames, n_frames)
    if spans is None:
        spans = [(0, limit)]
    spans = [(a, min(b, limit)) for a, b in spans if a < min(b, limit)]
    order = [i for a, b in spans for i in range(a, b)]
    written = posed = 0
    next_read = 0
    try:
        with Progress(*_PROGRESS_COLUMNS, console=console, transient=True) as progress:
            task = progress.add_task("render", total=len(order))
            for i in order:
                if i != next_read:   # a cut: jump ahead to the next jump's window
                    cap.set(cv2.CAP_PROP_POS_FRAMES, i)
                ok, frame = cap.read()
                next_read = i + 1
                if not ok:
                    break
                h, w = frame.shape[:2]
                plate_mask.draw(frame)

                jump = analysis.active(i, hold)
                if jump is not None:
                    landed = i >= jump.landing_frame
                    if landed:
                        reach = jump.end_m
                    else:
                        # In the air the tape runs out under the feet, never past the landing.
                        u = ank_u[i]
                        here = ground.x_m(u, jump.start_uv[1]) if np.isfinite(u) else jump.start_m
                        lo, hi = sorted((jump.start_m, jump.end_m))
                        reach = float(np.clip(here, lo, hi))
                        if (reach - jump.start_m) * jump.direction < 0:
                            reach = jump.start_m
                    _draw_tape(frame, jump, reach_m=reach, landed=landed,
                               thick=max(2, thickness - 1), font=panel.font, scale=scale / 1.5,
                               color=cfg.TAPE_COLOR)

                person = _person_at(by_index, i, hold=2)
                if person is not None and not _cut_off(person, cfg.EDGE_HIDE_MIN_SCORE):
                    draw_person(frame, person, w, h, edges=edges, points=points,
                                thickness=thickness, radius=radius, draw_bbox=False,
                                colors=cfg.SKELETON_COLORS)
                    posed += 1

                writer.write(np.vstack([frame, panel.render(i)]))
                written += 1
                progress.update(task, advance=1)
    finally:
        cap.release()
        writer.release()
    return {"frames_written": written, "frames_posed": posed, "spans": spans,
            "size": [info.width, out_h], "panel_height": panel_h}
