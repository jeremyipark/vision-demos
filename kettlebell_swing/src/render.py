"""Export video: overlays on the clip, velocity panel stacked below."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from matplotlib.figure import Figure
from rich.progress import BarColumn, Progress, TaskProgressColumn, TextColumn, TimeElapsedColumn

from .comet import Comet
from .panel import Panel, credit_lines
from .skeleton import draw_person, visible_parts
from .video import VideoInfo

_PROGRESS_COLUMNS = (
    TextColumn("[cyan]rendering[/]"),
    BarColumn(),
    TaskProgressColumn(),
    TextColumn("{task.completed}/{task.total} frames"),
    TimeElapsedColumn(),
)


def _draw_kettlebell(frame, track, i: int, *, cfg, stroke: int, fps: float, comet) -> None:
    if track is None:
        return
    h, w = frame.shape[:2]
    outline = track.outline_at(i)
    if outline is not None and np.isfinite(outline).all():
        pts = (outline * [w, h]).astype(np.int32).reshape(-1, 1, 2)
        layer = frame.copy()
        cv2.fillPoly(layer, [pts], cfg.KETTLEBELL_COLOR)
        cv2.addWeighted(layer, cfg.KETTLEBELL_FILL_OPACITY, frame, 1 - cfg.KETTLEBELL_FILL_OPACITY,
                        0, dst=frame)
        cv2.polylines(frame, [pts], True, cfg.KETTLEBELL_COLOR, stroke, cv2.LINE_AA)

    if comet is not None and np.isfinite(track.per_frame_cx[i]):
        a = max(0, i - int(cfg.BAR_PATH_SECONDS * fps))
        xs, ys = track.per_frame_cx[a:i + 1], track.per_frame_cy[a:i + 1]
        path = [(int(x * w), int(y * h)) if np.isfinite(x) and np.isfinite(y) else None
                for x, y in zip(xs, ys)]
        comet.draw(frame, [(path, cfg.BAR_TRAIL_COLOR)])
        head = (int(track.per_frame_cx[i] * w), int(track.per_frame_cy[i] * h))
        r = max(3, stroke * 2)
        cv2.circle(frame, head, r, cfg.BAR_TRAIL_COLOR, -1, cv2.LINE_AA)
        cv2.circle(frame, head, r, cfg.KETTLEBELL_COLOR, max(1, stroke // 2), cv2.LINE_AA)


def _last_peak_pill(frame, rep, *, scale: float, font, cfg=None) -> None:
    """Corner readout: the last finished rep's peak arc speed + kettlebell weight."""
    from .panel import _text, _rgb
    ok = rep is not None and np.isfinite(rep.peak_velocity_mps)
    text = f"{rep.peak_velocity_mps:.2f} m/s" if ok else "— m/s"
    label = f"rep {rep.number} peak" if rep is not None else "last rep peak"
    weight_lb = getattr(cfg, "KETTLEBELL_WEIGHT_LB", None) if cfg is not None else None
    if weight_lb is not None:
        label += f"  ·  {weight_lb:g} lb kettlebell"
    _text(frame, [
        (text, (int(18 * scale), int(28 * scale)), int(36 * scale), _rgb("#f2f4f7"), "lt"),
        (label, (int(18 * scale), int(68 * scale)), int(20 * scale), _rgb("#8b9199"), "lt"),
    ], font)


def render(info: VideoInfo, *, by_index, track, analysis, dst: Path, cfg, console) -> dict:
    """Write the overlaid clip with its velocity panel below."""
    if cfg.EXPORT_SQUARE and cfg.EXPORT_HEIGHT:
        panel_h = info.width - info.height
        if panel_h < 120:
            raise RuntimeError(
                f"The clip is {info.width}x{info.height}: too tall for a square panel. "
                "Film landscape / side-on, or set EXPORT_SQUARE = False."
            )
    else:
        panel_h = int(round(info.height * 0.45 / 2)) * 2

    footer = int(round(cfg.CREDIT_FOOTER * info.width / 1280 / 2)) * 2 if credit_lines(cfg) else 0
    if not (cfg.EXPORT_SQUARE and cfg.EXPORT_HEIGHT):
        panel_h += footer

    panel = Panel(analysis, info.width, panel_h, cfg=cfg, footer=footer)
    out_h = info.height + panel_h

    edges, points = visible_parts(cfg.DRAW_FACE)
    if cfg.DRAW_JOINTS is not None:
        keep = set()
        from .skeleton import KPT_NAMES, SKELETON, FACE_KPTS
        name_to_i = {n: i for i, n in enumerate(KPT_NAMES)}
        for joint in cfg.DRAW_JOINTS:
            for side in ("left_", "right_", ""):
                key = f"{side}{joint}" if side else joint
                if key in name_to_i:
                    keep.add(name_to_i[key])
        edges = [(a, b, s) for a, b, s in SKELETON if a in keep and b in keep]
        points = frozenset(keep) - (set() if cfg.DRAW_FACE else FACE_KPTS)

    scale = info.width / 720
    thickness = max(1, round(cfg.LINE_THICKNESS * scale))
    radius = max(1, round(cfg.POINT_RADIUS * scale))
    comet = None
    if cfg.BAR_PATH_SECONDS > 0:
        comet = Comet(
            width=max(1, round(cfg.BAR_TRAIL_WIDTH * scale)),
            taper=cfg.BAR_TRAIL_TAPER, opacity=cfg.BAR_TRAIL_OPACITY,
            fade=cfg.BAR_TRAIL_FADE, glow=cfg.BAR_TRAIL_GLOW,
            glow_opacity=cfg.BAR_TRAIL_GLOW_OPACITY, softness=cfg.BAR_TRAIL_SOFTNESS,
        )

    cap = cv2.VideoCapture(str(info.path))
    writer = cv2.VideoWriter(str(dst), cv2.VideoWriter_fourcc(*"mp4v"), info.fps,
                             (info.width, out_h))
    if not writer.isOpened():
        cap.release()
        raise RuntimeError(f"OpenCV could not open a writer for {dst}")

    written = posed = 0
    try:
        with Progress(*_PROGRESS_COLUMNS, console=console, transient=True) as progress:
            task = progress.add_task("render", total=info.n_frames)
            for i in range(info.n_frames):
                ok, frame = cap.read()
                if not ok:
                    break
                h, w = frame.shape[:2]
                _draw_kettlebell(frame, track, i, cfg=cfg, stroke=thickness, fps=info.fps,
                                 comet=comet)
                persons = by_index.get(i) or []
                for person in persons:
                    draw_person(frame, person, w, h, edges=edges, points=points,
                                thickness=thickness, radius=radius, draw_bbox=False)
                    posed += 1
                done = analysis.done_at(i)
                _last_peak_pill(frame, done[-1] if done else None, scale=scale,
                                font=panel.font, cfg=cfg)
                writer.write(np.vstack([frame, panel.render(i)]))
                written += 1
                progress.update(task, advance=1)
    finally:
        cap.release()
        writer.release()
    return {"frames_written": written, "frames_posed": posed,
            "size": [info.width, out_h], "panel_height": panel_h}


def plot_timeline(analysis, path: Path, *, cfg) -> None:
    """Static matplotlib figure: height + velocity with rep markers."""
    t = np.arange(len(analysis.height_cm)) / analysis.fps
    fig = Figure(figsize=(11, 5.2), dpi=140)
    ax1 = fig.add_subplot(2, 1, 1)
    ax2 = fig.add_subplot(2, 1, 2, sharex=ax1)
    ax1.plot(t, analysis.height_cm / 100.0, color="#28a0ff", lw=1.6)
    ax1.set_ylabel("height (m)")
    ax1.set_title(f"Kettlebell swing — {analysis.count} reps ({analysis.source})")
    ax1.grid(alpha=0.25)
    ax2.plot(t, analysis.velocity_mps, color="#ff922b", lw=1.6)
    ax2.set_ylabel("arc velocity (m/s)")
    ax2.set_xlabel("time (s)")
    ax2.grid(alpha=0.25)
    for rep in analysis.reps:
        for ax in (ax1, ax2):
            ax.axvspan(rep.onset_time, rep.end_time, color="#51cf66", alpha=0.12)
        ax2.plot(rep.peak_time, rep.peak_velocity_mps, "o", color="#c92a2a", ms=6)
        ax2.annotate(f"R{rep.number}", (rep.peak_time, rep.peak_velocity_mps),
                     textcoords="offset points", xytext=(4, 4), fontsize=8)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    fig.clear()
