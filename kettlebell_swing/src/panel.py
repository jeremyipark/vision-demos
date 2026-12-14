"""Bottom panel: one dot per rep at its peak arc velocity, plus the last rep's peak."""

from __future__ import annotations

from functools import lru_cache

import cv2
import numpy as np

from .text import resolve_font

BG = "#14161a"
FG = "#f2f4f7"
MUTED = "#8b9199"
GRID = "#2b3038"
TRACK = "#23272e"
ACCENT = "#28a0ff"
PEAK = "#ff922b"
DONE = "#51cf66"


def _rgb(color: str) -> tuple[int, int, int]:
    return tuple(int(color[i:i + 2], 16) for i in (1, 3, 5))


def _bgr(color: str) -> tuple[int, int, int]:
    return _rgb(color)[::-1]


@lru_cache(maxsize=32)
def _face(path: str, index: int, px: int):
    from PIL import ImageFont
    return ImageFont.truetype(path, px, index=index)


def _text(img: np.ndarray, items, font) -> np.ndarray:
    if not items:
        return img
    if font is None:
        for text, (x, y), px, rgb, anchor in items:
            fs = px / 34
            (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, fs, 2)
            x -= {"l": 0, "m": tw // 2, "r": tw}[anchor[0]]
            y += {"t": th, "m": th // 2, "b": 0, "s": 0}[anchor[1]]
            cv2.putText(img, text, (int(x), int(y)), cv2.FONT_HERSHEY_SIMPLEX, fs,
                        rgb[::-1], 2, cv2.LINE_AA)
        return img
    from PIL import Image, ImageDraw
    pil = Image.fromarray(img[..., ::-1])
    draw = ImageDraw.Draw(pil)
    for text, xy, px, rgb, anchor in items:
        draw.text(xy, text, font=_face(font[0], font[1], px), fill=rgb, anchor=anchor)
    img[:] = np.array(pil)[..., ::-1]
    return img


def credit_lines(cfg) -> list[tuple[str, str]]:
    lines = []
    for entry in getattr(cfg, "CREDIT", None) or []:
        if isinstance(entry, (tuple, list)):
            label, value = (entry[0], entry[1]) if len(entry) >= 2 else ("", entry[0])
        else:
            label, value = "", entry
        label, value = str(label or "").strip(), str(value or "").strip()
        if value:
            lines.append((label, value))
    return lines


def _draw_credit(panel, font, *, cfg, scale: float, footer: int) -> None:
    lines = credit_lines(cfg)
    if not lines or not footer:
        return
    h, w = panel.shape[:2]
    px = max(9, int(cfg.CREDIT_SIZE * scale))
    right = w - int(cfg.CREDIT_MARGIN * scale)
    y = h - footer // 2 + px // 3
    sep = int(getattr(cfg, "CREDIT_SEPARATION", 18) * scale)
    value_rgb, label_rgb = cfg.CREDIT_COLOR[::-1], cfg.CREDIT_LABEL_COLOR[::-1]
    if font is None:
        for label, value in reversed(lines):
            text = f"{label}: {value}" if label else value
            (tw, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, px / 34, 1)
            cv2.putText(panel, text, (right - tw, y), cv2.FONT_HERSHEY_SIMPLEX, px / 34,
                        cfg.CREDIT_COLOR, 1, cv2.LINE_AA)
            right -= tw + sep
        return
    from PIL import Image, ImageDraw
    pil = Image.fromarray(panel[..., ::-1])
    draw = ImageDraw.Draw(pil)
    face = _face(font[0], font[1], px)
    for label, value in reversed(lines):
        draw.text((right, y), value, font=face, fill=value_rgb, anchor="rs")
        vw = draw.textlength(value, font=face)
        lw = 0
        if label:
            lw = draw.textlength(f"{label}: ", font=face)
            draw.text((right - vw, y), f"{label}: ", font=face, fill=label_rgb, anchor="rs")
        right -= int(vw + lw + sep)
    panel[:] = np.array(pil)[..., ::-1]


class Panel:
    """Peak arc velocity per rep as dots (rep on x, m/s on y) + the last rep's peak."""

    def __init__(self, analysis, width: int, height: int, *, cfg, footer: int = 0):
        self.analysis, self.cfg = analysis, cfg
        self.w, self.h = width, height
        self.footer = footer
        plot_h = height - footer
        s = self.s = width / 1280
        self.font = resolve_font(cfg.PANEL_FONT, cfg.PANEL_FONT_INDEX)
        m = self.margin = int(36 * s)

        reps = analysis.reps
        self.n_reps = max(len(reps), 1)
        peaks = np.array([r.peak_velocity_mps for r in reps], float)
        finite = peaks[np.isfinite(peaks)]
        # Tight, round y-range around the peaks, so rep-to-rep changes are visible.
        lo_v = float(finite.min()) if len(finite) else 3.0
        hi_v = float(finite.max()) if len(finite) else 5.0
        self.vlo = max(0.0, np.floor((lo_v - 0.25) * 2) / 2)
        self.vhi = np.ceil((hi_v + 0.25) * 2) / 2
        if self.vhi - self.vlo < 1.0:
            self.vhi = self.vlo + 1.0

        base = np.zeros((height, width, 3), np.uint8)
        base[:] = _bgr(BG)

        weight_lb = getattr(cfg, "KETTLEBELL_WEIGHT_LB", None)
        weight_kg = getattr(cfg, "KETTLEBELL_WEIGHT_KG", None)
        weight_line = ""
        if weight_lb is not None:
            weight_line = (f"{weight_lb:g} lb"
                           + (f" / {weight_kg:g} kg" if weight_kg is not None else ""))
        subtitle = "per rep, m/s" + (f"  ·  {weight_line}" if weight_line else "")
        _text(base, [
            ("Peak velocity", (m, int(28 * s)), int(cfg.PANEL_HEADER_SIZE * s), _rgb(FG), "lt"),
            (subtitle, (m, int(28 * s) + int(cfg.PANEL_HEADER_SIZE * s) + 4),
             int(cfg.PANEL_NOTE_SIZE * s), _rgb(MUTED), "lt"),
        ], self.font)

        # Plot box: everything right of the readout
        self.x0 = m + int(330 * s)
        self.x1 = width - m - int(20 * s)
        self.y0 = int(40 * s)
        self.y1 = plot_h - int(70 * s)

        # Y grid every 0.5 m/s
        v = self.vlo
        while v <= self.vhi + 1e-6:
            y = self._y(v)
            cv2.line(base, (self.x0, y), (self.x1, y), _bgr(TRACK), 1, cv2.LINE_AA)
            _text(base, [(f"{v:.1f}", (self.x0 - int(12 * s), y), int(16 * s), _rgb(MUTED),
                          "rm")], self.font)
            v += 0.5
        # X: one tick per rep
        for k in range(1, self.n_reps + 1):
            x = self._x(k)
            _text(base, [(f"{k}", (x, self.y1 + int(14 * s)), int(18 * s), _rgb(MUTED), "mt")],
                  self.font)
        _text(base, [("rep", (self.x1, self.y1 + int(44 * s)), int(15 * s), _rgb(MUTED), "rt")],
              self.font)

        self.base = base
        _draw_credit(self.base, self.font, cfg=cfg, scale=s, footer=footer)

    def _x(self, rep_number: float) -> int:
        pad = 0.5
        f = (rep_number - 1 + pad) / (self.n_reps - 1 + 2 * pad)
        return int(self.x0 + f * (self.x1 - self.x0))

    def _y(self, v: float) -> int:
        f = np.clip((v - self.vlo) / max(self.vhi - self.vlo, 1e-6), 0, 1)
        return int(self.y1 - f * (self.y1 - self.y0))

    def render(self, frame_i: int) -> np.ndarray:
        panel = self.base.copy()
        s, a, cfg = self.s, self.analysis, self.cfg
        done = [r for r in a.done_at(frame_i) if np.isfinite(r.peak_velocity_mps)]
        last = a.done_at(frame_i)[-1] if a.done_at(frame_i) else None

        # Last completed rep's peak, large, on the left
        value = ("—" if last is None or not np.isfinite(last.peak_velocity_mps)
                 else f"{last.peak_velocity_mps:.2f}")
        top = int(28 * s) + int(cfg.PANEL_HEADER_SIZE * s)
        _text(panel, [
            (value, (self.margin, top + int(40 * s)), int(48 * s), _rgb(PEAK), "lt"),
            ("m/s", (self.margin + int(130 * s), top + int(58 * s)), int(22 * s),
             _rgb(MUTED), "lt"),
            ("last rep peak" if last is None else f"rep {last.number} peak",
             (self.margin, top + int(102 * s)), int(16 * s), _rgb(MUTED), "lt"),
        ], self.font)
        if not done:
            return panel

        peaks = np.array([r.peak_velocity_mps for r in done])
        mean, best = float(peaks.mean()), float(peaks.max())

        # Average so far: a dashed line with its value at the right end
        ym = self._y(mean)
        dash, gap = int(10 * s), int(8 * s)
        x = self.x0
        while x < self.x1:
            cv2.line(panel, (x, ym), (min(x + dash, self.x1), ym), _bgr(MUTED), 1, cv2.LINE_AA)
            x += dash + gap

        # Faint line joining the dots, then the dots
        pts = [(self._x(r.number), self._y(r.peak_velocity_mps)) for r in done]
        if len(pts) > 1:
            cv2.polylines(panel, [np.array(pts, np.int32).reshape(-1, 1, 2)], False,
                          _bgr(GRID), max(1, int(2 * s)), cv2.LINE_AA)
        r_dot = max(4, int(9 * s))
        for r, (x, y) in zip(done, pts):
            latest = r is done[-1]
            cv2.circle(panel, (x, y), r_dot, _bgr(PEAK if latest else ACCENT), -1, cv2.LINE_AA)
            if r.peak_velocity_mps == best and len(done) > 1:
                cv2.circle(panel, (x, y), r_dot + int(4 * s), _bgr(FG), max(1, int(2 * s)),
                           cv2.LINE_AA)
        labels = []
        xl, yl = pts[-1]
        labels.append((f"{done[-1].peak_velocity_mps:.2f}", (xl, yl - r_dot - int(8 * s)),
                       int(18 * s), _rgb(PEAK), "mb"))
        labels.append((f"avg {mean:.2f}", (self.x1 - int(4 * s), ym - int(6 * s)), int(15 * s),
                       _rgb(MUTED), "rb"))
        labels.append((f"{len(done)} reps   avg peak {mean:.2f} m/s   best {best:.2f} m/s",
                       (self.margin, self.y1 + int(44 * s)), int(16 * s), _rgb(MUTED), "lt"))
        _text(panel, labels, self.font)
        return panel
