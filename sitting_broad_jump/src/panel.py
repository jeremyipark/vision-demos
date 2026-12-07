"""The bottom panel: a number line in meters with a dot per jump as it lands, stats below."""

from __future__ import annotations

from functools import lru_cache

import cv2
import numpy as np

from .text import resolve_font

# One palette, shared with the other vision-demos panels.
BG = "#14161a"
FG = "#f2f4f7"
MUTED = "#8b9199"
GRID = "#2b3038"
FULL = "#51cf66"      # the longest jump, and the tape on the video
ACCENT = "#28a0ff"    # every other jump


def _rgb(color: str) -> tuple[int, int, int]:
    """``"#rrggbb"`` -> ``(r, g, b)``."""
    return tuple(int(color[i:i + 2], 16) for i in (1, 3, 5))


def _bgr(color: str) -> tuple[int, int, int]:
    return _rgb(color)[::-1]


@lru_cache(maxsize=32)
def _face(path: str, index: int, px: int):
    from PIL import ImageFont

    return ImageFont.truetype(path, px, index=index)


def _text(img: np.ndarray, items, font) -> np.ndarray:
    """Draw ``(text, (x, y), px, rgb, anchor)`` items; ``anchor`` is PIL's (e.g. "lm", "rm")."""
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
    """``cfg.CREDIT`` as ``[(label, value), ...]``, top line first; blank entries skipped.

    Each entry is a ``(label, value)`` pair or a plain string.
    """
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
    """The credit on one line, right-aligned in the footer strip under the graphs."""
    lines = credit_lines(cfg)
    if not lines or not footer:
        return
    h, w = panel.shape[:2]
    px = max(9, int(cfg.CREDIT_SIZE * scale))
    right = w - int(cfg.CREDIT_MARGIN * scale)
    y = h - footer // 2 + px // 3          # baseline, so the text sits mid-strip
    sep = int(cfg.CREDIT_SEPARATION * scale)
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
        # Baseline anchors ("rs"), so the label and value sit on one line.
        draw.text((right, y), value, font=face, fill=value_rgb, anchor="rs")
        vw = draw.textlength(value, font=face)
        lw = 0
        if label:
            lw = draw.textlength(f"{label}: ", font=face)
            draw.text((right - vw, y), f"{label}: ", font=face, fill=label_rgb, anchor="rs")
        right -= int(vw + lw + sep)
    panel[:] = np.array(pil)[..., ::-1]


def _axis_range(distances: list[float]) -> tuple[float, float, float]:
    """``(lo, hi, label_step)`` in meters: fit to the shortest and longest jump, a dot's room either side."""
    if not distances:
        return 0.0, 2.0, 0.5
    lo, hi = min(distances), max(distances)
    pad = max(0.1 * (hi - lo), 0.02)
    lo, hi = lo - pad, hi + pad
    step = 0.02 if hi - lo <= 0.16 else 0.05 if hi - lo <= 0.4 else 0.1 if hi - lo <= 1.0 else 0.25
    return np.floor(lo / step) * step, np.ceil(hi / step) * step, step


class Panel:
    """The distance panel for any frame, from one static base."""

    POP_FRAMES = 8   # a new dot grows in over this many frames

    def __init__(self, analysis, width: int, height: int, *, cfg, footer: int = 0):
        self.analysis, self.cfg = analysis, cfg
        self.w, self.h = width, height
        full_h, height = height, height - footer
        s = self.s = width / 1280
        self.font = resolve_font(cfg.PANEL_FONT, cfg.PANEL_FONT_INDEX)
        m = self.margin = int(40 * s)
        dists = [j.distance for j in analysis.jumps]

        base = np.zeros((full_h, width, 3), np.uint8)
        base[:] = _bgr(BG)

        # The plot on top: its title, then the number line, fixed so nothing rescales.
        _text(base, [("Jump distance", (m, int(height * 0.10)), int(40 * s), _rgb(FG), "lm")],
              self.font)
        lo, hi, step = _axis_range(dists)
        self.lo, self.hi = lo, hi
        self.x0, self.x1 = m + int(20 * s), width - m - int(20 * s)
        self.y_axis = int(height * 0.56)
        thick = max(1, int(2 * s))
        cv2.line(base, (self.x0, self.y_axis), (self.x1, self.y_axis), _bgr(GRID), thick, cv2.LINE_AA)
        items = []
        minor = step / (2 if step < 0.05 else 5)
        k0 = int(np.ceil(lo / minor - 1e-6))
        for k in range(k0, int(np.floor(hi / minor + 1e-6)) + 1):
            v = k * minor
            x = int(self.x_of(v))
            major = abs(v / step - round(v / step)) < 1e-6
            tick = int((12 if major else 6) * s)
            cv2.line(base, (x, self.y_axis - tick), (x, self.y_axis + tick),
                     _bgr(MUTED if major else GRID), thick, cv2.LINE_AA)
            if major:
                items.append((f"{v:.2f} m",
                              (x, self.y_axis + int(36 * s)), int(24 * s), _rgb(MUTED), "mm"))
        _text(base, items, self.font)

        # The stats row below: a small label over each value.
        rule_y = int(height * 0.70)
        cv2.line(base, (m, rule_y), (width - m, rule_y), _bgr(GRID), max(1, int(s)))
        self.y_label, self.y_value = int(height * 0.78), int(height * 0.90)
        self.cells = [int(m + (width - 2 * m) * (i + 0.5) / 3) for i in range(3)]
        _text(base, [(lab, (x, self.y_label), int(24 * s), _rgb(MUTED), "mm")
                     for lab, x in zip(("JUMPS", "LONGEST JUMP", "AVG JUMP"), self.cells)],
              self.font)

        _draw_credit(base, self.font, cfg=cfg, scale=s, footer=footer)
        self.base = base

    def x_of(self, meters: float) -> float:
        return self.x0 + (meters - self.lo) / (self.hi - self.lo) * (self.x1 - self.x0)

    def render(self, frame: int) -> np.ndarray:
        s = self.s
        panel = self.base.copy()
        done = self.analysis.done_at(frame)
        items = []
        r_full = 24 * s
        # Dots within a dot's width of each other stack.
        best_so_far = max(done, key=lambda j: j.distance).number if done else None
        placed: list[tuple[int, int]] = []          # (x, level)
        step_y = 2 * r_full + 4 * s
        newest = None
        for j in done:
            x = int(self.x_of(j.distance))
            level = 0
            while any(abs(x - px) < 2 * r_full + 2 * s and lv == level for px, lv in placed):
                level += 1
            placed.append((x, level))
            y = int(self.y_axis - r_full - 3 * s - level * step_y)
            age = frame - j.landing_frame
            grow = min(1.0, (age + 1) / self.POP_FRAMES)
            r = r_full * (0.4 + 0.6 * grow) * (1 + 0.25 * np.sin(np.pi * grow))
            color = FULL if j.number == best_so_far else ACCENT
            cv2.circle(panel, (x, y), int(r + 3 * s), _bgr(BG), -1, cv2.LINE_AA)
            cv2.circle(panel, (x, y), int(r), _bgr(color), -1, cv2.LINE_AA)
            items.append((str(j.number), (x, y), int(26 * s), _rgb(BG), "mm"))
            newest = (j, x)
        # The newest jump's value over its column, clear of every dot stacked there.
        if newest is not None:
            j, x = newest
            top = max(lv for px, lv in placed if abs(px - x) < 2 * r_full + 2 * s)
            y = int(self.y_axis - r_full - 3 * s - top * step_y)
            items.append((f"{j.distance:.2f} m", (x, int(y - r_full - 10 * s)), int(30 * s),
                          _rgb(FG), "mb"))

        # Stats row values.
        avg = float(np.mean([j.distance for j in done])) if done else None
        best = max((j.distance for j in done), default=None)
        n_total = len(self.analysis.jumps)
        big, val = int(self.cfg.PANEL_HEADER_SIZE * s), int(44 * s)
        cells = [
            (f"{len(done)} / {n_total}", _rgb(FG), big),
            (f"{best:.2f} m" if best is not None else "—", _rgb(FULL if done else MUTED), val),
            (f"{avg:.2f} m" if avg is not None else "—", _rgb(ACCENT if done else MUTED), val),
        ]
        items += [(text, (x, self.y_value), px, rgb, "mm")
                  for (text, rgb, px), x in zip(cells, self.cells)]
        _text(panel, items, self.font)
        return panel
