"""Rep counting (bell height, falling back to the wrists) and arc velocity:
the bell's speed along its path in m/s, peaked over each upswing."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .skeleton import KPT_NAMES

_INDEX = {name: i for i, name in enumerate(KPT_NAMES)}


@dataclass
class Rep:
    number: int
    onset_frame: int
    peak_frame: int       # first reach of near-top (lockout / float)
    end_frame: int
    fps: float
    top_frame: int = 0    # signal maximum
    height_cm: float = float("nan")
    peak_velocity_mps: float = float("nan")
    mean_velocity_mps: float = float("nan")
    peak_velocity_frame: int = -1

    @property
    def lift_seconds(self) -> float:
        return (self.peak_frame - self.onset_frame) / self.fps

    @property
    def lower_seconds(self) -> float:
        return (self.end_frame - self.peak_frame) / self.fps

    @property
    def onset_time(self) -> float:
        return self.onset_frame / self.fps

    @property
    def peak_time(self) -> float:
        return self.peak_frame / self.fps

    @property
    def end_time(self) -> float:
        return self.end_frame / self.fps

    def as_dict(self) -> dict:
        return {
            "number": self.number,
            "onset_time": round(self.onset_time, 3),
            "peak_time": round(self.peak_time, 3),
            "end_time": round(self.end_time, 3),
            "lift_seconds": round(self.lift_seconds, 3),
            "lower_seconds": round(self.lower_seconds, 3),
            "height_cm": None if np.isnan(self.height_cm) else round(self.height_cm, 1),
            "peak_velocity_mps": (None if np.isnan(self.peak_velocity_mps)
                                  else round(self.peak_velocity_mps, 3)),
            "mean_velocity_mps": (None if np.isnan(self.mean_velocity_mps)
                                  else round(self.mean_velocity_mps, 3)),
            "frames": {"onset": self.onset_frame, "lockout": self.peak_frame,
                       "top": self.top_frame, "end": self.end_frame},
        }


@dataclass
class RepAnalysis:
    fps: float
    source: str                   # "kettlebell" or "hands"
    raw_cm: np.ndarray
    height_cm: np.ndarray
    velocity_mps: np.ndarray      # arc speed per frame
    x_m: np.ndarray
    y_m: np.ndarray
    amplitude: float
    scale_info: dict = field(default_factory=dict)
    reps: list[Rep] = field(default_factory=list)
    kettlebell_reps: list[Rep] = field(default_factory=list)
    hands_reps: list[Rep] = field(default_factory=list)

    @property
    def count(self) -> int:
        return len(self.reps)

    def done_at(self, frame: int) -> list[Rep]:
        return [r for r in self.reps if r.peak_frame <= frame]

    def agreement(self, min_overlap: float) -> dict:
        counts = {"kettlebell_reps": len(self.kettlebell_reps),
                  "hands_reps": len(self.hands_reps)}
        if not self.kettlebell_reps or not self.hands_reps:
            return {**counts, "matched": 0}

        def overlap(a: Rep, b: Rep) -> float:
            inter = min(a.end_frame, b.end_frame) - max(a.onset_frame, b.onset_frame)
            union = max(a.end_frame, b.end_frame) - min(a.onset_frame, b.onset_frame)
            return max(0, inter) / union if union > 0 else 0.0

        pairs, used = [], set()
        for p in self.kettlebell_reps:
            best = max((h for h in self.hands_reps if h.number not in used),
                       key=lambda h: overlap(p, h), default=None)
            if best is not None and overlap(p, best) >= min_overlap:
                used.add(best.number)
                pairs.append((p, best))
        return {**counts, "matched": len(pairs),
                "mean_onset_offset_s": round(float(np.mean(
                    [h.onset_time - p.onset_time for p, h in pairs])), 3) if pairs else None,
                "mean_end_offset_s": round(float(np.mean(
                    [h.end_time - p.end_time for p, h in pairs])), 3) if pairs else None}

    def summary(self) -> dict:
        base = {"source": self.source, "reps": self.count, "scale": self.scale_info}
        if not self.reps:
            return base
        peaks = [r.peak_velocity_mps for r in self.reps if np.isfinite(r.peak_velocity_mps)]
        return {
            **base,
            "typical_rep_height_cm": round(self.amplitude, 1),
            "mean_peak_velocity_mps": round(float(np.mean(peaks)), 3) if peaks else None,
            "max_peak_velocity_mps": round(float(np.max(peaks)), 3) if peaks else None,
            "min_peak_velocity_mps": round(float(np.min(peaks)), 3) if peaks else None,
            "reps_detail": [r.as_dict() for r in self.reps],
            "kettlebell_reps": [r.as_dict() for r in self.kettlebell_reps],
            "hands_reps": [r.as_dict() for r in self.hands_reps],
        }


def _box_filter(x: np.ndarray, k: int) -> np.ndarray:
    if k < 2:
        return x
    k += (k + 1) % 2
    pad = np.pad(x, k // 2, mode="edge")
    return np.convolve(pad, np.ones(k) / k, mode="valid")


def _median_filter(x: np.ndarray, k: int) -> np.ndarray:
    if k < 3:
        return x
    k += (k + 1) % 2
    pad = np.pad(x, k // 2, mode="edge")
    return np.array([np.median(pad[i:i + k]) for i in range(len(x))])


def _fill_gaps(x: np.ndarray) -> np.ndarray:
    valid = np.isfinite(x)
    if valid.all() or not valid.any():
        return x
    idx = np.arange(len(x))
    return np.interp(idx, idx[valid], x[valid])


def _amplitude(signal: np.ndarray) -> float:
    top = float(np.nanmax(signal)) if np.isfinite(signal).any() else 0.0
    peaks = [signal[i] for i in range(1, len(signal) - 1)
             if signal[i] >= signal[i - 1] and signal[i] > signal[i + 1]
             and signal[i] > 0.5 * top]
    return float(np.median(peaks)) if peaks else top


def _first_reach(signal: np.ndarray, start: int, peak: int, level: float) -> int:
    above = np.where(signal[start:peak + 1] >= level)[0]
    return start + int(above[0]) if len(above) else peak


def _count(signal: np.ndarray, fps: float, *, amplitude: float, onset_level: float,
           cfg) -> list[Rep]:
    """Hysteresis: armed at a valley, counted past REP_PEAK_FRACTION of the typical
    amplitude, closed under REP_RESET_FRACTION (swings never rest on the floor)."""
    high = cfg.REP_PEAK_FRACTION * amplitude
    low = cfg.REP_RESET_FRACTION * amplitude
    ground = cfg.REP_FLOOR_FRACTION * amplitude

    reps: list[Rep] = []
    state, valley, peak, peak_v = "down", 0, 0, -np.inf
    for i, d in enumerate(signal):
        if state == "down":
            if d <= signal[valley] or d <= ground:
                valley = i
            if d > high:
                state, peak, peak_v = "up", i, d
        else:
            if d > peak_v:
                peak, peak_v = i, d
            if d < low or i == len(signal) - 1:
                end = i
                onset = valley
                # Prefer the last near-floor frame before the rise when it exists
                # and stays before the peak; otherwise the valley is the start.
                grounded = np.where(signal[valley:peak + 1] <= max(onset_level, ground))[0]
                if len(grounded):
                    onset = valley + int(grounded[-1])
                if onset > peak:
                    onset = valley
                lockout = _first_reach(signal, onset, peak, cfg.REP_LOCKOUT_FRACTION * peak_v)
                if lockout < onset:
                    lockout = peak
                reps.append(Rep(len(reps) + 1, onset, lockout, end, fps, top_frame=peak))
                state, valley = "down", end
    return reps


def _height_from_cy(cy: np.ndarray, *, meters_per_norm_y: float) -> tuple[np.ndarray, np.ndarray]:
    """Vertical height above the baseline, in cm."""
    floor = float(np.nanpercentile(cy, 100 - 10))  # low in image = high percentile of y
    # image y grows downward; height above floor is (floor - cy)
    raw_m = (floor - cy) * meters_per_norm_y
    raw_cm = raw_m * 100.0
    return raw_cm, raw_cm


def arc_velocity(cx: np.ndarray, cy: np.ndarray, *, scale, aspect: float, fps: float,
                 smooth: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(x_m, y_m, speed_mps)`` along the kettlebell path."""
    x_m = np.array([scale.x_m(u, aspect=aspect) if np.isfinite(u) else np.nan for u in cx])
    y_m = np.array([scale.y_m(v) if np.isfinite(v) else np.nan for v in cy])
    x_m = _box_filter(_fill_gaps(x_m), smooth)
    y_m = _box_filter(_fill_gaps(y_m), smooth)
    dx = np.gradient(x_m)
    dy = np.gradient(y_m)
    speed = np.hypot(dx, dy) * fps
    speed = _box_filter(speed, smooth)
    return x_m, y_m, speed


def _annotate_velocity(reps: list[Rep], height_cm: np.ndarray, velocity: np.ndarray) -> None:
    for rep in reps:
        top = rep.top_frame if 0 <= rep.top_frame < len(height_cm) else rep.peak_frame
        rep.height_cm = float(height_cm[top]) if np.isfinite(height_cm[top]) else float("nan")
        a, b = sorted((rep.onset_frame, top))
        span = velocity[a:b + 1]
        if len(span) and np.isfinite(span).any():
            rep.peak_velocity_mps = float(np.nanmax(span))
            rep.peak_velocity_frame = a + int(np.nanargmax(span))
            rep.mean_velocity_mps = float(np.nanmean(span))


def _hands_cy(by_index: dict[int, list[dict]], n_frames: int, *, min_score: float) -> np.ndarray:
    """Mean wrist y (normalized), nan where missing."""
    out = np.full(n_frames, np.nan)
    for i in range(n_frames):
        persons = by_index.get(i) or []
        if not persons:
            continue
        kpts = persons[0].get("kpts_xy") or []
        scores = persons[0].get("kpts_score") or []
        ys = []
        for name in ("left_wrist", "right_wrist"):
            idx = _INDEX[name]
            if idx < len(kpts) and idx < len(scores):
                x, y = kpts[idx]
                if (x, y) != (0, 0) and float(scores[idx] or 0) >= min_score:
                    ys.append(float(y))
        if ys:
            out[i] = float(np.mean(ys))
    return out


def analyze(track, by_index: dict[int, list[dict]], n_frames: int, fps: float, *,
            width: int, height: int, scale, cfg) -> RepAnalysis:
    """Count reps and compute arc velocity."""
    aspect = width / max(height, 1)
    meters_per_norm_y = scale.person_height_m / scale.height_norm
    scale_info = {
        "person_height_m": scale.person_height_m,
        "height_norm": round(scale.height_norm, 4),
        "source": scale.source,
        "px_per_m": round(scale.px_per_m, 2),
    }

    # ── kettlebell track signal ──────────────────────────────────────────────
    if track is not None and track.n_found:
        cx, cy = track.per_frame_cx.copy(), track.per_frame_cy.copy()
        raw_cm, _ = _height_from_cy(cy, meters_per_norm_y=meters_per_norm_y)
        height_cm = _box_filter(raw_cm, cfg.SMOOTH_MEAN_FRAMES)
        amp = _amplitude(height_cm)
        kb_reps = (_count(height_cm, fps, amplitude=amp, onset_level=cfg.REP_ONSET_CM, cfg=cfg)
                   if amp >= cfg.REP_MIN_HEIGHT_CM else [])
        x_m, y_m, velocity = arc_velocity(
            cx, cy, scale=scale, aspect=aspect, fps=fps, smooth=cfg.VELOCITY_SMOOTH_FRAMES)
        _annotate_velocity(kb_reps, height_cm, velocity)
    else:
        raw_cm = height_cm = np.full(n_frames, np.nan)
        x_m = y_m = velocity = np.full(n_frames, np.nan)
        amp, kb_reps = 0.0, []

    # ── hands fallback ───────────────────────────────────────────────────────
    hands_cy = _hands_cy(by_index, n_frames, min_score=cfg.HANDS_MIN_SCORE)
    hands_cy = _box_filter(_median_filter(_fill_gaps(hands_cy), cfg.HANDS_SMOOTH_FRAMES),
                           cfg.HANDS_SMOOTH_FRAMES)
    hands_raw, _ = _height_from_cy(hands_cy, meters_per_norm_y=meters_per_norm_y)
    hands_h = _box_filter(hands_raw, cfg.SMOOTH_MEAN_FRAMES)
    hands_amp = _amplitude(hands_h)
    hands_reps = (_count(hands_h, fps, amplitude=hands_amp,
                         onset_level=cfg.HANDS_ONSET_FRACTION * hands_amp, cfg=cfg)
                  if hands_amp >= cfg.HANDS_MIN_CM else [])
    # Velocity for hands path if we fall back
    if (cfg.REP_SOURCE == "hands" or (cfg.REP_SOURCE == "auto" and not kb_reps)):
        # synthesize cx from hip x so arc has some horizontal component
        hx = np.full(n_frames, 0.5)
        for i, persons in by_index.items():
            if not persons:
                continue
            box = persons[0].get("bbox_xywh")
            if box:
                hx[i] = float(box[0] + box[2] / 2)
        hx = _box_filter(_fill_gaps(hx), cfg.HANDS_SMOOTH_FRAMES)
        x_m, y_m, velocity = arc_velocity(
            hx, hands_cy, scale=scale, aspect=aspect, fps=fps, smooth=cfg.VELOCITY_SMOOTH_FRAMES)
        height_cm, raw_cm, amp = hands_h, hands_raw, hands_amp
        _annotate_velocity(hands_reps, height_cm, velocity)
        source, reps = "hands", hands_reps
    else:
        _annotate_velocity(kb_reps, height_cm, velocity)
        source, reps = "kettlebell", kb_reps

    if len(raw_cm) != n_frames:
        raw_cm = height_cm = velocity = x_m = y_m = np.full(n_frames, np.nan)

    return RepAnalysis(
        fps=fps, source=source, raw_cm=raw_cm, height_cm=height_cm,
        velocity_mps=velocity, x_m=x_m, y_m=y_m, amplitude=amp,
        scale_info=scale_info, reps=reps, kettlebell_reps=kb_reps, hands_reps=hands_reps,
    )


def summary_text(analysis: RepAnalysis, *, video_seconds: float, source: str,
                 agreement: dict, weight_lb: float | None = None,
                 weight_kg: float | None = None) -> str:
    lines = [
        "Kettlebell swing summary",
        "=" * 58,
        f"{'source':<22}{source}",
        f"{'clip length':<22}{video_seconds:.2f}s",
        f"{'total reps':<22}{analysis.count}   (counted off the {analysis.source})",
    ]
    if weight_lb is not None:
        lines.append(
            f"{'kettlebell':<22}{weight_lb:g} lb"
            + (f" ({weight_kg:g} kg)" if weight_kg is not None else "")
        )
    lines += [
        f"{'ruler':<22}person {analysis.scale_info.get('person_height_m', '?')} m "
        f"({analysis.scale_info.get('source')}, "
        f"span={analysis.scale_info.get('height_norm')})",
        f"{'cross-check':<22}kettlebell {agreement.get('kettlebell_reps', 0)} reps, "
        f"hands {agreement.get('hands_reps', 0)}, {agreement.get('matched', 0)} matched",
    ]
    if not analysis.reps:
        lines.append("\nNo reps detected. Check plots.png.")
        return "\n".join(lines) + "\n"
    peaks = [r.peak_velocity_mps for r in analysis.reps]
    lines += [
        f"{'typical height':<22}{analysis.amplitude / 100:.2f} m",
        f"{'mean peak velocity':<22}{np.nanmean(peaks):.2f} m/s",
        "",
        f"{'rep':>3} {'onset':>8} {'peak':>8} {'lift':>7} {'lower':>7} "
        f"{'height':>7} {'v_peak':>7}",
    ]
    for r in analysis.reps:
        ht = "   -  " if np.isnan(r.height_cm) else f"{r.height_cm / 100:>5.2f}m"
        vp = "   -  " if np.isnan(r.peak_velocity_mps) else f"{r.peak_velocity_mps:>5.2f}"
        lines.append(
            f"{r.number:>3} {r.onset_time:>7.2f}s {r.peak_time:>7.2f}s "
            f"{r.lift_seconds:>6.2f}s {r.lower_seconds:>6.2f}s {ht}  {vp}"
        )
    return "\n".join(lines) + "\n"
