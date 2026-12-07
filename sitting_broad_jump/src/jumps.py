"""Finding each seated broad jump off the hips and ankles, and measuring it in meters.

See how-it-works.md. `plate.Ground` turns a foot's position into floor meters.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .skeleton import KPT_NAMES

_I = {name: i for i, name in enumerate(KPT_NAMES)}


def _joint(person: dict, name: str, min_score: float):
    j = _I[name]
    xy = person.get("kpts_xy") or []
    sc = person.get("kpts_score") or []
    if j >= len(xy) or tuple(xy[j]) == (0, 0):
        return None
    if j < len(sc) and sc[j] is not None and float(sc[j]) < min_score:
        return None
    return float(xy[j][0]), float(xy[j][1])


def _median_filter(values: np.ndarray, k: int) -> np.ndarray:
    """NaN-aware running median; gaps of up to *k* frames are bridged, longer ones kept."""
    out = values.copy()
    ok = np.isfinite(out)
    if ok.sum() < 2:
        return out
    idx = np.arange(len(out))
    filled = np.interp(idx, idx[ok], out[ok])
    half = k // 2
    padded = np.pad(filled, half, mode="edge")
    med = np.array([np.median(padded[i:i + k]) for i in range(len(filled))])
    run = 0
    for i in range(len(out)):
        run = run + 1 if not ok[i] else 0
        if run > k:
            med[i - run + 1:i + 1] = np.nan
    # Before the first and after the last sighting there is no one to bridge to.
    first, last = idx[ok][0], idx[ok][-1]
    med[:first] = np.nan
    med[last + 1:] = np.nan
    return med


@dataclass
class Series:
    """Per-frame joint positions, normalized frame coordinates, lightly median-filtered."""

    hip_u: np.ndarray
    hip_v: np.ndarray
    lank_u: np.ndarray
    lank_v: np.ndarray
    rank_u: np.ndarray
    rank_v: np.ndarray

    @property
    def ank_u(self) -> np.ndarray:
        both = np.vstack([self.lank_u, self.rank_u])
        out = np.full(both.shape[1], np.nan)
        seen = np.isfinite(both).any(axis=0)
        out[seen] = np.nanmean(both[:, seen], axis=0)
        return out

    @property
    def floor_v(self) -> np.ndarray:
        """The lower ankle's row: the foot on (or nearest) the floor. Rows grow downward."""
        return np.fmax(self.lank_v, self.rank_v)


@dataclass
class Jump:
    number: int
    takeoff_frame: int      # last frame of the seated start
    flight_start: int       # first frame of fast hip motion
    landing_frame: int      # first frame with the feet planted again
    direction: int          # +1 toward the right of the frame, -1 toward the left
    start_m: float          # floor X of the feet at the start, meters
    end_m: float            # floor X of the rear ankle at the landing, meters
    start_uv: tuple         # normalized (u, v) of those two points, for drawing
    end_uv: tuple

    @property
    def distance(self) -> float:
        return float((self.end_m - self.start_m) * self.direction)

    def summary(self, fps: float) -> dict:
        return {"jump": self.number, "distance_m": round(self.distance, 3),
                "takeoff_s": round(self.takeoff_frame / fps, 2),
                "landing_s": round(self.landing_frame / fps, 2),
                "takeoff_frame": self.takeoff_frame, "landing_frame": self.landing_frame,
                "direction": "right" if self.direction > 0 else "left",
                "start_m": round(self.start_m, 3), "end_m": round(self.end_m, 3)}


@dataclass
class Analysis:
    jumps: list[Jump]
    series: Series
    fps: float
    m_per_u: float          # the athlete's typical scale, for the detection thresholds
    m_per_v: float
    rejected: list[dict] = field(default_factory=list)

    def done_at(self, frame: int) -> list[Jump]:
        """Jumps landed by *frame*."""
        return [j for j in self.jumps if j.landing_frame <= frame]

    def active(self, frame: int, hold: int) -> Jump | None:
        """The jump on at *frame*: from its takeoff until *hold* frames after its landing."""
        for j in self.jumps:
            if j.takeoff_frame <= frame < j.landing_frame + hold:
                return j
        return None


def _series(frames: list[dict], n: int, *, min_score: float, smooth: int) -> Series:
    by = {f["index"]: (f["persons"][0] if f["persons"] else None) for f in frames}
    cols = {k: np.full(n, np.nan) for k in ("hip_u", "hip_v", "lank_u", "lank_v", "rank_u", "rank_v")}
    for i in range(n):
        p = by.get(i)
        if p is None:
            continue
        hips = [h for h in (_joint(p, "left_hip", min_score), _joint(p, "right_hip", min_score)) if h]
        if hips:
            cols["hip_u"][i] = np.mean([h[0] for h in hips])
            cols["hip_v"][i] = np.mean([h[1] for h in hips])
        for side, key in (("left", "lank"), ("right", "rank")):
            a = _joint(p, f"{side}_ankle", min_score)
            if a:
                cols[f"{key}_u"][i], cols[f"{key}_v"][i] = a
    return Series(**{k: _median_filter(v, smooth) for k, v in cols.items()})


def _runs(mask: np.ndarray, min_len: int) -> list[tuple[int, int]]:
    """``[(start, end_exclusive), ...]`` of True runs at least *min_len* long."""
    out, start = [], None
    for i, v in enumerate(list(mask) + [False]):
        if v and start is None:
            start = i
        elif not v and start is not None:
            if i - start >= min_len:
                out.append((start, i))
            start = None
    return out


def _landing(floor_m: np.ndarray, ank_speed: np.ndarray, a: int, seated_floor_m: float, *,
             fps: float, cfg) -> int | None:
    """The first frame the feet are planted again after leaving the floor."""
    n = len(ank_speed)
    window = int(cfg.FLIGHT_MAX_SECONDS * fps)
    lift = seated_floor_m - floor_m[a:min(n, a + window)]   # rows grow down; up is positive
    up = np.where(np.nan_to_num(lift, nan=0) > cfg.AIRBORNE_M)[0]
    if not len(up):
        return None
    air = a + int(up[0])
    slow = np.nan_to_num(ank_speed, nan=np.inf) < cfg.PLANT_SPEED
    for k in range(air + 1, min(n - cfg.PLANT_FRAMES + 1, air + window)):
        if slow[k:k + cfg.PLANT_FRAMES].all():
            return k
    return None


def analyze(frames: list[dict], n_frames: int, fps: float, *, ground, cfg) -> Analysis:
    s = _series(frames, n_frames, min_score=cfg.KPT_MIN_SCORE, smooth=cfg.SMOOTH_FRAMES)

    # Detection uses one scale, at the athlete's usual depth; only the measured points get their own.
    if not np.isfinite(s.floor_v).any():
        raise RuntimeError("ViTPose never placed an ankle above KPT_MIN_SCORE, so there are "
                           "no feet to measure. Is the athlete in shot, side-on?")
    typical_v = float(np.nanmedian(s.floor_v))
    m_px = ground.m_per_px(typical_v)
    m_per_u, m_per_v = m_px * ground.width, m_px * ground.height

    hip_speed = np.gradient(s.hip_u) * fps * m_per_u                  # signed, m/s
    ank_speed = np.abs(np.gradient(s.ank_u) * fps * m_per_u)
    floor_m = s.floor_v * m_per_v
    seat_m = (s.floor_v - s.hip_v) * m_per_v                          # hips above the ankles
    still = np.nan_to_num(ank_speed, nan=np.inf) < cfg.STILL_SPEED
    still_n = max(2, int(round(cfg.STILL_SECONDS * fps)))

    def last_still_before(i: int) -> int | None:
        """The last frame at or before *i* that ends a still stretch of still_n frames."""
        for k in range(i, still_n - 2, -1):
            if still[k - still_n + 1:k + 1].all():
                return k
        return None

    fast = np.nan_to_num(np.abs(hip_speed), nan=0) > cfg.JUMP_HIP_SPEED
    jumps: list[Jump] = []
    rejected: list[dict] = []
    busy_until = -1
    for a, b in _runs(fast, cfg.JUMP_MIN_FRAMES):
        if a <= busy_until:
            continue
        why = None
        t = last_still_before(a)
        if t is None or a - t > fps * cfg.TAKEOFF_GAP_SECONDS:
            why = "feet not still just before"
        else:
            lo = max(0, t - still_n + 1)
            seat = float(np.nanmedian(seat_m[lo:t + 1]))
            if not np.isfinite(seat) or seat > cfg.SEATED_MAX_HIP_M:
                why = f"not seated (hips {seat:.2f} m above the ankles)"
        if why:
            rejected.append({"frames": [a, b], "s": round(a / fps, 2), "why": why})
            continue

        direction = int(np.sign(np.nanmedian(hip_speed[a:b])))
        start_u = float(np.nanmedian(s.ank_u[lo:t + 1]))
        start_v = float(np.nanmedian(s.floor_v[lo:t + 1]))
        land = _landing(floor_m, ank_speed, a, float(np.nanmedian(floor_m[lo:t + 1])),
                        fps=fps, cfg=cfg)
        if land is None:
            rejected.append({"frames": [a, b], "s": round(a / fps, 2),
                             "why": "no flight and touchdown found"})
            continue
        hi = land + cfg.PLANT_FRAMES
        feet = [(float(np.nanmedian(u[land:hi])), float(np.nanmedian(v[land:hi])))
                for u, v in ((s.lank_u, s.lank_v), (s.rank_u, s.rank_v))]
        feet = [f for f in feet if np.isfinite(f[0]) and np.isfinite(f[1])]
        if not feet or not np.isfinite(start_u):
            rejected.append({"frames": [a, b], "s": round(a / fps, 2), "why": "ankles not seen"})
            continue
        # Each foot measured at its own depth, then the one nearer the start.
        feet_m = [(ground.x_m(u, v), (u, v)) for u, v in feet]
        if cfg.DISTANCE_POINT == "mean_ankle":
            end_m = float(np.mean([m for m, _ in feet_m]))
            end_uv = tuple(np.mean([uv for _, uv in feet_m], axis=0))
        else:
            end_m, end_uv = (min if direction > 0 else max)(feet_m, key=lambda f: f[0])
        jump = Jump(len(jumps) + 1, t, a, land, direction,
                    ground.x_m(start_u, start_v), float(end_m),
                    (start_u, start_v), tuple(end_uv))
        if jump.distance < cfg.MIN_JUMP_M:
            rejected.append({"frames": [a, b], "s": round(a / fps, 2),
                             "why": f"too short ({jump.distance:.2f} m)"})
            continue
        jumps.append(jump)
        busy_until = max(b, land)
    return Analysis(jumps, s, fps, m_per_u, m_per_v, rejected)
