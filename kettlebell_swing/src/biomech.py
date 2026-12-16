"""Joint angles (hip hinge, knee) and bell power for each rep.

Angles come from the ViTPose keypoints of the leg nearest the camera (side-on
clip, so the 2D angle is close to the real one). Power is the rate the athlete
adds mechanical energy to the bell:

    E = ½·m·v² + m·g·h        (bell kinetic + potential energy)
    P = dE/dt

with m the bell's mass and v, h from the fused bell track. It is *bell* power,
not whole-body power, and a single camera misses motion toward/away from the
lens, so treat it as an estimate (see "How bell power is calculated" in the README).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .reps import RepAnalysis, _box_filter, _fill_gaps
from .skeleton import KPT_NAMES

_INDEX = {name: i for i, name in enumerate(KPT_NAMES)}
G = 9.81
SIDE_JOINTS = ("shoulder", "hip", "knee", "ankle")


@dataclass
class Angles:
    """Per-frame series (degrees unless noted), nan where the pose is missing."""

    side: str                   # the body side nearest the camera
    facing: int                 # +1 athlete faces image-right, -1 image-left
    trunk_deg: np.ndarray       # shoulder→hip line vs vertical; 0 upright, 90 horizontal
    hip_deg: np.ndarray         # interior angle shoulder-hip-knee; 180 = straight
    knee_deg: np.ndarray        # interior angle hip-knee-ankle; 180 = straight
    hip_y_m: np.ndarray         # hip height above the frame's lowest hip, meters


@dataclass
class RepBiomech:
    number: int
    # hinge (at the bottom of the backswing)
    bottom_frame: int
    top_frame: int                   # hips fully extended (lockout)
    trunk_bottom_deg: float          # max forward lean of the torso
    hip_bottom_deg: float            # min hip angle (deeper hinge = smaller)
    knee_bottom_deg: float           # knee angle at that moment
    knee_min_deg: float              # deepest knee bend in the rep
    hip_drop_cm: float               # how far the hips sink from standing
    # lockout (top of the swing)
    hip_top_deg: float
    knee_top_deg: float
    trunk_top_deg: float
    # ranges + speed
    hip_rom_deg: float               # hip angle: bottom → top
    knee_rom_deg: float              # knee angle: bottom → top
    hinge_ratio: float               # hip ROM / (hip ROM + knee ROM); 1 = pure hinge
    hip_ext_vel_dps: float           # peak hip extension speed (deg/s)
    knee_ext_vel_dps: float
    # power
    peak_power_w: float
    mean_power_w: float              # work / time, onset → top
    work_j: float                    # bell energy gained, onset → top
    peak_ke_j: float
    peak_power_frame: int
    # timing (ms; positive = the hips got there first)
    hip_lead_ms: float               # peak hip extension speed vs peak bell power
    knee_lead_ms: float

    def as_dict(self) -> dict:
        out = {}
        for k, v in self.__dict__.items():
            if isinstance(v, (float, np.floating)):
                out[k] = None if not np.isfinite(v) else round(float(v), 2)
            elif isinstance(v, (int, np.integer)):
                out[k] = int(v)
            else:
                out[k] = v
        return out


@dataclass
class Biomech:
    fps: float
    mass_kg: float
    angles: Angles
    power_w: np.ndarray
    energy_j: np.ndarray
    ke_j: np.ndarray
    pe_j: np.ndarray
    hip_vel_dps: np.ndarray
    knee_vel_dps: np.ndarray
    reps: list[RepBiomech] = field(default_factory=list)

    def series(self, digits: int = 2) -> dict:
        def s(x, d=digits):
            return [None if not np.isfinite(v) else round(float(v), d) for v in x]
        return {
            "power_w": s(self.power_w), "energy_j": s(self.energy_j),
            "trunk_deg": s(self.angles.trunk_deg), "hip_deg": s(self.angles.hip_deg),
            "knee_deg": s(self.angles.knee_deg), "hip_y_m": s(self.angles.hip_y_m, 3),
        }

    def summary(self) -> dict:
        def stat(key):
            vals = [getattr(r, key) for r in self.reps if np.isfinite(getattr(r, key))]
            return round(float(np.mean(vals)), 2) if vals else None
        keys = ("peak_power_w", "mean_power_w", "work_j", "hip_bottom_deg", "knee_bottom_deg",
                "hip_top_deg", "knee_top_deg", "hip_rom_deg", "knee_rom_deg", "hinge_ratio",
                "hip_ext_vel_dps", "hip_lead_ms", "hip_drop_cm")
        return {"mass_kg": self.mass_kg, "side": self.angles.side,
                "mean": {k: stat(k) for k in keys},
                "reps": [r.as_dict() for r in self.reps]}


# ── angles ───────────────────────────────────────────────────────────────────

def _pts(person: dict, side: str, aspect: float, min_score: float) -> dict | None:
    kpts, scores = person.get("kpts_xy") or [], person.get("kpts_score") or []
    out = {}
    for j in SIDE_JOINTS:
        i = _INDEX[f"{side}_{j}"]
        if i >= len(kpts) or i >= len(scores):
            return None
        x, y = kpts[i]
        if (x, y) == (0, 0) or float(scores[i] or 0) < min_score:
            return None
        out[j] = np.array([x * aspect, y])      # square-pixel units (frame heights)
    return out


def _interior(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    u, v = a - b, c - b
    cos = float(u @ v) / (np.linalg.norm(u) * np.linalg.norm(v) + 1e-9)
    return float(np.degrees(np.arccos(np.clip(cos, -1.0, 1.0))))


def _facing(by_index: dict) -> int:
    """+1 if the athlete faces image-right (nose ahead of the hips), else -1."""
    d = []
    for persons in by_index.values():
        if not persons:
            continue
        k, sc = persons[0].get("kpts_xy") or [], persons[0].get("kpts_score") or []
        n_, lh, rh = _INDEX["nose"], _INDEX["left_hip"], _INDEX["right_hip"]
        if len(k) > rh and min(sc[n_], sc[lh], sc[rh]) >= 0.3:
            d.append(k[n_][0] - (k[lh][0] + k[rh][0]) / 2)
    return 1 if not d or np.median(d) >= 0 else -1


def joint_angles(by_index: dict[int, list[dict]], n_frames: int, *, aspect: float,
                 height_norm: float, person_height_m: float, min_score: float,
                 smooth: int) -> Angles:
    facing = _facing(by_index)
    # Side-on geometry: an athlete facing image-right shows the camera their right
    # side (facing left, their left).
    side = "right" if facing > 0 else "left"
    trunk, hip, knee, hip_y = (np.full(n_frames, np.nan) for _ in range(4))
    for i in range(n_frames):
        persons = by_index.get(i) or []
        p = _pts(persons[0], side, aspect, min_score) if persons else None
        if p is None:
            continue
        up = p["shoulder"] - p["hip"]
        trunk[i] = np.degrees(np.arctan2(abs(up[0]), -up[1]))
        hip[i] = _interior(p["shoulder"], p["hip"], p["knee"])
        knee[i] = _interior(p["hip"], p["knee"], p["ankle"])
        hip_y[i] = -p["hip"][1] * person_height_m / height_norm
    out = []
    for x in (trunk, hip, knee, hip_y):
        out.append(_box_filter(_fill_gaps(x), smooth) if np.isfinite(x).any() else x)
    trunk, hip, knee, hip_y = out
    if np.isfinite(hip_y).any():
        hip_y = hip_y - np.nanmin(hip_y)
    return Angles(side, facing, trunk, hip, knee, hip_y)


# ── power ────────────────────────────────────────────────────────────────────

def bell_power(analysis: RepAnalysis, *, mass_kg: float, smooth: int = 5):
    """``(power_w, energy_j, ke_j, pe_j)`` per frame from the bell path."""
    fps = analysis.fps
    x, y = analysis.x_m, -analysis.y_m              # y up
    vx, vy = np.gradient(x) * fps, np.gradient(y) * fps
    ke = 0.5 * mass_kg * (vx ** 2 + vy ** 2)
    pe = mass_kg * G * (y - np.nanpercentile(y, 2))
    energy = _box_filter(ke + pe, smooth)
    power = np.gradient(energy) * fps
    return _box_filter(power, 3), energy, ke, pe


def _angular_velocity(deg: np.ndarray, fps: float, smooth: int = 5) -> np.ndarray:
    return _box_filter(np.gradient(deg) * fps, smooth)


def analyze(analysis: RepAnalysis, by_index: dict, n_frames: int, *, aspect: float,
            scale, mass_kg: float, cfg) -> Biomech:
    fps = analysis.fps
    angles = joint_angles(by_index, n_frames, aspect=aspect, height_norm=scale.height_norm,
                          person_height_m=scale.person_height_m,
                          min_score=cfg.HANDS_MIN_SCORE, smooth=cfg.BIOMECH_ANGLE_SMOOTH)
    power, energy, ke, pe = bell_power(analysis, mass_kg=mass_kg)
    hip_v = _angular_velocity(angles.hip_deg, fps)       # + = extending
    knee_v = _angular_velocity(angles.knee_deg, fps)

    standing_hip = float(np.nanpercentile(angles.hip_y_m, 90)) if np.isfinite(
        angles.hip_y_m).any() else float("nan")
    pad = int(round(cfg.BIOMECH_BOTTOM_PAD_S * fps))
    reps: list[RepBiomech] = []
    for rep in analysis.reps:
        a = max(0, rep.onset_frame - pad)
        top = rep.top_frame if rep.top_frame > rep.onset_frame else rep.peak_frame
        top = min(top, n_frames - 1)
        win = slice(a, top + 1)
        if not np.isfinite(angles.hip_deg[win]).any() or top <= a:
            continue
        hip_w = angles.hip_deg[win]
        bottom = a + int(np.nanargmin(hip_w))             # deepest hinge in this swing
        up = slice(bottom, top + 1)

        # Peak bell power on the upswing.
        pw = power[rep.onset_frame:top + 1]
        pk = rep.onset_frame + int(np.nanargmax(pw)) if len(pw) and np.isfinite(pw).any() \
            else rep.peak_frame
        work = float(energy[top] - energy[rep.onset_frame])
        dur = max((top - rep.onset_frame) / fps, 1e-6)

        hv_top = bottom + int(np.nanargmax(angles.hip_deg[up]))
        hip_top = float(np.nanmax(angles.hip_deg[up])) if up.stop > up.start else float("nan")
        hip_bot = float(angles.hip_deg[bottom])
        knee_bot = float(angles.knee_deg[bottom])
        knee_top = float(angles.knee_deg[top])
        hip_rom = hip_top - hip_bot
        knee_rom = knee_top - knee_bot
        den = max(hip_rom, 0) + max(knee_rom, 0)

        hv_up, kv_up = hip_v[up], knee_v[up]
        hv_frame = bottom + int(np.nanargmax(hv_up)) if np.isfinite(hv_up).any() else bottom
        kv_frame = bottom + int(np.nanargmax(kv_up)) if np.isfinite(kv_up).any() else bottom
        reps.append(RepBiomech(
            number=rep.number, bottom_frame=bottom, top_frame=hv_top,
            trunk_bottom_deg=float(np.nanmax(angles.trunk_deg[win])),
            hip_bottom_deg=hip_bot, knee_bottom_deg=knee_bot,
            knee_min_deg=float(np.nanmin(angles.knee_deg[win])),
            hip_drop_cm=(standing_hip - float(np.nanmin(angles.hip_y_m[win]))) * 100.0,
            hip_top_deg=hip_top, knee_top_deg=knee_top,
            trunk_top_deg=float(angles.trunk_deg[top]),
            hip_rom_deg=hip_rom, knee_rom_deg=knee_rom,
            hinge_ratio=hip_rom / den if den > 0 else float("nan"),
            hip_ext_vel_dps=float(np.nanmax(hv_up)) if np.isfinite(hv_up).any() else float("nan"),
            knee_ext_vel_dps=float(np.nanmax(kv_up)) if np.isfinite(kv_up).any() else float("nan"),
            peak_power_w=float(power[pk]), mean_power_w=work / dur, work_j=work,
            peak_ke_j=float(np.nanmax(ke[rep.onset_frame:top + 1])),
            peak_power_frame=pk,
            hip_lead_ms=(pk - hv_frame) / fps * 1000.0,
            knee_lead_ms=(pk - kv_frame) / fps * 1000.0,
        ))
    return Biomech(fps=fps, mass_kg=mass_kg, angles=angles, power_w=power, energy_j=energy,
                   ke_j=ke, pe_j=pe, hip_vel_dps=hip_v, knee_vel_dps=knee_v, reps=reps)
