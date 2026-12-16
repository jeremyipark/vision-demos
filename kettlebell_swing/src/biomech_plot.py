"""Plots for joint angles and bell power: one set, and every set together."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from matplotlib.figure import Figure

from .sets_plot import INK, MUTED, SET_COLORS

HIP, KNEE, POWER, SPEED, TRUNK = "#1864ab", "#e8590c", "#c92a2a", "#868e96", "#2b8a3e"


def _clean(ax, grid="y"):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(axis=grid, alpha=0.25)


def _save(fig: Figure, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight")
    fig.clear()
    return path


# ── one set ──────────────────────────────────────────────────────────────────

def set_plot(analysis, mech, path: Path, *, set_n: int | None = None) -> Path:
    """Bell power + speed on top, hip and knee angle below, every rep shaded."""
    t = np.arange(len(mech.power_w)) / mech.fps
    fig = Figure(figsize=(12, 7), dpi=140)
    ax1, ax2 = fig.subplots(2, 1, sharex=True, gridspec_kw={"height_ratios": [1, 1]})

    ax1.plot(t, mech.power_w, color=POWER, lw=1.8, label="bell power (W)")
    ax1.axhline(0, color=MUTED, lw=0.8)
    ax1.set_ylabel("bell power (W)", color=POWER)
    sp = ax1.twinx()
    sp.plot(t, analysis.velocity_mps, color=SPEED, lw=1.2, alpha=0.8)
    sp.set_ylabel("bell speed (m/s)", color=SPEED)
    sp.spines["top"].set_visible(False)
    title = f"Set {set_n}: " if set_n else ""
    ax1.set_title(f"{title}bell power and hip / knee angle, {len(mech.reps)} reps "
                  f"({mech.mass_kg:g} kg bell)", loc="left", fontsize=12, fontweight="bold")

    ax2.plot(t, mech.angles.hip_deg, color=HIP, lw=1.8, label="hip angle (shoulder–hip–knee)")
    ax2.plot(t, mech.angles.knee_deg, color=KNEE, lw=1.8, label="knee angle (hip–knee–ankle)")
    ax2.set_ylabel("joint angle (°)   180 = straight")
    ax2.set_xlabel("time (s)")
    ax2.legend(loc="lower right", fontsize=9, frameon=False, ncol=2)

    for r in mech.reps:
        rep = next(x for x in analysis.reps if x.number == r.number)
        for ax in (ax1, ax2):
            ax.axvspan(rep.onset_time, rep.end_time, color="#51cf66", alpha=0.10, lw=0)
        ax1.plot(r.peak_power_frame / mech.fps, r.peak_power_w, "o", color=POWER, ms=5,
                 markeredgecolor="white")
        ax2.plot(r.bottom_frame / mech.fps, r.hip_bottom_deg, "v", color=HIP, ms=6,
                 markeredgecolor="white")
    for ax in (ax1, ax2):
        _clean(ax)
    return _save(fig, path)


# ── every set ────────────────────────────────────────────────────────────────

def _rows(sets: list[dict]) -> list[dict]:
    rows = []
    for s in sets:
        for r in s["reps"]:
            rows.append({**r, "set": s["set"]})
    return rows


def _col(rows, key):
    return np.array([np.nan if r.get(key) is None else r[key] for r in rows], dtype=float)


def _fit(ax, x, y, color=INK):
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 4:
        return None
    slope, icpt = np.polyfit(x[ok], y[ok], 1)
    r = float(np.corrcoef(x[ok], y[ok])[0, 1])
    xs = np.array([x[ok].min(), x[ok].max()])
    ax.plot(xs, slope * xs + icpt, color=color, lw=1.6, ls="--", zorder=1)
    return slope, r


def power_by_set(sets: list[dict], path: Path) -> Path | None:
    """Peak bell power per rep, by set (box) and every rep in order."""
    sets = [s for s in sets if s["reps"]]
    if not sets:
        return None
    fig = Figure(figsize=(12, 4.8), dpi=150)
    grid = fig.add_gridspec(1, 2, width_ratios=[1 + 0.45 * len(sets), 5], wspace=0.08)
    box, line = fig.add_subplot(grid[0]), fig.add_subplot(grid[1])
    vals_all = _col(_rows(sets), "peak_power_w")
    low, top = np.nanmin(vals_all) * 0.9, np.nanmax(vals_all) * 1.08
    x = 0
    ticks, labels = [], []
    for i, s in enumerate(sets, 1):
        c = SET_COLORS[(s["set"] - 1) % len(SET_COLORS)]
        v = np.array([r["peak_power_w"] for r in s["reps"] if r.get("peak_power_w") is not None])
        box.boxplot([v], positions=[i], widths=0.5, showfliers=False, patch_artist=True,
                    boxprops=dict(facecolor=c + "26", edgecolor=c, lw=1.4),
                    medianprops=dict(color=c, lw=2.2), whiskerprops=dict(color=c),
                    capprops=dict(color=c))
        box.scatter(np.linspace(i - 0.2, i + 0.2, len(v)), v, s=30, color=c,
                    edgecolor="white", lw=0.7, zorder=3)
        xs = list(range(x, x + len(v)))
        if i % 2 == 0:
            line.axvspan(xs[0] - 0.5, xs[-1] + 0.5, color="#f1f3f5", zorder=0)
        line.plot(xs, v, color=c, lw=2, marker="o", ms=5, markeredgecolor="white", zorder=3)
        line.text((xs[0] + xs[-1]) / 2, 0.97, f"{s['set']}", ha="center", va="top",
                  fontsize=10, fontweight="bold", color=c, transform=line.get_xaxis_transform())
        ticks += xs
        labels += [f"R{j}" for j in range(1, len(v) + 1)]
        x += len(v) + 1
    box.set_xticks(range(1, len(sets) + 1), [f"Set {s['set']}" for s in sets], fontsize=8)
    box.set_ylabel("peak bell power (W)")
    box.set_ylim(low, top)
    line.set_ylim(low, top)
    line.set_yticklabels([])
    line.set_xticks([])
    box.set_title("By set", fontsize=11, fontweight="bold", loc="left")
    line.set_title("Every rep in order", fontsize=11, fontweight="bold", loc="left")
    _clean(box)
    _clean(line)
    return _save(fig, path)


def hinge_vs_power(sets: list[dict], path: Path) -> Path | None:
    """Does a deeper hinge / more hip drive / less knee bend go with more power?"""
    rows = _rows(sets)
    if len(rows) < 6:
        return None
    power = _col(rows, "peak_power_w")
    sid = np.array([r["set"] for r in rows])
    colors = [SET_COLORS[(s - 1) % len(SET_COLORS)] for s in sid]
    panels = [
        ("hip_bottom_deg", "hip angle at the bottom (°)   ← deeper hinge"),
        ("knee_bottom_deg", "knee angle at the bottom (°)   ← more knee bend"),
        ("hip_ext_vel_dps", "peak hip extension speed (°/s)"),
        ("hinge_ratio", "hinge ratio: hip ROM / (hip + knee ROM)"),
        ("hip_drop_cm", "hip drop from standing (cm)"),
        ("trunk_bottom_deg", "torso lean at the bottom (°, 90 = horizontal)"),
    ]
    fig = Figure(figsize=(13, 7.2), dpi=140)
    axes = fig.subplots(2, 3)
    for ax, (key, label) in zip(axes.ravel(), panels):
        x = _col(rows, key)
        ax.scatter(x, power, c=colors, s=34, edgecolor="white", lw=0.6, zorder=3)
        fit = _fit(ax, x, power)
        ax.set_xlabel(label, fontsize=9)
        if fit:
            ax.set_title(f"r = {fit[1]:+.2f}", fontsize=10, loc="right", color=INK)
        _clean(ax, "both")
    for ax in axes[:, 0]:
        ax.set_ylabel("peak bell power (W)")
    fig.suptitle("What goes with bell power? (one dot per rep, color = set)",
                 x=0.01, ha="left", fontsize=12, fontweight="bold")
    fig.tight_layout()
    return _save(fig, path)


def average_rep(sets: list[dict], series_by_set: dict[int, dict], path: Path,
                *, window_s: float = 0.9) -> Path | None:
    """Every rep centered on its peak bell power; mean ±1σ of power, hip, knee, trunk."""
    keys = ("power_w", "hip_deg", "knee_deg", "trunk_deg")
    stacks = {k: [] for k in keys}
    for s in sets:
        ser = series_by_set.get(s["set"])
        if not ser:
            continue
        half = int(round(window_s * s["fps"]))
        arrays = {k: np.array([np.nan if v is None else v for v in ser[k]], dtype=float)
                  for k in keys}
        for r in s["reps"]:
            c = r["peak_power_frame"]
            if c - half < 0 or c + half >= len(arrays["power_w"]):
                continue
            for k in keys:
                stacks[k].append(arrays[k][c - half:c + half + 1])
    n = len(stacks["power_w"])
    if n < 3:
        return None
    fps = sets[0]["fps"]
    half = int(round(window_s * fps))
    t = np.arange(-half, half + 1) / fps * 1000
    fig = Figure(figsize=(10, 8.4), dpi=140)
    axes = fig.subplots(3, 1, sharex=True)
    spec = [("power_w", "bell power (W)", POWER), ("hip_deg", "hip angle (°)", HIP),
            ("knee_deg", "knee angle (°)", KNEE)]
    for ax, (k, label, c) in zip(axes, spec):
        arr = np.array(stacks[k][:n])
        m, sd = np.nanmean(arr, 0), np.nanstd(arr, 0)
        ax.fill_between(t, m - sd, m + sd, color=c, alpha=0.18, lw=0)
        ax.plot(t, m, color=c, lw=2.4)
        ax.axvline(0, color=INK, lw=1, ls=":")
        ax.set_ylabel(label)
        _clean(ax)
    axes[0].set_title(f"The average swing, aligned on peak bell power (n = {n} reps, ±1σ)",
                      loc="left", fontsize=12, fontweight="bold")
    axes[-1].set_xlabel("time from peak bell power (ms)")
    return _save(fig, path)
