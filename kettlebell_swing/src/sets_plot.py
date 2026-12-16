"""Cross-set peak arc-velocity: a box per set with the individual reps scattered."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from matplotlib.figure import Figure

SET_COLORS = ["#1864ab", "#e8590c", "#2b8a3e", "#862e9c", "#c92a2a",
              "#0b7285", "#5c940d", "#d6336c", "#495057", "#e67700"]
INK, MUTED = "#495057", "#868e96"


def velocity_sets_plot(sets: list[tuple[int, list[dict]]], path: Path) -> Path | None:
    """*sets* is ``[(set_number, [{rep, peak_velocity_mps}, ...]), ...]``.

    Left: box + scatter per set. Right: every rep in order across sets.
    """
    sets = [(n, [r for r in reps if isinstance(r.get("peak_velocity_mps"), (int, float))])
            for n, reps in sets]
    sets = [(n, reps) for n, reps in sets if reps]
    if sum(len(r) for _, r in sets) < 2:
        return None

    color = {n: SET_COLORS[(n - 1) % len(SET_COLORS)] for n, _ in sets}
    values = [r["peak_velocity_mps"] for _, reps in sets for r in reps]
    low, high = min(values), max(values)
    span = max(high - low, 0.1 * max(high, 0.5))
    bottom, top = max(0.0, low - 0.25 * span), high + 0.35 * span

    fig = Figure(figsize=(12, 4.8), dpi=150)
    grid = fig.add_gridspec(1, 2, width_ratios=[1 + 0.45 * len(sets), 5], wspace=0.08)
    box_ax = fig.add_subplot(grid[0])
    line_ax = fig.add_subplot(grid[1], sharey=box_ax)

    for i, (n, reps) in enumerate(sets, 1):
        vals = [r["peak_velocity_mps"] for r in reps]
        c = color[n]
        box_ax.boxplot([vals], positions=[i], widths=0.5, showfliers=False,
                       patch_artist=True,
                       boxprops=dict(facecolor=c + "26", edgecolor=c, lw=1.4),
                       medianprops=dict(color=c, lw=2.2),
                       whiskerprops=dict(color=c, lw=1.2),
                       capprops=dict(color=c, lw=1.2))
        xs = np.linspace(i - 0.2, i + 0.2, len(vals)) if len(vals) > 1 else [i]
        box_ax.scatter(xs, vals, s=40, zorder=3, color=c, edgecolor="white", lw=0.8)
        for x, y, rep in zip(xs, vals, (r["rep"] for r in reps)):
            box_ax.annotate(str(rep), (x, y), textcoords="offset points",
                            xytext=(6, -3), fontsize=8, fontweight="bold", color=INK)

    box_ax.set_xticks(
        range(1, len(sets) + 1),
        [f"Set {n}\nn = {len(reps)}\nmed {np.median([r['peak_velocity_mps'] for r in reps]):.2f}"
         for n, reps in sets], fontsize=8)
    box_ax.set_xlim(0.4, len(sets) + 0.6)
    box_ax.set_ylim(bottom, top)
    box_ax.set_ylabel("peak arc velocity (m/s)")
    box_ax.set_title("By set", fontsize=11, fontweight="bold", loc="left")
    box_ax.grid(axis="y", alpha=0.25)

    x, ticks, labels = 0, [], []
    for i, (n, reps) in enumerate(sets):
        xs = list(range(x, x + len(reps)))
        vals = [r["peak_velocity_mps"] for r in reps]
        c = color[n]
        if i % 2:
            line_ax.axvspan(xs[0] - 0.5, xs[-1] + 0.5, color="#f1f3f5", zorder=0)
        line_ax.plot(xs, vals, color=c, lw=2, marker="o", ms=6,
                     markeredgecolor="white", markeredgewidth=0.8, zorder=3)
        line_ax.text((xs[0] + xs[-1]) / 2, 0.97, f"Set {n}", ha="center", va="top",
                     fontsize=10, fontweight="bold", color=c,
                     transform=line_ax.get_xaxis_transform())
        ticks += xs
        labels += [f"R{r['rep']}" for r in reps]
        x += len(reps) + 1

    line_ax.set_xticks(ticks, labels, fontsize=8)
    line_ax.set_title("Every rep in order", fontsize=11, fontweight="bold", loc="left")
    line_ax.grid(axis="y", alpha=0.25)
    fig.suptitle("Kettlebell swing — peak arc velocity across sets",
                 fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight")
    fig.clear()
    return path


def timing_sets_plot(cycles: list[dict], path: Path, *, fps: float) -> Path | None:
    """Time per swing (backswing → top → backswing), by set and every rep, with mean ± 1σ."""
    by_set: dict[int, list[dict]] = {}
    for c in cycles:
        by_set.setdefault(c["set"], []).append(c)
    sets = sorted(by_set.items())
    if sum(len(r) for _, r in sets) < 2:
        return None
    color = {n: SET_COLORS[(n - 1) % len(SET_COLORS)] for n, _ in sets}
    dur = lambda c: c["up_s"] + c["down_s"]
    allv = np.array([dur(c) for _, cs in sets for c in cs])
    mean, sd = float(allv.mean()), float(allv.std(ddof=1))
    # a window wide enough that ±1 frame reads as small, centred on the mean
    half = max(0.3, 1.6 * float(np.max(np.abs(allv - mean))))
    bottom, top = mean - half, mean + half

    fig = Figure(figsize=(16, 5.2), dpi=150)
    grid = fig.add_gridspec(1, 2, width_ratios=[4, 7], wspace=0.06)
    box_ax = fig.add_subplot(grid[0])
    line_ax = fig.add_subplot(grid[1], sharey=box_ax)

    for i, (n, cs) in enumerate(sets, 1):
        vals = [dur(c) for c in cs]
        c = color[n]
        box_ax.boxplot([vals], positions=[i], widths=0.5, showfliers=False, patch_artist=True,
                       boxprops=dict(facecolor=c + "26", edgecolor=c, lw=1.4),
                       medianprops=dict(color=c, lw=2.2),
                       whiskerprops=dict(color=c, lw=1.2), capprops=dict(color=c, lw=1.2))
        xs = np.linspace(i - 0.2, i + 0.2, len(vals)) if len(vals) > 1 else [i]
        box_ax.scatter(xs, vals, s=40, zorder=3, color=c, edgecolor="white", lw=0.8)
    box_ax.set_xticks(range(1, len(sets) + 1),
                      [f"Set {n}\n{np.median([dur(c) for c in cs]):.2f}" for n, cs in sets], fontsize=8)
    box_ax.set_xlim(0.4, len(sets) + 0.6)
    box_ax.set_ylim(bottom, top)
    box_ax.set_ylabel("time per swing (s)")
    box_ax.set_title("By set  (median below)", fontsize=11, fontweight="bold", loc="left")
    box_ax.grid(axis="y", alpha=0.25)

    x, ticks, labels = 0, [], []
    for i, (n, cs) in enumerate(sets):
        xs = list(range(x, x + len(cs)))
        c = color[n]
        if i % 2:
            line_ax.axvspan(xs[0] - 0.5, xs[-1] + 0.5, color="#f1f3f5", zorder=0)
        line_ax.plot(xs, [dur(r) for r in cs], color=c, lw=2, marker="o", ms=6,
                     markeredgecolor="white", markeredgewidth=0.8, zorder=3)
        line_ax.text((xs[0] + xs[-1]) / 2, 0.97, f"Set {n}", ha="center", va="top",
                     fontsize=9, fontweight="bold", color=c,
                     transform=line_ax.get_xaxis_transform())
        ticks += xs
        labels += [str(r["rep"]) for r in cs]
        x += len(cs) + 1
    line_ax.axhspan(mean - sd, mean + sd, color="#adb5bd", alpha=0.22, zorder=1, lw=0)
    line_ax.axhline(mean, color=INK, lw=1.2, ls="--", zorder=2)
    line_ax.text(1.0, mean + sd, f"  mean {mean:.2f} s\n  ±1σ = {sd:.3f} s", ha="left",
                 va="bottom", fontsize=9, color=INK, transform=line_ax.get_yaxis_transform())
    line_ax.set_xticks(ticks, labels, fontsize=7)
    line_ax.set_xlabel("rep within set", fontsize=9, color=MUTED)
    line_ax.set_title("Every rep in order", fontsize=11, fontweight="bold", loc="left")
    line_ax.grid(axis="y", alpha=0.25)
    fig.suptitle(f"Kettlebell swing — time per swing across sets:  σ = {sd:.3f} s "
                 f"({100 * sd / mean:.1f}% of {mean:.2f} s) over {len(allv)} reps",
                 fontsize=13, fontweight="bold", y=1.07)
    fig.text(0.5, 1.005, f"backswing → top → backswing, measured to the nearest frame "
             f"(1/{fps:g} s = {1 / fps:.3f} s)", ha="center", fontsize=9, color=MUTED)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight")
    fig.clear()
    return path


def _social_card(cycles: list[dict], path: Path, *, value, title: str, note: str, unit: str,
                 axis: str, tick: float, hi_word: str, lo_word: str, min_half: float) -> Path | None:
    """16:9 card: one value per rep, every rep in order, mean ± 1σ, top and bottom set marked."""
    from matplotlib.ticker import MultipleLocator
    by_set: dict[int, list[float]] = {}
    for c in cycles:
        v = value(c)
        if np.isfinite(v):
            by_set.setdefault(c["set"], []).append(v)
    sets = sorted(by_set.items())
    allv = np.array([v for _, vs in sets for v in vs])
    if len(allv) < 2:
        return None
    mean, sd = float(allv.mean()), float(allv.std(ddof=1))
    half = max(min_half, 1.6 * float(np.max(np.abs(allv - mean))))
    set_mean = {n: float(np.mean(vs)) for n, vs in sets}
    hi_set, lo_set = max(set_mean, key=set_mean.get), min(set_mean, key=set_mean.get)

    fig = Figure(figsize=(12.8, 7.2), dpi=150)
    ax = fig.add_axes([0.075, 0.1, 0.895, 0.6])
    x = 0
    for i, (n, vs) in enumerate(sets):
        xs = list(range(x, x + len(vs)))
        if n in (hi_set, lo_set) and hi_set != lo_set:
            m, hi = set_mean[n], n == hi_set
            ax.plot([xs[0] - 0.3, xs[-1] + 0.3], [m, m], color="#212529", lw=2.2, zorder=4,
                    solid_capstyle="round")
            ax.text((xs[0] + xs[-1]) / 2, max(vs) + 0.15 * half if hi else min(vs) - 0.15 * half,
                    f"{hi_word if hi else lo_word} set\navg {m:.2f} {unit}",
                    ha="center", va="bottom" if hi else "top", fontsize=13,
                    fontweight="bold", color="#212529", zorder=5, linespacing=1.15)
        if i % 2:
            ax.axvspan(xs[0] - 0.5, xs[-1] + 0.5, color="#f1f3f5", zorder=0, lw=0)
        ax.plot(xs, vs, color=SET_COLORS[(n - 1) % len(SET_COLORS)], lw=2.4, marker="o",
                ms=8, markeredgecolor="white", markeredgewidth=1.2, zorder=3)
        ax.text((xs[0] + xs[-1]) / 2, -0.04, f"Set {n}", ha="center", va="top",
                fontsize=12, fontweight="bold", color=INK, transform=ax.get_xaxis_transform())
        x += len(vs) + 1
    ax.axhspan(mean - sd, mean + sd, color="#adb5bd", alpha=0.25, zorder=1, lw=0)
    ax.axhline(mean, color=INK, lw=1.4, ls="--", zorder=2)
    ax.set_xlim(-1, x - 1)
    ax.set_ylim(mean - half, mean + half)
    ax.set_xticks([])
    ax.yaxis.set_major_locator(MultipleLocator(tick))
    ax.tick_params(axis="y", labelsize=12, colors=MUTED, length=0)
    ax.set_ylabel(axis, fontsize=12, color=MUTED)
    ax.grid(axis="y", alpha=0.25)
    for side in ("top", "right", "bottom", "left"):
        ax.spines[side].set_visible(False)

    fig.text(0.075, 0.9, title, fontsize=22, fontweight="bold", color="#212529", va="baseline")
    fig.text(0.075, 0.845, note, fontsize=15, color=MUTED, va="baseline")
    fig.text(0.075, 0.74, f"{mean:.2f} {unit} ± {sd:.2f} {unit}", fontsize=44, fontweight="bold",
             color="#212529", va="baseline")
    fig.text(0.97, 0.74, f"mean ± 1σ  ·  {len(allv)} reps  ·  {len(sets)} sets", fontsize=14,
             color=MUTED, va="baseline", ha="right")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, facecolor="white")
    fig.clear()
    return path


def timing_social_plot(cycles: list[dict], path: Path, *, name: str | None = None) -> Path | None:
    who = f"{name}'s avg" if name else "Avg"
    return _social_card(cycles, path, value=lambda c: c["up_s"] + c["down_s"],
                        title=f"{who} time per kettlebell swing",
                        note="(backswing → top → backswing)", unit="s", axis="seconds",
                        tick=0.1, hi_word="slowest", lo_word="fastest", min_half=0.3)


def velocity_social_plot(cycles: list[dict], path: Path, *, name: str | None = None) -> Path | None:
    who = f"{name}'s avg" if name else "Avg"
    return _social_card(cycles, path, value=lambda c: float(c["peak_mps"]),
                        title=f"{who} peak kettlebell swing velocity",
                        note="(fastest point of each upswing)", unit="m/s", axis="m/s",
                        tick=0.2, hi_word="fastest", lo_word="slowest", min_half=0.5)
