"""Across every rep: what goes with more bell power?

    python power_stats.py            # after main.py; reads each set's latest biomech.json

Left, hip angle against peak power, one dot per rep. Right, the correlation (r) and
p-value for each factor. Reps in a set share a warm-up, a stance and a scale, so they
are not independent: p comes from a wild cluster bootstrap that treats the *set* as
the unit (every +/- flip of the sets' residuals), not from pooling all reps. The
printout and .csv also give r and p within sets: rep to rep, set averages removed.

Writes power_stats.png and .csv into a new data/output/social_<timestamp>/.
"""

from __future__ import annotations

import argparse
import csv
import itertools
import sys

import numpy as np
from matplotlib import font_manager
from matplotlib.figure import Figure

import config as cfg
import hinge_power
from src import social
from src.text import resolve_font

BG, FG, MUTED, GRID = "#14161a", "#f2f4f7", "#8b9199", "#2a2e35"
GOOD, BAD, DOT = "#51cf66", "#ff9a3d", "#6b7280"
FACTORS = [("hip_ext_vel_dps", "Hip speed"), ("hip_bottom_deg", "Hip angle at bottom"),
           ("knee_ext_vel_dps", "Knee speed"), ("number", "Rep number"),
           ("trunk_bottom_deg", "Torso lean"), ("hip_top_deg", "Hip angle at top"),
           ("knee_top_deg", "Knee angle at top")]
MAX_FLIPS = 4096


def cluster_t(x, y, sets) -> float:
    """t of the slope of y on x, with standard errors clustered by set."""
    A = np.c_[np.ones(len(y)), x]
    inv = np.linalg.inv(A.T @ A)
    b = inv @ A.T @ y
    e = y - A @ b
    meat = sum(np.outer(v, v) for v in (A[sets == s].T @ e[sets == s] for s in np.unique(sets)))
    return float(b[1] / np.sqrt((inv @ meat @ inv)[1, 1]))


def cluster_p(x, y, sets) -> float:
    ids = np.unique(sets)
    if 2 ** len(ids) <= MAX_FLIPS:
        flips = np.array(list(itertools.product([-1, 1], repeat=len(ids))))
    else:
        flips = np.random.default_rng(0).choice([-1, 1], size=(MAX_FLIPS, len(ids)))
    where, mean = np.searchsorted(ids, sets), y.mean()
    ts = np.array([cluster_t(x, mean + (y - mean) * f[where], sets) for f in flips])
    return float(np.mean(np.abs(ts) >= abs(cluster_t(x, y, sets)) - 1e-9))


def within_sets(x, y, sets) -> tuple[float, float]:
    """(r, p) from rep to rep inside a set: each set's own average is taken out first."""
    x, y = x.astype(float), y.astype(float)
    for s in np.unique(sets):
        m = sets == s
        x[m] -= x[m].mean()
        y[m] -= y[m].mean()
    return float(np.corrcoef(x, y)[0, 1]), cluster_p(x, y, sets)


def load():
    """(rows, set per row, peak power per row, [(key, label, r, p)] strongest link first), or None."""
    sets_data, _ = hinge_power.collect(cfg.OUTPUT_DIR)
    rows = [{**r, "set": s["set"]} for s in sets_data for r in s["reps"]]
    rows = [r for r in rows if all(r.get(k) is not None for k in ("peak_power_w", *(k for k, _ in FACTORS)))]
    sets = np.array([r["set"] for r in rows])
    if len(np.unique(sets)) < 6:
        print("Needs at least 6 sets for the statistics. Run `python main.py` first.")
        return None
    y = np.array([r["peak_power_w"] for r in rows], float)
    stats = []
    for key, label in FACTORS:
        x = np.array([r[key] for r in rows], float)
        stats.append((key, label, float(np.corrcoef(x, y)[0, 1]), cluster_p(x, y, sets)))
    return rows, sets, y, sorted(stats, key=lambda s: -abs(s[2]))


def deeper_is_stronger(stats) -> bool:
    """Whether these reps back the claim: smaller hip angle, more power, p < 0.05."""
    return any(key == "hip_bottom_deg" and r < 0 and p < 0.05 for key, _, r, p in stats)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--highlight", nargs=2, type=int, metavar="SET", default=(2, 9))
    args = ap.parse_args(argv)
    data = load()
    if data is None:
        return 1
    rows, sets, y, full = data
    stats = [(label, r, p) for _, label, r, p in full]
    n_sets = len(np.unique(sets))

    font = resolve_font(cfg.PANEL_FONT, cfg.PANEL_FONT_INDEX)
    fp = {}
    if font and not font[0].endswith(".ttc"):       # matplotlib can't pick a face inside a .ttc
        fp = {"fontproperties": font_manager.FontProperties(fname=font[0])}
    fig = Figure(figsize=(16, 9), dpi=120, facecolor=BG)
    text = lambda x_, y_, s, size, color=FG, **k: fig.text(x_, y_, s, fontsize=size, color=color, **{**fp, **k})
    x = np.array([r["hip_bottom_deg"] for r in rows], float)
    title = ("A deeper hip hinge went with more power" if deeper_is_stronger(full)
             else "Hip angle and bell power, rep by rep")
    text(0.045, 0.925, title, 34, weight="bold", va="center")
    text(0.045, 0.868, f"{len(rows)} reps, {n_sets} sets", 19, MUTED, va="center")

    ax = fig.add_axes([0.085, 0.14, 0.45, 0.66], facecolor=BG)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.grid(color=GRID, lw=1)
    ax.set_axisbelow(True)
    ax.tick_params(colors=MUTED, labelsize=16, length=0)
    hi = dict(zip(args.highlight, (GOOD, BAD)))
    rest = ~np.isin(sets, args.highlight)
    ax.scatter(x[rest], y[rest], s=110, color=DOT, edgecolor=BG, lw=1.5, label="Other sets", zorder=2)
    for (s, c), mark in zip(hi.items(), "oD"):      # shape too: green and amber look alike to some
        ax.scatter(x[sets == s], y[sets == s], s=170, color=c, marker=mark, edgecolor=BG, lw=1.5, label=f"Set {s}", zorder=4)
    slope, icpt = np.polyfit(x, y, 1)
    xs = np.array([x.min(), x.max()])
    ax.plot(xs, slope * xs + icpt, color=FG, lw=2, ls=(0, (5, 4)), zorder=3)
    ax.set_xlabel("Hip angle at the bottom (smaller = deeper)", fontsize=18, color=FG, labelpad=12)
    ax.set_ylabel("Peak bell power (W, estimated)", fontsize=18, color=FG, labelpad=12)
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0f}°")
    ax.legend(loc="upper right", frameon=False, fontsize=17, labelcolor=FG, handletextpad=0.2)

    # right: r and p for every factor; bars share a zero line
    top, step = 0.735, 0.081
    text(0.585, 0.80, "Link with power", 19, MUTED, va="center")
    text(0.885, 0.80, "r", 20, MUTED, ha="center", va="center")
    text(0.955, 0.80, "p", 20, MUTED, ha="center", va="center")
    bars = fig.add_axes([0.745, top - step * (len(stats) - 0.5), 0.105, step * len(stats)], facecolor="none")
    bars.set_xlim(-0.8, 0.8)
    bars.set_ylim(len(stats) - 0.5, -0.5)
    bars.axis("off")
    bars.axvline(0, color=MUTED, lw=1.2)
    for i, (label, r, p) in enumerate(stats):
        sig = p < 0.05
        c, w, yy = FG if sig else MUTED, "bold" if sig else "normal", top - step * i
        bars.barh(i, r, height=0.46, color=FG if sig else "#4b515b")
        text(0.585, yy, label, 17, c, weight=w, va="center")
        text(0.885, yy, f"{r:+.2f}".replace("-", "−"), 20, c, weight=w, ha="center", va="center")
        text(0.955, yy, "<0.01" if p < 0.01 else f"{p:.2f}", 20, c, weight=w, ha="center", va="center")
    text(0.585, 0.125, "Bright = p < 0.05, with sets (not reps) as the unit.\nA correlation, not proof of cause.",
         15, MUTED, va="center", linespacing=1.5)

    out = social.new_folder(cfg.OUTPUT_DIR, cfg.RUN_STAMP_FORMAT) / "power_stats.png"
    fig.savefig(out, facecolor=BG)
    with out.with_suffix(".csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["factor", "r", "p_by_set", "r_within_sets", "p_within_sets"])
        print(f"  {'':20s} {'all reps':>16s}   {'within sets':>16s}")
        for key, label, r, p in full:
            rw, pw = within_sets(np.array([row[key] for row in rows]), y, sets)
            w.writerow([label, round(r, 3), round(p, 4), round(rw, 3), round(pw, 4)])
            print(f"  {label:20s} r {r:+.2f}  p {p:.3f}   r {rw:+.2f}  p {pw:.3f}")
    print(f"  -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
