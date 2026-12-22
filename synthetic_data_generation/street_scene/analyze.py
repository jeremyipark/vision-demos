"""Empty street against one car, a few cars and heavy traffic, in every condition -> results/metrics.json, distance_by_traffic.png."""
import json
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import *

unit = lambda v: v / np.linalg.norm(v, axis=-1, keepdims=True)
rank = lambda v: np.unique(v, return_inverse=True, return_counts=True)
def spearman(a, b):
    def r(v): _, i, c = rank(v); return (np.cumsum(c) - (c - 1) / 2)[i]
    return float(np.corrcoef(r(a), r(b))[0, 1])


def main():
    X, B = load(); names = list(X); n = min(map(len, X.values())); T = Truth(n); k = int(CAL_S * FPS); t = np.arange(n) / FPS; test = np.arange(n) >= k
    M = {"frames": n * len(X), "trigger_line_x_m": LINE_X, "frames_per_scene": {"empty": int(T.empty.sum()), "vehicle_beyond_line": int((~T.past & ~T.empty).sum()), **{l[0]: int((T.level == i).sum()) for i, l in enumerate(LEVELS)}},
         "most_vehicles_in_view": int(T.count.max()), "most_of_picture_covered": round(float(T.cover.max()), 3), "per_scene": {}}
    dist = {s: 1 - X[s][:n] @ unit(B[s]) for s in names}
    fig, axs = plt.subplots(len(names), 1, figsize=(11, 1.9 * len(names) + .6), dpi=150, facecolor="black", sharex=True, sharey=True); axs = np.atleast_1d(axs)
    for s, ax, sc in zip(names, axs, SCENES):
        d = dist[s]; th = d[:k].mean() + 6 * d[:k].std(); hit = d > th; e = T.empty & test
        M["per_scene"][s] = dict(threshold=round(float(th), 4), empty=dict(median=round(float(np.median(d[e])), 4), flagged=round(float(hit[e].mean()), 3)),
            **{l[0]: dict(median=round(float(np.median(d[T.level == i])), 4), flagged=round(float(hit[T.level == i].mean()), 3)) for i, l in enumerate(LEVELS) if (T.level == i).any()},
            rank_corr_distance_vs_vehicles=round(spearman(d[T.past], T.count[T.past]), 2), rank_corr_distance_vs_picture_covered=round(spearman(d[T.past], T.cover[T.past]), 2))
        ax.set_facecolor("black"); ax.plot(t, d, color="#5c616b", lw=1); ax.grid(axis="y", color="#262626", lw=.6)
        for i, l in enumerate(LEVELS): ax.plot(t, np.where(T.level == i, d, np.nan), color=[v / 255 for v in l[3]], lw=2.4, label=l[0])
        ax.axhline(th, color="#777", lw=.8, ls=":"); ax.set_title(sc["title"], color="white", loc="left", fontsize=10, weight="bold"); ax.tick_params(colors="#aaa")
        for q in ax.spines.values(): q.set_visible(False)
    # an empty street in one condition against another, next to what traffic does within one
    M["empty_vs_empty_other_condition"] = {f"{a} vs {b}": round(float(1 - unit(B[a]) @ unit(B[b])), 4) for i, a in enumerate(names) for b in names[i + 1:]}
    # do frames with the same traffic move the vector the same way in every condition?
    off = {(s, i): unit((X[s][:n][T.level == i] - B[s]).mean(0)) for s in names for i in range(len(LEVELS)) if (T.level == i).any()}; ks = list(off)
    M["push_direction_cosine_same_level_other_condition"] = {LEVELS[i][0]: round(float(np.mean([off[a] @ off[b] for x, a in enumerate(ks) for b in ks[x + 1:] if a[1] == b[1] == i])), 3) for i in range(len(LEVELS)) if len(names) > 1 and (names[0], i) in off}
    axs[0].legend(ncol=3, frameon=False, labelcolor="white", loc="upper right", fontsize=8, bbox_to_anchor=(1, 1.32), title=None); axs[-1].set_xlabel("seconds", color="#aaa"); fig.supylabel("cosine distance from that scene's own empty street", color="#aaa", fontsize=9, x=.012)
    axs[0].set_ylim(0); axs[0].set_xlim(0, t[-1]); fig.tight_layout(rect=(.025, 0, 1, 1)); fig.savefig(HERE / "results" / "distance_by_traffic.png")
    json.dump(M, open(HERE / "results" / "metrics.json", "w"), indent=1); print(json.dumps(M, indent=1))


if __name__ == "__main__":
    main()
