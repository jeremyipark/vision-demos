"""Two 16:9 charts, matrix on the left and example frames on the right -> results/*_16x9.png

  scene_change   traffic level, each frame compared with the empty street in the same weather (average of 4 weathers)
  weather_change weather, empty-street frames only, as embedded

  python wide_charts.py && python publish.py traffic
"""
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
from common import *
from cluster_eval import kmeans, l2
from animate_map import pca
from sklearn.cluster import KMeans
from scipy.optimize import linear_sum_assignment

W, H = 12.8, 7.2                                                                # 1920x1080 at 150 dpi


def chart(out, title, subtitle, M, acc, what, names, examples, colors, foot):
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes((.11, .15, .38, .62)); ax.imshow(M, cmap="magma", vmin=0, vmax=1, aspect="auto")
    for i in range(4):
        for j in range(4): ax.text(j, i, f"{M[i, j] * 100:.0f}%", ha="center", va="center", fontsize=15, color="black" if M[i, j] > .6 else "white")
    ax.set_yticks(range(4), names, fontsize=13); ax.set_xticks(range(4), [f"Group {j}" for j in range(1, 5)], fontsize=12); ax.tick_params(length=0)
    ax.set_xlabel("group found by clustering, no labels used", fontsize=11, color="#aaa", labelpad=8)
    fig.text(.025, .93, title, fontsize=23, weight="bold"); fig.text(.025, .875, subtitle, fontsize=13.5, color="#bbb")
    fig.text(.025, .805, f"{acc * 100:.0f}% of frames grouped by the right {what} (chance: about 25%)", fontsize=13.5, weight="bold")
    w, h = .232, .232 * 9 / 16 * W / H
    for k, (path, name, c) in enumerate(zip(examples, names, colors)):
        x, y = .515 + (k % 2) * (w + .008), .73 - h - (k // 2) * (h + .075)
        a = fig.add_axes((x, y, w, h)); a.imshow(Image.open(path)); a.set_xticks([]); a.set_yticks([])
        for s in a.spines.values(): s.set_color(c); s.set_linewidth(2.5)
        a.set_title(name, loc="left", fontsize=13, weight="bold", color=c, pad=6)
    fig.text(.025, .035, foot, fontsize=10, color="#999"); fig.text(.985, .035, "LI: Jeremy Park, PhD   X: @jeremyparkphd", fontsize=10, color="#999", ha="right")
    fig.savefig(HERE / "results" / out, dpi=150); plt.close(fig)


def found_levels(Z, y):
    """k-means cluster of each frame, renamed to the traffic level it matches best."""
    lab = KMeans(n_clusters=4, n_init=20, random_state=0).fit_predict(Z)
    r, c = linear_sum_assignment(-np.array([[np.sum((y == i) & (lab == j)) for j in range(4)] for i in range(4)]))
    return r[np.argsort(c)][lab]


def cuts(x, lab):
    """The three x positions that best separate clusters 0 | 1 | 2 | 3 along one stripe."""
    o = np.argsort(x); x, lab = x[o], lab[o]; n = len(x)
    hits = np.array([np.concatenate([[0], np.cumsum(lab == k)]) for k in range(4)])
    best, back = hits[0].copy(), []
    for k in range(1, 4):                                                       # best[i] = most frames right with the first i split into k + 1 runs
        v = best - hits[k]; arg = np.array([np.argmax(v[:i + 1]) for i in range(n + 1)]); back.append(arg); best = v[arg] + hits[k]
    at = [n]
    for arg in back[::-1]: at.append(arg[at[-1]])
    return [(x[i - 1] + x[i]) / 2 for i in at[1:][::-1]], best[n] / n


def with_map(out, M, acc, P, found, examples, names, colors):
    """Examples across the top, small confusion matrix bottom left, the video's 2D map bottom right, colored by cluster."""
    fig = plt.figure(figsize=(W, H))
    fig.text(.025, .935, "Detecting scene changes using EmbeddingGemma 2", fontsize=23, weight="bold")
    fig.text(.025, .888, "Each frame compared with the empty street in the same weather. Grouped with no labels.", fontsize=13.5, color="#bbb")
    w = .2315; h = w * 9 / 16 * W / H
    for k, (path, name, c) in enumerate(zip(examples, names, colors)):
        a = fig.add_axes((.025 + k * (w + .008), .815 - h, w, h)); a.imshow(Image.open(path)); a.set_xticks([]); a.set_yticks([])
        for s in a.spines.values(): s.set_color(c); s.set_linewidth(3)
        a.set_title(name, loc="left", fontsize=13, weight="bold", color=c, pad=6)

    fig.text(.025, .52, f"{acc * 100:.0f}% grouped correctly", fontsize=14, weight="bold")
    ax = fig.add_axes((.092, .14, .2, .355)); ax.imshow(M, cmap="magma", vmin=0, vmax=1, aspect="auto")
    for i in range(4):
        for j in range(4): ax.text(j, i, f"{M[i, j] * 100:.0f}", ha="center", va="center", fontsize=11, color="black" if M[i, j] > .6 else "white")
    ax.set_yticks(range(4), names, fontsize=10.5); ax.set_xticks(range(4), ["1", "2", "3", "4"], fontsize=10); ax.tick_params(length=0)
    ax.set_xlabel("group found (% of each row)", fontsize=9.5, color="#aaa")

    fig.text(.33, .52, "Frame embeddings in 2D, colored by the group found", fontsize=14, weight="bold")
    ax = fig.add_axes((.33, .095, .645, .405)); ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values(): s.set_color("#333")
    lo, hi = P[..., 0].min(), P[..., 0].max(); ax.set_xlim(lo - .17 * (hi - lo), hi + .025 * (hi - lo))
    pad = .06 * (P[..., 1].max() - P[..., 1].min()); ax.set_ylim(P[..., 1].min() - pad, P[..., 1].max() + pad)
    right = []
    for q, lab, sc in zip(P, found, SCENES):
        ax.scatter(q[:, 0], q[:, 1], s=13, c=np.array(colors, object)[lab].tolist(), linewidths=0)
        at, ok = cuts(q[:, 0], lab); right.append(ok)
        for x in at:                                                            # a tick across the stripe, at its local height
            near = q[np.argsort(np.abs(q[:, 0] - x))[:30], 1]
            ax.plot([x, x], [near.min() - .45 * pad, near.max() + .45 * pad], color="white", lw=1.8, solid_capstyle="round", zorder=3)
        ax.text(q[:, 0].min() - .012 * (hi - lo), np.median(q[lab == 0, 1]), sc["title"], ha="right", va="center", fontsize=11, weight="bold")
    print("frames on the right side of the drawn lines:", np.round(right, 3))
    fig.text(.025, .033, "Synthetic scenes created with Opus 5.6 + Blender. White lines: where the groups change along each weather's stripe.", fontsize=10, color="#999")
    fig.text(.975, .033, "LI: Jeremy Park, PhD   X: @jeremyparkphd", fontsize=10, color="#999", ha="right")
    fig.savefig(HERE / "results" / out, dpi=150); plt.close(fig)


def weather_map(out, M, acc, Q, lab, examples, names):
    """The same layout for weather: the empty-street frames in 2D, colored by the group found, lines between the groups."""
    colors = ["#4cc9f0", "#b388ff", "#ff9e40", "#f1f1f1"]
    fig = plt.figure(figsize=(W, H))
    fig.text(.025, .935, "Detecting weather changes on an empty street", fontsize=23, weight="bold")
    fig.text(.025, .888, "EmbeddingGemma 2 on empty-street frames only. Grouped with no labels.", fontsize=13.5, color="#bbb")
    w = .2315; h = w * 9 / 16 * W / H
    for k, (path, name, c) in enumerate(zip(examples, names, colors)):
        a = fig.add_axes((.025 + k * (w + .008), .815 - h, w, h)); a.imshow(Image.open(path)); a.set_xticks([]); a.set_yticks([])
        for s in a.spines.values(): s.set_color(c); s.set_linewidth(3)
        a.set_title(name, loc="left", fontsize=13, weight="bold", color=c, pad=6)

    fig.text(.025, .52, f"{acc * 100:.0f}% grouped correctly", fontsize=14, weight="bold")
    ax = fig.add_axes((.092, .14, .2, .355)); ax.imshow(M, cmap="magma", vmin=0, vmax=1, aspect="auto")
    for i in range(4):
        for j in range(4): ax.text(j, i, f"{M[i, j] * 100:.0f}", ha="center", va="center", fontsize=11, color="black" if M[i, j] > .6 else "white")
    ax.set_yticks(range(4), names, fontsize=10.5); ax.set_xticks(range(4), ["1", "2", "3", "4"], fontsize=10); ax.tick_params(length=0)
    ax.set_xlabel("group found (% of each row)", fontsize=9.5, color="#aaa")

    fig.text(.33, .52, "Frame embeddings in 2D, colored by the group found", fontsize=14, weight="bold")
    ax = fig.add_axes((.33, .095, .645, .405)); ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values(): s.set_color("#333")
    lo, hi = Q.min(0), Q.max(0); span = hi - lo; lo, hi = lo - .14 * span, hi + .14 * span
    ax.set_xlim(lo[0], hi[0]); ax.set_ylim(lo[1], hi[1])
    ax.scatter(Q[:, 0], Q[:, 1], s=16, c=np.array(colors)[lab].tolist(), linewidths=0)
    centres = np.array([Q[lab == k].mean(0) for k in range(4)])                 # each patch of the plane goes to its nearest group
    gx, gy = np.meshgrid(np.linspace(lo[0], hi[0], 900), np.linspace(lo[1], hi[1], 600))
    near = np.argmin((gx[..., None] - centres[:, 0]) ** 2 + (gy[..., None] - centres[:, 1]) ** 2, axis=2)
    for k in range(4): ax.contour(gx, gy, (near == k).astype(float), levels=[.5], colors="white", linewidths=1.2)
    for k, name in enumerate(names):
        below = name == "Night"                                                 # a border runs just above this blob
        ax.annotate(name, (centres[k, 0], Q[lab == k, 1].min() if below else Q[lab == k, 1].max()), xytext=(0, -9 if below else 9), textcoords="offset points", ha="center", va="top" if below else "bottom", fontsize=11, weight="bold", color=colors[k])
    d = ((Q[:, None] - centres[None]) ** 2).sum(2).argmin(1); print("weather dots inside their own region:", round(float((d == lab).mean()), 3))
    fig.text(.025, .033, "Synthetic scenes created with Opus 5.6 + Blender. White lines: borders between the groups. One clip per weather.", fontsize=10, color="#999")
    fig.text(.975, .033, "LI: Jeremy Park, PhD   X: @jeremyparkphd", fontsize=10, color="#999", ha="right")
    fig.savefig(HERE / "results" / out, dpi=150); plt.close(fig)


def main():
    X, B = load(); names = list(X); n = min(map(len, X.values())); T = Truth(n); idx = np.flatnonzero(T.empty | T.past); empty = np.flatnonzero(T.empty)
    frames = {s: sorted((HERE / "data" / "scenes" / s / "video").glob("*.jpg")) for s in names}
    plt.rcParams.update({"figure.facecolor": "black", "axes.facecolor": "black", "savefig.facecolor": "black", "text.color": "white",
                         "axes.labelcolor": "white", "xtick.color": "#bbb", "ytick.color": "#bbb", "axes.edgecolor": "#555"})
    rgb = lambda c: tuple(v / 255 for v in c)

    each = [kmeans(l2(X[s][idx] - B[s]), T.level[idx] + 1, 4) for s in names]
    one = np.flatnonzero(T.level == 0); few = np.flatnonzero((T.level == 1) & (T.count == 4)); many = np.flatnonzero((T.level == 2) & (T.count == T.count.max()))
    pick = [empty[0], one[np.argmax(T.cover[one])], few[np.argmin(T.cover[few])], many[np.argmin(T.cover[many])]]   # least blocked views, so the counts show
    chart("scene_change_16x9.png", "Detecting scene changes using EmbeddingGemma 2", "Each frame compared with the empty street in the same weather",
          np.mean([q[0] for q in each], 0), np.mean([q[1]["matched_accuracy"] for q in each]), "traffic level",
          ["Empty"] + [l[0] for l in LEVELS], [frames["day"][i] for i in pick], [rgb(EMPTY)] + [rgb(l[3]) for l in LEVELS],
          "Synthetic scenes created with Opus 5.6 + Blender. Average of 4 weathers, % of each row. Examples: clear day.")

    P = pca(np.concatenate([X[s][:n] for s in names]), np.tile(T.empty | T.past, len(names)))[0].reshape(len(names), n, 2)[:, idx]   # the video's layout
    found = [found_levels(l2(X[s][idx] - B[s]), T.level[idx] + 1) for s in names]
    with_map("scene_change_map_16x9.png", np.mean([q[0] for q in each], 0), np.mean([q[1]["matched_accuracy"] for q in each]), P, found,
             [frames["day"][i] for i in pick], ["Empty"] + [l[0] for l in LEVELS], [rgb(EMPTY)] + [rgb(l[3]) for l in LEVELS])

    y = np.repeat(np.arange(len(names)), len(empty))
    M, q = kmeans(l2(np.concatenate([X[s][empty] for s in names])), y, 4)
    print("weather, empty frames:", len(y), {k: round(float(v), 3) for k, v in q.items()})
    chart("weather_change_16x9.png", "Detecting weather changes on an empty street", "EmbeddingGemma 2 on empty-street frames only",
          M, q["matched_accuracy"], "weather", [s["title"] for s in SCENES], [frames[s][empty[0]] for s in names], ["#bbbbbb"] * 4,
          "Synthetic scenes created with Opus 5.6 + Blender. % of each row. One clip per weather.")

    Z = l2(np.concatenate([X[s][empty] for s in names])); Q = pca(Z, np.ones(len(Z), bool))[0]   # its own 2D layout, fit on these frames
    lab = KMeans(n_clusters=4, n_init=20, random_state=0).fit_predict(Z)
    r, c = linear_sum_assignment(-np.array([[np.sum((y == i) & (lab == j)) for j in range(4)] for i in range(4)]))
    weather_map("weather_change_map_16x9.png", M, q["matched_accuracy"], Q, r[np.argsort(c)][lab], [frames[s][empty[0]] for s in names], [s["title"] for s in SCENES])


if __name__ == "__main__":
    main()
