"""Do the frame embeddings notice the doe, and do they split into deer and no deer? No labels are used to fit anything.

  scene change  cosine distance of each frame from the empty yard (mean of the first second); threshold = mean + 6 sd of that second
  clusters.png  confusion matrix, the groups k-means found and the line between them, only the frames embedded live (live.py) that get a dot in the live video, so the two match
  k-means       k = 2 on the change from the empty yard, matched one-to-one to the true levels only to score it
  baseline      the same with raw pixels (64x36 gray)

  python cluster_eval.py   # results/scene_change.png, clusters.png, metrics.json
"""
import json
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, silhouette_score
from common import *

K, NAMES, RGB = len(LEVELS), [l[0] for l in LEVELS], [tuple(v / 255 for v in l[2]) for l in LEVELS]


def kmeans(Z, y):
    lab = KMeans(n_clusters=K, n_init=20, random_state=0).fit_predict(Z); M = np.array([[np.sum((y == c) & (lab == j)) for j in range(K)] for c in range(K)]); r, c = linear_sum_assignment(-M); M = M[:, c]; found = np.argsort(c)[lab]
    return M / M.sum(1, keepdims=True), found, dict(matched_accuracy=M[r, r].sum() / len(y), balanced_accuracy=float((M[r, r] / M.sum(1)).mean()), nmi=normalized_mutual_info_score(y, lab), ari=adjusted_rand_score(y, lab))


def main():
    X, B, y, share = load(); n, k = len(X), int(CAL_S * FPS); t = np.arange(n) / FPS; pix = np.array([np.asarray(Image.open(p).convert("L").resize((64, 36)), np.float32).ravel() for p in frames()]); pb = pix[:k].mean(0)
    d = 1 - X @ unit(B); th = d[:k].mean() + 6 * d[:k].std(); hit = d > th; test = np.arange(n) >= k; there = y > 0
    reps = {"EmbeddingGemma 2, change from empty": X - B, "EmbeddingGemma 2, as is": X, "Raw pixels, change from empty": pix - pb}; res = {a: kmeans(Z, y) for a, Z in reps.items()}
    sil = {j: silhouette_score(X, KMeans(j, n_init=10, random_state=0).fit_predict(X), metric="cosine") for j in range(2, 9)}
    f, XL = live_run(); yl = y[f]; resl = {"EmbeddingGemma 2": kmeans(XL, yl), "Raw pixels": kmeans(pix[f] - pb, yl)}; M, found, q = resl["EmbeddingGemma 2"]; miss = np.flatnonzero(found != yl)
    first, last = np.flatnonzero(there)[[0, -1]]; after = np.flatnonzero(hit & test)
    out = dict(frames=n, per_level={a: int((y == i).sum()) for i, a in enumerate(NAMES)}, largest_share_of_picture=float(share.max()), threshold=th, deer_in_view_s=[first / FPS, last / FPS], first_flag_s=after[0] / FPS if len(after) else None, last_flag_s=after[-1] / FPS if len(after) else None,
               flagged={a: float(hit[(y == i) & test].mean()) for i, a in enumerate(NAMES)}, median_distance={a: float(np.median(d[y == i])) for i, a in enumerate(NAMES)}, kmeans={a: r[2] for a, r in res.items()}, silhouette_by_k=sil, always_guess_biggest_level=float(np.bincount(y).max() / n),
               live=dict(frames=len(f), per_level={a: int((yl == i).sum()) for i, a in enumerate(NAMES)}, confusion=np.array([[np.sum((yl == a) & (found == b)) for b in range(K)] for a in range(K)]).tolist(), kmeans={a: r[2] for a, r in resl.items()}, misses=[dict(second=f[j] / FPS, share_of_picture=share[f[j]]) for j in miss]))
    out = json.loads(json.dumps(out, default=float), parse_float=lambda v: round(float(v), 4)); (HERE / "results").mkdir(exist_ok=True); json.dump(out, open(HERE / "results" / "metrics.json", "w"), indent=1); print(json.dumps(out, indent=1))

    plt.rcParams.update({"figure.facecolor": "black", "axes.facecolor": "black", "savefig.facecolor": "black", "text.color": "white", "axes.labelcolor": "#bbb", "xtick.color": "#bbb", "ytick.color": "#bbb", "axes.edgecolor": "#444"})
    credit = lambda f: (f.text(.025, .03, "Synthetic scene created with Opus 5.6 + Blender", fontsize=10, color="#999"), f.text(.975, .03, "LI: Jeremy Park, PhD   X: @jeremyparkphd", fontsize=10, color="#999", ha="right"))
    c = CFG["deer"]; pick = [k // 2] + [int(v * FPS) for v in ((c["enter_s"] + c["stop_s"]) / 2, (c["stop_s"] + c["look_up_s"]) / 2, c["bolt_s"] + .5)]; vid = frames()
    def examples(fig, top):
        w = .2315; h = w * 9 / 16 * 12.8 / 7.2
        for i, f in enumerate(pick):
            a = fig.add_axes((.025 + i * (w + .008), top - h, w, h)); a.imshow(Image.open(vid[f])); a.set_xticks([]); a.set_yticks([]); a.set_title(NAMES[y[f]], loc="left", fontsize=13, weight="bold", color=RGB[y[f]], pad=6)
            for s in a.spines.values(): s.set_color(RGB[y[f]]); s.set_linewidth(3)

    fig = plt.figure(figsize=(12.8, 7.2)); fig.text(.025, .935, "Detecting scene changes using EmbeddingGemma 2", fontsize=23, weight="bold"); fig.text(.025, .888, "How far each frame's embedding is from the empty yard", fontsize=13.5, color="#bbb"); examples(fig, .815)
    ax = fig.add_axes((.07, .14, .905, .37)); ax.grid(axis="y", color="#262626", lw=.6)
    ax.plot(t, d, color="#444", lw=1)
    for i in range(K): ax.scatter(t[y == i], d[y == i], s=11, color=RGB[i], linewidths=0, zorder=3)
    ax.axhline(th, color="#aaa", lw=1, ls=":"); ax.text(t[-1], th, "alarm level, set from the first second ", color="#aaa", fontsize=9.5, ha="right", va="bottom"); ax.set_xlim(0, t[-1]); ax.set_ylim(0); ax.set_xlabel("seconds"); ax.set_ylabel("cosine distance"); credit(fig)
    for s in ax.spines.values(): s.set_visible(False)
    fig.savefig(HERE / "results" / "scene_change.png", dpi=150); plt.close(fig)

    _, _, P = pca(X, XL)                                    # the same axes as the video
    fig = plt.figure(figsize=(12, 12)); fig.text(.025, .945, "Detecting scene changes using EmbeddingGemma 2", fontsize=25, weight="bold"); fig.text(.025, .915, f"k-means on the {len(f)} frames embedded live using VLM Run, k = 2, accuracy {q['matched_accuracy'] * 100:.0f}%", fontsize=15, color="#bbb")
    for i, j in enumerate((pick[0], pick[2])):              # one frame without the doe, one with her
        a = fig.add_axes((.025 + i * .48, .595, .47, .47 * 9 / 16)); a.imshow(Image.open(vid[j])); a.set_xticks([]); a.set_yticks([]); a.set_title(NAMES[y[j]], loc="left", fontsize=17, weight="bold", color=RGB[y[j]], pad=7)
        for sp in a.spines.values(): sp.set_color(RGB[y[j]]); sp.set_linewidth(3.5)
    ax = fig.add_axes((.125, .115, .37, .4)); ax.imshow(M, cmap="magma", vmin=0, vmax=1, aspect="auto"); ax.set_title("Confusion matrix (%)", loc="left", fontsize=15, weight="bold", pad=9)
    for i in range(K):
        for j in range(K):
            if M[i, j] >= .005: ax.text(j, i, f"{M[i, j] * 100:.0f}", ha="center", va="center", fontsize=24, color="black" if M[i, j] > .6 else "white")
    ax.set_yticks(range(K), NAMES, fontsize=15); ax.set_xticks(range(K), [f"C{j + 1}" for j in range(K)], fontsize=15); ax.set_xlabel("k-means cluster, found with no labels", fontsize=13)
    ax = fig.add_axes((.515, .115, .46, .4)); ax.scatter(P[:, 0], P[:, 1], s=34, c=[RGB[v] for v in found], linewidths=0, zorder=3); ax.set_xticks([]); ax.set_yticks([]); ax.margins(.06, .12); xl, yl2 = ax.get_xlim(), ax.get_ylim(); ax.set_title("Frame embeddings", loc="left", fontsize=15, weight="bold", pad=9); ax.set_xlabel("1 dot = 1 embedded frame, 2D PCA", fontsize=13)
    c0, c1 = (P[found == i].mean(0) for i in range(2)); w, mid = c1 - c0, (c0 + c1) / 2; assert (((P - mid) @ w > 0) == (found == 1)).all()      # k-means' own border: halfway between the two group centres
    yy = np.array(yl2); ax.plot(mid[0] - (yy - mid[1]) * w[1] / w[0], yy, color="#ddd", lw=1.8, ls=(0, (6, 4)), zorder=2); ax.set_xlim(xl); ax.set_ylim(yl2)
    for i, (xx, ha) in enumerate(((.025, "left"), (.975, "right"))): ax.text(xx, .97, f"C{i + 1}", transform=ax.transAxes, ha=ha, va="top", fontsize=17, weight="bold", color=RGB[i])
    credit(fig); fig.savefig(HERE / "results" / "clusters.png", dpi=150); plt.close(fig)


if __name__ == "__main__":
    main()
