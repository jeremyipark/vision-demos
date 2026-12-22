"""How well do the frame embeddings cluster, without labels? Scored against the scene's ground truth.

Two labels exist for every frame: the weather (4) and the traffic level (empty / 1 / 2 to 6 / 7 or more).
Same frames as the video's dots. Labels are only used to score, never to fit.

  k-means (k = 4)  clusters found with no labels, matched one-to-one to the classes (Hungarian), plus NMI / ARI.
  kNN (k = 10)     traffic level of the 10 nearest frames (cosine) FROM THE OTHER WEATHERS only: neighboring
                   frames of one clip are nearly identical, so a clip may not vouch for itself. The traffic is the same in every
                   weather, so a stricter run also drops neighbors within 2 s of the same moment.
  k sweep          k = 2..20: NMI, and the silhouette score, which needs no labels.

Baseline: the same frames as raw pixels (64x36 gray).

  python cluster_eval.py   # results/cluster_eval.png, confusion_kmeans.png, cluster_eval.json
"""
import json
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans
from sklearn.metrics import normalized_mutual_info_score as nmi, adjusted_rand_score as ari, silhouette_score, balanced_accuracy_score
from common import *

l2 = lambda v: v / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-8)
KS = list(range(2, 21))


def kmeans(Z, y, k):
    lab = KMeans(n_clusters=k, n_init=20, random_state=0).fit_predict(Z)
    M = np.array([[np.sum((y == c) & (lab == j)) for j in range(k)] for c in range(y.max() + 1)])
    r, c = linear_sum_assignment(-M)
    M = M[:, c]                                                                 # column j = cluster matched to class j
    return M / M.sum(1, keepdims=True), dict(matched_accuracy=M[r, r].sum() / len(y), nmi=nmi(y, lab), ari=ari(y, lab))


def knn(Z, y, scene, time, gap=None, k=10):
    S = Z @ Z.T; S[scene[:, None] == scene[None, :]] = -np.inf
    if gap: S[np.abs(time[:, None] - time[None, :]) <= gap] = -np.inf
    nb = np.argpartition(-S, k, axis=1)[:, :k]
    pred = np.array([np.bincount(y[r]).argmax() for r in nb])
    return dict(acc=float((pred == y).mean()), balanced_acc=float(balanced_accuracy_score(y, pred)))


def main():
    X, B = load(); names = list(X); n = min(map(len, X.values())); T = Truth(n); keep = T.empty | T.past; idx = np.flatnonzero(keep); m = len(names)
    scene = np.repeat(np.arange(m), len(idx)); traffic = np.tile(T.level[idx] + 1, m)
    time = np.tile(idx, m); titles = [s["title"] for s in SCENES]; levels = ["Empty"] + [l[0] for l in LEVELS]
    pixels = np.array([np.asarray(Image.open(p).convert("L").resize((64, 36)), np.float32).ravel()
                       for s in names for p in np.array(sorted((HERE / "data" / "scenes" / s / "video").glob("*.jpg"))[:n])[idx]])
    reps = {"EmbeddingGemma 2": l2(np.concatenate([X[s][idx] for s in names])),
            "Gemma, minus each scene's empty street": l2(np.concatenate([X[s][idx] - B[s] for s in names])),
            "Raw pixels": l2(pixels - pixels.mean(0))}
    out = {"frames": len(scene), "frames_per_scene": len(idx), "frames_per_traffic_level": {t: int((traffic == i).sum()) for i, t in enumerate(levels)}, "results": {}}
    conf, sweep = {}, {}
    for name, Z in reps.items():
        r = out["results"][name] = {}
        conf[name] = {}
        for label, y in (("weather", scene), ("traffic", traffic)):
            conf[name][label], r[f"kmeans_{label}"] = kmeans(Z, y, 4)
        r["knn_traffic_other_weathers"] = knn(Z, traffic, scene, time)
        r["knn_traffic_other_weathers_and_2s_away"] = knn(Z, traffic, scene, time, 2 * FPS)
        inside = [kmeans(Z[scene == s], traffic[scene == s], 4)[1] for s in range(m)]
        r["kmeans_traffic_within_one_weather"] = {k: float(np.mean([q[k] for q in inside])) for k in inside[0]}
        sw = sweep[name] = {"weather": [], "traffic": [], "silhouette": []}
        for k in KS:
            lab = KMeans(n_clusters=k, n_init=10, random_state=0).fit_predict(Z)
            sw["weather"].append(nmi(scene, lab)); sw["traffic"].append(nmi(traffic, lab))
            sw["silhouette"].append(silhouette_score(Z, lab, metric="cosine", sample_size=2000, random_state=0))
        r["best_k_silhouette"] = KS[int(np.argmax(sw["silhouette"]))]
    out = json.loads(json.dumps(out, default=float), parse_float=lambda v: round(float(v), 3))
    json.dump(out, open(HERE / "results" / "cluster_eval.json", "w"), indent=1); print(json.dumps(out, indent=1))

    plt.rcParams.update({"figure.facecolor": "black", "axes.facecolor": "black", "savefig.facecolor": "black", "text.color": "white", "axes.labelcolor": "white",
                         "xtick.color": "#bbb", "ytick.color": "#bbb", "axes.edgecolor": "#555", "font.size": 12})
    G = "EmbeddingGemma 2"
    def matrix(ax, label, classes, title):
        M = conf[G][label]; ax.imshow(M, cmap="magma", vmin=0, vmax=1)
        for i in range(4):
            for j in range(4): ax.text(j, i, f"{M[i, j] * 100:.0f}", ha="center", va="center", color="black" if M[i, j] > .6 else "white")
        ax.set_yticks(range(4), classes); ax.set_xticks(range(4), ["C1", "C2", "C3", "C4"]); ax.set_xlabel("k-means cluster, found with no labels")
        q = out["results"][G][f"kmeans_{label}"]
        ax.set_title(f"{title}: % of each row per cluster\nmatched accuracy {q['matched_accuracy'] * 100:.0f}%, NMI {q['nmi']:.2f}, ARI {q['ari']:.2f}", loc="left", fontsize=13)

    fig, axs = plt.subplots(1, 2, figsize=(14, 6.4))
    matrix(axs[0], "weather", titles, "Weather"); matrix(axs[1], "traffic", levels, "Traffic")
    fig.suptitle("EmbeddingGemma 2 on street frames: k-means, k = 4", x=.02, ha="left", fontsize=17); fig.tight_layout()
    fig.savefig(HERE / "results" / "confusion_kmeans.png", dpi=140)

    # the headline: traffic levels compared within the same weather, averaged over the four
    fig, axs = plt.subplots(1, 2, figsize=(14, 6.4))
    for ax, sub, title in zip(axs, (False, True), ("Frames as they are", "Change from the empty street in the same weather")):
        each = [kmeans(l2(X[s][idx] - (B[s] if sub else 0)), T.level[idx] + 1, 4) for s in names]
        M = np.mean([q[0] for q in each], 0); acc = np.mean([q[1]["matched_accuracy"] for q in each])
        ax.imshow(M, cmap="magma", vmin=0, vmax=1)
        for i in range(4):
            for j in range(4): ax.text(j, i, f"{M[i, j] * 100:.0f}", ha="center", va="center", color="black" if M[i, j] > .6 else "white")
        ax.set_yticks(range(4), levels); ax.set_xticks(range(4), ["C1", "C2", "C3", "C4"]); ax.set_xlabel("cluster, found with no labels")
        ax.set_title(f"{title}\nmatched accuracy {acc * 100:.0f}%", loc="left", fontsize=13)
    fig.suptitle("Traffic clusters, compared within the same setting (average of 4 weathers, % of each row)", x=.02, ha="left", fontsize=16); fig.tight_layout()
    fig.savefig(HERE / "results" / "within_setting.png", dpi=140)

    # the right-hand matrix on its own, square, for posting (M and acc are from the last pass above)
    fig = plt.figure(figsize=(7.2, 7.2)); ax = fig.add_axes((.19, .17, .75, .63))
    ax.imshow(M, cmap="magma", vmin=0, vmax=1, aspect="auto")
    for i in range(4):
        for j in range(4): ax.text(j, i, f"{M[i, j] * 100:.0f}%", ha="center", va="center", fontsize=15, color="black" if M[i, j] > .6 else "white")
    ax.set_yticks(range(4), levels, fontsize=13); ax.set_xticks(range(4), [f"Group {j}" for j in range(1, 5)], fontsize=12); ax.tick_params(length=0)
    ax.set_xlabel("group found by clustering, no labels used", fontsize=11, color="#aaa", labelpad=10)
    fig.text(.03, .945, "Detecting scene changes using EmbeddingGemma 2", fontsize=16.5, weight="bold")
    fig.text(.03, .895, "Each frame compared with the empty street in the same weather", fontsize=11.5, color="#bbb")
    fig.text(.03, .84, f"{acc * 100:.0f}% of frames grouped by the right traffic level (chance: about 25%)", fontsize=11.5, weight="bold")
    fig.text(.03, .055, "Synthetic scenes created with Opus 5.6 + Blender. Average of 4 weathers, % of each row.", fontsize=9, color="#999")
    fig.text(.97, .02, "LI: Jeremy Park, PhD   X: @jeremyparkphd", fontsize=9, color="#999", ha="right")
    fig.savefig(HERE / "results" / "scene_change.png", dpi=150); plt.close(fig)

    fig, axs = plt.subplots(2, 2, figsize=(16, 13))
    matrix(axs[0, 0], "weather", titles, "A. Weather"); matrix(axs[0, 1], "traffic", levels, "B. Traffic")
    colors = dict(zip(reps, ("#22d3ee", "#f472b6", "#888888")))
    ax = axs[1, 0]
    for name in reps:
        ax.plot(KS, sweep[name]["weather"], "-o", ms=3, color=colors[name], label=f"{name}: weather")
        ax.plot(KS, sweep[name]["traffic"], "--o", ms=3, color=colors[name], label=f"{name}: traffic")
    ax.set_ylim(0, 1.02); ax.set_title("C. NMI with the true label vs number of clusters", loc="left", fontsize=13); ax.legend(fontsize=9, facecolor="#111", labelcolor="white")
    ax = axs[1, 1]
    for name in reps: ax.plot(KS, sweep[name]["silhouette"], "-o", ms=3, color=colors[name], label=name)
    ax.set_title(f"D. Silhouette, no labels: best k = {out['results'][G]['best_k_silhouette']} for Gemma", loc="left", fontsize=13); ax.legend(fontsize=10, facecolor="#111", labelcolor="white")
    for ax in axs[1]: ax.set_xticks(KS[::2]); ax.set_xlabel("number of k-means clusters (k)"); ax.grid(color="#333", lw=.6)
    fig.suptitle(f"Street frames: how well do weather and traffic cluster without labels? ({out['frames']:,} frames)", x=.02, ha="left", fontsize=18); fig.tight_layout()
    fig.savefig(HERE / "results" / "cluster_eval.png", dpi=130)


if __name__ == "__main__":
    main()
