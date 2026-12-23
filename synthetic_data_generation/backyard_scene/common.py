"""Shared: embeddings, labels and colours."""
import json
import numpy as np
from build_config import HERE, load_config

CFG = load_config(); FPS = CFG["fps"]
CAL_S = 1.0                         # the "empty yard" = mean of the first second
SEEN = .001                         # she counts as in view once she covers 0.1% of the picture
LEVELS = [("No deer", ("empty",), (245, 245, 245)), ("Deer", ("walking", "grazing", "alert", "running"), (190, 122, 66))]
unit = lambda v: v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-9)


def load():
    """-> embeddings, their empty-yard mean, level of each frame, share of the picture she covers"""
    X = np.load(HERE / "data" / "embeddings.npy"); L = json.load(open(HERE / "data" / "labels.json"))["frames"][:len(X)]; share = np.array([r["share"] for r in L])
    y = np.array([0 if r["share"] < SEEN else next(i for i, l in enumerate(LEVELS) if r["state"] in l[1]) for r in L]); return X, X[:int(CAL_S * FPS)].mean(0), y, share


def frames(): return sorted((HERE / "data" / "video").glob("*.jpg"))


def live_run():
    """The run logged by live.py, only the frames that get a dot in the live video (those sent before it starts are already there when it does) -> frame numbers, embeddings"""
    L = np.load(HERE / "data" / "live.npz"); m = L["recv"] <= CFG["show_s"][1] - 1 / FPS; return L["k"][m], L["X"][m]


def pca(X, also=None):
    """2D PCA fit on X with the start of the video (the empty yard) on the left -> points, variance shown[, "also" on the same axes]"""
    mu = X.mean(0); U, s, V = np.linalg.svd(X - mu, full_matrices=False); V = V[:2].copy(); V[0] *= -np.sign(((X[:int(CAL_S * FPS)] - mu) @ V[0]).mean()); e = (s ** 2 / (s ** 2).sum())[:2]
    return ((X - mu) @ V.T, e) if also is None else ((X - mu) @ V.T, e, (also - mu) @ V.T)
