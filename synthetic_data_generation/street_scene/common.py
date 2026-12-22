"""Shared: embeddings, the trigger line, traffic levels and colours."""
import json
import numpy as np
from build_config import HERE, load_config, load_scenes

CFG, SC = load_config(), load_scenes()
FPS, LINE_X = CFG["fps"], SC["trigger_line_x"]
SCENES = [s for s in SC["scenes"] if (HERE / "data" / "scenes" / s["name"] / "embeddings.npy").exists()]
CAL_S = 2.0                         # each scene's own "empty street" = mean of its first 2 s
SEEN = .001                         # a vehicle counts as in view once it covers 0.1% of the picture
LEVELS = [("1 vehicle", 1, 1, (250, 205, 70)), ("2 to 6", 2, 6, (255, 135, 40)), ("7 or more", 7, 99, (240, 55, 75))]
FAR = .002                          # 0.2% of the picture
EMPTY = (150, 155, 165)


class Truth:
    """What is really in each frame, from the 3D scene."""
    def __init__(self, n=None):
        L = json.load(open(HERE / "data" / "labels.json"))["frames"][:n]
        self.cover = np.array([sum(v["share"] for v in r.values()) for r in L])                  # share of the picture that is vehicle
        self.count = np.array([sum(v["share"] >= SEEN for v in r.values()) for r in L])          # vehicles in view
        self.past = np.array([any(v["near_x"] < LINE_X for v in r.values()) for r in L])         # at least one past the invisible line
        self.empty = ~self.past & (self.cover <= FAR)
        self.level = np.array([-1 if not p else next(i for i, l in enumerate(LEVELS) if l[1] <= max(c, 1) <= l[2]) for p, c in zip(self.past, self.count)])


def load():
    X = {s["name"]: np.load(HERE / "data" / "scenes" / s["name"] / "embeddings.npy") for s in SCENES}
    B = {k: v[:int(CAL_S * FPS)].mean(0) for k, v in X.items()}
    return X, B
