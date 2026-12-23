"""Check the choreography without rendering: reach, clearances, jumps, and whether the held things stay in the grippers.

  python check_motion.py laundry
  python check_motion.py basket
  python check_motion.py slow
"""
import json, pathlib, sys
import numpy as np
from home import basket as B, motion as M, slow as V
from home.robot import Robot

HERE = pathlib.Path(__file__).parent; cfg = json.loads((HERE / "config.json").read_text()); scene = (sys.argv + ["laundry"])[1]; fps = cfg["fps"]; n = int(fps * cfg["scenes"][scene].get("seconds", cfg["seconds"])); tl = {"laundry": M.laundry, "basket": B.basket, "slow": V.slow}[scene]
class Ghost(Robot):                                               # same maths, no meshes
    def __init__(self): self.tl = tl; self.base, self.torso, self.head = "base", "torso", "head"; self.arm = {h: (s, h + " upper", h + " fore", h + " hand", []) for h, s in (("R", -1), ("L", 1))}

BOX = {"island": ((-1.02, -.44, .875), (1.02, .42, M.TOP)), "island body": ((-.94, -.24, 0), (.94, .34, .875)), "back counter": ((-2.12, 1.41, .885), (1.63, 2.05, .92)), "cabinets": ((-2.1, 1.39, .1), (.62, 2.05, .885))}
sx, sy = (V if scene == "slow" else M).STACK_AT
BOX["towel stack"] = ((sx - .16, sy - .13, .9), (sx + .16, sy + .13, M.TOP + M.STACK_H))
if scene == "slow": BOX.update({k: ((x - r, y - r, M.TOP), (x + r, y + r, M.TOP + z)) for k, x, y, r, z in V.THINGS})
if scene == "basket": (bx, by), (hx, hy) = B.BASKET, B.SIZE; z = M.TOP + B.HEIGHT; BOX.update({k: ((bx + a, by + b, M.TOP), (bx + c, by + d, z)) for k, a, b, c, d in (("basket left", -hx - .02, -hy, -hx + .008, hy), ("basket right", hx - .008, -hy, hx + .02, hy), ("basket front", -hx, -hy - .02, hx, -hy + .008), ("basket back", -hx, hy - .008, hx, hy + .02))})
def hits(points, r, skip=()):
    out = []
    for k, (lo, hi) in BOX.items():
        if k in skip: continue
        d = np.linalg.norm(np.maximum(np.maximum(np.array(lo) - points, points - hi), 0), axis=1).min() - r
        if d < -.001: out.append((k, round(float(d), 3)))
    return out

g = Ghost(); P = []; reach = 0; close = []; bad = []; body = []; s = np.linspace(0, 1, 14)[:, None]
for f in range(n):
    t = f / fps
    if scene == "basket": lo, hi = np.array(((M.STACK_AT[0] - .16, M.STACK_AT[1] - .13, M.TOP), (M.STACK_AT[0] + .16, M.STACK_AT[1] + .13, M.TOP + M.STACK_H))) + B.stack(t); BOX["towel stack"] = lo, hi
    o, r = g.pose(t); reach = max(reach, *r.values()); row = []; palms = []
    for h in "RL":
        S, E, W = (o[f"{h} {k}"][1] for k in ("upper", "fore", "hand")); F = o[f"{h} hand"][0]; tip = tl.hand(t, h)[0]; row += [E, W, tip]; palm = np.array([W + F @ (x, y, z) for x in (-.045, .045) for y in (-.033, .033) for z in (.045, .08)]); palms.append(palm)
        for name, p, rad in (("upper arm", S + (E - S) * s, .055), ("forearm", E + (W - E) * s, .045), ("palm", palm, .007), ("tip", tip[None], .002)):
            for k in hits(p, rad, ("towel stack",) if name in ("palm", "tip") else ()): bad.append((round(t, 2), h, name, *k))
        away = np.linalg.norm((palm - o["torso"][1] - o["torso"][0] @ (0, 0, 0)) @ o["torso"][0][:, :2] / (.19, .165), axis=1).min()
        if away < 1.0: bad.append((round(t, 2), h, "palm", "own body", round(float(away - 1), 2)))
    x, y, _, _ = tl.body(t)
    for k, (lo, hi) in BOX.items():
        if k != "island" and lo[2] < .22 and np.hypot(max(lo[0] - x, x - hi[0], 0), max(lo[1] - y, y - hi[1], 0)) < .256: bad.append((round(t, 2), "", "base", k, 0))
    close.append(min(np.linalg.norm(a - b) for a in np.r_[palms[0], row[2][None]] for b in np.r_[palms[1], row[5][None]])); P.append(row)
v = np.linalg.norm(np.diff(np.array(P), axis=0), axis=2) * fps; k = np.unravel_index(v.argmax(), v.shape)
print(f"{scene}: reach at most {reach:.0%} | fastest joint {v.max():.2f} m/s at {k[0] / fps:.2f}s | closest hands {min(close):.3f} m at {np.argmin(close) / fps:.2f}s | clipping {len(bad)}")
S = {"laundry": M, "basket": B, "slow": V}[scene]
X = np.load(HERE / ("data/cloth.npz" if scene == "laundry" else f"data/cloth_{scene}.npz"))["towel"]
gap = [min(np.linalg.norm(X[f] + (0, 0, M.TOP) - tl.hand(f / fps, h)[0], axis=1)) for (a, b), hs in ((S.FOLD1, "RL"), (S.FOLD2, "R"), (S.CARRY, "RL")) for h in hs for f in range(int(a * fps) + 8, int(b * fps))]
print(f"held cloth is at most {max(gap) * 1000:.0f} mm from the fingertips")
seen = {}
for b in bad: seen.setdefault(b[1:4], []).append((b[4], b[0]))
for k, w in seen.items(): print("  ", *k, f"{len(w)} frames, worst {min(w)[0]} at {min(w)[1]}s, from {w[0][1]}s to {w[-1][1]}s")
