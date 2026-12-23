"""Fold the towel with a small cloth solver (XPBD) -> data/cloth.npz (or cloth_basket.npz, cloth_slow.npz). The grippers in home/motion.py pull it; nothing is hand animated.

  python simulate.py          # the laundry scene, about 2 minutes
  python simulate.py basket   # the basket scene
  python simulate.py slow     # the robot's view
"""
import json, pathlib, sys, time
import numpy as np
from scipy.spatial import cKDTree
from home import basket as second, motion, slow

HERE = pathlib.Path(__file__).parent; SUB = 20; GAP = .0095; H = .010; SCENE = next((s for s in ("basket", "slow") if s in sys.argv), "laundry"); M = {"laundry": motion, "basket": second, "slow": slow}[SCENE]


class Cloth:
    def __init__(self, size, h=H, bend=4e-6, seed=0):
        self.nx, self.ny = (int(round(s / h)) + 1 for s in size); nx, ny = self.nx, self.ny; I = np.arange(nx * ny).reshape(nx, ny)
        gx, gy = np.meshgrid(np.linspace(-.5, .5, nx) * size[0], np.linspace(-.5, .5, ny) * size[1], indexing="ij"); self.rest = np.c_[gx.ravel(), gy.ravel()]
        self.x = np.c_[self.rest, np.zeros(nx * ny)]; self.v = np.zeros_like(self.x); self.w = np.ones(nx * ny); self.sets = []
        def add(a, b, period, axis, soft):
            k = np.arange(a.shape[axis]) % (2 * period) < period
            for m in (k, ~k):
                p, q = np.compress(m, a, axis).ravel(), np.compress(m, b, axis).ravel(); self.sets.append((p, q, np.linalg.norm(self.rest[p] - self.rest[q], axis=1), soft))
        add(I[:-2], I[2:], 2, 0, bend); add(I[:, :-2], I[:, 2:], 2, 1, bend)
        add(I[:-1, :-1], I[1:, 1:], 1, 0, 2e-6); add(I[:-1, 1:], I[1:, :-1], 1, 0, 2e-6); add(I[:-1], I[1:], 1, 0, 0); add(I[:, :-1], I[:, 1:], 1, 1, 0)

    def step(self, dt, pins, collide, mu=.9):
        """pins: list of (indices, target positions)."""
        x0 = self.x.copy(); self.v[:, 2] -= 9.81 * dt; self.v *= 1 - 1.2 * dt; x = x0 + self.v * dt; w = self.w.copy()
        for i, p in pins: x[i] = p; w[i] = 0
        for _ in range(2):
            for p, q, L, soft in self.sets:
                d = x[p] - x[q]; n = np.sqrt((d * d).sum(1)) + 1e-12; ws = w[p] + w[q]; c = (n - L) / (n * (ws + soft / dt ** 2 * .01 + 1e-9)); c = (c * (ws > 0))[:, None] * d
                x[p] -= w[p][:, None] * c; x[q] += w[q][:, None] * c
        pr = cKDTree(x).query_pairs(GAP, output_type="ndarray")
        if len(pr):
            p, q = pr.T; far = ((self.rest[p] - self.rest[q]) ** 2).sum(1) > (2.6 * H) ** 2; p, q = p[far], q[far]
        if len(pr) and len(p):
            d = x[p] - x[q]; n = np.sqrt((d * d).sum(1)) + 1e-9; ws = w[p] + w[q] + 1e-9; push = d / n[:, None] * (GAP - n)[:, None]
            slip = (x[p] - x0[p]) - (x[q] - x0[q]); slip -= d / n[:, None] * ((slip * d).sum(1) / n)[:, None]; k = np.minimum(1, 1.2 * mu * (GAP - n + 4e-5) / (np.linalg.norm(slip, axis=1) + 1e-12)); g = push - slip * k[:, None]
            cnt = np.maximum(1, np.bincount(p, minlength=len(x)) + np.bincount(q, minlength=len(x)))
            for a in range(3): x[:, a] += (np.bincount(p, g[:, a] * w[p] / ws, len(x)) - np.bincount(q, g[:, a] * w[q] / ws, len(x))) / cnt * 1.3
        free = w > 0; new = x.copy(); touch = collide(new) & free; depth = np.maximum(np.linalg.norm(new - x, axis=1), 9.81 * dt * dt)
        x[free] = new[free]; t = x[touch, :2] - x0[touch, :2]; n = np.linalg.norm(t, axis=1) + 1e-12; x[touch, :2] = x0[touch, :2] + t * np.maximum(0, 1 - mu * depth[touch] / n)[:, None]
        self.v = (x - x0) / dt; s = np.linalg.norm(self.v, axis=1); self.v *= np.minimum(1, 3 / (s + 1e-9))[:, None]; self.x = x


def table(x):
    """Keep points on the island, or on the stack of towels."""
    on = (np.abs(x[:, 0] - M.STACK_AT[0]) < .165) & (np.abs(x[:, 1] - M.STACK_AT[1]) < .14); floor = np.where(on & (x[:, 2] > M.STACK_H - .02), M.STACK_H, 0) + GAP / 2
    hit = x[:, 2] < floor; x[hit, 2] = floor[hit]; return hit


def towel(fps, seconds, quiet=False):
    c = Cloth(M.TOWEL); rng = np.random.default_rng(4); x, y = c.rest.T
    c.x[:, :2] = c.rest * .985 + M.TOWEL_AT; c.x[:, 2] = .012 + sum(a * np.sin(kx * x + ky * y + p) for a, kx, ky, p in zip((.005, .004, .003), (9, -6, 21), (5, 14, 11), rng.uniform(0, 6, 3)))
    dt = 1 / fps / SUB; out = []; grabs = [[M.FOLD1, "R", None], [M.FOLD1, "L", None], [M.HOLD, "L", None], [M.FOLD2, "R", None], [M.CARRY, "R", None], [M.CARRY, "L", None]]; n = int(fps * seconds); t0 = time.time()
    for f in range(-fps // 2, n):                                 # video frame f + 1 shows time f / fps
        if SCENE == "basket" and f / fps > M.GRAB: out.append((c.x + M.stack(f / fps)).astype(np.float32)); continue       # it travels with the stack
        for k in range(SUB):
            t = max(0, (f - 1 + (k + 1) / SUB) / fps); pins = []
            for g in grabs:
                (a, b), h, held = g
                if not a <= t < b: continue
                p, d = M.hand(t, h)[:2]; p = p - (0, 0, M.TOP)
                if held is None:
                    q = c.x - p; r = (.045, .05, .06) if g[0] == M.CARRY else (.024, .024, .03) if g[0] == M.HOLD else (.022, .085, .03) if g[0] == M.FOLD2 else (.045, .022, .03)
                    i = np.where((np.abs(q) < r).all(1))[0]; g[2] = held = (i, q[i]); quiet or print(f"{t:.2f}s {h} grabs {len(i)} points", flush=True)
                i, q = held; s = float(M.ease((t - a) / .25)); shrink = np.ones(3)
                if g[0] == M.FOLD1: shrink[1] = 1 - .88 * s; p = p - d * .014 * s
                if g[0] == M.FOLD2: shrink[0] = 1 - .85 * s; p = p - d * .016 * s
                if SCENE == "slow" and g[0] in (M.FOLD1, M.FOLD2): shrink[1 if g[0] == M.FOLD1 else 0] -= .45 * float(M.ease((t - a) / (b - a) * 1.6 - .5))      # the pinched edge turns over with the fold, so no corner flips back
                pins.append((i, p + q * shrink))
            tips = [M.hand(t, h)[0] - (0, 0, M.TOP) for h in "RL"] if M.PAT[0] < t < M.PAT[1] else []
            def ground(x):
                for p in tips: under = (np.abs(x[:, :2] - p[:2]) < (.05, .06)).all(1); x[under, 2] = np.minimum(x[under, 2], p[2])
                return table(x)
            c.step(dt, pins, ground)
        if f >= 0: out.append(c.x.astype(np.float32))
        if f == min(n - 1, int(M.FOLDED * fps)): folded = c.x.copy()
        if f > 0 and f % 24 == 0 and not quiet: z = c.x; print(f"frame {f} {time.time() - t0:.0f}s  x {z[:, 0].min():.2f}..{z[:, 0].max():.2f} y {z[:, 1].min():.2f}..{z[:, 1].max():.2f} top {z[:, 2].max():.3f}", flush=True)
    return c, np.array(out), folded


def basket(seed, size, lo, hi, base):
    """A piece of laundry dropped, crumpled, between four walls."""
    c = Cloth(size, h=.012, bend=8e-5); rng = np.random.default_rng(seed); x, y = c.rest.T; lo, hi = np.array(lo), np.array(hi)
    c.x = np.c_[x * .5, y * .5, .12 + base + .05 * np.sin(rng.uniform(18, 30) * x + rng.uniform(0, 6)) * np.cos(rng.uniform(18, 30) * y) + rng.normal(0, .003, len(x))]; mid = (lo + hi) / 2; half = (hi - lo) / 2
    def walls(p):
        d = p[:, :2] - mid; r = np.sqrt((d ** 2 / half ** 2).sum(1)); o = r > 1; p[o, :2] = mid + d[o] / r[o, None]; z = base + .06 * (1 - np.minimum(r, 1) ** 2); hit = p[:, 2] < z; p[hit, 2] = z[hit]; return hit | o
    for _ in range(20 * SUB): c.step(1 / 24 / SUB, [], walls)
    return c


if __name__ == "__main__":
    cfg = json.loads((HERE / "config.json").read_text()); (HERE / "data").mkdir(exist_ok=True); c, x, folded = towel(cfg["fps"], cfg["scenes"][SCENE].get("seconds", cfg["seconds"])); print("folded towel", np.ptp(folded, 0).round(3)); d = {"towel": x, "folded": folded, "shape": (c.nx, c.ny)}
    if SCENE != "laundry" or "--towel" in sys.argv: out = HERE / ("data/cloth.npz" if SCENE == "laundry" else f"data/cloth_{SCENE}.npz"); np.savez_compressed(out, rest=c.rest, **d); print(out); sys.exit()
    for i, (s, b) in enumerate((((.46, .42), .10), ((.40, .40), .13), ((.36, .30), .16))):
        p = basket(i + 1, s, (-.15, -.11), (.15, .11), b); d[f"heap{i}"] = p.x.astype(np.float32); d[f"heap{i}_shape"] = (p.nx, p.ny); d[f"heap{i}_rest"] = p.rest
    np.savez_compressed(HERE / "data/cloth.npz", rest=c.rest, **d); print("data/cloth.npz")
