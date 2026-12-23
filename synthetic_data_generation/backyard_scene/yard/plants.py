"""Grass, trees, shrubs and flowers grown from seeds. Returns raw arrays; build.py turns them into meshes.

Two ideas come from reading Zambrini's squirrel-view-opus-5-6: grow the wood as a branching model with leaves on the
finest shoots only, and light the leaves from behind as well as in front. The code here is written from scratch.
"""
import numpy as np
from .mesh import tubes

unit = lambda v: v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-9)


def grow(p, d, L, r0, r1, g, wander=.12, up=.05, step=.3):
    n = max(3, int(L / step)); P = [np.array(p, float)]; d = unit(np.array(d, float))
    for _ in range(n): d = unit(d + g.normal(0, wander, 3) + (0, 0, up)); P.append(P[-1] + d * L / n)
    return np.array(P), r0 + (r1 - r0) * np.linspace(0, 1, n + 1) ** .8


def fork(d, angle, az):
    d = unit(np.array(d, float)); a = unit(np.cross(d, (.31, .2, .93))); b = np.cross(d, a); return unit(d * np.cos(angle) + (a * np.cos(az) + b * np.sin(az)) * np.sin(angle))


def blades(P, axis, normal, size, width, tint, fold=.22, droop=.18):
    """Pointed leaves folded along the midrib: two quads each. -> verts, faces, tint"""
    n = len(P); axis = unit(axis); s = unit(np.cross(axis, normal)); nn = np.cross(s, axis); size = np.asarray(size)[:, None]; w = width * size
    at = lambda u, k, z: P + axis * u * size + s * k * w + nn * z * size
    v = np.stack([P, at(.38, -.5, fold * width), at(.40, 0, 0), at(.38, .5, fold * width), at(.74, -.36, fold * width * .7 - droop * .4), at(.76, 0, -droop * .45), at(.74, .36, fold * width * .7 - droop * .4), at(1, 0, -droop)], 1)
    q = np.array([(0, 2, 1, 1), (0, 3, 2, 2)]); i = np.arange(n)[:, None, None] * 8
    quads = np.array([(1, 2, 5, 4), (2, 3, 6, 5)]); tris = np.array([(0, 2, 1), (0, 3, 2), (4, 5, 7), (5, 6, 7)])
    return v.reshape(-1, 3), [(quads[None] + i).reshape(-1, 4), (tris[None] + i).reshape(-1, 3)], np.repeat(tint, 8, 0)


GREENS = dict(oak=((.044, .100, .017), (.120, .205, .032)), maple=((.060, .135, .020), (.165, .265, .040)), holly=((.016, .050, .012), (.045, .100, .022)), azalea=((.030, .075, .016), (.080, .150, .030)), myrtle=((.045, .105, .020), (.115, .200, .036)))


def tones(kind, n, g):
    a, b = map(np.array, GREENS[kind]); return a + (b - a) * g.random((n, 1)) ** 1.3


def broadleaf(seed, H=15, r=.22, crown=4.0, limbs=26, reach=(2.2, 4.2), twigs=9, shoots=6, leaves=16, leaf=.125, kind="oak", lean=.02, top=.6):
    """-> wood (v, f, uv), leaves (v, f, tint)"""
    g = np.random.default_rng(seed); W, A, D, N = [], [], [], []
    P, R = grow((0, 0, -.2), (g.normal(0, .04), g.normal(0, .04), 1), H, r, r * .15, g, lean, .05, .5); R = R * (1 + .5 * np.exp(-np.clip(P[:, 2], 0, None) / .3)); W.append((P, R)); az = g.uniform(0, 6)
    for z in np.sort(g.uniform(crown ** .5, (H * .98) ** .5, limbs) ** 2):
        i = int(np.clip(np.searchsorted(P[:, 2], z), 1, len(P) - 1)); q = (z - crown) / max(H - crown, .1); az += 2.4 + g.normal(0, .35)
        L = g.uniform(*reach) * (1 - top * q ** 1.6) * (.75 if q < .08 else 1); p1, r1 = grow(P[i], fork(P[i] - P[i - 1], np.radians(g.uniform(58, 85) - 28 * q), az), L, R[i] * .42 + .005, .005, g, .10, .05, .22); W.append((p1, r1)); a2 = g.uniform(0, 6)
        for u in np.linspace(.2, 1, max(3, int(twigs * L / reach[1]))):
            j = int(np.clip(u * (len(p1) - 1), 1, len(p1) - 1)); a2 += 2.4; p2, r2 = grow(p1[j], fork(p1[j] - p1[j - 1], np.radians(g.uniform(30, 65)), a2) * (1, 1, .6), g.uniform(.18, .38) * reach[1] * (1.1 - .45 * u), r1[j] * .5 + .001, .002, g, .14, .03, .14); W.append((p2, r2)); a3 = g.uniform(0, 6)
            for u3 in np.linspace(.25, 1, shoots):
                k = int(np.clip(u3 * (len(p2) - 1), 1, len(p2) - 1)); a3 += 2.4; d3 = unit(fork(p2[k] - p2[k - 1], np.radians(g.uniform(25, 65)), a3) * (1, 1, .55)); l3 = g.uniform(.09, .17) * reach[1]
                t = 1 - .85 * g.random(leaves) ** 1.6; A.append(p2[k] + d3 * (l3 * t)[:, None] + g.normal(0, .02, (leaves, 3))); D.append(d3 * .55 + g.normal(0, .6, (leaves, 3)) - (0, 0, .2)); N.append(np.array([0, 0, 1.]) + g.normal(0, .42, (leaves, 3)))
    A, D, N = map(np.concatenate, (A, D, N)); n = len(A); return tubes(W, 14), blades(A, D, N, leaf * g.uniform(.7, 1.2, n), .55, tones(kind, n, g))


def pine(seed, H=22, r=.19):
    """Loblolly: a tall bare trunk with a few dead stubs, needles in tufts far up."""
    g = np.random.default_rng(seed); W, A, D = [], [], []; P, R = grow((0, 0, -.2), (g.normal(0, .025), g.normal(0, .025), 1), H, r, .03, g, .012, .05, .6); R = R * (1 + .35 * np.exp(-np.clip(P[:, 2], 0, None) / .35)); W.append((P, R))
    for z in g.uniform(3, 9, 7): i = np.searchsorted(P[:, 2], z); W.append(grow(P[i], (*g.normal(0, 1, 2), .1), g.uniform(.3, 1.3), .016, .005, g, .1, -.02, .2))
    for z in np.linspace(H * .50, H * .98, 40):
        i = min(np.searchsorted(P[:, 2], z), len(P) - 1); q = (z / H - .5) / .5; p1, r1 = grow(P[i], (*g.normal(0, 1, 2), .35), (1.2 + 2.6 * (1 - q)) * g.uniform(.7, 1.1), .035, .008, g, .10, .08, .25); W.append((p1, r1))
        for _ in range(16):
            k = g.integers(len(p1) // 3, len(p1)); c = p1[k] + g.normal(0, .28, 3); d = unit(g.normal(0, .6, (60, 3)) + (0, 0, .7)); A.append(np.repeat(c[None], 60, 0) + d * .02); D.append(d)
    A, D = np.concatenate(A), np.concatenate(D); n = len(A); t = np.array([.035, .085, .022]) + np.array([.055, .085, .018]) * g.random((n, 1)); return tubes(W, 16), blades(A, D, g.normal(0, 1, (n, 3)), g.uniform(.16, .24, n), .035, t, 0, .15)


def shrub(seed, R=.6, H=.8, kind="azalea", leaves=9000, leaf=.045, bloom=None, blooms=0):
    """A clipped mound: twigs to a shell of leaves, a few blooms."""
    g = np.random.default_rng(seed); W = []; d = unit(g.normal(0, 1, (leaves, 3)) * (1, 1, .9)); d[:, 2] = np.abs(d[:, 2]) - .15 * (g.random(leaves) < .3); lump = 1 + .13 * np.sin(5 * d[:, 0] + seed) + .10 * np.sin(7 * d[:, 1] + 2 * seed) + .08 * np.sin(9 * d[:, 2])
    P = d * (R, R, H) * (lump * (1 - .30 * g.random(leaves) ** 2))[:, None] + (0, 0, .06)
    for _ in range(40): q = P[g.integers(leaves)]; W.append(grow((*g.normal(0, .05, 2), -.05), q, np.linalg.norm(q), .010, .003, g, .10, .02, .12))
    lv = blades(P, d + g.normal(0, .6, (leaves, 3)), d + (0, 0, .7) + g.normal(0, .3, (leaves, 3)), leaf * g.uniform(.7, 1.2, leaves), .42, tones(kind, leaves, g))
    fl = None
    if blooms:
        k = g.integers(0, leaves, blooms); c = np.repeat(d[k] * (R, R, H) * lump[k][:, None] * 1.03 + (0, 0, .06), 5, 0); dd = np.repeat(d[k], 5, 0) + g.normal(0, .75, (blooms * 5, 3)); fl = blades(c, dd, np.repeat(d[k], 5, 0), g.uniform(.022, .034, blooms * 5), .75, np.array(bloom) * g.uniform(.75, 1.2, (blooms * 5, 1)))
    return tubes(W, 5), lv, fl


def crape_myrtle(seed, H=3.6):
    """Several smooth stems in a vase, pink panicles at the tips: every other yard in North Carolina has one."""
    g = np.random.default_rng(seed); W, A, D, N, T = [], [], [], [], []
    for a in np.linspace(0, 6.28, 6)[:-1] + g.normal(0, .3, 5):
        p, r = grow((.10 * np.cos(a), .10 * np.sin(a), -.05), (.26 * np.cos(a), .26 * np.sin(a), 1), H * g.uniform(.72, .92), .034, .012, g, .06, .03, .2); W.append((p, r)); b = g.uniform(0, 6)
        for u in np.linspace(.42, 1, 11):
            i = int(u * (len(p) - 1)); b += 2.4; q, s = grow(p[i], fork(p[i] - p[i - 1], np.radians(g.uniform(25, 55)), b), g.uniform(.5, 1.0), r[i] * .5, .003, g, .12, .06, .1); W.append((q, s)); T.append((q[-1], unit(q[-1] - q[-2])))
            for _ in range(7):
                k = g.integers(1, len(q)); d3 = unit(fork(q[k] - q[k - 1], np.radians(g.uniform(30, 70)), g.uniform(0, 6))); m = 34; A.append(q[k] + d3 * (.34 * g.random(m))[:, None] + g.normal(0, .015, (m, 3))); D.append(d3 * .5 + g.normal(0, .6, (m, 3))); N.append(np.array([0, 0, 1.]) + g.normal(0, .45, (m, 3)))
    A, D, N = map(np.concatenate, (A, D, N)); n = len(A); lv = blades(A, D, N, .075 * g.uniform(.7, 1.2, n), .55, tones("myrtle", n, g)); C, E = [], []
    for p, d in T:
        if g.random() < .85: m = 190; u = g.random(m); C.append(p + unit(d + (0, 0, .4)) * (.26 * u)[:, None] + g.normal(0, 1, (m, 3)) * (.055 * (1 - .75 * u) + .006)[:, None]); E.append(g.normal(0, 1, (m, 3)))
    C, E = np.concatenate(C), np.concatenate(E); m = len(C); return tubes(W, 10), lv, blades(C, E, g.normal(0, 1, (m, 3)), g.uniform(.022, .036, m), .8, np.array([.68, .085, .235]) * g.uniform(.6, 1.35, (m, 1)))


def lawn(seed, size=1.0, n=5200, h=(.045, .085)):
    """One square metre of mown fescue; blades lean, bend and vary. Ends are cut, a few are dry."""
    g = np.random.default_rng(seed); base = g.uniform(-size * .53, size * .53, (n, 2)); a = g.uniform(0, 6.28, n); lean = g.uniform(.05, .75, n) ** 1.2; L = g.uniform(*h, n) * (1 + .25 * np.sin(7 * base[:, 0] + seed) * np.sin(6 * base[:, 1])); w = g.uniform(.0021, .0040, n)
    d = np.stack([np.cos(a), np.sin(a)], 1); s = np.stack([-np.sin(a), np.cos(a), 0 * a], 1); V = []
    for u, k in ((0, 1), (.4, .95), (.75, .72), (1, .22)):
        out = L * lean * u ** 1.8; z = L * u * (1 - .28 * lean * u); c = np.stack([base[:, 0] + d[:, 0] * out, base[:, 1] + d[:, 1] * out, z - .008], 1); V += [c - s * (w * k / 2)[:, None], c + s * (w * k / 2)[:, None]]
    v = np.stack(V, 1).reshape(-1, 3); q = np.array([(0, 1, 3, 2), (2, 3, 5, 4), (4, 5, 7, 6)]); f = (q[None] + np.arange(n)[:, None, None] * 8).reshape(-1, 4)
    t = np.array([.066, .150, .022]) + np.array([.075, .110, .020]) * g.random((n, 1)); dry = g.random(n) < .035; t[dry] = (.30, .245, .10); shade = np.repeat([.45, .85, 1.05, 1.15], 2)
    return v, f, (t[:, None] * shade[None, :, None]).reshape(-1, 3)


def tuft(seed, n=90, h=(.16, .42), spread=.10):
    """Longer unmown grass for the edge of the wood and the foot of posts."""
    g = np.random.default_rng(seed); a = g.uniform(0, 6.28, n); L = g.uniform(*h, n); D = np.stack([np.cos(a) * .5, np.sin(a) * .5, np.ones(n)], 1) + g.normal(0, .15, (n, 3)); P = np.c_[g.normal(0, spread, (n, 2)), np.zeros(n)]
    return blades(P, D, np.stack([np.cos(a), np.sin(a), 0 * a], 1), L, .028, np.array([.06, .13, .022]) + np.array([.09, .10, .02]) * g.random((n, 1)), 0, .30)


def fern(seed, fronds=11, L=.55):
    g = np.random.default_rng(seed); A, D, S = [], [], []
    for a in np.linspace(0, 6.28, fronds, endpoint=False) + g.normal(0, .2, fronds):
        l = L * g.uniform(.7, 1.1); u = np.linspace(.12, 1, 26); o = np.array([np.cos(a), np.sin(a), 0]); c = o * (l * u)[:, None] * .85 + np.array([0, 0, 1]) * (l * (1.1 * u - .95 * u * u))[:, None]; s = np.array([-np.sin(a), np.cos(a), 0])
        for sd in (1, -1): A.append(c); D.append(np.repeat((s * sd + o * .35 - [0, 0, .15])[None], 26, 0)); S.append(.17 * l / .55 * np.sin(np.pi * u ** .7) + .01)
    A, D, S = np.concatenate(A), np.concatenate(D), np.concatenate(S); n = len(A); return blades(A, D, np.array([0, 0, 1.]) + g.normal(0, .15, (n, 3)), S, .22, np.array([.055, .125, .022]) + np.array([.05, .07, .015]) * g.random((n, 1)))


def loose_leaves(seed, n=60, size=1.0):
    """Fallen leaves on one square metre of woodland floor."""
    g = np.random.default_rng(seed); P = np.c_[g.uniform(-size / 2, size / 2, (n, 2)), g.uniform(.004, .03, n)]; a = g.uniform(0, 6.28, n); pal = np.array([(.20, .095, .040), (.28, .150, .065), (.13, .060, .028), (.34, .215, .10)])
    return blades(P, np.stack([np.cos(a), np.sin(a), g.normal(0, .2, n)], 1), np.array([0, 0, 1.]) + g.normal(0, .35, (n, 3)), g.uniform(.06, .12, n), .55, pal[g.integers(0, 4, n)] * g.uniform(.7, 1.2, (n, 1)), .3, .2)


def clover(seed, n=14):
    """White clover heads and a few dandelions that the mower missed."""
    g = np.random.default_rng(seed); P, D, T = [], [], []
    for _ in range(n):
        c = np.array([*g.uniform(-.5, .5, 2), g.uniform(.06, .085)]); d = unit(g.normal(0, 1, (34, 3))); d[:, 2] = np.abs(d[:, 2]) - .25; P.append(c + d * .002); D.append(d); T.append(np.repeat([(.62, .60, .55)] if g.random() < .85 else [(.72, .48, .02)], 34, 0))
    P, D, T = map(np.concatenate, (P, D, T)); return blades(P, D, g.normal(0, 1, D.shape), np.full(len(P), .0095), .35, T)
