"""Sculpting with signed distance fields: blend simple shapes, then turn the zero surface into quads."""
import numpy as np


class Grid:
    """A box of sample points. Shapes are evaluated on it and combined with smooth unions."""
    def __init__(self, lo, hi, h):
        self.lo, self.h = np.array(lo, np.float32), h
        n = np.ceil((np.array(hi) - lo) / h).astype(int) + 1
        self.x, self.y, self.z = np.meshgrid(*[np.float32(lo[i]) + np.arange(n[i], dtype=np.float32) * np.float32(h) for i in range(3)],
                                             indexing="ij", sparse=True)

    def ell(self, c, r, rot=None):
        """Ellipsoid; rot is a 3x3 matrix whose rows are its axes."""
        x, y, z = self.x - c[0], self.y - c[1], self.z - c[2]
        if rot is not None:
            x, y, z = (rot[i][0] * x + rot[i][1] * y + rot[i][2] * z for i in range(3))
        k0 = np.sqrt((x / r[0]) ** 2 + (y / r[1]) ** 2 + (z / r[2]) ** 2)
        k1 = np.sqrt((x / r[0] ** 2) ** 2 + (y / r[1] ** 2) ** 2 + (z / r[2] ** 2) ** 2)
        return (k0 * (k0 - 1) / np.maximum(k1, 1e-6)).astype(np.float32)

    def cap(self, a, b, ra, rb=None, squash=None):
        """Capsule from a to b with a radius that changes along it; squash=(sx, sy, sz) flattens it."""
        rb = ra if rb is None else rb
        s = squash or (1, 1, 1)
        a, b = np.array(a, float) / s, np.array(b, float) / s
        x, y, z = self.x / s[0], self.y / s[1], self.z / s[2]
        d = b - a
        t = np.clip(((x - a[0]) * d[0] + (y - a[1]) * d[1] + (z - a[2]) * d[2]) / max(d @ d, 1e-9), 0, 1)
        q = np.sqrt((x - a[0] - t * d[0]) ** 2 + (y - a[1] - t * d[1]) ** 2 + (z - a[2] - t * d[2]) ** 2)
        return ((q - (ra + (rb - ra) * t)) * min(s)).astype(np.float32)

    def box(self, c, r, round_=0.0):
        q = [np.abs(v - c[i]) - (r[i] - round_) for i, v in enumerate((self.x, self.y, self.z))]
        out = np.sqrt(sum(np.maximum(v, 0) ** 2 for v in q))
        return (out + np.minimum(np.maximum(np.maximum(q[0], q[1]), q[2]), 0) - round_).astype(np.float32)

    def mesh(self, f, smooth=2):
        v, q = surface_nets(np.broadcast_to(f, np.broadcast_shapes(f.shape, self.x.shape, self.y.shape, self.z.shape)))
        v = relax(v, q, smooth)
        return v * self.h + self.lo, q


def union(a, b, k=0.0):
    if k <= 0: return np.minimum(a, b)
    h = np.clip(.5 + .5 * (b - a) / k, 0, 1)
    return b + (a - b) * h - k * h * (1 - h)


def cut(a, b, k=0.0):
    """a with b carved out."""
    return -union(-a, b, k)


def surface_nets(f):
    s = f < 0
    n = sum(s[i:s.shape[0] - 1 + i, j:s.shape[1] - 1 + j, k:s.shape[2] - 1 + k].astype(np.int8) for i in (0, 1) for j in (0, 1) for k in (0, 1))
    c = np.argwhere((n > 0) & (n < 8))
    ident = np.full(n.shape, -1, np.int32); ident[tuple(c.T)] = np.arange(len(c))
    off = np.array([(i, j, k) for i in (0, 1) for j in (0, 1) for k in (0, 1)])
    val = np.stack([f[tuple((c + o).T)] for o in off], 1)
    tot, cnt = np.zeros((len(c), 3)), np.zeros(len(c))
    for a in range(8):
        for b in range(a + 1, 8):
            if np.abs(off[a] - off[b]).sum() != 1: continue
            hit = (val[:, a] < 0) != (val[:, b] < 0)
            t = np.where(hit, val[:, a] / np.where(hit, val[:, a] - val[:, b], 1), 0)
            tot += hit[:, None] * (off[a] + t[:, None] * (off[b] - off[a])); cnt += hit
    quads = []
    for ax in range(3):
        u, w = (ax + 1) % 3, (ax + 2) % 3
        a = [slice(None)] * 3; b = [slice(None)] * 3; a[ax], b[ax] = slice(None, -1), slice(1, None)
        sa, sb = s[tuple(a)], s[tuple(b)]
        e = np.argwhere(sa != sb)
        e = e[(e[:, u] > 0) & (e[:, w] > 0) & (e[:, u] < s.shape[u] - 1) & (e[:, w] < s.shape[w] - 1)]
        du, dw = np.eye(3, dtype=int)[u], np.eye(3, dtype=int)[w]
        q = np.stack([ident[tuple((e - o).T)] for o in (du + dw, dw, 0 * du, du)], 1)
        flip = ~sa[tuple(e.T)]; q[flip] = q[flip][:, ::-1]
        quads.append(q)
    return c + tot / cnt[:, None], np.concatenate(quads)


def relax(v, q, n):
    e = np.concatenate([q[:, [0, 1]], q[:, [1, 2]], q[:, [2, 3]], q[:, [3, 0]]]); e = np.concatenate([e, e[:, ::-1]])
    deg = np.maximum(np.bincount(e[:, 0], minlength=len(v)), 1)[:, None]
    for i in range(2 * n):                                   # Taubin smoothing: no shrinking
        avg = np.stack([np.bincount(e[:, 0], v[e[:, 1], k], len(v)) for k in range(3)], 1) / deg
        v = v + (.5 if i % 2 == 0 else -.52) * (avg - v)
    return v


def keep(v, q, mask):
    """Drop every face that touches a vertex outside the mask, and the vertices nobody uses."""
    q = q[mask[q].all(1)]
    used = np.unique(q); new = np.full(len(v), -1); new[used] = np.arange(len(used))
    return v[used], new[q]
