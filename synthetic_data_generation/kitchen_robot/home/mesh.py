"""Mesh builder: boxes, tubes and lathes in metres, UV-mapped in metres so textures tile at real size."""
import math
import bpy
import numpy as np


def add_mesh(name, v, faces, mats, coll, mat_index=None, smooth=True, colors=None, uv=None):
    me = bpy.data.meshes.new(name)
    me.from_pydata(np.asarray(v).tolist(), [], np.asarray(faces).tolist() if isinstance(faces, np.ndarray) else faces)
    for m in mats: me.materials.append(m)
    if mat_index is not None: me.polygons.foreach_set("material_index", mat_index)
    me.polygons.foreach_set("use_smooth", [smooth] * len(me.polygons) if isinstance(smooth, bool) else smooth)
    if colors is not None:
        at = me.color_attributes.new("Color", "FLOAT_COLOR", "POINT")
        at.data.foreach_set("color", np.c_[colors, np.ones(len(colors))].astype(np.float32).ravel())
    if uv is not None:
        me.uv_layers.new(name="UVMap").data.foreach_set("uv", np.asarray(uv, np.float32).ravel())
    me.update()
    ob = bpy.data.objects.new(name, me); coll.objects.link(ob)
    return ob


class Builder:
    """Collects parts of one named, clickable thing. at/turn place the whole thing in the room."""
    def __init__(self, name, coll, at=(0, 0, 0), turn=0.0):
        self.name, self.coll, self.at, self.c, self.s = name, coll, at, math.cos(math.radians(turn)), math.sin(math.radians(turn))
        self.v, self.f, self.m, self.sm, self.uv, self.mats = [], [], [], [], [], []

    def mesh(self, verts, faces, mat, smooth=False, uv=None):
        i, V = len(self.v), np.asarray(verts, float)
        self.v += [(self.at[0] + self.c * x - self.s * y, self.at[1] + self.s * x + self.c * y, self.at[2] + z) for x, y, z in V]
        if mat not in self.mats: self.mats.append(mat)
        k = self.mats.index(mat)
        for f in faces:
            P = V[list(f)]
            n = np.abs(np.cross(P[1] - P[0], P[2] - P[0])); ax = int(np.argmax(n))
            a, b = [(1, 2), (0, 2), (0, 1)][ax]
            self.uv += [(p[a], p[b]) for p in P] if uv is None else [uv[j] for j in f]
            self.f.append([i + j for j in f]); self.m.append(k); self.sm.append(smooth)
        return self

    def box(self, lo, hi, mat):
        (x0, y0, z0), (x1, y1, z1) = lo, hi
        v = [(x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0), (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)]
        return self.mesh(v, [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)], mat)

    def beam(self, a, b, w, d, mat, up=(0, 0, 1)):
        """Rectangular beam from a to b: w across, d along `up`."""
        a, b = np.array(a, float), np.array(b, float); t = (b - a) / np.linalg.norm(b - a)
        s = np.cross(t, up); s /= np.linalg.norm(s); u = np.cross(s, t)
        v = [p + s * i * w / 2 + u * j * d / 2 for p in (a, b) for i, j in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
        return self.mesh(v, [(0, 1, 2, 3), (7, 6, 5, 4), (0, 4, 5, 1), (1, 5, 6, 2), (2, 6, 7, 3), (3, 7, 4, 0)], mat)

    def tube(self, pts, r, mat, n=12, closed=False):
        """Round tube through a list of points; r may be a list."""
        P = np.asarray(pts, float); r = np.broadcast_to(r, len(P))
        T = (np.roll(P, -1, 0) - np.roll(P, 1, 0)) if closed else np.gradient(P, axis=0)
        T /= np.linalg.norm(T, axis=1)[:, None]
        u = np.cross(T[0], (0, 0, 1) if abs(T[0][2]) < .9 else (1, 0, 0)); v = []; uv = []; L = 0
        for i, t in enumerate(T):
            u = u - t * (u @ t); u /= np.linalg.norm(u); w = np.cross(t, u)
            if i: L += np.linalg.norm(P[i] - P[i - 1])
            for k in range(n):
                a = 2 * math.pi * k / n; v.append(P[i] + r[i] * (math.cos(a) * u + math.sin(a) * w)); uv.append((r[i] * a, L))
        m = len(P); f = [(i * n + k, i * n + (k + 1) % n, (i + 1) % m * n + (k + 1) % n, (i + 1) % m * n + k) for i in range(m if closed else m - 1) for k in range(n)]
        self.mesh(v, f, mat, n > 5, uv)
        if not closed: self.mesh(v, [tuple(range(n))[::-1], tuple(range((m - 1) * n, m * n))], mat)
        return self

    def lathe(self, profile, center, axis, mat, n=40):
        """profile: [(radius, offset along axis)]."""
        c = np.array(center, float); ax = np.eye(3)["xyz".index(axis)] if isinstance(axis, str) else np.array(axis, float) / np.linalg.norm(axis)
        u = np.cross(ax, (0, 0, 1) if abs(ax[2]) < .9 else (1, 0, 0)); u /= np.linalg.norm(u); w = np.cross(ax, u)
        for (r0, h0), (r1, h1) in zip(profile, profile[1:]):       # each band is separate, so profile corners stay sharp
            if abs(r0 - r1) + abs(h0 - h1) < 1e-9: continue
            ring = lambda r, h: [c + ax * h + r * (math.cos(2 * math.pi * k / n) * u + math.sin(2 * math.pi * k / n) * w) for k in range(n)]
            self.mesh(ring(r0, h0) + ring(r1, h1), [(k, (k + 1) % n, n + (k + 1) % n, n + k) for k in range(n)], mat, True)
        return self

    def ball(self, c, r, mat, n=24):
        r = (r, r, r) if np.isscalar(r) else r
        v = [(c[0] + r[0] * math.sin(a) * math.cos(b), c[1] + r[1] * math.sin(a) * math.sin(b), c[2] + r[2] * math.cos(a))
             for a in np.linspace(.001, math.pi - .001, n // 2 + 1) for b in np.arange(n) * 2 * math.pi / n]
        return self.mesh(v, [((i + 1) * n + k, (i + 1) * n + (k + 1) % n, i * n + (k + 1) % n, i * n + k) for i in range(n // 2) for k in range(n)], mat, True)

    def done(self):
        return add_mesh(self.name, self.v, self.f, self.mats, self.coll, self.m, self.sm, uv=self.uv)


def collection(name):
    c = bpy.data.collections.new(name); bpy.context.scene.collection.children.link(c); return c


def text(body, size, mat, loc, rot, coll, extrude=.001):
    cu = bpy.data.curves.new(body, "FONT"); cu.body, cu.size, cu.extrude, cu.align_x, cu.align_y = body, size, extrude, "CENTER", "CENTER"
    cu.resolution_u = 3; cu.materials.append(mat)
    ob = bpy.data.objects.new("sign " + body, cu); ob.location, ob.rotation_euler = loc, rot; coll.objects.link(ob); return ob
