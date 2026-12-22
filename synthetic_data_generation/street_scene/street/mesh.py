"""Tiny mesh builder: collect boxes, quads and tubes, one Blender object per material set."""
import math
import bpy
import numpy as np


class Builder:
    def __init__(self, name, xf=None):
        self.name, self.xf = name, xf or (lambda p: p)
        self.v, self.f, self.m, self.c, self.smooth = [], [], [], [], []
        self.mats = []

    def _mat(self, mat):
        if mat not in self.mats:
            self.mats.append(mat)
        return self.mats.index(mat)

    def poly(self, pts, mat, col=(0, 0, 0), smooth=False):
        i = len(self.v)
        self.v += [self.xf(p) for p in pts]
        self.f.append(tuple(range(i, i + len(pts))))
        self.m.append(self._mat(mat)); self.c.append(col); self.smooth.append(smooth)

    def mesh(self, verts, faces, mat, col=(0, 0, 0), smooth=False):
        i = len(self.v)
        self.v += [self.xf(p) for p in verts]
        k = self._mat(mat)
        for f in faces:
            self.f.append(tuple(i + j for j in f)); self.m.append(k); self.c.append(col); self.smooth.append(smooth)

    def box(self, x0, x1, y0, y1, z0, z1, mat, col=(0, 0, 0)):
        v = [(x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0), (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)]
        f = [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]
        self.mesh(v, f, mat, col)

    def tube(self, a, b, r0, mat, r1=None, n=8, col=(0, 0, 0), caps=True):
        a, b = np.array(a, float), np.array(b, float)
        r1 = r0 if r1 is None else r1
        d = b - a; L = np.linalg.norm(d)
        if L < 1e-6:
            return
        d /= L
        u = np.cross(d, (0, 0, 1) if abs(d[2]) < 0.9 else (1, 0, 0)); u /= np.linalg.norm(u)
        w = np.cross(d, u)
        ring = [(math.cos(2 * math.pi * i / n), math.sin(2 * math.pi * i / n)) for i in range(n)]
        v = [tuple(a + r0 * (c * u + s * w)) for c, s in ring] + [tuple(b + r1 * (c * u + s * w)) for c, s in ring]
        self.mesh(v, [(i, (i + 1) % n, n + (i + 1) % n, n + i) for i in range(n)], mat, col, smooth=n > 5)
        if caps:
            self.mesh(v, [tuple(range(n))[::-1], tuple(range(n, 2 * n))], mat, col)

    def lathe(self, profile, center, axis, mat, n=32, smooth=True):
        """profile: [(radius, offset along axis)], axis 'x' | 'y' | 'z'."""
        cx, cy, cz = center
        v, f = [], []
        for r, h in profile:
            for i in range(n):
                c, s = r * math.cos(2 * math.pi * i / n), r * math.sin(2 * math.pi * i / n)
                v.append({"z": (cx + c, cy + s, cz + h), "y": (cx + c, cy + h, cz + s), "x": (cx + h, cy + c, cz + s)}[axis])
        for k in range(len(profile) - 1):
            for i in range(n):
                j = (i + 1) % n
                f.append((k * n + i, k * n + j, (k + 1) * n + j, (k + 1) * n + i))
        self.mesh(v, f, mat, smooth=smooth)

    def build(self, collection, fix_normals=False):
        me = bpy.data.meshes.new(self.name)
        me.from_pydata(self.v, [], self.f)
        for m in self.mats:
            me.materials.append(m)
        me.polygons.foreach_set("material_index", self.m)
        me.polygons.foreach_set("use_smooth", self.smooth)
        at = me.color_attributes.new("tint", "FLOAT_COLOR", "CORNER")
        cols = np.concatenate([np.tile([*c, 1.0], (len(f), 1)) for f, c in zip(self.f, self.c)])
        at.data.foreach_set("color", cols.ravel())
        me.validate(); me.update()
        if fix_normals:
            import bmesh
            bm = bmesh.new(); bm.from_mesh(me)
            bmesh.ops.recalc_face_normals(bm, faces=bm.faces); bm.to_mesh(me); bm.free()
        ob = bpy.data.objects.new(self.name, me)
        collection.objects.link(ob)
        return ob


def collection(name, parent=None):
    c = bpy.data.collections.new(name)
    (parent or bpy.context.scene.collection).children.link(c)
    return c


def text(body, size, mat, loc, rot, coll, font=None, extrude=0.02, align="CENTER"):
    cu = bpy.data.curves.new("text_" + body[:12], "FONT")
    cu.body, cu.size, cu.extrude, cu.align_x, cu.align_y = body, size, extrude, align, "CENTER"
    if font:
        cu.font = bpy.data.fonts.load(font, check_existing=True)
    cu.materials.append(mat)
    ob = bpy.data.objects.new("sign " + body, cu)
    ob.location, ob.rotation_euler = loc, rot
    coll.objects.link(ob)
    return ob
