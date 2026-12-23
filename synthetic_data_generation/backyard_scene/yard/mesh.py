"""NumPy arrays -> Blender meshes, and instancing of whole collections on points."""
import bpy
import numpy as np


def mesh(name, v, f, mat, tint=None, smooth=True, uv=None):
    """f: one (n, 3) or (n, 4) array, or a list of them."""
    fs = f if isinstance(f, list) else [f]; v = np.asarray(v, np.float32); loops = np.concatenate([np.asarray(a, np.int32).ravel() for a in fs]); sizes = np.concatenate([np.full(len(a), a.shape[1], np.int32) for a in fs])
    me = bpy.data.meshes.new(name); me.vertices.add(len(v)); me.vertices.foreach_set("co", v.ravel()); me.loops.add(len(loops)); me.loops.foreach_set("vertex_index", loops)
    me.polygons.add(len(sizes)); me.polygons.foreach_set("loop_start", np.concatenate([[0], np.cumsum(sizes)[:-1]]).astype(np.int32)); me.polygons.foreach_set("use_smooth", np.full(len(sizes), smooth))
    if tint is not None:
        a = me.color_attributes.new("tint", "FLOAT_COLOR", "POINT"); t = np.ones((len(v), 4), np.float32); t[:, :3] = tint; a.data.foreach_set("color", t.ravel())
    if uv is not None:
        l = me.uv_layers.new(name="UVMap"); l.uv.foreach_set("vector", np.asarray(uv, np.float32)[loops].ravel())
    me.update(calc_edges=True); me.materials.append(mat); return me


def obj(me, coll, loc=(0, 0, 0), rot=0.0, scale=1.0):
    o = bpy.data.objects.new(me.name, me); o.location = loc; o.rotation_euler = (0, 0, rot); o.scale = (scale,) * 3; coll.objects.link(o); return o


def collection(name, parent=None):
    c = bpy.data.collections.new(name); (parent or bpy.context.scene.collection).children.link(c); return c


def tubes(paths, sides=8):
    """[(points (n, 3), radii (n,))] -> one mesh, uv = (around, metres along)."""
    V, F, U, base = [], [], [], 0
    for p, r in paths:
        k = sides if r[0] > .03 else 5 if r[0] > .008 else 3; n = len(p); d = np.gradient(p, axis=0); d /= np.linalg.norm(d, axis=1, keepdims=True) + 1e-9
        a = np.cross(d, (.31, .2, .93) if abs(d[0][2]) < .9 else (1, .1, 0)); a /= np.linalg.norm(a, axis=1, keepdims=True); b = np.cross(d, a); th = np.linspace(0, 2 * np.pi, k + 1)
        V.append((p[:, None] + r[:, None, None] * (np.cos(th)[None, :, None] * a[:, None] + np.sin(th)[None, :, None] * b[:, None])).reshape(-1, 3))
        L = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]); U.append(np.stack(np.broadcast_arrays(th[None] / (2 * np.pi), L[:, None]), -1).reshape(-1, 2))
        i, j = np.meshgrid(np.arange(n - 1), np.arange(k), indexing="ij"); q = base + i * (k + 1) + j; F.append(np.stack([q, q + 1, q + k + 2, q + k + 1], -1).reshape(-1, 4)); base += n * (k + 1)
    return np.concatenate(V), np.concatenate(F), np.concatenate(U)


_group = None
def _nodes():
    """Put child number idx of a collection on every point, turned and scaled, swaying a little in the breeze."""
    global _group
    if _group and _group.name in bpy.data.node_groups: return _group
    g = _group = bpy.data.node_groups.new("scatter", "GeometryNodeTree"); N = lambda t, **p: _set(g.nodes.new(t), p); L = g.links.new
    g.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry"); g.interface.new_socket("Set", in_out="INPUT", socket_type="NodeSocketCollection"); g.interface.new_socket("Sway", in_out="INPUT", socket_type="NodeSocketFloat"); g.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    gi, go = N("NodeGroupInput"), N("NodeGroupOutput"); ci = N("GeometryNodeCollectionInfo"); ci.inputs["Separate Children"].default_value = ci.inputs["Reset Children"].default_value = True; L(gi.outputs["Set"], ci.inputs["Collection"])
    def attr(k, t): n = N("GeometryNodeInputNamedAttribute", data_type=t); n.inputs["Name"].default_value = k; return n.outputs[0]
    # gusts travel across the yard: noise sampled at a position that drifts with time
    pos, tm = N("GeometryNodeInputPosition"), N("GeometryNodeInputSceneTime"); cv = N("ShaderNodeCombineXYZ"); mu = N("ShaderNodeMath", operation="MULTIPLY"); mu.inputs[1].default_value = 1.3; L(tm.outputs["Seconds"], mu.inputs[0]); L(mu.outputs[0], cv.inputs[0]); L(tm.outputs["Seconds"], cv.inputs[2])
    ad = N("ShaderNodeVectorMath", operation="SUBTRACT"); L(pos.outputs[0], ad.inputs[0]); L(cv.outputs[0], ad.inputs[1]); no = N("ShaderNodeTexNoise"); no.inputs["Scale"].default_value = .55; no.inputs["Detail"].default_value = 2; L(ad.outputs[0], no.inputs["Vector"])
    ce = N("ShaderNodeVectorMath", operation="SUBTRACT"); ce.inputs[1].default_value = (.5, .5, .5); L(no.outputs["Color"], ce.inputs[0]); fl = N("ShaderNodeVectorMath", operation="MULTIPLY"); fl.inputs[1].default_value = (1, 1, 0); L(ce.outputs[0], fl.inputs[0]); sc = N("ShaderNodeVectorMath", operation="SCALE"); L(fl.outputs[0], sc.inputs[0]); L(gi.outputs["Sway"], sc.inputs["Scale"])
    e1, e2 = N("FunctionNodeEulerToRotation"), N("FunctionNodeEulerToRotation"); L(attr("rot", "FLOAT_VECTOR"), e1.inputs[0]); L(sc.outputs[0], e2.inputs[0]); rr = N("FunctionNodeRotateRotation"); rr.rotation_space = "GLOBAL"; L(e1.outputs[0], rr.inputs[0]); L(e2.outputs[0], rr.inputs[1])
    ip = N("GeometryNodeInstanceOnPoints"); ip.inputs["Pick Instance"].default_value = True; L(gi.outputs["Geometry"], ip.inputs["Points"]); L(ci.outputs[0], ip.inputs["Instance"]); L(attr("idx", "INT"), ip.inputs["Instance Index"]); L(rr.outputs[0], ip.inputs["Rotation"]); L(attr("scl", "FLOAT"), ip.inputs["Scale"]); L(ip.outputs[0], go.inputs[0]); return g


def _set(n, p):
    for k, v in p.items(): setattr(n, k, v)
    return n


def scatter(name, sets, pos, rot, scl, idx, coll, sway=0.0):
    """sets: list of lists of meshes (wood and leaves of one plant travel together). rot: (n, 3) euler angles."""
    lib = bpy.data.collections.new(name + " set")
    for i, ms in enumerate(sets):
        c = bpy.data.collections.new(f"{name} {i:02d}"); lib.children.link(c)
        for m in ms: c.objects.link(bpy.data.objects.new(m.name, m))
    n = len(pos); me = bpy.data.meshes.new(name); me.vertices.add(n); me.vertices.foreach_set("co", np.asarray(pos, np.float32).ravel())
    for k, t, slot, v in (("rot", "FLOAT_VECTOR", "vector", rot), ("scl", "FLOAT", "value", scl), ("idx", "INT", "value", idx)):
        a = me.attributes.new(k, t, "POINT"); a.data.foreach_set(slot, np.asarray(v, np.int32 if t == "INT" else np.float32).ravel())
    me.update(); o = bpy.data.objects.new(name, me); coll.objects.link(o); g = _nodes(); m = o.modifiers.new("scatter", "NODES"); m.node_group = g
    ids = {s.name: s.identifier for s in g.interface.items_tree if s.in_out == "INPUT"}; put = lambda k, v: setattr(getattr(m.properties.inputs, ids[k]), "value", v); put("Set", lib); put("Sway", float(sway)); return o
