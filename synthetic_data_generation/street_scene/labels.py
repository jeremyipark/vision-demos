"""Exact ground truth from the 3D scene: for every frame, how much of the picture each vehicle covers and its box.

Rays are cast from the camera through a 160x90 grid; whatever object a ray hits owns that pixel, so occlusion is
handled and nothing is annotated by hand. Writes data/labels.json.
"""
import json
import bpy, numpy as np
from mathutils import Vector
from build import HERE, build, load_config

GW, GH = 160, 90


def main():
    cfg = load_config(); moving = build(cfg); sc = bpy.context.scene; cam = sc.camera
    owner = {o.name: name for name, c in moving for o in c.all_objects}
    fr = [v for v in cam.data.view_frame(scene=sc)]
    tr, br, bl, tl = fr
    M = cam.matrix_world; org = M.translation.copy(); R = M.to_3x3()
    dirs = [[(R @ (tl + (tr - tl) * ((i + .5) / GW) + (bl - tl) * ((j + .5) / GH))).normalized() for i in range(GW)] for j in range(GH)]
    # only rays that can meet the road corridor need testing
    skip = {o.name for o in bpy.data.objects if o.name.startswith(("haze", "steam", "leaves"))}
    for o in bpy.data.objects:
        if o.name in skip: o.hide_viewport = True
    out = []
    for f in range(1, sc.frame_end + 1):
        sc.frame_set(f); dg = bpy.context.evaluated_depsgraph_get(); hit = {}
        roots = {n: bpy.data.objects[n].matrix_world.translation.x for n, _ in moving}
        if any(-20 < x < 125 for x in roots.values()):
            for j in range(18, GH):
                for i in range(GW):
                    ok, *_, ob, _ = sc.ray_cast(dg, org, dirs[j][i])
                    if ok and ob.name in owner: hit.setdefault(owner[ob.name], []).append((i, j))
        rec = {}
        near_x = {n: min((o.matrix_world @ Vector(c)).x for o in c_.all_objects if o.type == "MESH" for c in (o.bound_box[0], o.bound_box[6])) for n, c_ in moving}
        for n, px in hit.items():
            a = np.array(px)
            rec[n] = dict(near_x=round(near_x[n], 2), share=round(len(a) / (GW * GH), 5), box=[round(float(v), 4) for v in (a[:, 0].min() / GW, a[:, 1].min() / GH, (a[:, 0].max() + 1) / GW, (a[:, 1].max() + 1) / GH)])
        out.append(rec)
    json.dump(dict(fps=cfg["fps"], frames=out), open(HERE / "data" / "labels.json", "w"))
    for n, _ in moving:
        s = [r.get(n, {}).get("share", 0) for r in out]
        on = [i for i, v in enumerate(s) if v > .003]
        print(n, "visible >0.3% of picture:", f"{on[0] / cfg['fps']:.1f}-{on[-1] / cfg['fps']:.1f} s" if on else "never", "peak", max(s))


if __name__ == "__main__":
    main()
