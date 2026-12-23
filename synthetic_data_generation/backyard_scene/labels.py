"""Exact ground truth from the 3D scene: what the doe is doing in every frame, how much of the picture she covers, her box.

Her skin is projected through the camera and filled in; nothing stands between her and the lens. Writes data/labels.json.
"""
import json
import cv2
import numpy as np
from build import HERE, ground, load_config
from yard.deer import Doe
from yard.gait import Performance

W, H = 640, 360


def main():
    cfg = load_config(); P = Performance(cfg["deer"], cfg["seconds"]); D = Doe(strands=10); D.plan(P, ground); c = cfg["camera"]; eye, at = np.array(c["location"]), np.array(c["look_at"])
    f = (at - eye) / np.linalg.norm(at - eye); r = np.cross(f, (0, 0, 1)); r /= np.linalg.norm(r); u = np.cross(r, f); k = W * c["lens_mm"] / 36; out = []
    for i in range(int(cfg["fps"] * cfg["seconds"])):
        t = i / cfg["fps"]; rec = dict(state="empty", share=0.0, box=None)
        if abs(P.pos(t)[0]) < 9:
            v = D.deform(D.matrices(P, t, ground), D.skin_v, D.skin_w) - eye; z = v @ f; p = np.stack([W / 2 + k * (v @ r) / z, H / 2 - k * (v @ u) / z], 1); m = np.zeros((H, W), np.uint8); cv2.fillPoly(m, list(np.round(p[D.skin_q[::2]]).astype(np.int32)), 1); m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)); ys, xs = np.nonzero(m)
            if len(xs): rec = dict(state=P.state(t), share=round(len(xs) / (W * H), 5), box=[round(float(q), 4) for q in (xs.min() / W, ys.min() / H, (xs.max() + 1) / W, (ys.max() + 1) / H)])
        out.append(rec)
    json.dump(dict(fps=cfg["fps"], frames=out), open(HERE / "data" / "labels.json", "w")); s = [q["state"] for q in out]
    for name in ("empty", "walking", "grazing", "alert", "running"): i = [j for j, q in enumerate(s) if q == name]; print(name, len(i), "frames", f"{i[0] / cfg['fps']:.2f}-{i[-1] / cfg['fps']:.2f} s", "cover up to %.2f%%" % (100 * max(out[j]["share"] for j in i)))


if __name__ == "__main__":
    main()
