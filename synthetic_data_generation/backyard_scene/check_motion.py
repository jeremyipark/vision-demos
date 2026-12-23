"""Does the doe move like an animal? Planted hooves must not slide or float, and no joint may jump between frames."""
import numpy as np
from build_config import load_config
from yard.deer import Doe
from yard.gait import FEET, Performance

cfg = load_config(); P = Performance(cfg["deer"], cfg["seconds"]); D = Doe.__new__(Doe); D.rest_joints(); flat = lambda x, y: 0.0; D.plan(P, flat)
T = np.arange(cfg["deer"]["enter_s"] - .5, cfg["deer"]["bolt_s"] + 1.6, 1 / 96); joint = {f: [] for f in FEET}; miss = {f: [] for f in FEET}; planted = {f: [] for f in FEET}; pts = []
for t in T:
    B = D.bones(P, t, flat); w = lambda b, p: B[b][0] @ p + B[b][1]
    for f in FEET:
        q = w(f + "4", D.J[f + "4"][0]); x, y, z, _ = P.foot(f, t); joint[f].append(q); miss[f].append(np.linalg.norm(q - (x, y, D.J[f + "4"][0][2] + z))); planted[f].append(z == 0)
    pts.append([w(b, D.J[b][1]) for b in D.BONES])
bolt = T >= cfg["deer"]["bolt_s"]; pts = np.array(pts); jump = np.linalg.norm(np.diff(pts, 2, axis=0), axis=2)
for f in FEET:
    m, p = np.array(miss[f]), np.array(planted[f]); print(f, "planted hoof off its mark, mm: calm max %.0f, bolt max %.0f" % (1000 * m[p & ~bolt].max(), 1000 * m[p & bolt].max() if (p & bolt).any() else 0), "| in the air, max %.0f" % (1000 * m[~p].max()))
for name, k in (("calm", ~bolt[2:]), ("bolt", bolt[2:])):
    i, b = np.unravel_index(np.argmax(jump[k]), jump[k].shape); print(name, "largest jerk %.0f mm at %.2f s, %s" % (1000 * jump[k][i, b], T[2:][k][i], D.BONES[b]))
import sys
if "-v" in sys.argv:
    for f in FEET:
        m, p = np.array(miss[f]), np.array(planted[f]); bad = np.flatnonzero(p & (m > .015)); runs = np.split(bad, np.flatnonzero(np.diff(bad) > 1) + 1) if len(bad) else []
        for r in runs: k = r[np.argmax(m[r])]; h = D.bones(P, T[k], flat); q = P.foot(f, T[k]); top = "chest" if f[0] == "F" else "pelvis"; hip = h[top][0] @ D.J[f + "1"][0] + h[top][1]; print(f, "%.2f-%.2f s, %.0f mm, foot from hip x %.2f z %.2f, body speed %.2f" % (T[r[0]], T[r[-1]], 1000 * m[k], q[0] - hip[0], -hip[2], P.at(P.v, T[k])))
        print(f, "steps", [(round(a, 2), round(b, 2), round(float(np.linalg.norm(e - d)), 2)) for a, b, d, e, _ in P.steps[f]][-9:])
    top = np.argsort(-jump[~bolt[2:]].max(1))[:8]; print("calm jerks", [(round(T[2:][~bolt[2:]][i], 2), D.BONES[jump[~bolt[2:]][i].argmax()], round(1000 * jump[~bolt[2:]][i].max())) for i in top])
    top = np.argsort(-jump[bolt[2:]].max(1))[:8]; print("bolt jerks", [(round(T[2:][bolt[2:]][i], 2), D.BONES[jump[bolt[2:]][i].argmax()], round(1000 * jump[bolt[2:]][i].max())) for i in top])
