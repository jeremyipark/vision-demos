"""The doe's performance: walk in, stop, graze, look up, bolt. No Blender here, only NumPy.

Feet are planned first (when each hoof lifts, when and where it lands) so a planted hoof never slides; the body is
carried over them and the legs are solved to reach. Walk: four beats, hind then fore on the same side. Bolt: a bounding gallop.
"""
import numpy as np

HZ = 240
FEET = ("FL", "FR", "HL", "HR")
ss = lambda t, a, b: (lambda u: u * u * (3 - 2 * u))(np.clip((t - a) / (b - a), 0, 1))
WALK = {"HL": 0.0, "FL": .22, "HR": .5, "FR": .72}; DUTY = .62
# bolt cycle: (lift, land) in cycles. Hinds push, long stretched flight, fores land, hinds swing past them.
BOLT = {"FL": (-.22, .56), "FR": (-.16, .63), "HL": (.22, .96), "HR": (.26, 1.01)}
REST = {"FL": (.330, .075), "FR": (.330, -.075), "HL": (-.435, .075), "HR": (-.435, -.075)}      # fetlocks in the body frame
STAND = {"FL": .10, "FR": -.13, "HL": .09, "HR": -.09}      # standing to feed, the feet are never square
#        neck 1, 2, 3 and head: degrees above horizontal
POSE = {"walk": (30, 40, 48, -30), "graze": (-41, -51, -56, -66), "alert": (55, 70, 80, -20), "run": (34, 42, 46, -14)}


class Performance:
    def __init__(s, c, seconds, seed=3):
        """c: the "deer" block of scene.json."""
        s.c = c; n = int(seconds * HZ) + HZ; s.t = t = np.arange(n) / HZ; dt = 1 / HZ
        T0, T1, T2, T3 = c["enter_s"], c["stop_s"], c["look_up_s"], c["bolt_s"]; s.T1, s.T3 = T1, T3
        v = c["walk_mps"] * (1 - ss(t, T1 - .9, T1)) + 0 * t
        step = c["graze_step_s"]; v += np.where((t > step) & (t < step + 1.3), .62 * np.sin(np.pi * np.clip((t - step) / 1.3, 0, 1)) ** 2, 0)
        s.walk_v = v.copy(); v += np.where(t > T3 + .12, c["run_mps"] * ss(t, T3 + .02, T3 + .95), 0); s.v = v
        head = np.radians(c["walk_heading_deg"]) + np.radians(c["run_heading_deg"] - c["walk_heading_deg"]) * ss(t, T3 + .05, T3 + .8)
        s.head = head
        P = np.cumsum(np.stack([v * np.cos(head), v * np.sin(head)], 1) * dt, 0); i = np.searchsorted(t, T1)
        s.P = P - P[i] + np.array(c["graze_at"])
        active = (t < T1 + .9) | ((t > step) & (t < step + 1.9))
        rate = np.where(active, np.maximum(s.walk_v / (.56 + .36 * s.walk_v), .82), 0.0); rate[t >= T3] = 0
        s.ph = np.cumsum(rate) * dt
        s.bolt = -.25 + np.cumsum(np.where(t > T3 + .05, 1.55 + .45 * ss(t, T3, T3 + 1), 0)) * dt
        s.steps = {f: s._plan(f) for f in FEET}
        r = np.random.default_rng(seed)
        wob = lambda f: sum(a * np.sin(2 * np.pi * f * q * t + p) for a, q, p in zip((.6, .35, .25), (1, 2.3, 3.9), r.uniform(0, 6.28, 3)))
        # neck and head
        down = ss(t, T1 - .15, T1 + 1.25) * (1 - ss(t, T2, T2 + .55)); up = ss(t, T2 + .05, T2 + .6); run = ss(t, T3 + .02, T3 + .4)
        w = np.stack([np.clip(1 - down - up, 0, 1), down * (1 - up), up * (1 - run), run], 1); w /= w.sum(1, keepdims=True)
        A = w @ np.array([POSE[k] for k in ("walk", "graze", "alert", "run")], float)
        g = w[:, 1:2]; nib = wob(1.3)[:, None]; bob = np.sin(4 * np.pi * s.ph)[:, None] * np.clip(s.walk_v, 0, 1)[:, None]
        A += g * (nib * [2.2, 2.6, 2.0, 4.5]) + bob * [2.2, 1.6, 1.0, -.8]
        tug = np.clip(np.sin(2 * np.pi * .8 * t), .75, 1) - .75; A[:, 3] += g[:, 0] * tug * 36                          # tears the grass off
        s.graze = g[:, 0]; s.running = run
        look = ss(t, T2 + .15, T2 + .7) * (1 - ss(t, T3 - .15, T3 + .15))
        s.neck = A; s.yaw = np.radians(g[:, 0] * (13 * wob(.17) - 4) + look * -58 + w[:, 0] * 5 * wob(.3))              # looks at the house, then goes
        # trunk
        cyc = 2 * np.pi * s.bolt
        s.pitch = np.radians(.7 * np.sin(4 * np.pi * s.ph + .6) * np.clip(s.walk_v, 0, 1) - 3.4 * s.graze + run * 10 * np.cos(cyc - 2 * np.pi * .22))
        s.flex = np.radians(run * -13 * np.cos(cyc - 2 * np.pi * .42) + 2 * s.graze)
        u = np.mod(s.bolt - .20, 1) / .42; hop = np.where((u < 1) & (s.bolt > .2), np.sin(np.pi * np.clip(u, 0, 1)), 0)
        crouch = ss(t, T3 - .10, T3 + .10) * (1 - ss(t, T3 + .16, T3 + .34))
        s.z = .010 * np.cos(4 * np.pi * s.ph) * np.clip(s.walk_v, 0, 1) - .006 * s.graze + run * (.27 * hop - .045) - .09 * crouch + .002 * np.sin(2 * np.pi * .45 * t)
        s.roll = np.radians(1.6 * np.sin(2 * np.pi * s.ph) * np.clip(s.walk_v, 0, 1)); s.breath = np.sin(2 * np.pi * .45 * t)
        # tail: hangs, flicks now and then, goes straight up as a white flag when it bolts
        fl = sum(np.exp(-((t - q) / .16) ** 2) * np.sin(26 * (t - q)) for q in (T0 + 2.6, T1 + 1.9, T1 + 2.3, T1 + 4.1, T2 + .8))
        s.tail_up = ss(t, T3 - .25, T3 + .12); s.tail_side = np.radians(26 * fl + 9 * run * np.sin(cyc))
        # ears: forward when alert, one flicks while feeding
        fk = lambda ts: sum(np.exp(-((t - q) / .09) ** 2) for q in ts)
        s.ear = np.stack([.25 * wob(.21) - .5 * fk((T1 + 2.7, T1 + 4.8, T0 + 3.5)) - look * .55 + run * .7, .25 * wob(.26) - .5 * fk((T1 + 1.6, T1 + 5.2)) - look * .55 + run * .7], 1)

    def at(s, a, t): return np.interp(t, s.t, a)
    def pos(s, t): return np.array([s.at(s.P[:, 0], t), s.at(s.P[:, 1], t)])
    def rel(s, f, t):
        """Where this foot rests under the body at time t, in the world."""
        h = s.at(s.head, t); x, y = REST[f]; x += STAND[f] * (s.T1 - 1.3 < t < s.T3); c, q = np.cos(h), np.sin(h); return s.pos(t) + (x * c - y * q, x * q + y * c)

    def _plan(s, f):
        """[(lift time, land time, from, to, is_bolt)] in order."""
        out = []; when = lambda arr, p: float(np.interp(p, arr, s.t[:len(arr)])); i3 = np.searchsorted(s.t, s.T3)
        ph = s.ph[:i3]; mono = ph + np.arange(i3) * 1e-9; here = None
        for k in range(-1, int(ph[-1]) + 2):
            a, b = k + WALK[f] + DUTY, k + 1 + WALK[f]
            if a < ph[0] or b > ph[-1]: continue
            t0, t1 = when(mono, a), when(mono, b); mid = min(when(mono, min(b + DUTY / 2, ph[-1])), t1 + .6)
            to = s.rel(f, mid)
            if here is None: here = s.rel(f, max(t0 - .35, 0))
            if np.linalg.norm(to - here) < .035: continue
            if t1 - t0 > .6: t0 = t1 - .6
            out.append((t0, t1, here, to, False)); here = to
        if here is None: here = s.rel(f, 0)
        g = s.bolt + np.arange(len(s.t)) * 1e-9; lift, land = BOLT[f]
        for k in range(8):
            if k + land + .3 > g[-1]: break
            t0, t1 = when(g, k + lift), when(g, k + land); to = s.rel(f, when(g, k + land + .12))
            out.append((t0, t1, here, to, True)); here = to
        return out

    def foot(s, f, t):
        """-> world x, y, height above the ground, fold 0..1 (how far the hoof hangs back)."""
        st = s.steps[f]; here = st[0][2]
        for t0, t1, a, b, run in st:
            if t < t0: return (*a, 0.0, 0.0)
            if t < t1:
                u = (t - t0) / (t1 - t0); pa, pb, p = s.pos(t0), s.pos(t1), s.pos(t); d = (t1 - t0) * .8
                h = s.at(s.head, t); dirn = np.array([np.cos(h), np.sin(h)]); m0, m1 = -s.at(s.v, t0) * d * dirn, -s.at(s.v, t1) * d * dirn
                q = (2 * u ** 3 - 3 * u * u + 1) * (a - pa) + (u ** 3 - 2 * u * u + u) * m0 + (3 * u * u - 2 * u ** 3) * (b - pb) + (u ** 3 - u * u) * m1
                lift = (.27 if f[0] == "F" else .22) if run else (.095 if f[0] == "F" else .085) * min(1, np.linalg.norm(b - a) / .5 + .35)
                bump = np.sin(np.pi * u ** .8) ** 1.7
                return (*(p + q), lift * bump, np.sin(np.pi * min(1, u * 1.15)) ** 1.8 * (1 if run else .8))
            here = b
        return (*here, 0.0, 0.0)

    def state(s, t):
        """Ground truth for the labels."""
        T = s.c
        return "walking" if t < T["stop_s"] else "grazing" if t < T["look_up_s"] + .3 else "alert" if t < T["bolt_s"] else "running"
