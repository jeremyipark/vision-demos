"""A white-tailed doe in her summer coat: sculpted from signed distance fields, skinned to a skeleton, covered in short fur.

She faces +x, one unit is a metre, back about 0.93 m high. pose(t) gives every vertex at any moment of the performance.
"""
import numpy as np
from .sdf import Grid, union

rad = np.radians
def rx(a): c, s = np.cos(a), np.sin(a); return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
def ry(a): c, s = np.cos(a), np.sin(a); return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])       # positive tips the nose down
def rz(a): c, s = np.cos(a), np.sin(a); return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.]])
unit = lambda v: v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-9)

# joints of the sculpted pose (x, z)
F = dict(S=(.350, .610), E=(.262, .520), C=(.278, .305), F=(.265, .085), T=(.312, .012))          # shoulder, elbow, knee, fetlock, toe
H = dict(S=(-.355, .745), E=(-.235, .555), C=(-.475, .372), F=(-.435, .085), T=(-.388, .012))     # hip, stifle, hock, fetlock, toe
LAT = dict(F=(.085, .075), H=(.085, .075))
NECK = [(.340, .745)]
for L, a in ((.191, 15), (.180, 20), (.152, 25)): NECK.append((NECK[-1][0] + L * np.cos(rad(a)), NECK[-1][1] + L * np.sin(rad(a))))
NECK_REST, HEAD_REST = (15, 20, 25), -40
POLL = np.array(NECK[-1]); HU, HW = np.array([np.cos(rad(HEAD_REST)), np.sin(rad(HEAD_REST))]), np.array([-np.sin(rad(HEAD_REST)), np.cos(rad(HEAD_REST))])
hp = lambda u, w, y=0.0: (lambda p: (p[0], y, p[1]))(POLL + HU * u + HW * w)                       # point in the head: along, up, sideways
TAIL = [(-.545, .815), (-.590, .725), (-.612, .620)]
EYE = hp(.098, .017, .050)


def sculpt(h=.005):
    g = Grid((-.70, -.20, -.01), (1.12, .20, 1.06), h); g.y = np.abs(g.y); f = None
    def add(d, k=.03):
        nonlocal f; f = d if f is None else union(f, d, k)
    rot = lambda a: ry(rad(a)).T
    add(g.ell((.13, 0, .700), (.31, .134, .212)))
    add(g.ell((-.13, 0, .728), (.32, .130, .172)), .05)
    add(g.cap((.24, 0, .815), (-.02, 0, .812), .078), .06); add(g.cap((-.02, 0, .812), (-.30, 0, .850), .078), .06)
    add(g.ell((-.365, 0, .790), (.185, .114, .148)), .05)
    add(g.ell((-.360, .070, .665), (.122, .064, .215), rot(-10)), .05)                              # thigh
    add(g.cap((-.482, .038, .770), (-.448, .064, .560), .052, .036), .05); add(g.cap((-.440, .066, .57), (-.462, .074, .43), .036, .017), .04)      # hamstring down to the hock
    add(g.ell((.275, .085, .690), (.098, .052, .165), rot(14)), .05)                                # shoulder
    add(g.ell((.365, 0, .635), (.085, .078, .115)), .05)                                            # brisket
    j = lambda L, k, y: (L[k][0], y, L[k][1])
    ya, yb = LAT["F"]
    add(g.cap(j(F, "S", ya), j(F, "E", ya), .060, .046), .04)
    add(g.cap(j(F, "E", ya), j(F, "C", yb), .041, .0205), .03)
    add(g.ell(j(F, "C", yb), (.0235, .021, .031)), .012); add(g.cap(j(F, "C", yb), j(F, "F", yb), .0185, .0140), .012)
    ya, yb = LAT["H"]
    add(g.cap(j(H, "S", ya), j(H, "E", ya + .012), .085, .062, (1, .8, 1)), .05)
    add(g.cap(j(H, "E", ya + .008), j(H, "C", yb), .064, .0215), .035)
    add(g.ell((H["C"][0] - .010, yb, H["C"][1] + .008), (.026, .019, .036)), .014); add(g.cap(j(H, "C", yb), j(H, "F", yb), .0205, .0148), .012)
    for L in (F, H):
        add(g.ell(j(L, "F", yb), (.0195, .0185, .021)), .010); x, z = L["F"]
        for dy in (-.0105, .0105):
            add(g.cap((x + .005, yb + dy * .7, z - .008), (x + .028, yb + dy, z - .046), .0125, .0135), .006)
            add(g.cap((x + .026, yb + dy, z - .052), (x + .050, yb + dy * .8, z - .070), .0150, .0085), .003)
        add(g.ell((x - .017, yb, z - .012), (.008, .013, .010)), .004)                              # dew claws
    # neck, deeper than it is wide
    n = [(x, 0, z) for x, z in NECK]
    add(g.cap((.27, 0, .765), n[1], .128, .088, (1, .74, 1)), .06)
    add(g.cap(n[1], n[2], .088, .067, (1, .78, 1)), .04); add(g.cap(n[2], hp(.012, -.010), .067, .056, (1, .82, 1)), .03)
    # head
    R = rot(-HEAD_REST)
    add(g.ell(hp(.052, .003), (.078, .053, .054), R), .02)
    add(g.cap(hp(.10, -.008), hp(.205, -.017), .0445, .0285, (1, .86, 1)), .025); add(g.cap(hp(.20, -.016), hp(.243, -.018), .0270, .0240), .015)
    add(g.cap(hp(.045, -.040, .018), hp(.215, -.034, .004), .029, .0135), .018)                    # jaw
    add(g.ell(hp(.090, .024, .040), (.027, .013, .015), R), .012)                                   # brow
    add(g.ell(hp(.250, -.012), (.017, .0185, .0165), R), .006)                                      # nose pad
    f = np.maximum(f, -np.maximum(g.ell(hp(.264, -.009, .0125), (.007, .0045, .005), R), -1))       # nostrils
    f = np.maximum(f, -g.ell(EYE, (.0165, .0085, .0130), R))                                        # eye sockets
    return g.mesh(f, 2)


def ear(side):
    """A cupped leaf, inside and outside, 17 cm long. -> verts, quads, tint."""
    nu, nv = 18, 11; u, v = np.meshgrid(np.linspace(0, 1, nu), np.linspace(-1, 1, nv), indexing="ij")
    w = .047 * np.sin(np.pi * np.clip(u * .93 + .07, 0, 1) ** .72) ** .72 * (1 - .12 * u)
    P = np.stack([.168 * u, v * w, 1.05 * w * v * v * (1 - .45 * u) - .012 * np.sin(np.pi * u)], -1).reshape(-1, 3)          # length, width, cup (opening up)
    q = np.array([(i * nv + k, i * nv + k + 1, (i + 1) * nv + k + 1, (i + 1) * nv + k) for i in range(nu - 1) for k in range(nv - 1)])
    rim = np.clip((np.abs(v.ravel()) - .72) / .28, 0, 1)[:, None]; tip = u.ravel()[:, None]
    ins = (1 - rim) * np.array([.50, .40, .34]) + rim * np.array([.10, .066, .045]); ins = ins * (1 - .55 * tip ** 2)
    out = np.array([.175, .105, .062]) * (1 - .5 * tip); V = np.concatenate([P, P - [0, 0, .0022]]); Q = np.concatenate([q, q[:, ::-1] + len(P)])
    ax = unit(-HU * .55 + HW * .75); X = np.array([ax[0], side * .68, ax[1]]); X /= np.linalg.norm(X)
    open_ = np.array([.62, side * .78, -.10]); Z = open_ - X * (open_ @ X); Z /= np.linalg.norm(Z); Y = np.cross(Z, X)
    base = np.array(hp(.010, .030, side * .034)); return V @ np.stack([X, Y, Z]) + base, Q, np.concatenate([ins, out]), base


def tail_mesh():
    """Flat and tapered: brown on top, white below and along the edges."""
    n, m = 14, 9; V, C = [], []; p = np.array([(x, 0, z) for x, z in TAIL])
    for s_ in np.linspace(0, 1, n):
        c = p[0] * (1 - s_) ** 2 + 2 * s_ * (1 - s_) * p[1] + s_ * s_ * p[2]; w = .042 * np.sin(np.pi * (.22 + .74 * s_)) ** .8 + .004
        for a in np.linspace(0, 2 * np.pi, m, endpoint=False):
            V.append(c + [-.016 * np.sin(a) * (1 - .5 * s_), w * np.cos(a), .004 * np.sin(a)])
            C.append((.20, .085, .036) if np.sin(a) > .35 else (.72, .69, .64))
    Q = [(i * m + k, i * m + (k + 1) % m, (i + 1) * m + (k + 1) % m, (i + 1) * m + k) for i in range(n - 1) for k in range(m)]
    return np.array(V), np.array(Q), np.array(C)


def normals(v, q):
    n = np.cross(v[q[:, 2]] - v[q[:, 0]], v[q[:, 3]] - v[q[:, 1]]); N = np.zeros_like(v)
    for k in range(4):
        for a in range(3): N[:, a] += np.bincount(q[:, k], n[:, a], len(v))
    return unit(N)


def coat(v, n):
    """Colour of the summer coat at each point of the skin (linear RGB)."""
    from numpy import clip
    st = lambda x, a, b: (lambda u: u * u * (3 - 2 * u))(clip((x - a) / (b - a), 0, 1))
    x, y, z = v[:, 0], np.abs(v[:, 1]), v[:, 2]; col = np.tile([.235, .094, .036], (len(v), 1))
    def lay(k, c): nonlocal col; k = np.asarray(k)[:, None]; col = col * (1 - k) + np.array(c) * k
    wob = .018 * np.sin(23 * x + 3) + .012 * np.sin(41 * x + 19 * z)
    lay(.55 * st(z + wob, .82, .93) * st(-x, -.45, -.30), (.120, .050, .023))                       # darker along the back
    lay(.55 * st(-z, -.72, -.56) * st(z, .44, .52), (.42, .205, .095))                              # paler flank
    legs = st(-z, -.50, -.40); lay(.75 * legs, (.330, .165, .078))
    under = st(-n[:, 2], .30, .72) * st(z + wob, .47, .53) * st(-x, -.42, -.30) * st(x, -.40, -.30); lay(under, (.74, .71, .66))
    inner = st(-n[:, 1] * np.sign(v[:, 1]), .25, .75) * (z < .66) * st(z, .30, .46); lay(.85 * inner * st(.09 - y, -.01, .03), (.68, .62, .54))
    lay(st(-x, .485, .530) * st(z, .56, .62) * st(.075 - y, 0, .03), (.74, .71, .66))              # white behind, beside the tail
    hoof = st(-z, -.050, -.040); lay(hoof, (.018, .015, .013))
    # neck underside and head, in the head's own axes
    d = np.stack([x, z], 1) - POLL; u, w = d @ HU, d @ HW; hd = st(u, -.01, .03) * (x > .75)
    lay(st(-n[:, 2], .2, .8) * st(x, .66, .74) * (1 - hd), (.62, .56, .48))                         # white throat
    lay(.30 * st(x, .45, .8) * (1 - hd), (.25, .135, .072))
    lay(hd * .8, (.235, .118, .058)); lay(hd * st(-w, .018, .034), (.60, .53, .45))
    lay(hd * st(w, -.012, .02) * st(u, .10, .165), (.062, .048, .040))                              # dark bridge of the nose
    lay(hd * st(u, .165, .20) * st(w, -.034, -.024), (.055, .044, .038)); lay(hd * st(u, .205, .215) * st(-u, -.232, -.226) * st(.022 - np.abs(w + .02), 0, .01) * .8, (.55, .50, .45))
    lay(hd * st(u, .236, .243) * st(w, -.034, -.028), (.010, .009, .009))
    e = np.linalg.norm(v * [1, 0, 1] + np.stack([0 * x, y, 0 * x], 1) - np.array(EYE), axis=1); lay(hd * st(-e, -.027, -.020) * .32, (.45, .35, .26)); lay(hd * st(-e, -.0185, -.0160), (.012, .010, .009))
    return col


class Doe:
    BONES = ["pelvis", "loin", "chest", "n1", "n2", "n3", "head", "earL", "earR", "tail1", "tail2"] + [f + b for f in ("FL", "FR", "HL", "HR") for b in "1234"]

    def __init__(s, strands=130000, seed=1, h=.005):
        r = np.random.default_rng(seed); v, q = sculpt(h); n = normals(v, q); C = coat(v, n)
        if (n * (v - [0, 0, .7]))[(np.abs(v[:, 0]) < .2) & (v[:, 2] > .6)].sum() < 0: q = q[:, ::-1]; n = -n; C = coat(v, n)
        s.rest_joints(); W = s.weights(v, q); parts = [(v, q, C, W)]
        for side, b in ((1, "earL"), (-1, "earR")):
            ev, eq, ec, _ = ear(side); parts.append((ev, eq, ec, s.hard(len(ev), b)))
        tv, tq, tc = tail_mesh(); k = np.clip((TAIL[0][1] - tv[:, 2]) / (TAIL[0][1] - TAIL[2][1]) * 2 - .5, 0, 1); tw = np.zeros((len(tv), len(s.BONES))); tw[:, 9], tw[:, 10] = 1 - k, k; parts.append((tv, tq, tc, tw))
        base = 0; V, Q, K, WW = [], [], [], []
        for a, b, c, w in parts: V.append(a); Q.append(b + base); K.append(c); WW.append(w); base += len(a)
        s.skin_v, s.skin_q, s.skin_c, s.skin_w = map(np.concatenate, (V, Q, K, WW)); N = normals(s.skin_v, s.skin_q); N[:len(n)] = n
        s._fur(r, strands, N, len(v)); s._eyes()

    def hard(s, n, bone): w = np.zeros((n, len(s.BONES))); w[:, s.BONES.index(bone)] = 1; return w

    def rest_joints(s):
        p = lambda q, y=0.0: np.array([q[0], y, q[1]]); J = s.J = {}
        J["pelvis"] = (p((-.20, .79)), p((-.50, .80))); J["loin"] = (p((-.20, .79)), p((.08, .78))); J["chest"] = (p((.08, .78)), p(NECK[0]))
        for i in range(3): J[f"n{i + 1}"] = (p(NECK[i]), p(NECK[i + 1]))
        J["head"] = (p(NECK[3]), np.array(hp(.25, -.012))); J["tail1"] = (p(TAIL[0]), p(TAIL[1])); J["tail2"] = (p(TAIL[1]), p(TAIL[2]))
        for sd, b in ((1, "earL"), (-1, "earR")): b0 = np.array(hp(.010, .030, sd * .034)); J[b] = (b0, b0 + [-.05, sd * .09, .12])
        for f in ("FL", "FR", "HL", "HR"):
            L = F if f[0] == "F" else H; sd = 1 if f[1] == "L" else -1; ya, yb = LAT[f[0]]
            q = [p(L["S"], sd * ya), p(L["E"], sd * ya), p(L["C"], sd * yb), p(L["F"], sd * yb), p(L["T"], sd * yb)]
            for i in range(4): J[f + str(i + 1)] = (q[i], q[i + 1])

    def weights(s, v, q):
        """Nearest bones, measured from the bone's own flesh, then diffused over the skin so joints bend softly."""
        fat = dict(pelvis=.13, loin=.16, chest=.17, n1=.10, n2=.075, n3=.06, head=.045); leg = dict(F=(.065, .03, .016, .015), H=(.10, .04, .018, .015)); D = []
        for b in s.BONES:
            a, c = s.J[b]; d = c - a; t = np.clip(((v - a) @ d) / (d @ d), 0, 1); r = np.linalg.norm(v - a - t[:, None] * d, axis=1)
            if b[:3] == "ear" or b[:4] == "tail": r += 9
            elif b in fat: r -= fat[b]
            else: r = r - leg[b[0]][int(b[2]) - 1] + np.where(v[:, 1] * (1 if b[1] == "L" else -1) < -.012, 9, 0)
            D.append(r)
        D = np.stack(D, 1); w = np.clip(1 - (D - D.min(1, keepdims=True)) / .035, 0, 1) ** 2; mid_ = np.clip((np.abs(v[:, 1]) - .035) / .045, 0, 1)
        for b in ('FL1', 'FR1', 'HL1', 'HR1'): w[:, s.BONES.index(b)] *= mid_                       # the brisket and belly stay with the trunk
        w[:, 2] += 1e-6; w /= w.sum(1, keepdims=True)
        e = np.concatenate([q[:, [0, 1]], q[:, [1, 2]], q[:, [2, 3]], q[:, [3, 0]]]); e = np.concatenate([e, e[:, ::-1]]); deg = np.bincount(e[:, 0], minlength=len(v))[:, None]
        import scipy.sparse as sp
        A = sp.csr_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), (len(v), len(v))).multiply(1 / np.maximum(deg, 1)).tocsr()
        z = v[:, 2]; keep = np.clip((z - .40) / .15, .0, 1)[:, None]; soft = w                       # trunk and neck: wide blends; thin legs: short ones
        for i in range(90): soft = A @ soft
        mid = w
        for i in range(8): mid = A @ mid
        w = mid * (1 - keep) + soft * keep; return w / w.sum(1, keepdims=True)

    def _fur(s, r, m, N, nbody):
        v, q = s.skin_v, s.skin_q; area = np.linalg.norm(np.cross(v[q[:, 2]] - v[q[:, 0]], v[q[:, 3]] - v[q[:, 1]]), axis=1); tail0 = len(v) - 14 * 9
        boost = np.where(q[:, 0] >= tail0, 7.0, 1.0) * np.where((q[:, 0] >= nbody) & (q[:, 0] < tail0), .5, 1); p = area * boost; f = r.choice(len(q), m, p=p / p.sum())
        a, b = r.random((2, m, 1)); w4 = np.concatenate([(1 - a) * (1 - b), a * (1 - b), a * b, (1 - a) * b], 1); mixq = lambda X: np.einsum("nk,nkj->nj", w4, X[q[f]])
        P, n, c, W = mixq(v), unit(mixq(N)), mixq(s.skin_c), mixq(s.skin_w); x, z = P[:, 0], P[:, 2]; tail = q[f][:, 0] >= tail0; ears = (q[f][:, 0] >= nbody) & ~tail
        flow = np.stack([-1 - 0 * x, 0 * x, -.55 - 0 * x], 1); legs = z < .50; flow[legs] = (-.15, 0, -1); d = np.stack([x, z], 1) - POLL; u = d @ HU; hd = (u > 0) & (x > .75) & ~ears
        flow[hd] = (-HU[0], 0, -HU[1]); flow[tail] = (-.12, 0, -1); flow[ears] = (-.3, 0, 1); flow[tail, 1] = np.sign(P[tail, 1]) * .45
        L = np.where(legs, .008, .023); L = np.where((c.mean(1) > .5) & ~legs, .030, L); L = np.where(hd, np.interp(u, [.03, .12, .2], [.012, .006, .003]), L); L = np.where(tail, .078, L); L = np.where(ears, .007, L); L = np.where(z < .05, 0, L)
        e = np.linalg.norm(np.stack([x, np.abs(P[:, 1]), z], 1) - np.array(EYE), axis=1); L = np.where((e < .023) | (hd & (u > .23)), 0, L); ok = L > 0
        P, n, c, W, L, flow = (k[ok] for k in (P, n, c, W, L, flow)); m = len(P); flow = flow + r.normal(0, .16, (m, 3)); t = unit(flow - n * (flow * n).sum(1, keepdims=True))
        L = L * r.uniform(.6, 1.25, m); bend = np.clip(1 - np.abs(P[:, 0] - .42) / .22, 0, 1) * np.clip((P[:, 2] - .74) / .08, 0, 1)      # stands up more where the neck folds
        dirn = unit(t + n * (r.uniform(.12, .42, m) + .35 * bend)[:, None]); sidev = unit(np.cross(dirn, n)) * (.0011 * r.uniform(.7, 1.3, (m, 1)))
        tip = P + dirn * L[:, None] - n * (.10 * L)[:, None]; s.fur_v = np.concatenate([P - sidev, P + sidev, tip]); i = np.arange(m); s.fur_f = np.stack([i, i + m, i + 2 * m], 1)
        c = c * r.uniform(.50, 1.45, (m, 1)); s.fur_c = np.concatenate([c * .85, c * .85, c * 1.12]); s.fur_w = np.concatenate([W] * 3)

    def _eyes(s):
        nu, nv = 12, 20; V, Q = [], []
        for sd in (1, -1):
            b = len(V); c = np.array(EYE) * [1, sd, 1] - [0, sd * .0065, 0]
            for i in range(nu + 1):
                for k in range(nv): a, o = np.pi * i / nu, 2 * np.pi * k / nv; V.append(c + .0148 * np.array([np.sin(a) * np.cos(o), np.sin(a) * np.sin(o), np.cos(a)]))
            Q += [(b + i * nv + k, b + i * nv + (k + 1) % nv, b + (i + 1) * nv + (k + 1) % nv, b + (i + 1) * nv + k) for i in range(nu) for k in range(nv)]
        s.eye_v, s.eye_f = np.array(V), np.array(Q); s.eye_w = s.hard(len(V), "head")

    # ---- posing -------------------------------------------------------------------------------------------------
    def leg(s, f, hip, target, fold, a1=None):
        """Bend one leg so its fetlock reaches target (body frame). -> rotations of its four bones."""
        L = F if f[0] == "F" else H; q = {k: np.array(L[k]) for k in L}; l1, l2, l3 = (np.linalg.norm(q[b] - q[a]) for a, b in (("S", "E"), ("E", "C"), ("C", "F")))
        ang = lambda a, b: np.arctan2(*(q[b] - q[a])[::-1]); r1, r2, r3 = ang("S", "E"), ang("E", "C"), ang("C", "F")
        d = target - hip; roll = np.arctan2(d[1], -d[2]) if -d[2] > .05 else 0.0; roll = np.clip(roll, -.5, .5); reach = .13 * np.tanh(d[0] / .30) if f[0] == 'F' else 0.0; T = np.array([d[0] - reach, -np.hypot(d[1], d[2]) if d[2] < 0 else d[2]])
        rest = q["F"] - q["S"]; sw = np.arctan2(T[0], -T[1]) - np.arctan2(rest[0], -rest[1]); short = np.clip(1 - np.linalg.norm(T) / np.linalg.norm(rest), 0, .6)
        want = r1 + (.55 * sw + (.9 if f[0] == "F" else 1.0) * short * (-1 if f[0] == "F" else 1)); cand = want + np.linspace(-1.25, 1.25, 3001)
        E = l1 * np.stack([np.cos(cand), np.sin(cand)], 1); D = np.linalg.norm(T - E, axis=1); cost = np.abs(cand - want) + 40 * np.clip(D - .985 * (l2 + l3), 0, None) + 40 * np.clip(abs(l2 - l3) + .05 - D, 0, None)
        if a1 is None: return cand[int(np.argmin(cost))]
        e = l1 * np.array([np.cos(a1), np.sin(a1)]); dd = max(min(np.linalg.norm(T - e), .9995 * (l2 + l3)), abs(l2 - l3) + .01); base = np.arctan2(*(T - e)[::-1]); k = np.arccos(np.clip((l2 * l2 + dd * dd - l3 * l3) / (2 * l2 * dd), -1, 1))
        a2 = base + k if f[0] == "F" else base - k; c = e + l2 * np.array([np.cos(a2), np.sin(a2)]); a3 = np.arctan2(*(T - c)[::-1]); R = rx(roll)
        hoof = -(a3 - r3) * .0 - fold * (1.25 if f[0] == "F" else 1.05)
        return R @ ry(-(a1 - r1)), R @ ry(-(a2 - r2)), R @ ry(-(a3 - r3)), R @ ry(-hoof - .55 * fold * ((a3 - r3 + np.pi) % (2 * np.pi) - np.pi))

    def plan(s, P, ground):
        """Solve the upper legs along the whole performance first, then smooth them: joints ease, they never snap."""
        s.tab_t = np.arange(0, P.t[-1], 1 / 96); rows = []
        for t in s.tab_t: u = {}; s.bones(P, t, ground, u); rows.append(u)
        k = np.exp(-.5 * (np.arange(-9, 10) / 2.6) ** 2); k /= k.sum(); s.tab = {f: np.convolve(np.pad(np.unwrap([r[f] for r in rows]), 9, mode="edge"), k, "valid") for f in ("FL", "FR", "HL", "HR")}

    def bones(s, P, t, ground, upper=None):
        """World rotation and translation of every bone at time t."""
        A = lambda a: P.at(a, t); J = s.J; pos = P.pos(t); g0 = ground(*pos); e = .35; h = A(P.head)
        slope = np.arctan2(ground(pos[0] + e * np.cos(h), pos[1] + e * np.sin(h)) - ground(pos[0] - e * np.cos(h), pos[1] - e * np.sin(h)), 2 * e)
        yaw = rz(h); B = yaw @ ry(-(A(P.pitch) + slope)) @ rx(A(P.roll)); piv = np.array([-.05, 0, .60]); org = np.array([pos[0], pos[1], g0 + A(P.z)]) + yaw @ piv
        out = {}
        def put(b, R, joint_world): out[b] = (R, joint_world - R @ J[b][0])
        w = lambda b, p: out[b][0] @ p + out[b][1]                                                   # rest point carried by bone b
        out["loin"] = (B, org - B @ piv); fx = A(P.flex)
        put("pelvis", B @ ry(-fx), w("loin", J["pelvis"][0])); put("chest", B @ ry(fx * .7), w("loin", J["chest"][0]))
        nk = [np.interp(t, P.t, P.neck[:, i]) for i in range(4)]; yw = A(P.yaw); prev = "chest"; Bc = yaw @ rx(A(P.roll))
        for i, (b, share) in enumerate((("n1", .22), ("n2", .52), ("n3", .80), ("head", 1.0))):
            r = NECK_REST[i] if i < 3 else HEAD_REST; put(b, Bc @ rz(yw * share) @ ry(-rad(nk[i] - r)), w(prev, J[b][0])); prev = b
        for i, b in enumerate(("earL", "earR")): sd = 1 - 2 * i; a = np.interp(t, P.t, P.ear[:, i]); put(b, out["head"][0] @ rz(sd * a * .7) @ ry(-.35 * a), w("head", J[b][0]))
        up = A(P.tail_up); sdw = A(P.tail_side); Rt = out["pelvis"][0] @ rz(sdw * up) @ rx(sdw * (1 - up) * .8) @ ry(-rad(8 - 150 * up) * -1 * -1); put("tail1", Rt, w("pelvis", J["tail1"][0])); put("tail2", Rt @ ry(rad(18 * up)) @ rx(.6 * sdw), w("tail1", J["tail2"][0]))
        for f in ("FL", "FR", "HL", "HR"):
            top = "chest" if f[0] == "F" else "pelvis"; hip = w(top, J[f + "1"][0]); x, y, z, fold = P.foot(f, t); R0 = B
            tgt = np.array([x, y, ground(x, y) + J[f + "4"][0][2] + z]); loc = R0.T @ (tgt - hip); prev = top
            if upper is not None: upper[f] = s.leg(f, np.zeros(3), loc, fold); continue
            Rs = s.leg(f, np.zeros(3), loc, fold, np.interp(t, s.tab_t, s.tab[f]))
            glide = R0 @ np.array([.13 * np.tanh(loc[0] / .30) if f[0] == 'F' else 0.0, 0, 0])      # the shoulder blade slides on the ribs
            for i, R in enumerate(Rs): b = f + str(i + 1); put(b, (R0 if i < 3 or fold > .02 else yaw) @ R, w(prev, J[b][0]) + (glide if i == 0 else 0)); prev = b
        return out

    def matrices(s, P, t, ground): o = s.bones(P, t, ground); return np.array([np.concatenate([o[b][0], o[b][1][:, None]], 1) for b in s.BONES])
    @staticmethod
    def deform(M, v, w): T = np.tensordot(w, M, 1); return np.einsum("nij,nj->ni", T[:, :, :3], v) + T[:, :, 3]
