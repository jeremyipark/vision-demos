"""Every surface is a procedural node material: no image textures, nothing downloaded."""
import bpy


class Mat:
    def __init__(self, name):
        self.mat = bpy.data.materials.new(name)
        self.mat.use_nodes = True
        self.nt = self.mat.node_tree
        self.nt.nodes.clear()
        self.out = self.nt.nodes.new("ShaderNodeOutputMaterial")

    def n(self, kind, inputs=None, out=0, **props):
        nd = self.nt.nodes.new("ShaderNode" + kind)
        for k, v in props.items():
            setattr(nd, k, v)
        for k, v in (inputs or {}).items():
            s = nd.inputs[k]
            if isinstance(v, bpy.types.NodeSocket):
                self.nt.links.new(v, s)
            else:
                if s.type == "RGBA" and len(v) == 3:
                    v = (*v, 1.0)
                s.default_value = v
        return nd if out is None else nd.outputs[out]

    # shorthands
    def obj(self): return self.n("TexCoord", out="Object")
    def math(self, op, a, b=0.0, c=0.0, clamp=False):
        return self.n("Math", {0: a, 1: b, 2: c}, operation=op, use_clamp=clamp)
    def noise(self, vec, scale, detail=4.0, rough=0.55, out=0):
        return self.n("TexNoise", {"Vector": vec, "Scale": scale, "Detail": detail, "Roughness": rough}, out=out)
    def ramp(self, x, a, b, lo=0.0, hi=1.0):
        return self.n("MapRange", {"Value": x, "From Min": a, "From Max": b, "To Min": lo, "To Max": hi},
                      interpolation_type="SMOOTHSTEP")
    def mix(self, f, a, b, blend="MIX"):
        return self.n("MixRGB", {0: f, 1: a, 2: b}, blend_type=blend)
    def bump(self, h, strength, dist, normal=None):
        i = {"Height": h, "Strength": strength, "Distance": dist}
        if normal is not None: i["Normal"] = normal
        return self.n("Bump", i)
    def scale(self, vec, s):
        return self.n("Mapping", {"Vector": vec, "Scale": s})
    def pbr(self, **k):
        names = dict(color="Base Color", metal="Metallic", rough="Roughness", normal="Normal", coat="Coat Weight",
                     coat_rough="Coat Roughness", emit="Emission Color", emit_s="Emission Strength", alpha="Alpha",
                     spec="Specular IOR Level", ior="IOR", trans="Transmission Weight")
        return self.n("BsdfPrincipled", {names[a]: v for a, v in k.items()})
    def done(self, shader):
        kind = SNOWY.get(self.mat.name.split(".")[0]) if SNOW else None
        if kind: shader = self.snow(shader, kind)
        self.nt.links.new(shader, self.out.inputs[0])
        return self.mat


    def snow(self, under, kind):
        """Snow lies on upward faces on the street side of the shop windows; traffic wears it down to slush."""
        p = self.obj(); s = self.n("SeparateXYZ", {0: p}, out=None); y = self.math("ABSOLUTE", s.outputs[1])
        up = self.ramp(self.n("SeparateXYZ", {0: self.n("NewGeometry", out="True Normal")}, out=2), .35, .75)
        n = self.math("ADD", self.math("MULTIPLY", self.noise(p, 1.1, 6, .6), .7), self.math("MULTIPLY", self.noise(p, 9, 4), .3))
        if kind == "road":
            d = self.math("ABSOLUTE", self.math("SUBTRACT", self.math("ABSOLUTE", self.math("SUBTRACT", y, 1.95)), .76))
            rut = self.ramp(d, .16, .46)                       # two wheel tracks per lane
            churn = self.math("ADD", n, self.math("MULTIPLY", self.math("SUBTRACT", self.noise(p, 3.2, 7, .7), .5), .75))
            edge = self.ramp(y, 2.6, 4.2, 0, .22)               # cleaner snow toward the kerb
            cover = self.ramp(self.math("ADD", self.math("ADD", self.math("MULTIPLY", churn, .85), self.math("MULTIPLY", rut, .27)), edge), .56, .82)
            grey = self.ramp(self.math("ADD", self.noise(self.scale(p, (.4, 1.6, 1)), 2.2, 6, .65), edge), .40, .72)
            tone = self.mix(self.math("MULTIPLY", grey, rut), (.27, .265, .26), (.72, .74, .78))
        else:
            cover = self.ramp(self.math("ADD", n, .22 if kind == "ledge" else .0), .30 if kind == "ledge" else .36, .52); tone = (.78, .80, .84)
            if kind == "ledge": cover = self.math("MULTIPLY", cover, self.math("LESS_THAN", y, 9.25))
        h = self.math("ADD", self.math("MULTIPLY", cover, 1.0), self.math("MULTIPLY", self.noise(p, 22, 5), .25))
        white = self.pbr(color=tone, rough=.65, normal=self.bump(h, .6, .03))
        return self.n("MixShader", {0: self.math("MULTIPLY", up, cover), 1: under, 2: white})


SNOW = False
SNOWY = {"asphalt": "road", "road paint": "road", "yellow road paint": "road", "sidewalk": "walk", "kerb": "walk", "soil": "walk", "trim pale": "ledge", "trim dark": "ledge",
         "fire escape iron": "ledge", "painted": "ledge", "painted steel": "ledge", "bark": "ledge", "rubbish bag": "ledge", "cast iron": "road"}


def simple(name, color, rough=0.5, metal=0.0, coat=0.0, bump=0.0, scale=40, vary=0.0):
    m = Mat(name); p = m.obj()
    c = color
    kw = {}
    if vary:
        c = m.mix(m.ramp(m.noise(p, 1.3, 6), 0.3, 0.7), tuple(x * (1 - vary) for x in color), tuple(min(1, x * (1 + vary)) for x in color))
    if bump:
        kw["normal"] = m.bump(m.noise(p, scale, 5), bump, 0.01)
    return m.done(m.pbr(color=c, rough=rough, metal=metal, coat=coat, coat_rough=0.05, **kw))


def emission(name, color, strength):
    m = Mat(name)
    return m.done(m.n("Emission", {"Color": color, "Strength": strength}))


def sign_letters(name, color, light):
    """Painted acrylic letters: ordinary paint in daylight, softly lit from inside after dark (light = 0 turns them off)."""
    m = Mat(name)
    return m.done(m.pbr(color=color, rough=.5, emit=color, emit_s=light))


def asphalt(wet):
    m = Mat("asphalt"); p = m.obj()
    agg = m.noise(p, 90, 3, 0.7)                       # stone aggregate
    big = m.noise(p, 0.35, 5, 0.6)
    blot = m.noise(m.scale(p, (0.35, 1.3, 1)), 1.6, 6, 0.65)      # stains drawn out along the road
    col = m.mix(m.ramp(blot, 0.35, 0.7), (0.030, 0.030, 0.032), (0.072, 0.070, 0.068))
    col = m.mix(m.ramp(agg, 0.55, 0.75, 0, 0.5), col, (0.16, 0.155, 0.15))
    # cracks: edges of a warped voronoi, only in some areas; sealed with tar
    warp = m.n("VectorMath", {0: p, 1: m.n("VectorMath", {0: m.noise(p, 1.2, 4, out=1), "Scale": 0.9}, operation="SCALE")}, operation="ADD")
    vor = m.n("TexVoronoi", {"Vector": warp, "Scale": 0.33}, feature="DISTANCE_TO_EDGE")
    crack = m.math("MULTIPLY", m.ramp(vor, 0.0, 0.009, 1, 0), m.ramp(big, 0.42, 0.56))
    col = m.mix(crack, col, (0.008, 0.008, 0.009))
    # utility patch: darker, newer rectangle
    s = m.n("SeparateXYZ", {0: p}, out=None)
    px = m.math("LESS_THAN", m.math("ABSOLUTE", m.math("SUBTRACT", s.outputs[0], 3.6)), 2.6)
    py = m.math("LESS_THAN", m.math("ABSOLUTE", m.math("SUBTRACT", s.outputs[1], 1.7)), 0.8)
    patch = m.math("MULTIPLY", px, py)
    col = m.mix(m.math("MULTIPLY", patch, 0.7), col, (0.022, 0.022, 0.024))
    # water: pools in low noise, wheel tracks and along the gutters
    ay = m.math("ABSOLUTE", s.outputs[1])
    gutter = m.ramp(ay, 3.9, 5.4, 0, 0.16)
    track = m.math("MULTIPLY", m.n("TexWave", {"Vector": m.scale(p, (0, 1, 0)), "Scale": 0.18, "Distortion": 0.0}, bands_direction="Y"), 0.05)
    low = m.math("ADD", m.math("ADD", m.noise(m.scale(p, (0.55, 1, 1)), 0.55, 6, 0.55), gutter), track)
    th = 0.79 - 0.345 * wet
    low = m.math("ADD", low, m.math("MULTIPLY", m.math("SUBTRACT", m.noise(p, 9, 5, 0.7), 0.5), 0.10))
    pool = m.ramp(low, th, th + 0.13) if wet > 0 else 0.0
    damp = 0.35 + 0.65 * min(1, wet * 1.2)
    col = m.mix(damp * 0.55 if wet else 0.0, col, m.mix(1.0, col, (0.30, 0.30, 0.32), "MULTIPLY"))
    sheen = m.math("MULTIPLY", m.ramp(blot, 0.3, 0.7), 0.16)
    dry_r = m.math("ADD", sheen, m.ramp(agg, 0.3, 0.7, 0.74 - 0.62 * wet, 0.88 - 0.56 * wet))
    rough = m.math("ADD", m.math("MULTIPLY", dry_r, m.math("SUBTRACT", 1.0, pool)), 0.035)
    h = m.math("SUBTRACT", m.math("MULTIPLY", agg, 0.5), m.math("MULTIPLY", crack, 0.8))
    h = m.math("MULTIPLY", h, m.math("SUBTRACT", 1.0, m.math("MULTIPLY", pool, 0.985)))
    nrm = m.bump(h, 0.55, 0.012)
    ripple = m.bump(m.noise(p, 3.0, 2), 0.05, 0.01, nrm)
    return m.done(m.pbr(color=col, rough=rough, normal=ripple, spec=0.5))


def paint_marking(color=(0.62, 0.62, 0.58), name="road paint"):
    m = Mat(name); p = m.obj()
    wear = m.math("ADD", m.math("MULTIPLY", m.noise(p, 45, 3, 0.7), 0.6), m.math("MULTIPLY", m.noise(p, 1.6, 5), 0.55))
    a = m.ramp(wear, 0.47, 0.60, 1, 0)
    return m.done(m.pbr(color=m.mix(m.ramp(m.noise(p, 3, 5), 0.3, 0.7), tuple(c * 0.55 for c in color), color), rough=0.35, alpha=m.math("MULTIPLY", a, 0.92)))


def sidewalk(wet):
    m = Mat("sidewalk"); p = m.obj()
    br = m.n("TexBrick", {"Vector": p, "Scale": 1.0, "Mortar Size": 0.012, "Mortar Smooth": 0.3, "Brick Width": 1.5, "Row Height": 1.5,
                          "Color1": (0.0, 0.0, 0.0), "Color2": (1, 1, 1), "Mortar": (0.5, 0.5, 0.5)}, out=None, offset=0.0)
    col = m.mix(br.outputs[0], (0.17, 0.165, 0.155), (0.25, 0.24, 0.225))
    col = m.mix(m.ramp(m.noise(p, 1.1, 7, 0.65), 0.35, 0.72), col, (0.10, 0.098, 0.093))
    spots = m.n("TexVoronoi", {"Vector": p, "Scale": 3.2, "Randomness": 1.0})
    col = m.mix(m.ramp(spots, 0.035, 0.05, 0.75, 0), col, (0.025, 0.025, 0.025))    # old gum
    col = m.mix(br.outputs[1], col, (0.03, 0.03, 0.03))
    pool = m.ramp(m.noise(p, 0.7, 6), 0.64 - 0.14 * wet, 0.80 - 0.14 * wet) if wet else 0.0
    col = m.mix(0.5 * wet, col, m.mix(1.0, col, (0.35, 0.35, 0.36), "MULTIPLY"))
    fine = m.noise(p, 130, 2)
    rough = m.math("ADD", 0.07, m.math("MULTIPLY", 0.78 - 0.42 * wet, m.math("SUBTRACT", 1.0, pool)))
    h = m.math("SUBTRACT", m.math("MULTIPLY", fine, 0.12), br.outputs[1])
    return m.done(m.pbr(color=col, rough=rough, normal=m.bump(h, 0.5, 0.012)))


def wall_uv(m):
    """(along the wall, height): works for walls facing any axis."""
    s = m.n("SeparateXYZ", {0: m.obj()}, out=None)
    return m.n("CombineXYZ", {0: m.math("ADD", s.outputs[0], s.outputs[1]), 1: s.outputs[2]}), s


def brick(name, a, b, mortar=(0.20, 0.185, 0.165)):
    m = Mat(name); uv, s = wall_uv(m); p = m.obj()
    br = m.n("TexBrick", {"Vector": uv, "Scale": 1.0, "Mortar Size": 0.007, "Mortar Smooth": 0.25, "Bias": -0.1, "Brick Width": 0.215,
                          "Row Height": 0.075, "Color1": a, "Color2": b, "Mortar": mortar}, out=None)
    dirt = m.ramp(m.noise(m.scale(p, (1, 1, 0.25)), 0.9, 7, 0.65), 0.35, 0.75)      # vertical streaks
    col = m.mix(m.math("MULTIPLY", dirt, 0.55), br.outputs[0], (0.035, 0.03, 0.028))
    col = m.mix(m.ramp(m.noise(p, 24, 3), 0.3, 0.8, 0, 0.3), col, tuple(x * 1.5 for x in a))
    h = m.math("SUBTRACT", m.math("MULTIPLY", m.noise(p, 60, 4), 0.35), br.outputs[1])
    return m.done(m.pbr(color=col, rough=0.82, normal=m.bump(h, 0.7, 0.012)))


def stone(name, c, joints=True):
    m = Mat(name); uv, s = wall_uv(m); p = m.obj()
    streak = m.ramp(m.noise(m.scale(p, (1, 1, 0.18)), 1.4, 7, 0.65), 0.35, 0.75)
    col = m.mix(m.math("MULTIPLY", streak, 0.6), c, tuple(x * 0.35 for x in c))
    h = m.math("MULTIPLY", m.noise(p, 35, 5), 0.3)
    if joints:
        br = m.n("TexBrick", {"Vector": uv, "Scale": 1.0, "Mortar Size": 0.006, "Brick Width": 0.9, "Row Height": 0.42, "Color1": (0.8,) * 3,
                              "Color2": (1, 1, 1), "Mortar": (0.3,) * 3}, out=None)
        col = m.mix(1.0, col, br.outputs[0], "MULTIPLY")
        h = m.math("SUBTRACT", h, br.outputs[1])
    return m.done(m.pbr(color=col, rough=0.75, normal=m.bump(h, 0.5, 0.012)))


def window_glass(name="window glass", tint=0.86, wavy=0.02):
    """Reflect by Fresnel, otherwise see straight through: no refraction, so no noise."""
    m = Mat(name); p = m.obj()
    nrm = m.bump(m.noise(p, 0.9, 1), wavy, 0.4)
    f = m.math("ADD", m.n("Fresnel", {"IOR": 1.55, "Normal": nrm}), 0.05, clamp=True)
    gl = m.n("BsdfAnisotropic", {"Color": (1, 1, 1), "Roughness": 0.02, "Normal": nrm})
    tr = m.n("BsdfTransparent", {"Color": (tint, tint, tint * 1.01)})
    return m.done(m.n("MixShader", {0: f, 1: tr, 2: gl}))


def interior():
    """What is behind an upstairs window. Vertex colour = light in the room (black = off)."""
    m = Mat("room behind window"); p = m.obj()
    t = m.n("Attribute", attribute_name="tint", out=0)
    s = m.n("SeparateXYZ", {0: p}, out=None)
    folds = m.n("TexWave", {"Vector": m.scale(p, (1, 1, 0.02)), "Scale": 3.5, "Distortion": 2.5, "Detail": 2.0}, bands_direction="X")
    blotch = m.ramp(m.noise(p, 1.4, 3), 0.3, 0.7, 0.35, 1.1)
    e = m.mix(1.0, t, m.mix(m.math("MULTIPLY", folds, 0.45), (1, 1, 1), (0.35, 0.33, 0.3)), "MULTIPLY")
    e = m.mix(1.0, e, m.n("CombineColor", {0: blotch, 1: blotch, 2: blotch}), "MULTIPLY")
    dark = m.pbr(color=(0.05, 0.05, 0.055), rough=0.9)
    return m.done(m.n("AddShader", {0: dark, 1: m.n("Emission", {"Color": e, "Strength": 1.0})}))


def tinted(name="painted", rough=0.45, metal=0.0, emit=0.0):
    """Colour comes from the builder's per-face tint."""
    m = Mat(name)
    t = m.n("Attribute", attribute_name="tint", out=0)
    return m.done(m.pbr(color=t, rough=rough, metal=metal, emit=t, emit_s=emit))


def leaves():
    m = Mat("leaves")
    t = m.n("Attribute", attribute_name="tint", out=0)
    a = m.pbr(color=t, rough=0.45)
    b = m.n("BsdfTranslucent", {"Color": t})
    return m.done(m.n("MixShader", {0: 0.35, 1: a, 2: b}))


def haze_card(color, density):
    m = Mat("haze"); p = m.obj()
    s = m.n("SeparateXYZ", {0: p}, out=None)
    a = m.math("MULTIPLY", m.ramp(s.outputs[2], 0, 45, density, density * 0.35), m.ramp(m.noise(p, 0.06, 3), 0.2, 0.8, 0.75, 1.1))
    lp = m.n("LightPath", out=0)       # camera rays only
    a = m.math("MULTIPLY", a, lp)
    return m.done(m.n("MixShader", {0: a, 1: m.n("BsdfTransparent"), 2: m.n("Emission", {"Color": color, "Strength": 1.0})}))
