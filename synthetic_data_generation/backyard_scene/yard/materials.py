"""Every surface is a procedural node material: no image textures, nothing downloaded."""
import bpy


class Mat:
    def __init__(self, name):
        self.mat = bpy.data.materials.new(name); self.mat.use_nodes = True; self.nt = self.mat.node_tree; self.nt.nodes.clear(); self.out = self.nt.nodes.new("ShaderNodeOutputMaterial")

    def n(self, kind, inputs=None, out=0, **props):
        nd = self.nt.nodes.new("ShaderNode" + kind)
        for k, v in props.items(): setattr(nd, k, v)
        for k, v in (inputs or {}).items():
            s = nd.inputs[k]
            if isinstance(v, bpy.types.NodeSocket): self.nt.links.new(v, s)
            else: s.default_value = (*v, 1.0) if s.type == "RGBA" and len(v) == 3 else v
        return nd if out is None else nd.outputs[out]

    def obj(self): return self.n("TexCoord", out="Object")
    def world(self): return self.n("NewGeometry", out="Position")
    def uv(self): return self.n("TexCoord", out="UV")
    def random(self): return self.n("ObjectInfo", out="Random")
    def tint(self): return self.n("Attribute", attribute_name="tint", out=0)
    def math(self, op, a, b=0.0, c=0.0, clamp=False): return self.n("Math", {0: a, 1: b, 2: c}, operation=op, use_clamp=clamp)
    def noise(self, vec, scale, detail=4.0, rough=0.55, out=0): return self.n("TexNoise", {"Vector": vec, "Scale": scale, "Detail": detail, "Roughness": rough}, out=out)
    def ramp(self, x, a, b, lo=0.0, hi=1.0): return self.n("MapRange", {"Value": x, "From Min": a, "From Max": b, "To Min": lo, "To Max": hi}, interpolation_type="SMOOTHSTEP")
    def mix(self, f, a, b, blend="MIX"): return self.n("MixRGB", {0: f, 1: a, 2: b}, blend_type=blend)
    def hsv(self, c, h=.5, s=1.0, v=1.0): return self.n("HueSaturation", {"Hue": h, "Saturation": s, "Value": v, "Color": c})
    def scale(self, vec, s): return self.n("Mapping", {"Vector": vec, "Scale": s})
    def bump(self, h, strength, dist, normal=None):
        i = {"Height": h, "Strength": strength, "Distance": dist}
        if normal is not None: i["Normal"] = normal
        return self.n("Bump", i)
    def pbr(self, **k):
        names = dict(color="Base Color", metal="Metallic", rough="Roughness", normal="Normal", spec="Specular IOR Level", sheen="Sheen Weight", sheen_rough="Sheen Roughness", coat="Coat Weight")
        return self.n("BsdfPrincipled", {names[a]: v for a, v in k.items()})
    def done(self, shader): self.nt.links.new(shader, self.out.inputs[0]); return self.mat


def simple(name, color, rough=.7, vary=.0, scale=3, bump=0.0):
    m = Mat(name); p = m.obj(); c = color if not vary else m.mix(m.ramp(m.noise(p, scale, 5), .3, .7), tuple(x * (1 - vary) for x in color), tuple(x * (1 + vary) for x in color)); k = {}
    if bump: k["normal"] = m.bump(m.noise(p, scale * 12, 4), bump, .004)
    return m.done(m.pbr(color=c, rough=rough, **k))


def leaf(name, trans=.45, rough=.42, vary=.30, warm=1.55):
    """Thin leaves: sunlight comes through them, brighter and yellower than what they reflect."""
    m = Mat(name); r = m.random(); c = m.hsv(m.tint(), m.n("MapRange", {"Value": r, "To Min": .487, "To Max": .510}), 1.0, m.n("MapRange", {"Value": m.math("FRACT", m.math("MULTIPLY", r, 7.7)), "To Min": 1 - vary, "To Max": 1 + vary * .8}))
    back = m.n("NewGeometry", out="Backfacing"); face = m.mix(m.math("MULTIPLY", back, .35), c, m.hsv(c, .5, .75, 1.25))
    return m.done(m.n("MixShader", {0: trans, 1: m.pbr(color=face, rough=rough, spec=.4), 2: m.n("BsdfTranslucent", {"Color": m.hsv(c, .488, 1.08, warm)})}))


def grass():
    """Fescue. Tone drifts across the lawn in patches, as real lawns do; blades glow when the sun is behind them."""
    m = Mat("grass"); w = m.world(); big, mid = m.noise(w, .22, 4), m.noise(w, 1.7, 4)
    c = m.hsv(m.tint(), m.ramp(big, .32, .68, .512, .487), m.ramp(mid, .3, .7, 1.06, .92), m.math("MULTIPLY", m.ramp(big, .3, .7, .84, 1.16), m.ramp(mid, .3, .7, .84, 1.14)))
    return m.done(m.n("MixShader", {0: .42, 1: m.pbr(color=c, rough=.48, spec=.35), 2: m.n("BsdfTranslucent", {"Color": m.hsv(c, .492, 1.08, 1.5)})}))


def soil(edge_y):
    """Thatch under the lawn; leaf litter and pine straw under the trees."""
    m = Mat("ground"); w = m.world(); y = m.n("SeparateXYZ", {0: w}, out=1); n = m.noise(w, 14, 6, .65)
    lawn = m.mix(m.ramp(n, .35, .65), (.022, .028, .010), (.060, .064, .022)); straw = m.noise(m.scale(w, (9, 45, 9)), 1.0, 5, .7)
    wood = m.mix(m.ramp(straw, .35, .68), (.050, .026, .013), (.215, .118, .060)); wood = m.mix(m.ramp(m.noise(w, .8, 5), .45, .62, 0, .6), wood, (.055, .062, .022))
    k = m.ramp(m.math("ADD", y, m.math("MULTIPLY", m.math("SUBTRACT", m.noise(w, .35, 4), .5), 5.0)), edge_y - .6, edge_y + .9)
    return m.done(m.pbr(color=m.mix(k, lawn, wood), rough=.92, spec=.2, normal=m.bump(m.math("ADD", n, straw), .8, .03)))


def bark(kind):
    """oak: grey, long furrows. pine: loblolly, big flat orange-brown plates. smooth: young trunks, crape myrtle."""
    m = Mat("bark " + kind); uv = m.uv(); p = m.obj()
    if kind == "smooth": n = m.noise(p, 9, 5); return m.done(m.pbr(color=m.mix(m.ramp(n, .4, .62), (.115, .078, .050), (.300, .225, .160)), rough=.7, normal=m.bump(n, .3, .004)))
    sc = (13.0, 2.4, 1) if kind == "oak" else (7.0, 5.0, 1); q = m.n("VectorMath", {0: m.scale(uv, sc), 1: m.n("VectorMath", {0: m.noise(p, 3.5, 4, out=1), "Scale": .9}, operation="SCALE")}, operation="ADD")
    d = m.n("TexVoronoi", {"Vector": q, "Scale": 1.0}, feature="DISTANCE_TO_EDGE"); cr = m.ramp(d, .0, .26 if kind == "oak" else .16); cr = cr if kind == "oak" else m.math("MULTIPLY", cr, m.ramp(m.n("TexVoronoi", {"Vector": m.scale(q, (2.1, 2.6, 1)), "Scale": 1.0}, feature="DISTANCE_TO_EDGE"), .0, .10, .55, 1)); f = m.noise(m.scale(p, (22, 22, 7)), 1.0, 6, .65)
    lo, a, b = ((.050, .041, .033), (.110, .092, .074), (.205, .180, .150)) if kind == "oak" else ((.050, .031, .022), (.125, .078, .055), (.250, .172, .128))
    c = m.mix(cr, lo, m.mix(m.ramp(f, .32, .68), a, b)); moss = m.math("MULTIPLY", m.ramp(m.noise(p, 1.6, 5), .52, .68), .35); c = m.mix(moss, c, (.090, .110, .045))
    h = m.math("ADD", cr, m.math("MULTIPLY", f, .4)); return m.done(m.pbr(color=c, rough=.88, spec=.25, normal=m.bump(h, 1.0, .028)))


def timber(name, a, b):
    """Weathered boards and rails."""
    m = Mat(name); p = m.obj(); g = m.noise(m.scale(p, (3, 40, 40)), 1.0, 6, .7); r = m.random()
    return m.done(m.pbr(color=m.hsv(m.mix(m.ramp(g, .3, .7), a, b), .5, 1, m.n("MapRange", {"Value": r, "To Min": .8, "To Max": 1.2})), rough=.8, normal=m.bump(g, .6, .006)))


def coat():
    m = Mat("deer skin"); n = m.noise(m.obj(), 160, 3); return m.done(m.pbr(color=m.mix(1.0, m.tint(), m.mix(n, (.62, .62, .62), (1.15, 1.15, 1.15)), "MULTIPLY"), rough=.62, spec=.3))


def fur():
    m = Mat("deer fur"); c = m.tint(); return m.done(m.n("MixShader", {0: .12, 1: m.pbr(color=c, rough=.50, spec=.35), 2: m.n("BsdfTranslucent", {"Color": c})}))


def eye(): m = Mat("deer eye"); return m.done(m.pbr(color=(.006, .004, .003), rough=.06, spec=.6, coat=1.0))
