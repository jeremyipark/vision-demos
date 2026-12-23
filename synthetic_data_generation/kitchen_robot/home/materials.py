"""Surfaces, all drawn in code: small numpy images for patterns, shader noise for fine texture."""
import pathlib
import bpy, cv2
import numpy as np

TEX = pathlib.Path(__file__).parents[1] / "data" / "textures"
rng = np.random.default_rng(7)


def noise(n, cells, octaves=4, ay=1.0):
    """Tiling fractal noise in 0..1; ay < 1 stretches it along the image height."""
    out = np.zeros((n, n), np.float32); amp = 1
    for o in range(octaves):
        c = cells * 2 ** o; g = rng.random((max(1, int(c * ay)), c), np.float32); g = np.pad(g, 2, mode="wrap"); k = n / c; ky = n / (g.shape[0] - 4)
        big = cv2.resize(g, None, fx=k, fy=ky, interpolation=cv2.INTER_CUBIC); out += amp * big[round(2 * ky):round(2 * ky) + n, round(2 * k):round(2 * k) + n]; amp *= .5
    return (out - out.min()) / (out.max() - out.min())


def srgb(c): c = np.clip(c, 0, 1); return np.where(c < .0031308, c * 12.92, 1.055 * c ** (1 / 2.4) - .055)
def save(name, img): TEX.mkdir(parents=True, exist_ok=True); p = TEX / (name + ".png"); cv2.imwrite(str(p), (srgb(img)[..., ::-1] * 255).astype(np.uint8)); return str(p)


def mat(name, color=(.5, .5, .5), rough=.5, metal=0.0, tex=None, size=(1.0, 1.0), coat=0.0, emit=0.0, sheen=0.0, bump=None, glass=0.0, sss=0.0):
    """bump = (noise scale, strength, distance)."""
    m = bpy.data.materials.new(name); m.use_nodes = True; nt = m.node_tree; b = nt.nodes["Principled BSDF"]; L = nt.links.new
    for k, v in {"Base Color": (*color, 1), "Roughness": rough, "Metallic": metal, "Coat Weight": coat, "Coat Roughness": .08, "Sheen Weight": sheen, "Transmission Weight": glass, "Subsurface Weight": sss, "Subsurface Scale": .01}.items(): b.inputs[k].default_value = v
    if emit: b.inputs["Emission Color"].default_value = (*color, 1); b.inputs["Emission Strength"].default_value = emit
    if tex:
        uv = nt.nodes.new("ShaderNodeUVMap"); uv.uv_map = "UVMap"; mp = nt.nodes.new("ShaderNodeMapping"); L(uv.outputs[0], mp.inputs[0]); mp.inputs["Scale"].default_value = (1 / size[0], 1 / size[1], 1)
        im = nt.nodes.new("ShaderNodeTexImage"); im.image = bpy.data.images.load(tex, check_existing=True); L(mp.outputs[0], im.inputs[0]); L(im.outputs[0], b.inputs["Base Color"])
    if bump:
        t = nt.nodes.new("ShaderNodeTexNoise"); t.inputs["Scale"].default_value = bump[0]; t.inputs["Detail"].default_value = 3; c = nt.nodes.new("ShaderNodeUVMap" if sheen else "ShaderNodeTexCoord")
        if sheen: c.uv_map = "UVMap"; L(c.outputs[0], t.inputs["Vector"])
        else: L(c.outputs["Object"], t.inputs["Vector"])
        u = nt.nodes.new("ShaderNodeBump"); u.inputs["Strength"].default_value = bump[1]; u.inputs["Distance"].default_value = bump[2]; L(t.outputs[0], u.inputs["Height"]); L(u.outputs[0], b.inputs["Normal"])
    return m


def boards(name, light, dark, rows, joints, seam=.0, rough=.4, size=(1.2, 1.2), coat=0.0, spread=.5):
    """Wood strips running along u: butcher block (many short strips) or floor planks."""
    n = 2048; y, x = np.mgrid[0:n, 0:n] / n; r = np.floor(y * rows).astype(int); off = rng.random(rows)[r]; k = np.floor((x + off) * joints).astype(int) % joints; tone = rng.random((rows, joints))[r, k]
    grain = noise(n, 4, 6, ay=24); big = noise(n, 3, 3, ay=4); t = np.clip(spread * tone + .45 * (grain - .3) + .2 * big, 0, 1)[..., None]; c = np.array(light) * (1 - t) + np.array(dark) * t
    e = np.minimum((y * rows) % 1, 1 - (y * rows) % 1) / rows; f = ((x + off) * joints) % 1; e2 = np.minimum(f, 1 - f) / joints; line = np.clip(1 - np.minimum(e, e2) / .0010, 0, 1)[..., None]
    return mat(name, light, rough, tex=save(name, c * (1 - seam * line)), size=size, coat=coat)


def tiles(name, color, grout, nx=4, ny=8, size=(.8, .8)):
    """Glazed tiles in running bond, each a slightly different tone."""
    n = 1024; y, x = np.mgrid[0:n, 0:n] / n; r = np.floor(y * ny).astype(int); xs = x * nx + (r % 2) * .5; k = np.floor(xs).astype(int) % nx; tone = rng.random((ny, nx))[r, k]
    d = np.minimum(np.minimum(xs % 1, 1 - xs % 1) / nx * size[0], np.minimum((y * ny) % 1, 1 - (y * ny) % 1) / ny * size[1]); g = np.clip(1.6 - d / .0016, 0, 1)[..., None]
    c = np.array(color) * (.82 + .30 * tone + .10 * (noise(n, 8, 3) - .5))[..., None]; return mat(name, color, .16, tex=save(name, c * (1 - g) + np.array(grout) * g), size=size, bump=(9, .25, .004))


def terry(name, color, stripes=None, length=.66):
    """Towel cloth; stripes are cream bands near both ends (u runs along the length, in metres)."""
    n = 1024; c = np.array(color) * (.86 + .28 * noise(n, 160, 2))[..., None]
    if stripes is not None:
        u = np.arange(n) / n * length; e = np.minimum(u, length - u); band = ((e > .055) & (e < .085)) | ((e > .097) & (e < .104)) | ((e > .036) & (e < .043)); c = np.where(band[None, :, None], np.array(stripes) * (.9 + .2 * noise(n, 160, 2))[..., None], c)
    return mat(name, color, .95, tex=save(name, c), size=(length, length), sheen=.25, bump=(420, .55, .0035))
