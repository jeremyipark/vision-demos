"""Save Blender's own "AgX Medium High Contrast" as a lookup table, so post.py can grade without Blender. -> data/agx_lut.npy"""
import os
import bpy, cv2
import numpy as np
from build_config import HERE

N, LO, HI = 64, -14.0, 8.0                  # table points per channel; range covered, in stops

bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene
sc.view_settings.view_transform, sc.view_settings.look = "AgX", "AgX - Medium High Contrast"
v = (2.0 ** np.linspace(LO, HI, N)).astype(np.float32)
r, g, b = np.meshgrid(v, v, v, indexing="ij")
w, h = 512, N ** 3 // 512
rgba = np.stack([r, g, b, np.ones_like(r)], -1).reshape(h, w, 4)
img = bpy.data.images.new("lattice", w, h, alpha=True, float_buffer=True)
img.pixels.foreach_set(rgba[::-1].ravel())                      # Blender stores the bottom row first
s = sc.render.image_settings
s.file_format, s.color_mode, s.color_depth = "PNG", "RGB", "16"
tmp = str(HERE / "data" / "agx_lut.png")
img.save_render(tmp, scene=sc)
out = cv2.imread(tmp, cv2.IMREAD_UNCHANGED)[..., ::-1].astype(np.float32) / 65535
np.save(HERE / "data" / "agx_lut.npy", out.reshape(N, N, N, 3)); os.remove(tmp)
print("wrote data/agx_lut.npy")
