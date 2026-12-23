"""Read scene.json, with optional path=value overrides. No Blender import."""
import json, pathlib

HERE = pathlib.Path(__file__).parent


def load_config(argv=()):
    cfg = json.load(open(HERE / "scene.json"))
    for a in argv:
        path, val = a.split("=", 1); node = cfg; *keys, k = path.split(".")
        for q in keys: node = node[q]
        assert k in node, f"no setting called {path}"; node[k] = json.loads(val)
    return cfg
