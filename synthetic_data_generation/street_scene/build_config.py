"""Read scene.json, with optional path=value overrides. No Blender import."""
import json, pathlib

HERE = pathlib.Path(__file__).parent
EV = {"dusk": .45, "night": .85, "snow": .10, "day": .25}      # exposure per time of day, in stops; scene.json "exposure" adds to it


def load_config(argv=()):
    cfg = json.load(open(HERE / "scene.json"))
    argv = list(argv)
    for a in [a for a in argv if a.startswith("traffic=")]:
        cfg["traffic"] = a.split("=", 1)[1]; argv.remove(a)
    cfg.update(json.load(open(HERE / "traffic" / f"{cfg['traffic']}.json")))          # seconds, vehicles
    for a in argv:
        path, val = a.split("=", 1)
        try: val = json.loads(val)
        except json.JSONDecodeError: pass
        node = cfg; keys = path.split(".")
        for k in keys[:-1]:
            node = node[int(k)] if isinstance(node, list) else node[k]
        k = keys[-1]
        assert isinstance(node, list) or k in node, f"no setting called {path}"
        node[int(k) if isinstance(node, list) else k] = val
    return cfg


def load_scenes():
    return json.load(open(HERE / "scenes.json"))


def scene_overrides(name):
    s = next(s for s in load_scenes()["scenes"] if s["name"] == name)
    return [f"{k}={json.dumps(v)}" for k, v in s["set"].items()]
