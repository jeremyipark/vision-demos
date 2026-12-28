"""Paths, settings and small helpers shared by the scripts. Everything generated goes to data/."""
import os
from pathlib import Path

import cv2

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
CLIP = HERE.parent / "data/laundry_robot.mp4"      # made by ../render.py --scene slow
MASKS, STEPS = DATA / "masks.npz", DATA / "actions.json"
GATEWAY = "https://gateway.vlm.run/v1/openai"

# action: RGB color in the timeline
ACTIONS = {
    "approach": (59, 130, 246), "grasp": (239, 68, 68), "fold": (168, 85, 247), "lift": (100, 116, 139),
    "move": (245, 158, 11), "place": (6, 182, 212), "release": (236, 72, 153), "retract": (34, 197, 94),
}
OTHER = (148, 163, 184)


def client():
    """The VLM Run Gateway, with VLMRUN_API_KEY from the environment or from a .env above this folder."""
    from openai import OpenAI
    key = os.getenv("VLMRUN_API_KEY")
    for d in HERE.parents:
        if key or not (d / ".env").is_file():
            continue
        for line in (d / ".env").read_text().splitlines():
            k, _, v = line.partition("=")
            if k.replace("export ", "").strip() == "VLMRUN_API_KEY":
                key = v.strip().strip("\"'")
    if not key:
        raise SystemExit("No VLMRUN_API_KEY: export it or put it in a .env above this folder")
    return OpenAI(base_url=GATEWAY, api_key=key, timeout=900, max_retries=2)


def cost(reply):
    return float((reply.usage.model_dump() if reply.usage else {}).get("cost") or 0)


def read(path, size=None):
    """-> frames (BGR), fps"""
    if not Path(path).is_file():
        raise SystemExit(f"{path} not found; render it with ../render.py first, or pass --video")
    cap, out = cv2.VideoCapture(str(path)), []
    fps = cap.get(cv2.CAP_PROP_FPS)
    while (r := cap.read())[0]:
        out.append(cv2.resize(r[1], size, interpolation=cv2.INTER_AREA) if size else r[1])
    return out, fps


def active_step(steps, t):
    """The step at time t (the last one from its start on)."""
    for s in steps:
        if s["start_s"] <= t < s["end_s"]:
            return s
    return steps[-1] if steps and t >= steps[-1]["start_s"] else None
