"""Label the robot's actions with Qwen 4, from every frame of the clip.

  python label.py                       # -> data/actions.json (needs VLMRUN_API_KEY)

The gateway takes at most 64 images a request, so the clip goes in overlapping windows: 48 consecutive frames plus
16 frames spread over the whole clip for context. Three passes are voted per 0.1 s. The model does not answer exactly
the same way twice, so a new run can differ a little.
"""
import argparse, base64, json, time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
from common import ACTIONS, CLIP, DATA, STEPS, active_step, client, cost, read

MODEL = "qwen/qwen4-35b-a3b"
WINDOW, STRIDE, CONTEXT, PASSES = 48, 36, 16, 3
SLICE, MIN_STEP = .1, .15                                     # seconds; a grasp lasts about a quarter of a second
OBJECTS = "towel, stack of towels"
PROMPT = """You are annotating atomic robot manipulation steps in a {dur:.1f}-second robotics clip shown as {n} consecutive frames sampled at {fps:g} fps (each frame has its exact timestamp in seconds stamped in the top-left corner).
Scene: first-person view of a two-armed robot working on a tabletop.
Objects present (use only these names): {objects}.

Segment the ENTIRE {dur:.1f}s clip into a chronological list of ALL non-overlapping atomic steps covering 0.0 to {dur:.1f}s (as many as really happen, often just 1-4). Use the exact frame timestamps where each motion starts and ends — do not divide the clip into equal-length blocks.
Allowed actions ONLY: {actions}.
Allowed objects ONLY: {objects}, or none.

Return strict JSON ONLY with a top-level "steps" array (no markdown, no extra text). Each step has start_s, end_s, action, object, and description (one short plain-English sentence).

A step starts at the FIRST frame where its motion is visible, not when it is well underway. grasp is only the moment the gripper closes on the towel. fold starts as soon as the towel edge begins to rise and ends when it is laid down. approach is moving empty grippers toward the towel. Use approach again before every grasp.
fold continues while the grippers still hold the lowered edge. release starts only when the grippers visibly open and let go. Short steps under half a second are fine; do not skip a grasp.

You see only part of the clip: consecutive frames from {a:.2f}s to {b:.2f}s at {fps:g} fps. Label just that range, from {a:.2f} to {b:.2f}, using the stamped times. The range may begin or end in the middle of a step."""
FIELDS = {"start_s": "number", "end_s": "number", "action": "string", "object": "string", "description": "string"}
STEP = {"type": "object", "properties": {k: {"type": v} for k, v in FIELDS.items()}, "required": list(FIELDS), "additionalProperties": False}
SCHEMA = {"type": "json_schema", "json_schema": {"name": "action_steps", "strict": True, "schema": {
    "type": "object", "properties": {"steps": {"type": "array", "items": STEP}}, "required": ["steps"], "additionalProperties": False}}}


def images(frames, ks, fps):
    out = []
    for k in ks:
        img = cv2.resize(frames[k], (512, 288), interpolation=cv2.INTER_AREA)
        cv2.rectangle(img, (4, 4), (112, 32), (0, 0, 0), -1)
        cv2.putText(img, f"{k / fps:05.2f}s", (8, 25), 0, .6, (255, 255, 255), 2, cv2.LINE_AA)
        jpg = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 92])[1]
        out.append({"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(jpg.tobytes()).decode()}})
    return out


def windows(n):
    out, b = [], 0
    while b < n:
        b = min(n, len(out) * STRIDE + WINDOW)
        out.append((max(0, b - WINDOW), b))
    return out


def content(frames, a, b, fps):
    n = len(frames)
    text = PROMPT.format(dur=n / fps, n=b - a, fps=fps, actions=", ".join(ACTIONS), objects=OBJECTS, a=a / fps, b=b / fps)
    overview = [round(k * (n - 1) / (CONTEXT - 1)) for k in range(CONTEXT)]
    return [{"type": "text", "text": text},
            {"type": "text", "text": f"For orientation only, {CONTEXT} frames spread over the whole clip:"}, *images(frames, overview, fps),
            {"type": "text", "text": "Now the consecutive frames to label:"}, *images(frames, range(a, b), fps)]


def one_pass(api, frames, fps, pool):
    def ask(w):
        r = api.chat.completions.create(model=MODEL, temperature=0, max_tokens=1500, response_format=SCHEMA,
                                        extra_body={"chat_template_kwargs": {"enable_thinking": False}},
                                        messages=[{"role": "user", "content": content(frames, *w, fps)}])
        return json.loads(r.choices[0].message.content)["steps"], cost(r)
    W, dur, steps = windows(len(frames)), len(frames) / fps, []
    R = list(pool.map(ask, W))
    for i, ((a, b), (found, _)) in enumerate(zip(W, R)):      # each window decides up to the middle of its overlaps
        lo = 0 if i == 0 else (W[i - 1][1] + a) / (2 * fps)
        hi = dur if i == len(W) - 1 else (b + W[i + 1][0]) / (2 * fps)
        for s in found:
            u, v = max(s["start_s"], lo), min(s["end_s"], hi)
            if v > u:
                steps.append(dict(s, start_s=u, end_s=v))
    return clean(steps, dur), sum(c for _, c in R)


def clean(steps, dur):
    """Steps that cover the whole clip without gaps, with equal neighbors joined and tiny ones absorbed."""
    out = []
    for s in sorted(steps, key=lambda s: (s["start_s"], s["end_s"])):
        action = s["action"].strip().lower()
        out.append(dict(s, action=action if action in ACTIONS else "other", object=s["object"].strip().lower(), description=s["description"].strip()))
    if not out:
        return out
    out[0]["start_s"] = 0.0
    for p, s in zip(out, out[1:]):
        s["start_s"] = p["end_s"]
        s["end_s"] = max(s["end_s"], s["start_s"])
    out[-1]["end_s"] = dur
    joined = []
    for s in out:
        if s["end_s"] <= s["start_s"]:
            continue
        if joined and (joined[-1]["action"], joined[-1]["object"]) == (s["action"], s["object"]):
            joined[-1]["end_s"] = s["end_s"]
        else:
            joined.append(s)
    out, length = joined, lambda s: s["end_s"] - s["start_s"]
    while len(out) > 1 and (i := next((i for i, s in enumerate(out) if length(s) < MIN_STEP), None)) is not None:
        s = out.pop(i)                                        # goes to its shorter neighbor
        if i == len(out) or i > 0 and length(out[i - 1]) <= length(out[i]):
            out[i - 1]["end_s"] = s["end_s"]
        else:
            out[i]["start_s"] = s["start_s"]
    return out


def vote(runs, dur):
    """The most common label per slice; ties go to the earliest pass. The description comes from a pass that agrees."""
    key, segs, t = lambda s: (s["action"], s["object"]), [], 0.0
    while t < dur - 1e-9:
        now = [s for r in runs if (s := active_step(r, min(dur, t + SLICE / 2)))]
        top = Counter(map(key, now)).most_common(1)[0][0] if now else ("other", "none")
        end = min(dur, t + SLICE)
        if segs and key(segs[-1]) == top:
            segs[-1]["end_s"] = end
        else:
            text = next((s["description"] for s in now if key(s) == top), "")
            segs.append({"start_s": t, "end_s": end, "action": top[0], "object": top[1], "description": text})
        t = end
    return clean(segs, dur)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", type=Path, default=CLIP)
    ap.add_argument("--out", type=Path, default=STEPS)
    a = ap.parse_args()
    if a.out.exists():
        raise SystemExit(f"{a.out} exists; delete it or pass another --out")
    frames, fps = read(a.video, (960, 540))
    api, t = client(), time.time()
    with ThreadPoolExecutor(8) as pool:
        runs, costs = zip(*(one_pass(api, frames, fps, pool) for _ in range(PASSES)))
    steps = vote(runs, len(frames) / fps)
    DATA.mkdir(exist_ok=True)
    a.out.write_text(json.dumps({"steps": steps, "cost": sum(costs), "runs": runs}, indent=1))
    for s in steps:
        print(f"{s['start_s']:5.2f} {s['end_s']:5.2f} {s['action']:9} {s['description']}")
    print(f"{time.time() - t:.0f}s, ${sum(costs):.3f} -> {a.out}")
