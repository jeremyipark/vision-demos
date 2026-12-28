"""Mask the robot arms, the towels, the tableware, the plant and the apples with SAM 3.1.

  python segment.py                     # -> data/masks.npz (needs VLMRUN_API_KEY)

SAM takes up to 128 frames a call, so the clip goes in chunks of 120. Each chunk is tracked forwards and backwards,
because SAM follows best what it sees at the start. Replies are cached in data/sam, so running again is free.
"""
import argparse, base64, hashlib, json, subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from common import CLIP, DATA, MASKS, client, cost, read

MODEL, CACHE = "facebook/sam3.1", DATA / "sam"
CHUNK, WIDTH, MIN_SCORE, MIN_FRAMES = 120, 1280, .4, 24
# what is drawn: what SAM is asked for (several prompts are combined into one mask)
PROMPTS = {"robotic arm": ("robot arm", "robot hand", "white robot"), "stack of towels": ("stack of towels", "folded towels"), "towel": ("blue towel",),
           "plant": ("potted plant",), "plate": ("orange plate",), "bowl": ("teal bowl",), "cup": ("cup", "green glass"), "apples": ("apple",), "spoon": ("spoon",)}


def track(api, clip, prompt, fps):
    """One SAM call, cached by the clip's content and the prompt."""
    raw = clip.read_bytes()
    f = CACHE / f"{prompt.replace(' ', '_')}.{hashlib.sha256(raw + prompt.encode()).hexdigest()[:12]}.json"
    if f.exists():
        return json.loads(f.read_text())
    from openai import APIStatusError
    url = "data:video/mp4;base64," + base64.b64encode(raw).decode()
    try:
        r = api.chat.completions.create(
            model=MODEL, response_format={"type": "json_object"},
            messages=[{"role": "user", "content": [{"type": "text", "text": prompt}, {"type": "video_url", "video_url": {"url": url}}]}],
            extra_body={"method": "track", "method_params": {"prompt": prompt, "video_fps": fps, "video_max_frames": 128, "mask_format": "png", "polygons": False}})
        out = dict(json.loads(r.choices[0].message.content), cost=cost(r))
    except APIStatusError as e:
        if "found no object" not in e.response.text:
            raise
        out = {"cost": 0}                                     # nothing with that name in this chunk
    f.write_text(json.dumps(out))
    return out


def decode(reply):
    """-> {frame: [mask of each object]} from SAM's label maps."""
    c = reply.get("content") or {}
    maps, out, seen = {}, {}, {}
    for it in c.get("items") or []:
        seen[it.get("track_id")] = seen.get(it.get("track_id"), 0) + 1
    for f in c.get("frames") or []:
        m = f.get("mask")
        if isinstance(m, dict) and isinstance(m.get("data"), str):
            im = cv2.imdecode(np.frombuffer(base64.b64decode(m["data"].split(",", 1)[-1]), np.uint8), cv2.IMREAD_UNCHANGED)
            maps[int(f["frame_id"])] = im if im.ndim == 2 else im[..., 0]
    for it in c.get("items") or []:
        i, k = it.get("frame_id"), it.get("track_id")
        lm = maps.get(int(i)) if i is not None else None
        if lm is None or k is None or float(it.get("score") or 0) < MIN_SCORE or seen[k] < MIN_FRAMES:      # a blip under a second is a mistake
            continue
        m = largest(lm == int(k), .05, 40)
        if m.any():
            out.setdefault(int(i), []).append(m)
    return out


def largest(m, share=.2, least=0):
    """The mask without its pieces smaller than a share of the biggest one."""
    n, lab, st, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)
    a = st[1:, 4]
    return np.isin(lab, 1 + np.nonzero(a >= max(least, share * a.max()))[0]) if n > 1 else m


def same(a, b):
    return (a & b).sum() > .5 * min(a.sum(), b.sum())


def steady(det, n, gap=5, short=10):
    """Follow each object from frame to frame, fill gaps of a few frames and drop what shows up only briefly."""
    chains, live = [], []
    for f in range(n):
        free = list(det[f])
        live = [c for c in live if f - max(c) <= gap]
        for c in sorted(live, key=lambda c: -max(c)):
            j = next((j for j, m in enumerate(free) if same(m, c[max(c)])), None)
            if j is not None:
                c[f] = free.pop(j)
        for m in free:
            live.append({f: m})
            chains.append(live[-1])
    out = {f: [] for f in range(n)}
    for c in chains:
        if len(c) >= short:
            for f in range(min(c), max(c) + 1):
                out[f].append(c[max(k for k in c if k <= f)])
    return out


def cut(video, n, fps):
    """-> {(first frame, 1 forwards or -1 backwards): clip}"""
    enc, clips = ["-c:v", "libx264", "-crf", "16", "-threads", "1", "-pix_fmt", "yuv420p"], {}
    for s in range(0, n, CHUNK):
        a, b = CACHE / f"{s:04d}.mp4", CACHE / f"{s:04d}_back.mp4"
        vf = f"select='between(n,{s},{s + CHUNK - 1})',setpts=N/{fps}/TB,scale={WIDTH}:-2:flags=lanczos"
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(video), "-vf", vf, "-r", str(fps), *enc, "-an", str(a)], check=True)
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(a), "-vf", "reverse", *enc, str(b)], check=True)
        clips[s, 1], clips[s, -1] = a, b
    return clips


def combine(replies, n):
    """{(first frame, direction, prompt): reply} -> {name: {frame: [mask, ...]}}"""
    found = {q: {} for qs in PROMPTS.values() for q in qs}
    for (s, way, q), r in sorted(replies.items(), key=lambda v: -v[0][1]):      # forwards first; backwards only adds what is new
        for f, m in decode(r).items():
            f = s + f if way > 0 else min(n, s + CHUNK) - 1 - f
            have = found[q].setdefault(f, [])
            have += m if way > 0 or not have else [o for o in m if not any(same(o, h) for h in have)]
    det = {k: {} for k in PROMPTS}
    for f in range(n):
        for k, qs in PROMPTS.items():
            got = [found[q].get(f, []) for q in qs]
            det[k][f] = list(got[0])
            if k in ("robotic arm", "stack of towels"):       # different names for parts of the same thing
                det[k][f] = [np.logical_or.reduce(sum(got, []))] if any(got) else []
        for o in found["green glass"].get(f, []):             # "cup" misses the glass
            if not any(same(o, h) for h in det["cup"][f] + det["bowl"][f]):
                det["cup"][f].append(o)
        for m in det["towel"][f]:                             # the towel being folded is not part of the stack
            det["stack of towels"][f] = [o & ~m for o in det["stack of towels"][f] if (o & ~m).sum() > 60]
    det = {k: v if k == "spoon" else steady(v, n) for k, v in det.items()}      # the spoon is so thin that a moving camera shifts it off its own last mask
    for f in range(n):
        det["stack of towels"][f] = [largest(o) for o in det["stack of towels"][f]]
        det["cup"][f] = [o for o in det["cup"][f] if not any(is_bowl(o, h) for h in det["bowl"][f])]
    return det


def is_bowl(cup, bowl):
    """The bowl, or just its foot, also passes for a cup."""
    return same(cup, bowl) or cup.sum() < 600 and (cv2.dilate(cup.astype(np.uint8), np.ones((9, 9))) & bowl).any()


def save(path, det, price):
    names = list(PROMPTS)
    index = [(k, f) for k, name in enumerate(names) for f in sorted(det[name]) for _ in det[name][f]]
    if not index:
        raise SystemExit("SAM found none of the objects")
    bits = np.array([np.packbits(m, axis=1) for name in names for f in sorted(det[name]) for m in det[name][f]])
    np.savez_compressed(path, bits=bits, index=np.array(index), cost=price)


def load(path, n):
    """-> for each frame, [(name, packed mask), ...] in drawing order, and what the SAM calls cost. np.unpackbits(mask, axis=1) unpacks one."""
    z, names = np.load(path), list(PROMPTS)
    out = [[] for _ in range(n)]
    for (k, f), b in zip(z["index"], z["bits"]):
        out[f].append((names[k], b))
    return out, float(z["cost"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", type=Path, default=CLIP)
    a = ap.parse_args()
    CACHE.mkdir(parents=True, exist_ok=True)
    frames, fps = read(a.video)
    api, clips = client(), cut(a.video, len(frames), fps)
    jobs = [(*c, q) for c in clips for qs in PROMPTS.values() for q in qs]
    with ThreadPoolExecutor(8) as pool:
        replies = dict(zip(jobs, pool.map(lambda j: track(api, clips[j[:2]], j[2], fps), jobs)))
    price = sum(r["cost"] for r in replies.values())
    save(MASKS, combine(replies, len(frames)), price)
    print(f"{len(jobs)} SAM calls, ${price:.3f} -> {MASKS}")
