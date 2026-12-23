"""Label the rendered clip with SAM 3.1 through the VLM Run Gateway, in the style of auto-labeling-demos.

  python segment.py                          # data/kitchen_robot.mp4 -> data/kitchen_robot_sam31.mp4
  python segment.py --video data/laundry_robot.mp4 --stills 40,115,290

Each name below is one SAM 3.1 `track` call per 120 frames (two for the later scenes: forwards and backwards). Replies are cached in data/sam, so drawing again is free.
Needs VLMRUN_API_KEY, in the environment or in a .env above this folder.
"""
import argparse, base64, hashlib, json, os, pathlib, subprocess, time
from concurrent.futures import ThreadPoolExecutor
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = pathlib.Path(__file__).parent; CACHE = HERE / "data/sam"; GATEWAY, MODEL = "https://gateway.vlm.run/v1/openai", "facebook/sam3.1"; CHUNK, WIDTH, MIN_SCORE, MIN_FRAMES, ALPHA = 120, 1280, .4, 24, .45
# label: (what SAM is asked for, RGB color); drawn in this order. Several prompts are combined in label().
BLUE, ORANGE, PINK, PURPLE, GREEN, AMBER, CYAN, RED, TEAL, GOLD = (59, 130, 246), (249, 115, 22), (236, 72, 153), (168, 85, 247), (34, 197, 94), (245, 158, 11), (6, 182, 212), (239, 68, 68), (13, 148, 136), (234, 190, 20)
SETS = {"kitchen_robot": {"robot": (("robot", "robot hand"), BLUE), "basket": (("wicker basket",), ORANGE), "laundry": (("pile of clothes",), PINK), "towel": (("blue towel",), PURPLE), "plant": (("potted plant",), GREEN), "plate": (("orange plate",), AMBER), "bowl": (("teal bowl",), CYAN), "cup": (("cup",), RED)},
        "laundry_basket": {"robot": (("robot", "robot hand"), BLUE), "basket": (("wicker basket",), ORANGE), "laundry": (("stack of towels", "folded towels"), PINK), "towel": (("blue towel",), PURPLE), "plate": (("orange plate",), AMBER), "bowl": (("teal bowl",), CYAN), "cup": (("cup", "green glass"), RED)},
        "laundry_robot": {"robot": (("robot arm", "robot hand", "white robot"), BLUE), "laundry": (("stack of towels", "folded towels"), PINK), "towel": (("blue towel",), PURPLE), "plant": (("potted plant",), GREEN), "plate": (("orange plate",), AMBER), "bowl": (("teal bowl",), TEAL), "cup": (("cup", "green glass"), RED), "apples": (("apple",), ORANGE), "spoon": (("spoon",), GOLD)}}
CLASSES = SETS["kitchen_robot"]
CREDIT = (("LI: ", "Jeremy Park, PhD"), ("X: ", "@jeremyparkphd"))              # bottom right; () for none


def api_key():
    if os.getenv("VLMRUN_API_KEY"): return os.environ["VLMRUN_API_KEY"]
    for d in HERE.resolve().parents:
        if (d / ".env").is_file():
            for line in (d / ".env").read_text().splitlines():
                k, _, v = line.partition("=")
                if k.replace("export ", "").strip() == "VLMRUN_API_KEY": return v.strip().strip("\"'")
    raise SystemExit("Set VLMRUN_API_KEY")


def read(path):
    cap, out = cv2.VideoCapture(str(path)), []; fps = cap.get(cv2.CAP_PROP_FPS)
    while (r := cap.read())[0]: out.append(r[1])
    return out, fps


def track(clip, prompt, fps):
    """One SAM call, cached by the clip's content and the prompt."""
    raw = clip.read_bytes(); f = CACHE / f"{prompt.replace(' ', '_')}.{hashlib.sha256(raw + prompt.encode()).hexdigest()[:12]}.json"
    if f.exists(): return json.loads(f.read_text())
    from openai import OpenAI, APIStatusError
    client = OpenAI(base_url=GATEWAY, api_key=api_key(), timeout=900, max_retries=1); url = "data:video/mp4;base64," + base64.b64encode(raw).decode()
    for k in range(4):
        try: r = client.chat.completions.create(model=MODEL, messages=[{"role": "user", "content": [{"type": "text", "text": prompt}, {"type": "video_url", "video_url": {"url": url}}]}], response_format={"type": "json_object"}, extra_body={"method": "track", "method_params": {"prompt": prompt, "video_fps": fps, "video_max_frames": 128, "mask_format": "png", "polygons": False}}); break
        except APIStatusError as e:
            if "found no object" in e.response.text: f.write_text('{"cost": 0}'); return {"cost": 0}      # nothing with that name in this clip
            if e.status_code < 500 or k == 3: raise
            time.sleep(3 * (k + 1))
    out = json.loads(r.choices[0].message.content); out["cost"] = float((r.usage.model_dump() if r.usage else {}).get("cost") or 0); f.write_text(json.dumps(out)); return out


def masks(reply, least=MIN_SCORE):
    """-> {frame: [mask of each object]} from SAM's label maps."""
    c = reply.get("content") or {}; maps, out = {}, {}; seen = {}
    for it in c.get("items") or []: seen[it.get("track_id")] = seen.get(it.get("track_id"), 0) + 1
    for f in c.get("frames") or []:
        m = f.get("mask")
        if isinstance(m, dict) and isinstance(m.get("data"), str): im = cv2.imdecode(np.frombuffer(base64.b64decode(m["data"].split(",", 1)[-1]), np.uint8), cv2.IMREAD_UNCHANGED); maps[int(f["frame_id"])] = im if im.ndim == 2 else im[..., 0]
    for it in c.get("items") or []:
        i = it.get("frame_id"); lm = maps.get(int(i)) if i is not None else None
        if lm is None or float(it.get("score") or 0) < least or it.get("track_id") is None or seen[it["track_id"]] < MIN_FRAMES: continue      # a blip under a second is a mistake
        n, lab, st, _ = cv2.connectedComponentsWithStats((lm == int(it["track_id"])).astype(np.uint8), connectivity=8)
        if n < 2: continue
        a = st[1:, 4]; out.setdefault(int(i), []).append(np.isin(lab, 1 + np.nonzero(a >= max(40, .05 * a.max()))[0]))         # drop stray specks
    return out


def largest(m, share=.2):
    """The mask without its pieces smaller than a share of the biggest one."""
    n, lab, st, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8); a = st[1:, 4]; return np.isin(lab, 1 + np.nonzero(a >= share * a.max())[0]) if n > 1 else m


def same(a, b): return (a & b).sum() > .5 * min(a.sum(), b.sum())


def steady(det, n, gap=5, short=10):
    """Follow each object from frame to frame, fill gaps of a few frames and drop what shows up only briefly."""
    chains = []; live = []
    for f in range(n):
        free = list(det[f]); live = [c for c in live if f - max(c) <= gap]
        for c in sorted(live, key=lambda c: -max(c)):
            j = next((j for j, m in enumerate(free) if same(m, c[max(c)])), None)
            if j is not None: c[f] = free.pop(j)
        for m in free: live.append({f: m}); chains.append(live[-1])
    out = {f: [] for f in range(n)}
    for c in chains:
        if len(c) < short: continue
        for f in range(min(c), max(c) + 1): out[f].append(c[max(k for k in c if k <= f)])
    return out


def label(video):
    global CLASSES
    CLASSES = SETS.get(video.stem, CLASSES); both = video.stem in SETS and video.stem != "kitchen_robot"; CACHE.mkdir(parents=True, exist_ok=True); frames, fps = read(video); n = len(frames); jobs = []; clips = {}
    enc = ["-c:v", "libx264", "-crf", "16", "-threads", "1", "-pix_fmt", "yuv420p"]; prompts = [q for qs, _ in CLASSES.values() for q in qs]
    for s in range(0, n, CHUNK):
        c = CACHE / f"{video.stem}_{s:04d}.mp4"; clips[s, 1] = c; subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(video), "-vf", f"select='between(n,{s},{s + CHUNK - 1})',setpts=N/{fps}/TB,scale={WIDTH}:-2:flags=lanczos", "-r", str(fps), *enc, "-an", str(c)], check=True); jobs += [(s, 1, q) for q in prompts]
        if both or s == 0:                                                     # backwards too: SAM follows best what it sees at the start, and things come into view later
            back = CACHE / f"{video.stem}_{s:04d}_back.mp4"; clips[s, -1] = back; subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(c), "-vf", "reverse", *enc, str(back)], check=True); jobs += [(s, -1, q) for q in (prompts if both else ["blue towel"])]
    t = time.time()
    with ThreadPoolExecutor(8) as ex: replies = list(ex.map(lambda j: track(clips[j[:2]], j[2], fps), jobs))
    found = {q: {} for q in prompts}
    for (s, way, q), r in sorted(zip(jobs, replies), key=lambda v: -v[0][1]):
        for f, m in masks(r, .7 if video.stem == "laundry_basket" and q == "cup" else MIN_SCORE).items():      # a jar behind the robot scores .67 as a cup
            f = s + f if way > 0 else min(n, s + CHUNK) - 1 - f; have = found[q].setdefault(f, [])
            if way > 0 or not have: have += m
            elif both: have += [o for o in m if not any(same(o, h) for h in have)]
    det = {k: {} for k in CLASSES}
    for f in range(n):
        got = lambda q: found[q].get(f, [])
        for k in CLASSES: det[k][f] = list(got(CLASSES[k][0][0]))
        body = [m for q in CLASSES["robot"][0] for m in got(q)]                                  # "robot" sometimes leaves out the grippers
        det["robot"][f] = [np.logical_or.reduce(body)] if body else []
        if both:                                                                 # "cup" misses the glass, and the stack has two names
            det["cup"][f] += [o for o in got("green glass") if not any(same(o, h) for h in det["cup"][f] + det["bowl"][f])]; pile = got("stack of towels") + got("folded towels"); det["laundry"][f] = [np.logical_or.reduce(pile)] if pile else []
        for m in det["towel"][f]: det["laundry"][f] = [o & ~m for o in det["laundry"][f] if (o & ~m).sum() > 60]
    if both: det = {k: v if k == "spoon" else steady(v, n) for k, v in det.items()}      # the spoon is so thin that a moving camera shifts it off its own last mask
    if video.stem == "laundry_robot":
        for f in range(n):                                                       # the teal bowl, or just its foot, also passes for a cup, and the towel's edge leaves slivers of "laundry"
            det["cup"][f] = [o for o in det["cup"][f] if not any(same(o, h) or o.sum() < 600 and (cv2.dilate(o.astype(np.uint8), np.ones((9, 9))) & h).any() for h in det["bowl"][f])]; det["laundry"][f] = [largest(o) for o in det["laundry"][f]]
    cost = sum(r["cost"] for r in replies); print(f"{len(jobs)} SAM calls, {time.time() - t:.0f}s, ${cost:.2f}"); return frames, fps, det, cost


def font(size, bold=True):
    try: return ImageFont.truetype("/System/Library/Fonts/Avenir Next.ttc", size, index=0 if bold else 5)
    except OSError: return ImageFont.load_default(size)


def pill(d, x, y, text, f, fill, pad=(9, 4), dot=None):
    l, t, r, b = d.textbbox((0, 0), text, font=f); a, _ = f.getmetrics(); w, h = r - l + 2 * pad[0] + (22 if dot else 0), int(a * .82) + 2 * pad[1] + 2; d.rounded_rectangle((x, y, x + w, y + h), h / 2 if dot else 7, fill=fill)
    if dot: d.ellipse((x + 11, y + h / 2 - 6, x + 23, y + h / 2 + 6), fill=dot)
    d.text((x + pad[0] + (22 if dot else 0), y + h - pad[1] - 2), text, font=f, fill="white", anchor="ls"); return w, h


class Painter:
    """1080 x 1080: title, labeled video, legend, credits."""
    def __init__(self, title, sub): self.text = title, sub; self.at = {}; self.fonts = font(52), font(27, False), font(19), font(23), font(23, False)

    def frame(self, img, det, i):
        W, H = 1080, 608; top = 236; out = cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA); over = out.copy(); shapes = []; seen = {}
        for k, (_, rgb) in CLASSES.items():
            for m in det[k].get(i, []):
                m = cv2.resize(m.astype(np.float32), (W, H)) > .5
                if m.sum() < 60: continue
                over[m] = rgb[::-1]; shapes.append((k, rgb[::-1], cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0], m)); seen[k] = 1
        out = cv2.addWeighted(over, ALPHA, out, 1 - ALPHA, 0)
        for _, c, cn, _ in shapes: cv2.drawContours(out, cn, -1, (255, 255, 255), 3, cv2.LINE_AA); cv2.drawContours(out, cn, -1, c, 1, cv2.LINE_AA)
        page = np.zeros((1080, 1080, 3), np.uint8); page[top:top + H] = out; im = Image.fromarray(page[..., ::-1]); d = ImageDraw.Draw(im); big, mid, tag, leg, small = self.fonts; boxes = []; now = {}
        spots = []
        arms = "apples" in CLASSES; sides = {}                    # the slow scene, from the robot's eyes: tag each arm, not the pair
        for k, c, cn, m in shapes:                                # a crowd of the same thing gets one tag
            if arms and k == "robot":
                for part in cv2.findContours(cv2.dilate(m.astype(np.uint8), np.ones((25, 25))), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]:
                    size = cv2.contourArea(part); side = part[:, 0, 0].mean() > W / 2
                    if size > max(2500, sides.get(side, (0,))[0]): sides[side] = size, part[:, 0]
                continue
            ys, xs = np.nonzero(m); b = [xs.min(), ys.min(), xs.max(), ys.max()]
            spots.append((k, b))
        for _, pts in sides.values():                             # the tag sits on the arm's highest point
            x0, y0 = pts[pts[:, 1] <= pts[:, 1].min() + 6].mean(0); spots.append(("robot", [x0, y0, x0, y0]))
        name = lambda k: "robotic arm" if arms and k == "robot" else k
        for k, b in spots:                                        # name tags glide instead of jumping, and never cover each other
            goal = np.array([(b[0] + b[2]) / 2, b[1]], float); near = [(np.linalg.norm(p - goal), p) for (q, _), p in self.at.items() if q == k]; old = min(near, key=lambda v: v[0]) if near else (1e9, None); p = goal if old[0] > 90 else old[1] + (goal - old[1]) * (.7 if arms and k == "robot" else .35); now[(k, len(now))] = p
            w = d.textlength(name(k), font=tag) + 18; x = min(max(6, p[0] - w / 2), W - w - 6); y = max(6, p[1] - 28)
            for _ in range(8):
                hit = [b for b in boxes if x < b[2] + 3 and x + w > b[0] - 3 and y < b[3] + 2 and y + 25 > b[1] - 2]
                if not hit: break
                y = hit[0][1] - 28 if hit[0][1] >= 34 else hit[0][3] + 3
            boxes.append((x, y, x + w, y + 25)); pill(d, x, top + y, name(k), tag, CLASSES[k][1])
        self.at = now; title, sub = self.text; d.text((540, 128), title, font=big, fill="white", anchor="ms"); d.text((540, 184), sub, font=mid, fill=(190, 196, 206), anchor="ms"); x, y = 24, top + H + 40
        for j, k in enumerate(CLASSES):
            on = k in seen; w = d.textlength(name(k), font=leg) + 40
            if j == (len(CLASSES) + 1) // 2: x, y = 24, y + 46
            pill(d, x, y, name(k), leg, (32, 36, 42) if on else (18, 20, 23), (9, 7), CLASSES[k][1] if on else tuple(v // 4 for v in CLASSES[k][1])); x += w + 10
        right = 1056
        for who, name in reversed(CREDIT): d.text((right, 1046), name, font=small, fill=(180, 180, 180), anchor="rs"); right -= d.textlength(name, font=small); d.text((right, 1046), who, font=small, fill=(120, 120, 120), anchor="rs"); right -= d.textlength(who, font=small) + 26
        return np.asarray(im)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--video", type=pathlib.Path, default=HERE / "data/kitchen_robot.mp4"); ap.add_argument("--stills"); a = ap.parse_args()
    frames, fps, det, cost = label(a.video); n = len(frames); p = Painter("Synthetic Data Generation", "Created with Opus 5.6 + Blender, auto-labeled with SAM 3.1")
    for k in CLASSES: c = [len(det[k].get(i, [])) for i in range(n)]; print(f"{k:15} in {sum(v > 0 for v in c)}/{n} frames, up to {max(c)} at once")
    if a.stills:
        for i in map(int, a.stills.split(",")): Image.fromarray(p.frame(frames[i - 1], det, i - 1)).save(HERE / f"data/stills/sam_{a.video.stem}_{i:04d}.png")
    else:
        out = a.video.with_name(a.video.stem + "_sam31.mp4"); ff = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "1080x1080", "-r", str(fps), "-i", "-", "-vf", "scale=out_color_matrix=bt709:out_range=tv", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-c:v", "libx264", "-crf", "16", "-preset", "slow", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out)], stdin=subprocess.PIPE)
        for i in range(n): ff.stdin.write(p.frame(frames[i], det, i).tobytes())
        ff.stdin.close(); ff.wait(); print(out)
