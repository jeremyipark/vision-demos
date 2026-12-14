"""The kettlebell: SAM 3.1 masks plus the hands, fused into one path per frame."""

from __future__ import annotations

import base64
import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

CONTENT_OBJECT = "vid.segment.masks"

# Bumped when the request or the response shape this module reads changes.
CONTRACT = "sam31-kettlebell-track-v1"

# SAM 3.1's tracker holds one frame of memory per sample and the gateway caps a
# request at this many; a longer clip is cut into segments instead.
TRACK_MAX_FRAMES = 128


def request_track(client, *, model: str, video_b64: str, prompt: str,
                  skip_frames: int, max_frames: int, fps: float
                  ) -> tuple[dict, dict | None]:
    """One call: every instance of *prompt*, tracked through the clip.

    Gateway track expects ``video_fps`` (detector cadence), not ``video_skip_frames``.
    A stride of *skip_frames* at *fps* ≈ ``fps / skip_frames`` samples per second.
    """
    track_fps = max(fps / max(skip_frames, 1), 0.5)
    response = client.chat.completions.create(
        model=model,
        messages=[{
            "role": "user",
            "content": [
                {"type": "text", "text": prompt},
                {"type": "video_url", "video_url": {"url": f"data:video/mp4;base64,{video_b64}"}},
            ],
        }],
        response_format={"type": "json_object"},
        extra_body={"method": "track", "method_params": {
            "prompt": prompt, "video_fps": track_fps,
            "video_max_frames": max_frames, "mask_format": "png", "polygons": True}},
    )
    payload = json.loads(response.choices[0].message.content)
    usage = response.usage.model_dump() if response.usage else None
    return payload, usage


def unwrap(payload: dict) -> tuple[list[dict], list[dict]]:
    """``(items, frames)`` out of the envelope, with the payload tag checked."""
    content = payload.get("content")
    if not isinstance(content, dict):
        raise RuntimeError(f"Unexpected response envelope: {json.dumps(payload)[:400]}")
    got = content.get("object")
    if got != CONTENT_OBJECT:
        raise RuntimeError(f"Expected a {CONTENT_OBJECT} payload, got {got!r}.")
    return content.get("items") or [], content.get("frames") or []


# ── long clips: tracking in segments ─────────────────────────────────────────

def segment_plan(n_frames: int, stride: int, *, max_frames: int = TRACK_MAX_FRAMES
                 ) -> list[tuple[int, int]]:
    """``[(start, length), ...]`` covering the clip at *stride* within the per-call cap."""
    span = max_frames * stride
    if n_frames <= span:
        return [(0, n_frames)]
    count = -(-n_frames // span)
    length = -(-n_frames // count)
    return [(i * length, min(length, n_frames - i * length)) for i in range(count)]


def shift(payload: dict, *, frame_offset: int, track_offset: int) -> dict:
    """Renumber one segment's reply into the whole clip's frame and track space."""
    items, frames = unwrap(payload)
    for item in items:
        if item.get("frame_id") is not None:
            item["frame_id"] = int(item["frame_id"]) + frame_offset
        if item.get("track_id") is not None:
            # The frame's label map still paints SAM's own id, so keep it for the lookup.
            item.setdefault("mask_id", int(item["track_id"]))
            item["track_id"] = int(item["track_id"]) + track_offset
    for frame in frames:
        frame["frame_id"] = int(frame["frame_id"]) + frame_offset
    return payload


def concat(payloads: list[dict]) -> dict:
    """Fuse already-shifted segment replies into one, as if a single call made it."""
    items: list[dict] = []
    frames: list[dict] = []
    for payload in payloads:
        part_items, part_frames = unwrap(payload)
        items += part_items
        frames += part_frames
    head = dict(payloads[0])
    head["content"] = {"object": CONTENT_OBJECT, "items": items,
                       "frames": sorted(frames, key=lambda f: f["frame_id"])}
    return head


# ── cache ────────────────────────────────────────────────────────────────────

def cache_path(video: Path, cache_dir: Path, *, model: str, prompt: str, settings: dict) -> Path:
    stat = video.stat()
    key = json.dumps({
        "video": video.name, "size": stat.st_size, "mtime_ns": stat.st_mtime_ns,
        "model": model, "prompt": prompt, "settings": settings, "contract": CONTRACT,
    }, sort_keys=True)
    return cache_dir / f"plate.{hashlib.sha256(key.encode()).hexdigest()[:12]}.json"


def save_cache(path: Path, payload: dict, usage: dict | None, *, stamp: str) -> None:
    """The raw reply, so every selection threshold below stays free to re-tune."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"created": stamp, "payload": payload, "usage": usage}))


def load_cache(path: Path):
    if not path.is_file():
        return None
    try:
        blob = json.loads(path.read_text())
        return blob["payload"], blob.get("usage"), blob.get("created", "unknown")
    except (json.JSONDecodeError, KeyError, OSError):
        return None


# ── the plate, per frame ─────────────────────────────────────────────────────

def _decode_label_map(mask: dict | None) -> np.ndarray | None:
    """A frame's label map as uint8: pixel = ``track_id``, 0 = no object."""
    if not isinstance(mask, dict) or mask.get("format") != "png":
        return None
    data = mask.get("data")
    if not isinstance(data, str):
        return None
    raw = base64.b64decode(data.split(",", 1)[-1])
    labels = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    if labels is None:
        return None
    if labels.ndim == 3:
        labels = labels[:, :, 0]
    return labels.astype(np.uint8)


def _contour(mask: np.ndarray) -> np.ndarray:
    """The largest external contour of a boolean mask, in that mask's pixels."""
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_NONE)
    if not contours:
        return np.zeros((0, 2))
    return max(contours, key=cv2.contourArea).reshape(-1, 2).astype(np.float64)


@dataclass
class KettlebellTrack:
    """The kettlebell at every sampled frame, interpolated onto every video frame.

    Positions are normalized frame coordinates; ``outlines`` are normalized too,
    so one track serves any render size.
    """

    sampled: np.ndarray
    found: np.ndarray
    cx: np.ndarray
    cy: np.ndarray
    height: np.ndarray
    outlines: dict[int, np.ndarray] = field(default_factory=dict)
    track_ids: list[int] = field(default_factory=list)
    per_frame_cx: np.ndarray = field(default_factory=lambda: np.zeros(0))
    per_frame_cy: np.ndarray = field(default_factory=lambda: np.zeros(0))
    quality: np.ndarray = field(default_factory=lambda: np.zeros(0))
    offset: np.ndarray = field(default_factory=lambda: np.zeros(2))
    prior_cx: np.ndarray | None = None
    prior_cy: np.ndarray | None = None

    @property
    def n_found(self) -> int:
        return int(self.found.sum())

    @property
    def n_whole(self) -> int:
        """Samples where SAM saw (nearly) the whole bell."""
        return int((self.quality >= 0.7).sum())

    @property
    def median_height(self) -> float:
        """Bell bbox height as a fraction of frame height (not used as the ruler)."""
        return float(np.nanmedian(self.height[self.found])) if self.found.any() else float("nan")

    def outline_at(self, frame: int) -> np.ndarray | None:
        """Nearest sampled outline, translated to the interpolated center."""
        if not self.outlines:
            return None
        keys = np.fromiter(self.outlines.keys(), int)
        nearest = int(keys[np.argmin(np.abs(keys - frame))])
        i = int(np.where(self.sampled == nearest)[0][0])
        dx = self.per_frame_cx[frame] - self.cx[i]
        dy = self.per_frame_cy[frame] - self.cy[i]
        return self.outlines[nearest] + [dx, dy]


# Back-compat alias for older call sites.
PlateTrack = KettlebellTrack


# ── the arm: where the hands say the bell is ─────────────────────────────────
# The bell sits a fixed distance past the wrists on the shoulder→wrist line,
# which covers frames SAM can't see (behind the legs).

_L_SH, _R_SH, _L_WR, _R_WR = 5, 6, 9, 10


def _pick_joint(kpts, scores, left: int, right: int, *, min_score: float,
                max_split: float) -> tuple[np.ndarray | None, float]:
    """Mean of the left/right joint, or the confident one when they disagree."""
    pts = []
    for idx in (left, right):
        if idx < len(kpts) and idx < len(scores):
            x, y = kpts[idx]
            sc = float(scores[idx] or 0)
            if (x, y) != (0, 0) and sc >= min_score:
                pts.append((np.array([float(x), float(y)]), sc))
    if not pts:
        return None, 0.0
    if len(pts) == 2:
        (a, sa), (b, sb) = pts
        if np.linalg.norm(a - b) > max_split:      # one side flipped to a knee etc.
            return (a, sa) if sa >= sb else (b, sb)
        return (a * sa + b * sb) / (sa + sb), max(sa, sb)
    return pts[0]


def _smooth(x: np.ndarray, window: int) -> np.ndarray:
    """Savitzky–Golay (quadratic) smoothing of a gap-free series."""
    window = max(3, window | 1)
    if len(x) < window:
        return x
    half = window // 2
    t = np.arange(-half, half + 1, dtype=float)
    A = np.vstack([np.ones_like(t), t, t * t]).T
    coef = np.linalg.pinv(A)[0]
    pad = np.pad(x, half, mode="reflect", reflect_type="odd")
    return np.convolve(pad, coef[::-1], mode="valid")


def _interp_nan(x: np.ndarray) -> np.ndarray:
    ok = np.isfinite(x)
    if ok.all() or not ok.any():
        return x
    idx = np.arange(len(x))
    return np.interp(idx, idx[ok], x[ok])


@dataclass
class ArmTrack:
    """Smoothed wrist + shoulder per frame, in pixel-aspect coords (x·aspect, y)."""

    wrist: np.ndarray      # (n, 2)
    shoulder: np.ndarray   # (n, 2)
    conf: np.ndarray       # (n,) wrist confidence 0..1, 0 where interpolated

    def frame_basis(self, i: int) -> tuple[np.ndarray, np.ndarray]:
        u = self.wrist[i] - self.shoulder[i]
        norm = np.linalg.norm(u)
        u = u / norm if norm > 1e-6 else np.array([0.0, 1.0])
        return u, np.array([-u[1], u[0]])


def arm_track(by_index: dict | None, n_frames: int, *, aspect: float, min_score: float = 0.35,
              smooth_frames: int = 7) -> ArmTrack | None:
    if not by_index:
        return None
    wrist = np.full((n_frames, 2), np.nan)
    shoulder = np.full((n_frames, 2), np.nan)
    conf = np.zeros(n_frames)
    for i in range(n_frames):
        persons = by_index.get(i) or []
        if not persons:
            continue
        kpts = persons[0].get("kpts_xy") or []
        scores = persons[0].get("kpts_score") or []
        w, wc = _pick_joint(kpts, scores, _L_WR, _R_WR, min_score=min_score, max_split=0.06)
        s, _ = _pick_joint(kpts, scores, _L_SH, _R_SH, min_score=min_score, max_split=0.08)
        if w is not None:
            wrist[i], conf[i] = w, wc
        if s is not None:
            shoulder[i] = s
    if not np.isfinite(wrist[:, 0]).sum() >= max(5, n_frames // 10):
        return None
    for arr in (wrist, shoulder):
        arr[:, 0] *= aspect
        # a single-frame keypoint glitch shouldn't bend the arc: median-of-5 first
        for k in range(2):
            col = _interp_nan(arr[:, k])
            med = np.array([np.median(col[max(0, j - 2):j + 3]) for j in range(n_frames)])
            arr[:, k] = _smooth(med, smooth_frames)
    return ArmTrack(wrist, shoulder, conf)


# ── SAM measurements ─────────────────────────────────────────────────────────

@dataclass
class _Blob:
    center: np.ndarray     # normalized (x, y)
    area: float            # fraction of frame
    height: float          # normalized bbox height
    outline: np.ndarray    # normalized contour


def _blobs(item: dict, labels: np.ndarray | None) -> list[_Blob]:
    """Connected pieces of one SAM mask (it often bleeds onto the forearms)."""
    out: list[_Blob] = []
    mask_id = item.get("mask_id", item.get("track_id"))
    if labels is not None and mask_id is not None:
        blob = (labels == int(mask_id)).astype(np.uint8)
        H, W = blob.shape
        n, comp, stats, cents = cv2.connectedComponentsWithStats(blob, connectivity=8)
        for c in range(1, n):
            area = stats[c, cv2.CC_STAT_AREA]
            if area < 12:
                continue
            pts = _contour(comp == c)
            if len(pts) < 3:
                continue
            out.append(_Blob(np.array([cents[c][0] / W, cents[c][1] / H]), area / (W * H),
                             stats[c, cv2.CC_STAT_HEIGHT] / H, pts / [W, H]))
    if not out:
        for ring in item.get("polys_xy") or []:
            ring = np.asarray(ring, dtype=np.float64)
            if len(ring) < 3:
                continue
            m = cv2.moments(ring.astype(np.float32))
            if m["m00"] <= 0:
                continue
            out.append(_Blob(np.array([m["m10"] / m["m00"], m["m01"] / m["m00"]]),
                             float(m["m00"]), float(np.ptp(ring[:, 1])), ring))
    return out


def select(payload: dict, n_frames: int, *, min_score: float, min_area_fraction: float,
           size_tolerance: float, by_index: dict | None = None,
           hand_near_weight: float = 0.75, hand_search_pad: float = 0.35,
           aspect: float = 16 / 9, fuse_cfg=None) -> KettlebellTrack:
    """SAM blobs + the arm prior → one smooth kettlebell position on every frame.

    1. Split every SAM mask into connected pieces and keep the bell-sized piece
       nearest the hands (a mask that bled onto the arms is no longer a miss).
    2. Learn where the bell sits relative to the arm (past the wrist, along the
       shoulder→wrist line) from the confident samples.
    3. Solve one smooth path through all frames: pulled hard to SAM where it saw
       the whole bell, softly to the arm prior everywhere else (behind the legs).
    """
    f = fuse_cfg
    items, frames = unwrap(payload)
    sampled = np.array(sorted(int(fr["frame_id"]) for fr in frames), dtype=int)
    sampled = sampled[sampled < n_frames]
    masks = {int(fr["frame_id"]): fr.get("mask") for fr in frames}
    arm = arm_track(by_index, n_frames, aspect=aspect)

    by_frame: dict[int, list[dict]] = {}
    for item in items:
        if item.get("frame_id") is None or float(item.get("score") or 0) < min_score:
            continue
        by_frame.setdefault(int(item["frame_id"]), []).append(item)

    # every piece of every mask
    pieces: dict[int, list[_Blob]] = {}
    for frame in sampled:
        cand = by_frame.get(int(frame), [])
        if not cand:
            continue
        labels = _decode_label_map(masks.get(int(frame)))
        pieces[int(frame)] = [b for it in cand for b in _blobs(it, labels)]

    # typical bell = median of each frame's largest piece (bleed is thin, the bell is a lump)
    largest = [max(bs, key=lambda b: b.area) for bs in pieces.values() if bs]
    if not largest:
        return _empty(sampled, n_frames)
    typical_area = float(np.median([b.area for b in largest]))
    typical_h = float(np.median([b.height for b in largest]))
    bell_px = typical_h  # bell size in y-normalized units, also the gating scale

    def px(c):  # normalized → aspect-corrected
        return np.array([c[0] * aspect, c[1]])

    # first pass: raw prior (wrist only) to pick pieces; then learn the arm offset
    def pick(frame: int, prior: np.ndarray | None) -> tuple[_Blob | None, float]:
        best, best_cost = None, np.inf
        for b in pieces.get(frame, []):
            frac = b.area / max(typical_area, 1e-12)
            if frac < min_area_fraction or frac > 2.5:
                continue
            d = 0.0 if prior is None else np.linalg.norm(px(b.center) - prior) / bell_px
            if prior is not None and d > 2.5:
                continue
            cost = d + 0.5 * abs(np.log(frac))
            if cost < best_cost:
                best, best_cost = b, cost
        if best is None:
            return None, 0.0
        q = float(np.clip(best.area / typical_area, 0, 1))   # occluded → partial → lower trust
        return best, q

    offset = np.array([0.0, 0.0])   # (along arm, across arm), in bell-heights
    if arm is not None:
        rel = []
        for frame in pieces:
            b, q = pick(frame, arm.wrist[frame])
            if b is None or q < 0.7:
                continue
            u, n = arm.frame_basis(frame)
            v = (px(b.center) - arm.wrist[frame]) / bell_px
            rel.append([v @ u, v @ n])
        if len(rel) >= 3:
            offset = np.median(np.array(rel), axis=0)

    prior = None
    if arm is not None:
        prior = np.empty((n_frames, 2))
        for i in range(n_frames):
            u, n = arm.frame_basis(i)
            prior[i] = arm.wrist[i] + bell_px * (offset[0] * u + offset[1] * n)

    cx = np.full(len(sampled), np.nan)
    cy = np.full(len(sampled), np.nan)
    height = np.full(len(sampled), np.nan)
    quality = np.zeros(len(sampled))
    outlines: dict[int, np.ndarray] = {}
    meas = np.full((n_frames, 2), np.nan)
    w_meas = np.zeros(n_frames)
    for k, frame in enumerate(sampled):
        b, q = pick(int(frame), None if prior is None else prior[frame])
        if b is None:
            continue
        cx[k], cy[k] = b.center
        height[k] = b.height
        quality[k] = q
        meas[frame] = px(b.center)
        w_meas[frame] = q * q
        if q >= 0.7:   # only whole-bell outlines get re-drawn on neighboring frames
            outlines[int(frame)] = b.outline

    path = _fuse(meas, w_meas, prior, None if arm is None else arm.conf, bell_px=bell_px,
                 f=f)
    track = KettlebellTrack(sampled, np.isfinite(cy), cx, cy, height, outlines, [])
    track.quality = quality
    track.offset = offset
    if path is None:
        track.per_frame_cx = np.full(n_frames, np.nan)
        track.per_frame_cy = np.full(n_frames, np.nan)
    else:
        track.per_frame_cx = path[:, 0] / aspect
        track.per_frame_cy = path[:, 1]
    if prior is not None:
        track.prior_cx, track.prior_cy = prior[:, 0] / aspect, prior[:, 1]
    return track


def _empty(sampled: np.ndarray, n_frames: int) -> KettlebellTrack:
    nan = np.full(len(sampled), np.nan)
    t = KettlebellTrack(sampled, np.zeros(len(sampled), bool), nan, nan.copy(), nan.copy())
    t.per_frame_cx = np.full(n_frames, np.nan)
    t.per_frame_cy = np.full(n_frames, np.nan)
    return t


def _fuse(meas: np.ndarray, w_meas: np.ndarray, prior: np.ndarray | None,
          arm_conf: np.ndarray | None, *, bell_px: float, f) -> np.ndarray | None:
    """Smooth path p minimizing  Σ w_m|p−SAM|² + Σ w_p|p−prior'|² + λ Σ |Δ²p|².

    prior' is the arm prior with its slowly varying error vs. SAM taken out, so
    between samples the path follows the arm's motion but SAM's absolute place.
    """
    n = len(meas)
    have = w_meas > 0
    if not have.any() and prior is None:
        return None
    lam = getattr(f, "FUSE_SMOOTHNESS", 2.0)
    w_prior = getattr(f, "FUSE_PRIOR_WEIGHT", 0.25)
    resid_frames = getattr(f, "FUSE_RESIDUAL_FRAMES", 15)

    if prior is not None:
        target = prior.copy()
        if have.sum() >= 2:
            # Drop SAM blips that jump away from their own neighbors (wrong object).
            # Not "far from the arm": once the hands let go, the arm is what's wrong.
            idx = np.where(have)[0]
            r = meas[have] - prior[have]
            keep = np.ones(len(idx), bool)
            for j, fi in enumerate(idx):
                near = (np.abs(idx - fi) <= 4) & (idx != fi)
                if near.sum() >= 2:
                    ref = np.median(meas[idx[near]], axis=0)
                    keep[j] = np.linalg.norm(meas[fi] - ref) < 1.0 * bell_px
            bad = idx[~keep]
            w_meas = w_meas.copy()
            w_meas[bad] = 0.0
            have = w_meas > 0
            if keep.sum() >= 2:
                full = np.full((n, 2), np.nan)
                full[idx[keep]] = r[keep]
                for k in range(2):
                    full[:, k] = _smooth(_interp_nan(full[:, k]), resid_frames)
                target = prior + full
        wp = w_prior * (0.3 + 0.7 * np.clip(arm_conf, 0, 1)) if arm_conf is not None \
            else np.full(n, w_prior)
    else:
        target = np.zeros((n, 2))
        wp = np.zeros(n)
        # no arm: interpolate SAM so the system stays well-posed
        for k in range(2):
            target[:, k] = _interp_nan(np.where(have, meas[:, k], np.nan))
        wp[:] = 1e-3

    W = np.diag(w_meas + wp)
    D = np.diff(np.eye(n), 2, axis=0)
    A = W + lam * D.T @ D
    out = np.empty((n, 2))
    m = np.where(have[:, None], meas, 0.0)
    for k in range(2):
        b = w_meas * m[:, k] + wp * target[:, k]
        out[:, k] = np.linalg.solve(A, b)
    return out
