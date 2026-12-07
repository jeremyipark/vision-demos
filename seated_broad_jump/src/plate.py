"""The weight plate, segmented by SAM 3.1 on a few stills, and the floor it scales.

The first still is the ruler; the rest confirm the plate stayed put. `Ground`
extends the plate's scale to the rest of the floor.
"""

from __future__ import annotations

import base64
import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

CONTENT_OBJECT = "img.segment.masks"
CONTRACT = "sam31-plate-stills-v1"


def read_stills(video: Path, indices: list[int]) -> list[tuple[int, np.ndarray]]:
    cap = cv2.VideoCapture(str(video))
    out = []
    for index in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(index))
        ok, frame = cap.read()
        if ok:
            out.append((int(index), frame))
    cap.release()
    return out


def sample_indices(n_frames: int, count: int) -> list[int]:
    """*count* frames spread over the clip, a little in from each end."""
    if count <= 1:
        return [0]
    lo, hi = 0, max(0, n_frames - 5)
    return [int(round(lo + (hi - lo) * k / (count - 1))) for k in range(count)]


def _jpeg_b64(frame: np.ndarray) -> str:
    ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    if not ok:
        raise RuntimeError("cv2.imencode failed on a plate still")
    return base64.b64encode(buf.tobytes()).decode("ascii")


def request_segment(client, frame: np.ndarray, *, model: str, prompt: str) -> tuple[dict, dict | None]:
    """One still, one call: every instance of *prompt*, with a PNG label map."""
    response = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": [{
            "type": "image_url",
            "image_url": {"url": f"data:image/jpeg;base64,{_jpeg_b64(frame)}"},
        }]}],
        response_format={"type": "json_object"},
        extra_body={"method": "segment", "method_params": {"prompt": prompt, "mask_format": "png"}},
    )
    payload = json.loads(response.choices[0].message.content)
    content = payload.get("content") or {}
    if content.get("object") != CONTENT_OBJECT:
        raise RuntimeError(f"Expected {CONTENT_OBJECT}, got {content.get('object')!r}.")
    return payload, (response.usage.model_dump() if response.usage else None)


# ── cache ────────────────────────────────────────────────────────────────────

def cache_path(video: Path, cache_dir: Path, *, model: str, prompt: str, indices: list[int]) -> Path:
    stat = video.stat()
    key = json.dumps({"video": video.name, "size": stat.st_size, "mtime_ns": stat.st_mtime_ns,
                      "model": model, "prompt": prompt, "indices": indices,
                      "contract": CONTRACT}, sort_keys=True)
    return cache_dir / f"plate.{hashlib.sha256(key.encode()).hexdigest()[:12]}.json"


def save_cache(path: Path, replies: list[dict], *, stamp: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"created": stamp, "replies": replies}))


def load_cache(path: Path):
    if not path.is_file():
        return None
    try:
        blob = json.loads(path.read_text())
        return blob["replies"], blob.get("created", "unknown")
    except (json.JSONDecodeError, KeyError, OSError):
        return None


# ── measuring ────────────────────────────────────────────────────────────────

def _label_map(mask: dict | None) -> np.ndarray | None:
    if not isinstance(mask, dict) or mask.get("format") != "png" or not isinstance(mask.get("data"), str):
        return None
    raw = base64.b64decode(mask["data"].split(",", 1)[-1])
    labels = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    if labels is None:
        return None
    return (labels[:, :, 0] if labels.ndim == 3 else labels).astype(np.uint8)


@dataclass
class PlateSighting:
    frame: int
    cx: float          # center, normalized
    cy: float
    w: float           # extent, normalized
    h: float
    score: float
    outline: np.ndarray   # (N, 2) normalized


def measure(payload: dict, frame: int, *, min_score: float) -> PlateSighting | None:
    """The largest confident instance's largest blob, opened to shed anything stuck to it."""
    content = payload.get("content") or {}
    # Number before filtering, so the positional fallback id matches the label map.
    items = [(k, i) for k, i in enumerate(content.get("items") or [], 1)
             if float(i.get("score") or 0) >= min_score]
    labels = _label_map(content.get("mask"))
    if not items or labels is None:
        return None
    best = None
    for k, item in items:
        mask_id = item.get("instance_id", item.get("mask_id", item.get("track_id", k)))
        m = (labels == int(mask_id)).astype(np.uint8)
        n, comp, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
        if n < 2:
            continue
        big = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        m = (comp == big).astype(np.uint8)
        k_open = max(3, int(stats[big, cv2.CC_STAT_WIDTH] / 3) | 1)
        opened = cv2.morphologyEx(m, cv2.MORPH_OPEN,
                                  cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_open, k_open)))
        if opened.any():
            m = opened
        area = int(m.sum())
        if best is None or area > best[0]:
            best = (area, m, float(item.get("score") or 0))
    if best is None:
        return None
    _, m, score = best
    h, w = m.shape
    ys, xs = np.nonzero(m)
    contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    outline = max(contours, key=cv2.contourArea).reshape(-1, 2).astype(float) / [w, h]
    return PlateSighting(frame=frame, cx=float(xs.mean() / w), cy=float(ys.mean() / h),
                         w=float((xs.max() - xs.min() + 1) / w),
                         h=float((ys.max() - ys.min() + 1) / h), score=score, outline=outline)


@dataclass
class Plate:
    """The ruler: one plate, seen on a few stills."""

    sightings: list[PlateSighting]
    frame_height: int                 # px of the frames the ratio below is in
    diameter_m: float
    moved: list[int] = field(default_factory=list)   # stills that disagree with the first

    @property
    def ref(self) -> PlateSighting:
        return self.sightings[0]

    @property
    def diameter_px(self) -> float:
        """Vertical diameter in px of the inference frame: the median over the stills that agree."""
        hs = [s.h for s in self.sightings if s.frame not in self.moved]
        return float(np.median(hs)) * self.frame_height


def build(sightings: list[PlateSighting], *, frame_height: int, aspect: float,
          diameter_m: float, tolerance: float) -> Plate | None:
    """The first sighting is the ruler; any later one that moved is flagged."""
    sightings = [s for s in sightings if s is not None]
    if not sightings:
        return None
    ref = sightings[0]
    moved = []
    for s in sightings[1:]:
        # In plate diameters; x is scaled by the aspect so both axes are in heights.
        shift = np.hypot((s.cx - ref.cx) * aspect, s.cy - ref.cy) / ref.h
        size = abs(s.h / ref.h - 1)
        if shift > tolerance or size > tolerance:
            moved.append(s.frame)
    return Plate(sightings, frame_height, diameter_m, moved)


# ── the floor ────────────────────────────────────────────────────────────────

@dataclass
class Ground:
    """Floor meters from pixels for a level camera at height H.

    A floor point at row v is ``H / (v - horizon)`` meters per px. The plate's
    floor contact and diameter solve for H. ASSUMPTION: the camera is level.
    """

    width: int
    height: int
    horizon: float          # normalized row of the horizon
    camera_height_m: float
    ankle_height_m: float   # the ankle joint's height above the floor when standing on it

    @classmethod
    def from_plate(cls, plate: "Plate", *, width: int, height: int, horizon: float,
                   ankle_height_m: float) -> "Ground":
        ref = plate.ref
        floor_row = (ref.cy + ref.h / 2) * height          # the disc's contact with the floor
        above = floor_row - horizon * height
        if above <= 0:
            raise RuntimeError("The plate sits above the horizon; the camera can't be level.")
        cam_h = plate.diameter_m * above / plate.diameter_px
        return cls(width, height, horizon, cam_h, ankle_height_m)

    def _below_horizon(self, ankle_v: float) -> float:
        """Pixels from the horizon down to the floor under an ankle at normalized row *ankle_v*."""
        drop = ankle_v * self.height - self.horizon * self.height
        return drop / (1 - self.ankle_height_m / self.camera_height_m)

    def m_per_px(self, ankle_v: float) -> float:
        """Meters per pixel at the depth of a foot whose ankle is at normalized row *ankle_v*."""
        below = self._below_horizon(ankle_v)
        return self.camera_height_m / below if below > 0 else float("nan")

    def x_m(self, u: float, ankle_v: float) -> float:
        """Floor-plane X in meters (0 = the frame's center line) of a foot at (u, ankle_v), normalized."""
        return (u - 0.5) * self.width * self.m_per_px(ankle_v)

    def u_of(self, x_m: float, ankle_v: float) -> float:
        """Inverse of `x_m`: the normalized column of floor X *x_m* at that foot's depth."""
        return 0.5 + x_m / (self.width * self.m_per_px(ankle_v))
