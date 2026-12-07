"""The Gateway request and the shape of what comes back."""

from __future__ import annotations

import base64
import hashlib
import json
from pathlib import Path

from .skeleton import KPT_NAMES

CONTENT_OBJECT_KPTS = "vid.pose.kpts"

# Bump when the request or response shape changes, so old caches miss instead of crashing.
CONTRACT = "flat-envelope-v1"


def build_request(*, every_frame: bool, fps: float, n_frames: int,
                  video_fps: float, video_max_frames, precision: int) -> dict:
    """The request's ``extra_body``, which also keys the cache.

    ``video_fps`` sets detector cadence; ``video_max_frames`` caps frames posed and billed.
    """
    if every_frame:
        video_fps, video_max_frames = fps, n_frames

    extra_body = {"method": "pose", "video_fps": video_fps, "precision": precision}
    if video_max_frames is not None:
        extra_body["video_max_frames"] = video_max_frames
    return extra_body


def encode_video(video: Path) -> str:
    """The clip as base64, for the upload. Only read on a cache miss."""
    return base64.b64encode(video.read_bytes()).decode("ascii")


def unwrap(payload: dict) -> tuple[list[dict], dict[int, list[dict]]]:
    """Group flat person records by `frame_id`; `frames` keeps empty frames as gaps.

    Callers that rebind `frame["persons"]` must rebuild `by_index`.
    Joint order is checked against COCO-17.
    """
    content = payload.get("content")
    if not isinstance(content, dict):
        raise RuntimeError(f"Unexpected response envelope: {json.dumps(payload)[:400]}")

    got = content.get("object")
    if got != CONTENT_OBJECT_KPTS:
        raise RuntimeError(
            f"Expected a video pose payload ({CONTENT_OBJECT_KPTS}), got {got!r}. "
            "Did the request send an image_url instead of a video_url?"
        )

    labels = content.get("kpts_labels")
    if labels is not None and list(labels) != KPT_NAMES:
        raise RuntimeError(
            f"The model returned {len(labels)} joints in an order this demo does "
            f"not know: {list(labels)}. src/skeleton.py is written against COCO-17."
        )

    by_index: dict[int, list[dict]] = {
        int(f["frame_id"]): [] for f in content.get("frames") or []}
    for person in content.get("items") or []:
        index = person.get("frame_id")
        if index is not None:
            by_index.setdefault(int(index), []).append(person)

    frames = [{"index": i, "persons": by_index[i]} for i in sorted(by_index)]
    return frames, by_index


def request_poses(client, *, model: str, video_b64: str,
                  extra_body: dict) -> tuple[dict, dict | None]:
    """One blocking chat-completions call, returning ``(payload, usage)``."""
    response = client.chat.completions.create(
        model=model,
        messages=[{
            "role": "user",
            "content": [{
                "type": "video_url",
                "video_url": {"url": f"data:video/mp4;base64,{video_b64}"},
            }],
        }],
        response_format={"type": "json_object"},
        extra_body=extra_body,
    )
    payload = json.loads(response.choices[0].message.content)
    usage = response.usage.model_dump() if response.usage else None
    return payload, usage


def cache_path(video: Path, cache_dir: Path, *, model: str, extra_body: dict) -> Path:
    """Cache file for this request, keyed on the video, model and every request field."""
    stat = video.stat()
    key = json.dumps(
        {
            "video": video.name,
            "size": stat.st_size,
            "mtime_ns": stat.st_mtime_ns,
            "model": model,
            "extra_body": extra_body,
            "contract": CONTRACT,
        },
        sort_keys=True,
    )
    digest = hashlib.sha256(key.encode()).hexdigest()[:12]
    return cache_dir / f"poses.{digest}.json"


def save_cache(path: Path, payload: dict, usage: dict | None, timing_dict: dict,
               *, stamp: str) -> None:
    """Store the response plus the timings it was actually measured with."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({
        "created": stamp,
        "payload": payload,
        "usage": usage,
        "timing": timing_dict,
    }))


def load_cache(path: Path) -> tuple[dict, dict | None, dict, str] | None:
    """Read a cached response, or None if it is missing or unreadable."""
    if not path.is_file():
        return None
    try:
        blob = json.loads(path.read_text())
        return blob["payload"], blob.get("usage"), blob.get("timing") or {}, blob.get(
            "created", "unknown")
    except (json.JSONDecodeError, KeyError, OSError):
        return None


def _area(box) -> float:
    return float(box[2] * box[3])


def _iou(a, b) -> float:
    """Intersection over union for two normalized ``[x, y, w, h]`` boxes."""
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    x0, y0 = max(ax, bx), max(ay, by)
    x1, y1 = min(ax + aw, bx + bw), min(ay + ah, by + bh)
    inter = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    union = aw * ah + bw * bh - inter
    return float(inter / union) if union > 0 else 0.0


def dedupe(frames: list[dict], *, max_persons: int | None, iou: float) -> int:
    """Collapse duplicate boxes per frame. Returns how many were dropped.

    Track handoffs briefly double-report one body; keep the best match to the
    previous frame, then the larger box.
    """
    previous = None
    dropped = 0

    for frame in frames:
        persons = frame.get("persons") or []
        if not persons:
            continue

        order = sorted(
            persons,
            key=lambda p: (
                -(_iou(p["bbox_xywh"], previous) if previous is not None else 0.0),
                -_area(p["bbox_xywh"]),
            ),
        )

        kept: list[dict] = []
        for person in order:
            if all(_iou(person["bbox_xywh"], k["bbox_xywh"]) < iou for k in kept):
                kept.append(person)

        if max_persons:
            kept = kept[:max_persons]

        dropped += len(persons) - len(kept)
        frame["persons"] = kept
        if kept:
            previous = kept[0]["bbox_xywh"]

    return dropped
