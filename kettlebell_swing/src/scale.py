"""Person-height → meters: the ruler for kettlebell arc velocity.

You give your standing height. The keypoints only span the eyes to the ankles, which
is about 90% of it (no top of head, no feet), so the span is divided by that fraction
before it is matched to your height. The person box is only the fallback: the foot
nearer the camera, hair, headphones and shoes all stretch it, and a foot out of
frame shortens it.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .skeleton import KPT_NAMES

_INDEX = {name: i for i, name in enumerate(KPT_NAMES)}


@dataclass
class Scale:
    """Pixels (as a fraction of frame height) → meters at the athlete's depth."""

    person_height_m: float
    height_norm: float          # full standing height as fraction of frame height
    source: str                 # "keypoints" | "bbox"
    px_per_m: float             # at the export/inference frame height in pixels
    span_norm: float = 0.0      # what was measured: eye→ankle, or the box

    def x_m(self, u: float, *, aspect: float) -> float:
        """Normalized column *u* → meters (origin arbitrary; differences matter)."""
        return float(u) * aspect * self.person_height_m / self.height_norm

    def y_m(self, v: float) -> float:
        """Normalized row *v* → meters (y increases downward in image space)."""
        return float(v) * self.person_height_m / self.height_norm


def _person_span_norm(person: dict, *, min_score: float) -> float | None:
    """Head→ankle span as a fraction of frame height, or None if not posed well."""
    kpts = np.asarray(person.get("kpts_xy") or [], dtype=float)
    scores = np.asarray(person.get("kpts_score") or [], dtype=float)
    if len(kpts) < len(KPT_NAMES) or len(scores) < len(KPT_NAMES):
        return None

    head_idxs = [_INDEX[n] for n in ("nose", "left_ear", "right_ear", "left_eye", "right_eye")]
    ankle_idxs = [_INDEX["left_ankle"], _INDEX["right_ankle"]]
    heads = [kpts[i][1] for i in head_idxs
             if scores[i] >= min_score and tuple(kpts[i]) != (0.0, 0.0)]
    ankles = [kpts[i][1] for i in ankle_idxs
              if scores[i] >= min_score and tuple(kpts[i]) != (0.0, 0.0)]
    if not heads or not ankles:
        return None
    span = float(np.median(ankles) - np.min(heads))
    return span if span > 0.15 else None


def _bbox_height_norm(person: dict) -> float | None:
    box = person.get("bbox_xywh")
    if not (isinstance(box, (list, tuple)) and len(box) == 4):
        return None
    h = float(box[3])
    return h if h > 0.15 else None


def estimate(by_index: dict[int, list[dict]], *, person_height_m: float,
             frame_height_px: int, min_score: float = 0.3,
             upright_percentile: float = 90.0, eye_to_ankle: float = 0.90) -> Scale:
    """Build a Scale from the tallest (most upright) moments in the clip."""
    key_spans, box_spans = [], []
    for persons in by_index.values():
        if not persons:
            continue
        person = persons[0]
        ks = _person_span_norm(person, min_score=min_score)
        if ks is not None:
            key_spans.append(ks)
        bs = _bbox_height_norm(person)
        if bs is not None:
            box_spans.append(bs)

    if key_spans:
        span_norm = float(np.percentile(key_spans, upright_percentile))
        height_norm = span_norm / eye_to_ankle
        source = "keypoints"
    elif box_spans:
        span_norm = height_norm = float(np.percentile(box_spans, upright_percentile))
        source = "bbox"
    else:
        # Last resort: assume the athlete fills ~55% of a landscape frame.
        span_norm = height_norm = 0.55
        source = "default"

    height_norm = max(height_norm, 0.2)
    px_per_m = frame_height_px * height_norm / person_height_m
    return Scale(person_height_m=person_height_m, height_norm=height_norm,
                 source=source, px_per_m=px_per_m, span_norm=span_norm)
