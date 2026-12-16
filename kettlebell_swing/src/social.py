"""Folders for the files you post. Each run of compare_sets.py, power_share.py or power_stats.py
starts a new ``data/output/social_<timestamp>/``, so older versions stay put. It begins as a copy
of the newest folder, so the newest one always holds the latest of everything: the video, its
thumbnail and the graph. Upload from there."""

from __future__ import annotations

import shutil
from datetime import datetime
from pathlib import Path


def latest(output_dir: Path) -> Path | None:
    found = sorted(p for p in Path(output_dir).glob("social_[0-9]*") if p.is_dir())
    return found[-1] if found else None


def new_folder(output_dir: Path, stamp_format: str) -> Path:
    """A new social_<timestamp>/, started as a copy of the newest one."""
    prev = latest(output_dir)
    folder = Path(output_dir) / f"social_{datetime.now().strftime(stamp_format)}"
    if folder.exists():             # two runs in the same second share a folder
        return folder
    folder.mkdir(parents=True)
    if prev:
        for f in prev.iterdir():
            if f.is_file():
                shutil.copy2(f, folder / f.name)
    return folder
