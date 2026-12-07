"""Measure every seated broad jump in a clip, in meters, off a weight plate in shot.

    python main.py                        # every clip in data/input/
    python main.py data/input/round.mov   # just this one
    python main.py -h                     # every flag
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

import config as cfg
from src import jumps as jumps_mod, plate as plate_mod, pose, render, video
from src.env import load_api_key

console = Console()


def rule(step: int, title: str) -> None:
    console.rule(f"[bold cyan]{step}[/] {title}", align="left")


def kv(pairs: dict, title: str | None = None) -> None:
    table = Table.grid(padding=(0, 2))
    table.add_column(style="dim", justify="right")
    table.add_column()
    for key, value in pairs.items():
        table.add_row(key, str(value))
    console.print(Panel(table, title=title, title_align="left", expand=False) if title else table)


def rel(path: Path) -> Path:
    try:
        return path.relative_to(cfg.PROJECT_DIR)
    except ValueError:
        return path


def stamp_now() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def prepare(clip: Path, height, label: str, *, tonemap: str | None, n_frames: int,
            width: int | None = None) -> Path:
    """Convert *clip* to *height*, or to *width* if given (None = source), reusing a cached copy."""
    path = video.cache_path(clip, cfg.CACHE_DIR, target_height=height,
                            trim_seconds=cfg.TRIM_SECONDS, crf=cfg.CONVERT_CRF,
                            tonemap=tonemap, target_width=width)
    if path.is_file() and not cfg.FORCE_RECONVERT:
        console.print(f"  [green]cache hit[/] ({label}): [dim]{rel(path)}[/]")
    else:
        console.print(f"  [yellow]converting[/] ({label})")
        video.convert(clip, path, target_height=height, trim_seconds=cfg.TRIM_SECONDS,
                      crf=cfg.CONVERT_CRF, total_frames=n_frames, console=console,
                      tonemap=tonemap, target_width=width)
    return path


def client_for(api_key: str):
    from openai import OpenAI

    return OpenAI(base_url=cfg.GATEWAY_BASE_URL, api_key=api_key,
                  timeout=cfg.REQUEST_TIMEOUT, max_retries=1)


def find_plate(api_key: str, mp4: Path, info: video.VideoInfo) -> tuple[plate_mod.Plate | None, float]:
    """SAM 3.1 on a few stills; the first sighting is the ruler. Returns ``(plate, cost)``."""
    indices = plate_mod.sample_indices(info.n_frames, cfg.PLATE_SAMPLES)
    cache = plate_mod.cache_path(mp4, cfg.CACHE_DIR, model=cfg.PLATE_MODEL,
                                 prompt=cfg.PLATE_PROMPT, indices=indices)
    cached = plate_mod.load_cache(cache) if cfg.REUSE_PLATE else None
    cost = 0.0
    if cached is not None:
        replies, created = cached
        console.print(f"  [green]cache hit[/]: plate from [dim]{created}[/]; no gateway call")
    else:
        client = client_for(api_key)
        replies = []
        with console.status(f"[cyan]SAM is looking for the plate on {len(indices)} stills…[/]",
                            spinner="dots"):
            for index, frame in plate_mod.read_stills(mp4, indices):
                payload, usage = plate_mod.request_segment(client, frame, model=cfg.PLATE_MODEL,
                                                           prompt=cfg.PLATE_PROMPT)
                replies.append({"frame": index, "payload": payload, "usage": usage})
                cost += float((usage or {}).get("cost") or 0)
        plate_mod.save_cache(cache, replies, stamp=stamp_now())

    sightings = [plate_mod.measure(r["payload"], r["frame"], min_score=cfg.PLATE_MIN_SCORE)
                 for r in replies]
    for r, s in zip(replies, sightings):
        console.print(f"  frame [dim]{r['frame']:>5}[/]: " + (
            "[yellow]no plate[/]" if s is None else
            f"plate at ({s.cx:.3f}, {s.cy:.3f}), {s.h * info.height:.0f} px tall, score {s.score:.2f}"))
    plate = plate_mod.build(sightings, frame_height=info.height, aspect=info.width / info.height,
                            diameter_m=cfg.PLATE_DIAMETER_M, tolerance=cfg.PLATE_MOVE_TOLERANCE)
    return plate, cost


def pose_clip(api_key: str, mp4: Path, info: video.VideoInfo) -> dict:
    """ViTPose on every frame of *mp4*, from the cache when it matches."""
    extra_body = pose.build_request(
        every_frame=cfg.EVERY_FRAME, fps=info.fps, n_frames=info.n_frames,
        video_fps=cfg.VIDEO_FPS, video_max_frames=cfg.VIDEO_MAX_FRAMES, precision=cfg.PRECISION)
    cache = pose.cache_path(mp4, cfg.CACHE_DIR, model=cfg.POSE_MODEL, extra_body=extra_body)
    cached = pose.load_cache(cache) if cfg.REUSE_POSES else None
    seconds = None
    if cached is not None:
        payload, usage, _, created = cached
        console.print(f"  [green]cache hit[/]: poses from [dim]{created}[/]; no gateway call")
    else:
        t0 = time.perf_counter()
        with console.status("[cyan]waiting on the gateway[/]; ViTPose on every frame…",
                            spinner="dots"):
            payload, usage = pose.request_poses(client_for(api_key), model=cfg.POSE_MODEL,
                                                video_b64=pose.encode_video(mp4),
                                                extra_body=extra_body)
        seconds = time.perf_counter() - t0
        pose.save_cache(cache, payload, usage, {}, stamp=stamp_now())
        console.print(f"  [green]done in {seconds:.1f}s[/]")

    frames, _ = pose.unwrap(payload)
    dropped = pose.dedupe(frames, max_persons=cfg.MAX_PERSONS, iou=cfg.PERSON_IOU_THRESHOLD)
    return {
        "frames": frames,
        "by_index": {f["index"]: f["persons"] for f in frames},
        "extra_body": extra_body,
        "dropped": dropped,
        "seconds": seconds,
        "cost": 0.0 if cached is not None else float((usage or {}).get("cost") or 0),
    }


def summary_text(analysis, *, source: str, plate, ground) -> str:
    lines = [f"Seated broad jump: {source}", ""]
    if not analysis.jumps:
        lines.append("No jumps found.")
    for j in analysis.jumps:
        lines.append(f"  jump {j.number}: {j.distance:.2f} m  "
                     f"(takeoff {j.takeoff_frame / analysis.fps:.1f}s, "
                     f"landing {j.landing_frame / analysis.fps:.1f}s)")
    if analysis.jumps:
        d = [j.distance for j in analysis.jumps]
        lines += ["", f"  best {max(d):.2f} m · mean {np.mean(d):.2f} m · spread {max(d) - min(d):.2f} m"]
    lines += ["",
              f"Ruler: a {cfg.PLATE_DIAMETER_M * 100:.0f} cm plate, {plate.diameter_px:.0f} px tall "
              f"({cfg.PLATE_DIAMETER_M / plate.diameter_px * 1000:.2f} mm/px at the plate).",
              f"Floor model: level camera {ground.camera_height_m:.2f} m up; at the athlete "
              f"{analysis.m_per_u / ground.width * 1000:.2f} mm/px.",
              "Distance: the feet at the start (mean ankle) to the "
              + ("midpoint of the ankles" if cfg.DISTANCE_POINT == "mean_ankle" else "rear ankle")
              + " at touchdown, horizontally on the floor."]
    return "\n".join(lines) + "\n"


def run_clip(api_key: str, clip: Path) -> dict:
    t_start = time.perf_counter()

    # ── 2. Source ────────────────────────────────────────────────────────────
    rule(2, "Source video")
    src_info = video.probe_source(clip)
    kv({
        "path": rel(clip),
        "size": f"{clip.stat().st_size / 1e6:.1f} MB",
        "codec": f"{src_info['codec']} ({src_info['pix_fmt']})",
        "stored": f"{src_info['width']}x{src_info['height']}",
        "color": f"{src_info['color_primaries'] or '?'} / {src_info['color_transfer'] or '?'}"
                 + ("  [yellow](HDR)[/]" if src_info["is_hdr"] else "  [dim](SDR)[/]"),
        "frames": f"{src_info['n_frames']} ({src_info['duration']:.1f}s)",
    })

    # ── 3. Convert (cached) ──────────────────────────────────────────────────
    rule(3, "Convert to MP4")
    tonemap, reason = video.tonemap_filter(src_info, mode=cfg.TONEMAP, algorithm=cfg.TONEMAP_ALGORITHM)
    infer_tonemap = tonemap if cfg.TONEMAP_INFERENCE else None
    console.print(f"  tone-map: {'[green]on[/] — ' if tonemap else ''}{reason}")
    mp4 = prepare(clip, cfg.INFERENCE_HEIGHT, "inference", tonemap=infer_tonemap,
                  n_frames=src_info["n_frames"])
    info = video.inspect(mp4)
    console.print(f"  inference [bold]{info}[/]")
    square = cfg.EXPORT_SQUARE and cfg.EXPORT_HEIGHT
    if not square and cfg.EXPORT_HEIGHT == cfg.INFERENCE_HEIGHT and tonemap == infer_tonemap:
        export_info = info
    else:
        export_info = video.inspect(prepare(clip, None if square else cfg.EXPORT_HEIGHT, "export",
                                            tonemap=tonemap, n_frames=src_info["n_frames"],
                                            width=cfg.EXPORT_HEIGHT if square else None))
        console.print(f"  export    [bold]{export_info}[/]")

    # ── 4. Plate: SAM 3.1 ────────────────────────────────────────────────────
    rule(4, "Plate (SAM 3.1): the ruler")
    plate, plate_cost = find_plate(api_key, mp4, info)
    if plate is None:
        raise RuntimeError(f"SAM found no {cfg.PLATE_PROMPT!r} in any still, so there is no ruler. "
                           "Try another PLATE_PROMPT in config.py.")
    if plate.moved:
        console.print(f"  [yellow]the plate moved[/] on frames {plate.moved}; "
                      "the first still is used as the ruler")
    ground = plate_mod.Ground.from_plate(plate, width=info.width, height=info.height,
                                         horizon=cfg.CAMERA_HORIZON,
                                         ankle_height_m=cfg.ANKLE_HEIGHT_M)
    kv({"diameter": f"{plate.diameter_px:.0f} px = {cfg.PLATE_DIAMETER_M:.2f} m",
        "at the plate": f"{cfg.PLATE_DIAMETER_M / plate.diameter_px * 1000:.2f} mm/px",
        "stayed put": "yes" if not plate.moved else f"no (frames {plate.moved})",
        "camera height": f"{ground.camera_height_m:.2f} m (level camera)",
        "cost": f"${plate_cost:.4f}"}, title="plate")

    # ── 5. Pose: ViTPose ─────────────────────────────────────────────────────
    rule(5, "Pose (ViTPose)")
    posed = pose_clip(api_key, mp4, info)
    n_posed = sum(1 for f in posed["frames"] if f["persons"])
    kv({"model": cfg.POSE_MODEL, "frames with a person": f"{n_posed} of {info.n_frames}",
        "cost": f"${posed['cost']:.4f}"}, title="pose")

    # ── 6. Jumps ─────────────────────────────────────────────────────────────
    rule(6, "Jumps")
    analysis = jumps_mod.analyze(posed["frames"], info.n_frames, info.fps, ground=ground, cfg=cfg)
    console.print(f"  at the athlete: [bold]{analysis.m_per_u / info.width * 1000:.2f} mm/px[/] "
                  f"[dim](the plate: {cfg.PLATE_DIAMETER_M / plate.diameter_px * 1000:.2f})[/]")
    if analysis.jumps:
        table = Table(box=None, pad_edge=False)
        for col in ("jump", "takeoff", "landing", "direction", "distance"):
            table.add_column(col, justify="right", style="dim" if col == "jump" else None)
        best = max(j.distance for j in analysis.jumps)
        for j in analysis.jumps:
            table.add_row(str(j.number), f"{j.takeoff_frame / info.fps:.1f}s",
                          f"{j.landing_frame / info.fps:.1f}s",
                          "→" if j.direction > 0 else "←",
                          f"[bold {'green' if j.distance == best else 'cyan'}]{j.distance:.2f} m[/]")
        console.print(Panel(table, title=f"[bold green]{len(analysis.jumps)} jumps[/] · best "
                                         f"[bold]{best:.2f} m[/]", title_align="left", expand=False))
    else:
        console.print("  [yellow]no jumps found[/]")

    # ── 7. Output ────────────────────────────────────────────────────────────
    rule(7, "Render")
    stamp = datetime.now().strftime(cfg.RUN_STAMP_FORMAT)
    run_dir = cfg.OUTPUT_DIR / stamp
    n = 2
    while run_dir.exists():
        run_dir = cfg.OUTPUT_DIR / f"{stamp}-{n}"
        n += 1
    run_dir.mkdir(parents=True)

    raw = run_dir / "_raw.mp4"
    t0 = time.perf_counter()
    spans = (render.highlight_spans(analysis, info.n_frames, before=cfg.HIGHLIGHT_BEFORE_SECONDS,
                                    after=cfg.HIGHLIGHT_AFTER_SECONDS,
                                    exit_hold=cfg.HIGHLIGHT_EXIT_SECONDS)
             if cfg.HIGHLIGHTS and analysis.jumps else None)
    if spans:
        kept = sum(b - a for a, b in spans) / info.fps
        console.print(f"  highlight reel: {len(spans)} jumps, {kept:.1f}s of {info.duration:.1f}s")
    stats = render.render(export_info, by_index=posed["by_index"], analysis=analysis,
                          ground=ground, plate=plate, n_frames=info.n_frames, dst=raw, cfg=cfg,
                          console=console,
                          spans=spans)
    render_seconds = time.perf_counter() - t0
    out_video = run_dir / f"{clip.stem}_broad_jump.mp4"
    video.encode_h264(raw, out_video, crf=cfg.OUTPUT_CRF)
    raw.unlink(missing_ok=True)
    console.print(f"  video  -> [dim]{rel(out_video)}[/] "
                  f"({out_video.stat().st_size / 1e6:.1f} MB, {render_seconds:.1f}s)")

    rows = [j.summary(info.fps) for j in analysis.jumps]
    (run_dir / "jumps.json").write_text(json.dumps({
        "source": clip.name, "fps": info.fps, "jumps": rows, "rejected": analysis.rejected}, indent=2))
    with (run_dir / f"{clip.stem}_jumps.csv").open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]) if rows else ["jump"])
        writer.writeheader()
        writer.writerows(rows)
    (run_dir / "summary.txt").write_text(summary_text(analysis, source=clip.name, plate=plate,
                                                      ground=ground))

    total = time.perf_counter() - t_start
    cost = plate_cost + posed["cost"]
    (run_dir / "run.json").write_text(json.dumps({
        "stamp": run_dir.name, "total_seconds": round(total, 2),
        # Project-relative where possible, so a shared run.json doesn't carry your home directory.
        "input": {"path": str(rel(clip)), **src_info},
        "converted": {"path": str(rel(mp4)), "width": info.width, "height": info.height,
                      "fps": info.fps, "n_frames": info.n_frames},
        "plate": {"model": cfg.PLATE_MODEL, "prompt": cfg.PLATE_PROMPT,
                  "diameter_m": cfg.PLATE_DIAMETER_M, "diameter_px": round(plate.diameter_px, 1),
                  "stills": [s.frame for s in plate.sightings], "moved": plate.moved,
                  "camera_height_m": round(ground.camera_height_m, 3),
                  "horizon": cfg.CAMERA_HORIZON},
        "pose": {"model": cfg.POSE_MODEL, "extra_body": posed["extra_body"], "frames_posed": n_posed},
        "jumps": rows,
        "cost_usd": {"plate": round(plate_cost, 6), "pose": round(posed["cost"], 6),
                     "total": round(cost, 6)},
        "render": {**stats, "highlights": bool(spans), "seconds": round(render_seconds, 2), "credit": cfg.CREDIT},
    }, indent=2))

    console.print()
    kv({"plate": f"${plate_cost:.4f}", "pose": f"${posed['cost']:.4f}",
        "total": f"[bold]${cost:.4f}[/]"}, title="cost")
    console.rule(f"[bold green]done[/] in {total:.1f}s", align="left")
    console.print(f"  [bold]{rel(run_dir)}/[/]\n")
    return {"jumps": [j.distance for j in analysis.jumps], "cost": cost, "output": run_dir}


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Measure every seated broad jump in a clip, in meters, off a weight plate in "
                    "shot. Flags override config.py for this run only.")
    parser.add_argument("inputs", nargs="*", type=Path, metavar="CLIP|DIR",
                        help=f"clips, or folders of clips, to run (config: {rel(cfg.INPUT)})")
    parser.add_argument("--plate", type=float, metavar="METERS",
                        help=f"the plate's diameter (config: {cfg.PLATE_DIAMETER_M:g})")
    parser.add_argument("--trim", type=float, metavar="SECONDS",
                        help="use only the first SECONDS of each clip, for a quick test")
    parser.add_argument("--uncut", action="store_true",
                        help="the whole clip, not just the jumps back to back")
    parser.add_argument("--fresh", action="store_true",
                        help="ignore the cached plate and poses and call the models again")
    credit = parser.add_argument_group("credit", "the lines in the panel's corner")
    credit.add_argument("--li", metavar="TEXT", help='LinkedIn, e.g. "Your Name"')
    credit.add_argument("--x", metavar="HANDLE", help="X handle")
    credit.add_argument("--ig", metavar="HANDLE", help="Instagram handle")
    credit.add_argument("--no-credit", action="store_true", help="no credit at all")
    return parser.parse_args(argv)


def apply_args(args: argparse.Namespace) -> None:
    if args.plate:
        cfg.PLATE_DIAMETER_M = args.plate
    if args.trim:
        cfg.TRIM_SECONDS = args.trim
    if args.fresh:
        cfg.REUSE_POSES = cfg.REUSE_PLATE = False
    if args.uncut:
        cfg.HIGHLIGHTS = False

    def at(handle):
        return handle if handle.startswith("@") else f"@{handle}"

    handles = [(label, value) for label, value in
               (("LI", args.li), ("X", args.x and at(args.x)), ("IG", args.ig and at(args.ig)))
               if value]
    if args.no_credit:
        cfg.CREDIT = []
    elif handles:
        cfg.CREDIT = handles


def find_clips(inputs: list[Path]) -> list[Path]:
    clips: list[Path] = []
    for item in inputs:
        path = item.expanduser().resolve()
        if path.is_dir():
            clips += sorted(p for p in path.iterdir()
                            if p.is_file() and not p.name.startswith(".")
                            and p.suffix.lower() in cfg.VIDEO_EXTENSIONS)
        elif path.is_file():
            clips.append(path)
        else:
            console.print(f"[red]Not found:[/] {item}")
    return list(dict.fromkeys(clips))


def main(argv=None) -> int:
    args = parse_args(argv)
    apply_args(args)
    clips = find_clips(args.inputs or [cfg.INPUT])
    console.print()
    console.rule("[bold]Seated broad jump: distance off a weight plate[/]", align="center")
    if not clips:
        console.print(f"[red]No clips to run.[/] Put a video in {rel(cfg.INPUT)}/, "
                      "or pass one: python main.py path/to/clip.mov")
        return 1

    rule(1, "API key")
    api_key, source = load_api_key(cfg.PROJECT_DIR)
    console.print(f"  key loaded from [green]{source}[/]")

    results: dict[str, dict | str] = {}
    for n, clip in enumerate(clips, 1):
        if len(clips) > 1:
            console.print()
            console.rule(f"[bold magenta]round {n}/{len(clips)}[/] {clip.name}", align="left")
        try:
            results[clip.name] = run_clip(api_key, clip)
        except KeyboardInterrupt:
            raise
        except Exception as exc:
            console.print(f"\n[red]error on {clip.name}:[/] {exc}")
            results[clip.name] = str(exc).splitlines()[0][:100]

    if len(clips) > 1:
        table = Table(title="rounds", box=None, pad_edge=False, title_justify="left")
        for col in ("clip", "jumps", "distances", "best", "cost", "output"):
            table.add_column(col)
        for name, r in results.items():
            if isinstance(r, str):
                table.add_row(name, "[red]failed[/]", r, "", "", "")
            else:
                d = r["jumps"]
                table.add_row(name, str(len(d)), "  ".join(f"{x:.2f}" for x in d),
                              f"{max(d):.2f} m" if d else "—", f"${r['cost']:.3f}",
                              str(rel(r["output"])))
        console.print(table)
    return 0 if all(not isinstance(r, str) for r in results.values()) else 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        console.print("\n[yellow]interrupted[/]")
        sys.exit(130)
