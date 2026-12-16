"""Track kettlebell swings (ViTPose + SAM 3.1): reps and peak velocity per set.

    python main.py                        # every clip in data/input/
"""

from __future__ import annotations

import argparse
import base64
import json
import re
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

import config as cfg
from src import (biomech as bio, biomech_plot, kettlebell as kb_mod, pose, render, reps,
                 scale as scale_mod, thumbs, video)
from src.env import load_api_key
from src.sets_plot import velocity_sets_plot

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


def set_number(clip: Path) -> int:
    m = re.match(r"set(\d+)_", clip.name, re.I)
    return int(m.group(1)) if m else 0


def track_kettlebell(client, mp4: Path, video_b64: str, plan, *, fps: float) -> tuple[dict, dict]:
    parts, usages = [], []
    for n, (start, length) in enumerate(plan):
        clip = mp4
        if len(plan) > 1:
            clip = cfg.CACHE_DIR / f"{mp4.stem}.seg{n}_{start}_{length}.mp4"
            if not clip.is_file():
                video.segment(mp4, clip, start_frame=start, n_frames=length, fps=fps)
        with console.status(
            f"[cyan]waiting on the gateway[/]; SAM tracking kettlebell "
            f"({n + 1}/{len(plan)})…", spinner="dots"):
            part, usage = kb_mod.request_track(
                client, model=cfg.KETTLEBELL_MODEL,
                video_b64=video_b64 if clip is mp4 else base64.b64encode(
                    clip.read_bytes()).decode("ascii"),
                prompt=cfg.KETTLEBELL_PROMPT, skip_frames=cfg.KETTLEBELL_TRACK_STRIDE,
                max_frames=cfg.KETTLEBELL_TRACK_MAX_FRAMES, fps=fps)
        parts.append(kb_mod.shift(part, frame_offset=start, track_offset=n * 1000))
        usages.append(usage or {})
    return kb_mod.concat(parts), {"cost": sum(u.get("cost") or 0.0 for u in usages)}


def run_clip(api_key: str) -> dict:
    t_start = time.perf_counter()

    rule(2, "Source video")
    src_info = video.probe_source(cfg.INPUT_VIDEO)
    kv({
        "path": rel(cfg.INPUT_VIDEO),
        "size": f"{cfg.INPUT_VIDEO.stat().st_size / 1e6:.1f} MB",
        "stored": f"{src_info['width']}x{src_info['height']}",
        "rotation": f"{src_info['rotation']}°",
        "frames": f"{src_info['n_frames']} ({src_info['duration']:.1f}s)",
        "set": set_number(cfg.INPUT_VIDEO) or "—",
    })

    rule(3, "Convert to MP4")
    tonemap, tonemap_reason = video.tonemap_filter(
        src_info, mode=cfg.TONEMAP, algorithm=cfg.TONEMAP_ALGORITHM)
    infer_tonemap = tonemap if cfg.TONEMAP_INFERENCE else None
    console.print(f"  tone-map: {'[green]on[/] — ' if tonemap else ''}{tonemap_reason}")

    def prepare(height, label: str, tonemap_filter: str | None) -> Path:
        path = video.cache_path(cfg.INPUT_VIDEO, cfg.CACHE_DIR, target_height=height,
                                trim_seconds=cfg.TRIM_SECONDS, crf=cfg.CONVERT_CRF,
                                tonemap=tonemap_filter)
        if path.is_file() and not cfg.FORCE_RECONVERT:
            console.print(f"  [green]cache hit[/] ({label}): [dim]{rel(path)}[/]")
        else:
            console.print(f"  [yellow]converting[/] ({label})")
            video.convert(cfg.INPUT_VIDEO, path, target_height=height,
                          trim_seconds=cfg.TRIM_SECONDS, crf=cfg.CONVERT_CRF,
                          total_frames=src_info["n_frames"], console=console,
                          tonemap=tonemap_filter)
        return path

    mp4 = prepare(cfg.INFERENCE_HEIGHT, "inference", infer_tonemap)
    info = video.inspect(mp4)
    console.print(f"  inference [bold]{info}[/]  ({mp4.stat().st_size / 1e6:.1f} MB)")
    if cfg.EXPORT_HEIGHT == cfg.INFERENCE_HEIGHT and tonemap == infer_tonemap:
        export_info = info
    else:
        export_info = video.inspect(prepare(cfg.EXPORT_HEIGHT, "export", tonemap))
        console.print(f"  export    [bold]{export_info}[/]")

    from openai import OpenAI
    client = OpenAI(base_url=cfg.OPENAI_BASE_URL, api_key=api_key,
                    timeout=cfg.VIDEO_REQUEST_TIMEOUT, max_retries=1)
    costs: dict[str, float] = {}
    seconds: dict[str, float] = {}

    rule(4, "Pose (ViTPose)")
    video_b64, extra_body = pose.build_request(
        mp4, every_frame=cfg.EVERY_FRAME, fps=info.fps, n_frames=info.n_frames,
        video_fps=cfg.VIDEO_FPS, video_max_frames=cfg.VIDEO_MAX_FRAMES, precision=cfg.PRECISION)
    poses_cache = pose.cache_path(mp4, cfg.CACHE_DIR, model=cfg.POSE_MODEL, extra_body=extra_body)
    cached = pose.load_cache(poses_cache) if cfg.REUSE_POSES else None
    if cached is not None:
        payload, usage, _, created = cached
        console.print(f"  [green]cache hit[/]: poses from [dim]{created}[/]")
    else:
        t0 = time.perf_counter()
        with console.status("[cyan]waiting on the gateway[/]; ViTPose…", spinner="dots"):
            payload, usage = pose.request_poses(client, model=cfg.POSE_MODEL,
                                                video_b64=video_b64, extra_body=extra_body)
        seconds["pose"] = time.perf_counter() - t0
        pose.save_cache(poses_cache, payload, usage, {}, stamp=stamp_now())
        console.print(f"  [green]done in {seconds['pose']:.1f}s[/]")
    costs["pose"] = 0.0 if cached is not None else float((usage or {}).get("cost") or 0)

    frames, by_index = pose.unwrap(payload)
    dropped = pose.dedupe(frames, max_persons=cfg.MAX_PERSONS, iou=cfg.PERSON_IOU_THRESHOLD)
    by_index = {f["index"]: f["persons"] for f in frames}
    n_posed = sum(1 for f in frames if f["persons"])
    kv({"model": cfg.POSE_MODEL,
        "frames with a person": f"{n_posed} of {info.n_frames}",
        "duplicates dropped": dropped,
        "cost": f"${costs['pose']:.4f}"}, title="pose")

    rule(5, "Scale (person height)")
    scale = scale_mod.estimate(
        by_index, person_height_m=cfg.PERSON_HEIGHT_M, frame_height_px=info.height,
        min_score=cfg.SCALE_MIN_SCORE, upright_percentile=cfg.SCALE_UPRIGHT_PERCENTILE,
        eye_to_ankle=cfg.EYE_TO_ANKLE_FRACTION)
    kv({"assumed height": f"{cfg.PERSON_HEIGHT_CM:g} cm",
        "measured span": f"{scale.span_norm:.3f} of frame height ({scale.source})",
        "px per m": f"{scale.px_per_m:.1f}"}, title="ruler")

    rule(6, "Kettlebell (SAM 3.1)")
    plan = kb_mod.segment_plan(info.n_frames, cfg.KETTLEBELL_TRACK_STRIDE,
                               max_frames=cfg.KETTLEBELL_TRACK_MAX_FRAMES)
    kb_settings = {"stride": cfg.KETTLEBELL_TRACK_STRIDE,
                   "max_frames": cfg.KETTLEBELL_TRACK_MAX_FRAMES, "segments": len(plan),
                   "track_fps": round(info.fps / max(cfg.KETTLEBELL_TRACK_STRIDE, 1), 4)}
    kb_cache = kb_mod.cache_path(mp4, cfg.CACHE_DIR, model=cfg.KETTLEBELL_MODEL,
                                 prompt=cfg.KETTLEBELL_PROMPT, settings=kb_settings)
    cached = kb_mod.load_cache(kb_cache) if cfg.REUSE_KETTLEBELL else None
    payload, usage = None, None
    if cfg.REP_SOURCE == "hands":
        console.print('  [dim]skipped: REP_SOURCE = "hands"[/]')
    elif cached is not None:
        payload, usage, created = cached
        console.print(f"  [green]cache hit[/]: kettlebell track from [dim]{created}[/]")
    else:
        try:
            t0 = time.perf_counter()
            payload, usage = track_kettlebell(client, mp4, video_b64, plan, fps=info.fps)
            costs["kettlebell"] = float((usage or {}).get("cost") or 0)
            seconds["kettlebell"] = time.perf_counter() - t0
            kb_mod.save_cache(kb_cache, payload, usage, stamp=stamp_now())
            console.print(f"  [green]done in {seconds['kettlebell']:.1f}s[/]")
        except Exception as exc:
            console.print(f"  [yellow]kettlebell tracking failed[/] "
                          f"({str(exc).splitlines()[0][:120]}); reps fall back to hands")
    costs.setdefault("kettlebell", 0.0)

    track = None
    if payload is not None:
        try:
            track = kb_mod.select(
                payload, info.n_frames, min_score=cfg.KETTLEBELL_MIN_SCORE,
                min_area_fraction=cfg.KETTLEBELL_MIN_AREA_FRACTION,
                size_tolerance=cfg.KETTLEBELL_SIZE_TOLERANCE, by_index=by_index,
                hand_near_weight=cfg.HAND_NEAR_WEIGHT, hand_search_pad=cfg.HAND_SEARCH_PAD,
                aspect=info.width / info.height, fuse_cfg=cfg)
        except Exception as exc:
            console.print(f"  [yellow]track unusable[/] ({str(exc).splitlines()[0][:120]})")
            track = None
        else:
            if not track.n_found:
                console.print(f"  [yellow]no kettlebell found[/] for prompt "
                              f"{cfg.KETTLEBELL_PROMPT!r}; falling back to hands")
                track = None
    if track is not None:
        kv({"model": cfg.KETTLEBELL_MODEL, "prompt": cfg.KETTLEBELL_PROMPT,
            "found": f"{track.n_found} of {len(track.sampled)} samples "
                     f"({track.n_whole} whole bell, rest partial / behind legs)",
            "arm offset": f"{track.offset[0]:+.2f} along, {track.offset[1]:+.2f} across "
                          "(bell-heights past the wrist)",
            "cost": f"${costs['kettlebell']:.4f}"}, title="kettlebell")

    rule(7, "Reps + arc velocity")
    analysis = reps.analyze(track, by_index, info.n_frames, info.fps,
                            width=info.width, height=info.height, scale=scale, cfg=cfg)
    agreement = analysis.agreement(cfg.HANDS_MATCH_OVERLAP)
    peaks = [r.peak_velocity_mps for r in analysis.reps if np.isfinite(r.peak_velocity_mps)]
    console.print(f"  [bold green]{analysis.count} reps[/] off the [bold]{analysis.source}[/]"
                  + (f", mean peak [bold]{np.mean(peaks):.2f} m/s[/]" if peaks else ""))
    console.print(f"  cross-check: kettlebell {agreement['kettlebell_reps']} reps, hands "
                  f"{agreement['hands_reps']}, [bold]{agreement['matched']} matched[/]")

    if analysis.reps:
        table = Table(box=None, pad_edge=False)
        for col in ("rep", "onset", "peak", "lift", "height", "v_peak"):
            table.add_column(col, justify="right")
        for r in analysis.reps:
            table.add_row(str(r.number), f"{r.onset_time:.2f}s", f"{r.peak_time:.2f}s",
                          f"{r.lift_seconds:.2f}s",
                          "—" if np.isnan(r.height_cm) else f"{r.height_cm/100:.2f}m",
                          "—" if np.isnan(r.peak_velocity_mps) else f"{r.peak_velocity_mps:.2f}")
        console.print(Panel(table, title=f"[bold green]{analysis.count} reps[/]",
                            title_align="left", expand=False))

    rule(8, "Joint angles + bell power")
    mech = bio.analyze(analysis, by_index, info.n_frames, aspect=info.width / info.height,
                       scale=scale, mass_kg=cfg.KETTLEBELL_WEIGHT_KG, cfg=cfg)
    mean = mech.summary()["mean"]
    kv({"bell": f"{cfg.KETTLEBELL_WEIGHT_LB:g} lb ({cfg.KETTLEBELL_WEIGHT_KG:g} kg)",
        "near side": mech.angles.side,
        "peak power": f"{mean['peak_power_w']} W (mean of reps)",
        "hip angle": f"{mean['hip_bottom_deg']}° bottom → {mean['hip_top_deg']}° top",
        "knee angle": f"{mean['knee_bottom_deg']}° bottom → {mean['knee_top_deg']}° top",
        "hip leads bell power by": f"{mean['hip_lead_ms']} ms"}, title="biomechanics")

    rule(9, "Render")
    stamp = datetime.now().strftime(cfg.RUN_STAMP_FORMAT)
    run_dir = cfg.OUTPUT_DIR / stamp
    n = 2
    while run_dir.exists():
        run_dir = cfg.OUTPUT_DIR / f"{stamp}-{n}"
        n += 1
    stamp = run_dir.name
    run_dir.mkdir(parents=True)

    def series(x: np.ndarray, digits: int) -> list:
        return [None if not np.isfinite(v) else round(float(v), digits) for v in x]

    implement = {
        "kettlebell_weight_lb": cfg.KETTLEBELL_WEIGHT_LB,
        "kettlebell_weight_kg": cfg.KETTLEBELL_WEIGHT_KG,
    }
    (run_dir / "reps.json").write_text(json.dumps({
        "fps": info.fps, "set": set_number(cfg.INPUT_VIDEO),
        "implement": implement, **analysis.summary(),
        "agreement": agreement,
        "series": {
            "height_cm": series(analysis.height_cm, 2),
            "velocity_mps": series(analysis.velocity_mps, 3),
            "x_m": series(analysis.x_m, 3),
            "y_m": series(analysis.y_m, 3),
        },
    }, indent=2))
    (run_dir / "biomech.json").write_text(json.dumps({
        "fps": info.fps, "set": set_number(cfg.INPUT_VIDEO), **mech.summary(),
        "series": mech.series(),
    }, indent=2))

    raw = run_dir / "_raw.mp4"
    t0 = time.perf_counter()
    stats = render.render(export_info, by_index=by_index, track=track, analysis=analysis,
                          dst=raw, cfg=cfg, console=console)
    render_seconds = time.perf_counter() - t0
    out_video = run_dir / f"{cfg.INPUT_VIDEO.stem}_kettlebell_swing.mp4"
    video.encode_h264(raw, out_video, crf=cfg.OUTPUT_CRF)
    raw.unlink(missing_ok=True)
    console.print(f"  video  -> [dim]{rel(out_video)}[/] "
                  f"({out_video.stat().st_size / 1e6:.1f} MB, {render_seconds:.1f}s)")

    plots = run_dir / "plots.png"
    render.plot_timeline(analysis, plots, cfg=cfg)
    console.print(f"  graph  -> [dim]{rel(plots)}[/]")
    power_png = run_dir / "power.png"
    biomech_plot.set_plot(analysis, mech, power_png, set_n=set_number(cfg.INPUT_VIDEO))
    console.print(f"  graph  -> [dim]{rel(power_png)}[/]")

    thumb_info = thumbs.save(export_info.path, by_index, track, mech, run_dir,
                             width=export_info.width, height=export_info.height, cfg=cfg)
    if thumb_info:
        bj = json.loads((run_dir / "biomech.json").read_text())
        bj["thumbs"] = thumb_info
        (run_dir / "biomech.json").write_text(json.dumps(bj, indent=2))
        console.print(f"  thumbs -> [dim]{rel(run_dir)}/thumb_*.jpg[/] "
                      f"(rep {thumb_info['rep']}, hip {thumb_info['hip_bottom_deg']:.0f}°)")

    summary = reps.summary_text(analysis, video_seconds=info.duration,
                                source=cfg.INPUT_VIDEO.name, agreement=agreement,
                                weight_lb=cfg.KETTLEBELL_WEIGHT_LB,
                                weight_kg=cfg.KETTLEBELL_WEIGHT_KG)
    (run_dir / "summary.txt").write_text(summary)

    total = time.perf_counter() - t_start
    cost = sum(costs.values())
    (run_dir / "run.json").write_text(json.dumps({
        "stamp": stamp,
        "set": set_number(cfg.INPUT_VIDEO),
        "total_seconds": round(total, 2),
        "input": {"path": str(cfg.INPUT_VIDEO), **src_info},
        "export": {"path": str(export_info.path), "width": export_info.width,
                   "height": export_info.height},
        "implement": implement,
        "pose": {"model": cfg.POSE_MODEL, "frames_posed": n_posed},
        "kettlebell": None if track is None else {
            "model": cfg.KETTLEBELL_MODEL, "prompt": cfg.KETTLEBELL_PROMPT, **kb_settings,
            "found": track.n_found, "samples": len(track.sampled), "track_ids": track.track_ids,
            "weight_lb": cfg.KETTLEBELL_WEIGHT_LB, "weight_kg": cfg.KETTLEBELL_WEIGHT_KG},
        "scale": analysis.scale_info,
        "rep_source": analysis.source,
        "agreement": agreement,
        "reps": analysis.summary(),
        "cost_usd": {k: round(v, 6) for k, v in costs.items()} | {"total": round(cost, 6)},
        "gateway_seconds": {k: round(v, 2) for k, v in seconds.items()},
        "render": {**stats, "seconds": round(render_seconds, 2)},
    }, indent=2))

    console.print()
    kv({k: f"${v:.4f}" for k, v in costs.items()} | {"total": f"[bold]${cost:.4f}[/]"},
       title="cost")
    console.rule(f"[bold green]done[/] in {total:.1f}s", align="left")
    console.print(f"  [bold]{rel(run_dir)}/[/]\n")
    return {
        "reps": analysis.count, "source": analysis.source, "set": set_number(cfg.INPUT_VIDEO),
        "peaks": [r.peak_velocity_mps for r in analysis.reps],
        "cost": cost, "seconds": total, "output": run_dir,
        "reps_detail": [r.as_dict() for r in analysis.reps],
        "biomech": mech.summary()["reps"],
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Count kettlebell-swing reps and measure peak arc velocity.")
    parser.add_argument("inputs", nargs="*", type=Path, metavar="CLIP|DIR",
                        help=f"clips or folders (config: {rel(cfg.INPUT)})")
    parser.add_argument("--height", type=lambda t: None if t.lower() in ("full", "source")
                        else int(t), metavar="PX|full",
                        help=f"export height (config: {cfg.EXPORT_HEIGHT})")
    parser.add_argument("--trim", type=float, metavar="SECONDS",
                        help="use only the first SECONDS of each clip")
    parser.add_argument("--prompt", metavar="TEXT",
                        help=f'SAM prompt (config: "{cfg.KETTLEBELL_PROMPT}")')
    parser.add_argument("--person-cm", type=float, metavar="CM",
                        help=f"standing height ruler (config: {cfg.PERSON_HEIGHT_CM:g})")
    parser.add_argument("--rep-source", choices=("auto", "kettlebell", "hands"),
                        help=f"rep signal (config: {cfg.REP_SOURCE})")
    parser.add_argument("--fresh", action="store_true",
                        help="ignore cached gateway replies")
    credit = parser.add_argument_group("credit")
    credit.add_argument("--li", metavar="TEXT")
    credit.add_argument("--x", metavar="HANDLE")
    credit.add_argument("--ig", metavar="HANDLE")
    credit.add_argument("--no-credit", action="store_true")
    return parser.parse_args(argv)


def apply_args(args: argparse.Namespace) -> None:
    if any(a == "--height" or a.startswith("--height=") for a in sys.argv):
        cfg.EXPORT_HEIGHT = args.height  # None => source resolution
    if args.trim:
        cfg.TRIM_SECONDS = args.trim
    if args.prompt:
        cfg.KETTLEBELL_PROMPT = args.prompt
    if args.person_cm:
        cfg.PERSON_HEIGHT_CM = args.person_cm
        cfg.PERSON_HEIGHT_M = args.person_cm / 100.0
    if args.rep_source:
        cfg.REP_SOURCE = args.rep_source
    if args.fresh:
        cfg.REUSE_POSES = cfg.REUSE_KETTLEBELL = False

    def at(handle):
        return handle if handle.startswith("@") else f"@{handle}"

    handles = [(label, value) for label, value in
               (("LI", args.li), ("X", args.x and at(args.x)),
                ("IG", args.ig and at(args.ig))) if value]
    if args.no_credit:
        cfg.CREDIT = []
    elif handles:
        cfg.CREDIT = handles


def find_clips(inputs: list[Path]) -> list[Path]:
    """Return clip paths. Keep symlink names (set01_…) so set numbering survives resolve()."""
    clips: list[Path] = []
    for item in inputs:
        path = item.expanduser()
        if not path.exists():
            path = path.resolve()
        if path.is_dir():
            clips += sorted(
                (p if not p.is_symlink() else p)  # keep the link path, not its target
                for p in path.iterdir()
                if (p.is_file() or p.is_symlink()) and not p.name.startswith(".")
                and p.suffix.lower() in cfg.VIDEO_EXTENSIONS
            )
        elif path.is_file() or path.is_symlink():
            clips.append(path)
        else:
            console.print(f"[red]Not found:[/] {item}")
    # Absolute paths, but do not follow symlinks (Path.resolve follows by default).
    out = []
    for c in clips:
        out.append(c.absolute() if not c.is_absolute() else c)
    return list(dict.fromkeys(out))


def write_batch_plot(results: dict[str, dict | str]) -> Path | None:
    sets: list[tuple[int, list[dict]]] = []
    for name, r in results.items():
        if isinstance(r, str):
            continue
        set_n = r.get("set") or set_number(Path(name))
        detail = []
        for i, peak in enumerate(r.get("peaks") or [], 1):
            if peak is None or (isinstance(peak, float) and not np.isfinite(peak)):
                continue
            detail.append({"rep": i, "peak_velocity_mps": float(peak)})
        if detail:
            sets.append((set_n or len(sets) + 1, detail))
    sets.sort(key=lambda x: x[0])
    if not sets:
        return None
    out = cfg.OUTPUT_DIR / f"sets_velocity_{datetime.now().strftime(cfg.RUN_STAMP_FORMAT)}.png"
    return velocity_sets_plot(sets, out)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    apply_args(args)
    clips = find_clips(args.inputs or [cfg.INPUT])
    console.print()
    console.rule("[bold]Kettlebell swing: pose, SAM, arc velocity[/]", align="center")
    if not clips:
        console.print(f"[red]No clips.[/] Put videos in {rel(cfg.INPUT)}/")
        return 1

    rule(1, "API key")
    api_key, source = load_api_key(cfg.PROJECT_DIR)
    console.print(f"  loaded from [green]{source}[/]")
    if len(clips) > 1:
        console.print(f"  {len(clips)} clips: " + ", ".join(c.name for c in clips))

    results: dict[str, dict | str] = {}
    for n, clip in enumerate(clips, 1):
        if len(clips) > 1:
            console.print()
            console.rule(f"[bold magenta]clip {n}/{len(clips)}[/] {clip.name}", align="left")
        cfg.INPUT_VIDEO = clip
        try:
            results[clip.name] = run_clip(api_key)
        except KeyboardInterrupt:
            raise
        except Exception as exc:
            console.print(f"\n[red]error on {clip.name}:[/] {exc}")
            results[clip.name] = str(exc).splitlines()[0][:120]

    if len(clips) > 1:
        table = Table(title="batch", box=None, pad_edge=False, title_justify="left")
        for col in ("clip", "set", "reps", "mean peak m/s", "cost", "output"):
            table.add_column(col)
        for name, r in results.items():
            if isinstance(r, str):
                table.add_row(name, "", "[red]failed[/]", r, "", "")
            else:
                peaks = [p for p in r["peaks"] if p is not None and np.isfinite(p)]
                mean_p = f"{np.mean(peaks):.2f}" if peaks else "—"
                table.add_row(name, str(r.get("set") or "—"), f"{r['reps']} ({r['source']})",
                              mean_p, f"${r['cost']:.3f}", str(rel(r["output"])))
        console.print(table)
        plot = write_batch_plot(results)
        if plot:
            console.print(f"\n  sets plot -> [bold]{rel(plot)}[/]")
        # also dump a batch json for later replotting
        batch_path = cfg.OUTPUT_DIR / f"batch_{datetime.now().strftime(cfg.RUN_STAMP_FORMAT)}.json"
        batch_path.write_text(json.dumps({
            name: ({"error": r} if isinstance(r, str) else {
                "set": r.get("set"), "reps": r["reps"], "source": r["source"],
                "peaks": r["peaks"], "cost": r["cost"], "output": str(r["output"]),
            })
            for name, r in results.items()
        }, indent=2))
        console.print(f"  batch json -> [dim]{rel(batch_path)}[/]")
        import hinge_power
        sets_b, series_b = hinge_power.collect(cfg.OUTPUT_DIR)
        if sets_b:
            out = hinge_power.render_all(
                sets_b, series_b,
                cfg.OUTPUT_DIR / f"hinge_power_{datetime.now().strftime(cfg.RUN_STAMP_FORMAT)}")
            console.print(f"  hinge + power -> [bold]{rel(out['findings'].parent)}/[/]")

    return 0 if all(not isinstance(r, str) for r in results.values()) else 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        console.print("\n[yellow]interrupted[/]")
        sys.exit(130)
    except Exception as exc:
        console.print(f"\n[red]error:[/] {exc}")
        sys.exit(1)
