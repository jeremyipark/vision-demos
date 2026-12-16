"""Hinge and power across every set: what goes with a more powerful swing?

    python hinge_power.py            # after main.py; reads each set's latest biomech.json

Writes, to data/output/hinge_power_<stamp>/:
    power_by_set.png      peak bell power per rep, by set and in order
    hinge_vs_power.png    peak power against hinge depth, knee bend, hip speed, timing
    average_rep.png       every rep aligned on peak power: power, hip and knee angle
    findings.json         the numbers behind the plots
"""

from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

import config as cfg
from src import biomech_plot as bp


def collect(output_dir: Path) -> tuple[list[dict], dict[int, dict]]:
    """The newest biomech.json per set number."""
    latest: dict[int, Path] = {}
    for path in sorted(output_dir.glob("*/biomech.json")):
        n = json.loads(path.read_text()).get("set") or 0
        latest[n] = path            # sorted by run stamp, so the last one wins
    sets, series = [], {}
    for n in sorted(latest):
        data = json.loads(latest[n].read_text())
        series[n] = data.pop("series")
        data["set"] = n
        data["run_dir"] = str(latest[n].parent)
        sets.append(data)
    return sets, series


def _corr(x, y):
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 4:
        return None
    return round(float(np.corrcoef(x[ok], y[ok])[0, 1]), 2)


def findings(sets: list[dict]) -> dict:
    rows = bp._rows(sets)
    col = lambda k: bp._col(rows, k)
    power = col("peak_power_w")
    keys = ("hip_bottom_deg", "knee_bottom_deg", "knee_min_deg", "hip_top_deg", "knee_top_deg",
            "hip_rom_deg", "knee_rom_deg", "hinge_ratio", "hip_drop_cm", "hip_ext_vel_dps",
            "knee_ext_vel_dps", "hip_lead_ms", "knee_lead_ms", "trunk_bottom_deg", "work_j")

    def stat(k):
        v = col(k)
        v = v[np.isfinite(v)]
        return {"mean": round(float(v.mean()), 2), "sd": round(float(v.std()), 2),
                "min": round(float(v.min()), 2), "max": round(float(v.max()), 2)} if len(v) else None

    per_set = []
    for s in sets:
        p = [r["peak_power_w"] for r in s["reps"] if r.get("peak_power_w") is not None]
        per_set.append({"set": s["set"], "reps": len(p),
                        "mean_peak_power_w": round(float(np.mean(p)), 1) if p else None,
                        "first_half_w": round(float(np.mean(p[:len(p) // 2])), 1) if p else None,
                        "second_half_w": round(float(np.mean(p[len(p) // 2:])), 1) if p else None,
                        "mean_hip_bottom_deg": s["mean"]["hip_bottom_deg"],
                        "mean_knee_bottom_deg": s["mean"]["knee_bottom_deg"]})
    # Fatigue: power vs rep number inside a set.
    rep_no = np.array([r["number"] for r in rows], dtype=float)
    return {
        "n_reps": len(rows), "n_sets": len(sets), "mass_kg": sets[0]["mass_kg"] if sets else None,
        "peak_power_w": stat("peak_power_w"), "mean_power_w": stat("mean_power_w"),
        "stats": {k: stat(k) for k in keys},
        "corr_with_peak_power": {k: _corr(col(k), power) for k in keys},
        "corr_power_vs_rep_number": _corr(rep_no, power),
        "per_set": per_set,
    }


def render_all(sets: list[dict], series: dict[int, dict], out_dir: Path) -> dict[str, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    out = {}
    for name, fn in (("power_by_set", lambda p: bp.power_by_set(sets, p)),
                     ("hinge_vs_power", lambda p: bp.hinge_vs_power(sets, p)),
                     ("average_rep", lambda p: bp.average_rep(sets, series, p))):
        path = fn(out_dir / f"{name}.png")
        if path:
            out[name] = path
    f = findings(sets)
    (out_dir / "findings.json").write_text(json.dumps(f, indent=2))
    out["findings"] = out_dir / "findings.json"
    return out


def main() -> int:
    sets, series = collect(cfg.OUTPUT_DIR)
    if not sets:
        print("No biomech.json found. Run `python main.py` first.")
        return 1
    stamp = datetime.now().strftime(cfg.RUN_STAMP_FORMAT)
    out = render_all(sets, series, cfg.OUTPUT_DIR / f"hinge_power_{stamp}")
    print(f"{len(sets)} sets -> {out['findings'].parent}")
    for name, path in out.items():
        print(f"  {name}: {path.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
