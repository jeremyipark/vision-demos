"""results/ -> outputs/<date>_<time>_<experiment>/ (every run kept) and final/<experiment>/ (latest videos, charts and numbers).

  python publish.py traffic
"""
import filecmp, shutil, sys, time
from build_config import HERE


def publish(name):
    files = sorted(p for p in (HERE / "results").iterdir() if p.suffix in (".mp4", ".png", ".json", ".md"))
    run = HERE / "outputs" / f"{time.strftime('%Y-%m-%d_%H%M%S')}_{name}"; run.mkdir(parents=True)
    final = HERE / "final" / name; final.mkdir(parents=True, exist_ok=True)
    changed = []
    for p in files:
        shutil.copy2(p, run / p.name)
        q = final / p.name
        if not (q.exists() and filecmp.cmp(p, q, shallow=False)): shutil.copy2(p, q); changed.append(p.name)
    print("run saved to", run.relative_to(HERE), "| updated in", final.relative_to(HERE), ":", ", ".join(changed) or "nothing")


if __name__ == "__main__":
    publish(sys.argv[1])
