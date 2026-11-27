"""Copy the final models and result figures into app_models/ and app_results/ so the
app can be hosted without the whole runs/ folder.

  MERGE_RL_RUN=v2 python scripts/export_models.py     # run name: final (original) or v2 (rebuilt)
"""
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from merge_rl import config as C
from merge_rl.registry import RUN_NAME


def main():
    src = C.ROOT / "runs" / RUN_NAME / "models"
    n = 0
    for p in sorted(src.glob("*/seed*/model.zip")):
        dst = C.ROOT / "app_models" / p.parent.parent.name / p.parent.name / "model.zip"
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(p, dst)
        n += 1
    print(f"copied {n} models to app_models/")

    res = C.ROOT / "results" / f"analysis_{RUN_NAME}"
    out = C.ROOT / "app_results"
    out.mkdir(exist_ok=True)
    k = 0
    for f in list(res.glob("*.png")) + [res / "summary.csv"]:
        if f.exists():
            shutil.copy2(f, out / f.name)
            k += 1
    sweep = C.ROOT / "results" / f"analysis_{RUN_NAME}_sweep"
    for f in list(sweep.glob("*.png")) + [sweep / "sweep_collision.csv"]:
        if f.exists():
            shutil.copy2(f, out / f.name)
            k += 1
    print(f"copied {k} result files to app_results/")
    levels = C.LEVELS_FILE
    if levels.exists():
        print(f"traffic levels are in {levels} and are needed by the app: {levels.read_text().strip()}")


if __name__ == "__main__":
    main()
