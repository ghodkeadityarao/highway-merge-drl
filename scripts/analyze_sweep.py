"""Turn the density-sweep CSV into figures and a short report.

  python scripts/analyze_sweep.py --csv results/episodes_sweep.csv --out results/analysis_sweep
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from merge_rl import config as C
from merge_rl import sweep


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--csv", default=str(C.ROOT / "results" / "episodes_sweep.csv"))
    p.add_argument("--out", default=str(C.ROOT / "results" / "analysis_sweep"))
    args = p.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    df = sweep.load(args.csv)
    lv = C.load_levels()
    sweep.curves(df).to_csv(out / "sweep_collision.csv", index=False)
    sweep.fig_curves(df, out / "fig_sweep_collision.png")
    sweep.fig_curves(df, out / "fig_sweep_speed.png", column="mean_speed", ylabel="Mean speed (m/s)")
    text = sweep.report(df, lv["low"], lv["heavy"])
    (out / "sweep_report.md").write_text(text)
    print(text)
    print(f"saved to {out}")


if __name__ == "__main__":
    main()
