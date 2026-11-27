"""Make tables and figures from results/episodes.csv.

  python scripts/analyze.py
Output goes to results/analysis/ (summary.csv, hypotheses.md, fig_*.png).
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from merge_rl import config as C
from merge_rl.analysis import run_all


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--csv", default=str(C.ROOT / "results" / "episodes.csv"))
    p.add_argument("--out", default=str(C.ROOT / "results" / "analysis"))
    args = p.parse_args()
    summary = run_all(args.csv, args.out)
    print(summary.round(3).to_string(index=False))
    print(f"\nwrote tables and figures to {args.out}")


if __name__ == "__main__":
    main()
