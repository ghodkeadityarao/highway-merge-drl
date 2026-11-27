"""Run scripts/evaluate.py for many models at once and merge the results into one CSV.

  python scripts/evaluate_parallel.py --methods dqn_low dqn_heavy --seeds 0 1 2 \
      --taus 0 1.0 1.5 2.0 2.5 3.0 --episodes 100 --workers 4 --out results/episodes_v2.csv

One job per (method, seed). Each job writes its own part file, so nothing is written by two
processes at once; the parts are merged at the end. Re-running resumes unfinished parts.
"""
import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from merge_rl import config as C
from merge_rl.registry import BASELINES, RUN_NAME
from parallel import run_jobs


def merge(parts, out):
    rows, header = [], None
    for part in sorted(parts):
        if not part.exists():
            continue
        with open(part, newline="") as f:
            reader = csv.DictReader(f)
            header = header or reader.fieldnames
            rows += list(reader)
    if not rows:
        return 0
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=header)
        w.writeheader()
        w.writerows(rows)
    return len(rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--methods", nargs="+", required=True)
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument("--densities", nargs="+", default=None, help="default: every level in configs/levels.json")
    p.add_argument("--taus", nargs="+", type=float, default=[0.0])
    p.add_argument("--episodes", type=int, default=100)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--out", required=True)
    args = p.parse_args()

    out = Path(args.out)
    parts_dir = out.parent / f"{out.stem}_parts"
    parts_dir.mkdir(parents=True, exist_ok=True)
    densities = args.densities or C.level_names()
    if out.exists() and not list(parts_dir.glob("*.csv")):
        sys.exit(f"{out} already exists and was not made by this script, so it would be overwritten. "
                 "Move or rename it first (your old results stay safe that way).")

    jobs, parts = [], []
    for method in args.methods:
        for seed in ([0] if method in BASELINES else args.seeds):
            part = parts_dir / f"{method}_seed{seed}.csv"
            parts.append(part)
            jobs.append((f"{method}_seed{seed}",
                         [sys.executable, "scripts/evaluate.py", "--methods", method, "--seeds", str(seed),
                          "--densities", *densities, "--taus", *[str(t) for t in args.taus],
                          "--episodes", str(args.episodes), "--out", str(part)]))
    failed = run_jobs(jobs, args.workers, C.ROOT / "logs" / RUN_NAME / "eval", label="evaluation")
    # merge every part in the folder, including parts written by earlier calls with other methods
    n = merge(sorted(parts_dir.glob("*.csv")), out)
    print(f"wrote {n} episode rows to {out}")
    if failed:
        sys.exit(f"{len(failed)} evaluation job(s) failed: {failed}")


if __name__ == "__main__":
    main()
