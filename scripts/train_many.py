"""Train many models at once. Finished models are skipped, so it can be re-run.

  python scripts/train_many.py --methods dqn_low dqn_medium dqn_heavy --seeds 0 1 2 --workers 4
  MERGE_RL_RUN=v2 python scripts/train_many.py --methods dqn_low --seeds 0 1 2 --workers 3

Each worker uses one CPU core. Per-model logs go to logs/<run>/train/.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from merge_rl import config as C
from merge_rl.registry import RUN_NAME, model_path
from parallel import run_jobs


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--methods", nargs="+", required=True)
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument("--steps", type=int, default=100_000)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--device", default="cpu")
    args = p.parse_args()

    jobs = []
    for method in args.methods:
        for seed in args.seeds:
            if model_path(method, seed).exists():
                print(f"skip {method} seed {seed}: model exists")
                continue
            jobs.append((f"{method}_seed{seed}",
                         [sys.executable, "scripts/train.py", "--method", method, "--seed", str(seed),
                          "--steps", str(args.steps), "--device", args.device, "--threads", "1"]))
    if not jobs:
        print("nothing to train")
        return
    failed = run_jobs(jobs, args.workers, C.ROOT / "logs" / RUN_NAME / "train", label="training")
    if failed:
        sys.exit(f"{len(failed)} training job(s) failed: {failed}")


if __name__ == "__main__":
    main()
