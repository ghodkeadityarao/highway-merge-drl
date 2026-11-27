"""Quick check before a long run: does every traffic level (and the sweep range) work, and how fast?

  python scripts/preflight.py
  python scripts/preflight.py --counts 3-18

Plays a few episodes with the random and IDM/MOBIL drivers at each vehicle count and prints
episodes per second, so you can estimate how long the evaluation will take.
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from merge_rl import config as C


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--counts", nargs="+", default=None, help="vehicle counts or ranges (default: the levels)")
    p.add_argument("--episodes", type=int, default=3)
    args = p.parse_args()

    from merge_rl.baselines import IDMMOBILPolicy, RandomPolicy
    from merge_rl.envs import make_env
    from merge_rl.rollout import run_episode

    counts = C.expand_densities(args.counts) if args.counts else C.level_names()
    bad, total_eps, total_time = [], 0, 0.0
    print(f"{'vehicles':>8} {'driver':>10} {'ok':>4} {'sec/episode':>12}")
    for c in counts:
        n = C.vehicles_for(c)
        try:
            env = make_env(n)
            for name, pol in (("random", RandomPolicy(0)), ("idm_mobil", IDMMOBILPolicy())):
                t0 = time.time()
                res = [run_episode(env, pol, C.EVAL_SEED_BASE + i) for i in range(args.episodes)]
                dt = time.time() - t0
                total_eps += len(res)
                total_time += dt
                print(f"{n:>8} {name:>10} {'yes':>4} {dt / len(res):>12.3f}")
            env.close()
        except Exception as exc:  # report and continue so one bad count does not hide the rest
            bad.append(n)
            print(f"{n:>8} {'-':>10} {'NO':>4}   {type(exc).__name__}: {exc}")
    if total_eps:
        print(f"\naverage {total_time / total_eps:.3f} s per episode (single process)")
    if bad:
        sys.exit(f"these vehicle counts failed: {bad}")
    print("all vehicle counts work")


if __name__ == "__main__":
    main()
