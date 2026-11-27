"""Evaluate methods on identical held-out scenarios and append per-episode rows to a CSV.

Examples:
  python scripts/evaluate.py --methods random idm_mobil --densities low medium heavy --episodes 100
  # density sweep: every vehicle count from 3 to 18 (numbers and ranges are allowed)
  python scripts/evaluate.py --methods dqn_heavy --seeds 0 1 2 --densities 3-18 --episodes 50 \
        --out results/episodes_sweep.csv
  python scripts/evaluate.py --methods dqn_low dqn_medium dqn_heavy dqn_random \
        --seeds 0 1 2 --densities low medium heavy --taus 0 1.0 1.5 2.0 --episodes 100

tau = 0 means no shield. The script skips rows that are already in the output
file, so an interrupted run can simply be started again.
"""
import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from merge_rl import config as C
from merge_rl.registry import BASELINES, load_policy

FIELDS = ["method", "seed", "test_density", "vehicles_count", "tau", "episode_seed",
          "ret", "length", "crashed", "merge_success", "reached_end", "timed_out",
          "mean_speed", "lane_changes", "interventions", "collision_type"]


def cell_key(row):
    return (row["method"], str(row["seed"]), str(row["test_density"]), str(row["tau"]))


def load_complete(path, episodes):
    """Cells (method, seed, density, tau) that already have all their episodes.

    If an earlier run was interrupted in the middle of a cell, its half-written rows are
    removed from the file so the cell is run again from scratch.
    """
    if not path.exists():
        return set()
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        fields, rows = reader.fieldnames, list(reader)
    counts = {}
    for r in rows:
        counts[cell_key(r)] = counts.get(cell_key(r), 0) + 1
    complete = {k for k, n in counts.items() if n >= episodes}
    if len(complete) < len(counts):
        dropped = len(counts) - len(complete)
        tmp = path.with_suffix(".tmp")
        with open(tmp, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(r for r in rows if cell_key(r) in complete)
        tmp.replace(path)
        print(f"removed {dropped} unfinished cell(s) from {path.name}; they will be re-run")
    return complete


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--methods", nargs="+", required=True)
    p.add_argument("--seeds", nargs="+", type=int, default=[0])
    p.add_argument("--densities", nargs="+", default=["low", "medium", "heavy"],
                   help="names (low medium heavy), vehicle counts (12) or ranges (3-18)")
    p.add_argument("--taus", nargs="+", type=float, default=[0.0])
    p.add_argument("--episodes", type=int, default=100)
    p.add_argument("--out", default=str(C.ROOT / "results" / "episodes.csv"))
    args = p.parse_args()

    from merge_rl.envs import make_env
    from merge_rl.rollout import run_episode
    from merge_rl.shield import TTCShield

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    seen = load_complete(out, args.episodes)
    new_file = not out.exists()
    levels = C.load_levels()
    scenario_seeds = [C.EVAL_SEED_BASE + i for i in range(args.episodes)]
    densities = C.expand_densities(args.densities)

    with open(out, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        if new_file:
            writer.writeheader()
        for method in args.methods:
            seeds = [0] if method in BASELINES else args.seeds
            for seed in seeds:
                policy = None
                for density in densities:
                    env = make_env(C.vehicles_for(density))  # evaluation always uses the default reward
                    for tau in args.taus:
                        key = (method, str(seed), density, str(tau))
                        if key in seen:
                            continue
                        if policy is None:
                            policy = load_policy(method, seed)
                        shield = TTCShield(tau) if tau > 0 else None
                        n_crash = 0
                        for es in scenario_seeds:
                            r = run_episode(env, policy, es, shield=shield).as_dict()
                            n_crash += int(r["crashed"])
                            writer.writerow({"method": method, "seed": seed,
                                             "test_density": density,
                                             "vehicles_count": C.vehicles_for(density),
                                             "tau": tau, **r})
                        f.flush()
                        print(f"{method} seed={seed} test={density} tau={tau}: "
                              f"collision rate {n_crash / len(scenario_seeds):.2f}")
                    env.close()


if __name__ == "__main__":
    main()
