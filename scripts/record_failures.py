"""Save short GIFs of collisions for the failure analysis.

  python scripts/record_failures.py --method dqn_medium --seed 0 --density heavy --max-videos 5
  python scripts/record_failures.py --method idm_mobil --density heavy --tau 1.5
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from merge_rl import config as C
from merge_rl.registry import load_policy


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--method", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--density", default="heavy")
    p.add_argument("--tau", type=float, default=0.0)
    p.add_argument("--episodes", type=int, default=100)
    p.add_argument("--max-videos", type=int, default=5)
    args = p.parse_args()

    import imageio.v2 as imageio

    from merge_rl.envs import make_env
    from merge_rl.rollout import run_episode
    from merge_rl.shield import TTCShield

    levels = C.load_levels()
    env = make_env(levels[args.density], render_mode="rgb_array")
    from merge_rl.live import attach_collector
    attach_collector(env)  # smoother GIFs (falls back to one frame per step)
    policy = load_policy(args.method, args.seed)
    shield = TTCShield(args.tau) if args.tau > 0 else None
    out_dir = C.ROOT / "results" / "videos"
    out_dir.mkdir(parents=True, exist_ok=True)

    saved = 0
    for i in range(args.episodes):
        frames = []
        r = run_episode(env, policy, C.EVAL_SEED_BASE + i, shield=shield, frames=frames)
        if r.crashed:
            name = f"{args.method}_s{args.seed}_{args.density}_ep{i}_{r.collision_type}.gif"
            imageio.mimsave(out_dir / name, frames, fps=15)
            print("saved", out_dir / name)
            saved += 1
            if saved >= args.max_videos:
                break
    print(f"{saved} failure videos saved in {out_dir}")


if __name__ == "__main__":
    main()
