"""Train one DQN agent.

Examples:
  python scripts/train.py --method dqn_medium --seed 0 --steps 50000
  python scripts/train.py --method dqn_random --seed 0 --steps 100000
  python scripts/train.py --method dqn_randomwide --seed 0      # random 4..18 vehicles
  python scripts/train.py --method dqn_randomheavy --seed 0     # 4..13, heavier traffic more often
  python scripts/train.py --method dqn_medium_safety --seed 0 --steps 100000
  python scripts/train.py --method dqn_medium --seed 0 --shield-tau 1.5   # stretch goal
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from merge_rl import config as C
from merge_rl.registry import model_path, parse_method


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--method", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=100_000)
    p.add_argument("--slow-penalty", type=float, default=0.0,
                   help="extra penalty weight for driving below 20 m/s (0 = off)")
    p.add_argument("--shield-tau", type=float, default=None,
                   help="train with the TTC shield switched on (stretch goal)")
    p.add_argument("--force", action="store_true", help="retrain even if a model exists")
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "mps", "cuda"],
                   help="auto = Apple GPU (mps) if available, else cuda, else cpu")
    p.add_argument("--threads", type=int, default=0,
                   help="limit PyTorch CPU threads (use 1 when several trainings run at once)")
    args = p.parse_args()

    from stable_baselines3 import DQN
    from stable_baselines3.common.monitor import Monitor
    from stable_baselines3.common.utils import set_random_seed

    from merge_rl.envs import make_env
    from merge_rl.shield import TTCShield

    out = model_path(args.method, args.seed)
    if out.exists() and not args.force:
        print(f"{out} exists, skipping (use --force to retrain)")
        return
    out.parent.mkdir(parents=True, exist_ok=True)

    density, reward = parse_method(args.method)
    levels = C.load_levels()
    if density in C.RANDOM_VARIANTS:
        low, high, bias = C.random_spec(density)
        n, randomize = high, (low, high, bias)
        print(f"randomized density: {low}..{high} vehicles ({bias})")
    else:
        n, randomize = levels[density], None
    shield = TTCShield(args.shield_tau) if args.shield_tau else None

    set_random_seed(args.seed)
    env = make_env(n, reward=reward, slow_penalty=args.slow_penalty,
                   randomize=randomize, shield=shield)
    env = Monitor(env, filename=str(out.parent / "train_monitor"))
    env.reset(seed=args.seed)

    import torch
    if args.threads:
        torch.set_num_threads(args.threads)
    device = args.device
    if device == "auto":
        if torch.backends.mps.is_available():
            device = "mps"
        elif torch.cuda.is_available():
            device = "cuda"
        else:
            device = "cpu"
    print(f"training on device: {device}")

    model = DQN(env=env, seed=args.seed, verbose=1, device=device, **C.DQN_KWARGS)
    model.learn(total_timesteps=args.steps, progress_bar=False)
    model.save(str(out))
    print(f"saved {out}")


if __name__ == "__main__":
    main()
