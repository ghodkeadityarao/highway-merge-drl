"""Central settings: traffic densities, reward presets, DQN hyperparameters."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LEVELS_FILE = ROOT / "configs" / "levels.json"

ENV_ID = "merge-generic-v1"

# What the agent sees: its own car plus the 4 nearest cars, each as [presence, x, y, vx, vy]
# (positions relative to our car, normalized; these are HighwayEnv's defaults for Kinematics).
OBSERVATION = {
    "type": "Kinematics",
    "vehicles_count": 5,
    "features": ["presence", "x", "y", "vx", "vy"],
    "absolute": False,
    "normalize": True,
    "order": "sorted",
}

# An episode is cut off after this many policy steps (about 1 step per second).
MAX_EPISODE_STEPS = 200

# Number of highway vehicles for each density level (names are single words, no "_").
# low / medium / heavy are required; others (busy, extreme) are optional. They are
# The values are set in configs/levels.json (changing them means retraining every model).
DEFAULT_LEVELS = {"low": 4, "medium": 9, "busy": 11, "heavy": 13, "extreme": 16}
REQUIRED_LEVELS = ("low", "medium", "heavy")


def load_levels():
    """Density levels from configs/levels.json (or the defaults), ordered by vehicle count."""
    if LEVELS_FILE.exists():
        levels = {k: int(v) for k, v in json.loads(LEVELS_FILE.read_text()).items()}
    else:
        levels = dict(DEFAULT_LEVELS)
    missing = [k for k in REQUIRED_LEVELS if k not in levels]
    if missing:
        raise ValueError(f"levels file is missing {missing}")
    return dict(sorted(levels.items(), key=lambda kv: kv[1]))


def level_names():
    """Level names from the fewest to the most vehicles."""
    return list(load_levels())


def vehicles_for(density):
    """Vehicle count for a density name ('low', 'medium', 'heavy') or a number ('12')."""
    levels = load_levels()
    if density in levels:
        return int(levels[density])
    return int(density)


def expand_densities(tokens):
    """['low', '3-6', '9'] -> ['low', '3', '4', '5', '6', '9'] (ranges are inclusive)."""
    out = []
    for t in tokens:
        t = str(t)
        if "-" in t and t.replace("-", "").isdigit():
            a, b = (int(x) for x in t.split("-"))
            out += [str(n) for n in range(a, b + 1)]
        else:
            out.append(t)
    return out


# Domain-randomized training variants. The vehicle count is drawn every episode from
# low .. heavy + extra. "uniform" draws every count equally often; "linear" makes a
# count more likely the larger it is (probability proportional to n - low + 1).
RANDOM_VARIANTS = {
    "random": {"extra": 0, "bias": "uniform"},       # original: low..heavy, uniform
    "randomwide": {"extra": 5, "bias": "uniform"},   # sees denser traffic than any test level
    "randomheavy": {"extra": 0, "bias": "linear"},   # same range, spends more time in heavy traffic
}


def density_probs(low, high, bias="uniform"):
    """(counts, probabilities) for sampling the vehicle count each episode."""
    counts = list(range(int(low), int(high) + 1))
    if bias == "uniform":
        weights = [1.0] * len(counts)
    elif bias == "linear":
        weights = [float(n - low + 1) for n in counts]
    else:
        raise ValueError(f"unknown bias '{bias}'")
    total = sum(weights)
    return counts, [w / total for w in weights]


def random_spec(name="random"):
    """(low, high, bias) for a randomized training variant."""
    v = RANDOM_VARIANTS[name]
    lv = load_levels()
    return lv["low"], lv["heavy"] + v["extra"], v["bias"]


def random_range():
    """Range sampled by the original randomized agent (kept for older code)."""
    low, high, _ = random_spec("random")
    return low, high


REWARD_PRESETS = {
    "balanced": {},
    "efficiency": {"high_speed_reward": 0.6, "collision_reward": -1.0,
                   "lane_change_reward": 0.0},
    "safety": {"high_speed_reward": 0.1, "collision_reward": -3.0,
               "lane_change_reward": -0.05},
}

# Speed below which the optional slow-speed penalty applies (m/s). This matches
# the bottom of HighwayEnv's reward_speed_range (20-30 m/s).
SLOW_SPEED_THRESHOLD = 20.0

# DQN settings. These follow the example in the HighwayEnv docs.
DQN_KWARGS = dict(
    policy="MlpPolicy",
    policy_kwargs=dict(net_arch=[256, 256]),
    learning_rate=5e-4,
    buffer_size=15_000,
    learning_starts=200,
    batch_size=32,
    gamma=0.8,
    train_freq=1,
    gradient_steps=1,
    target_update_interval=50,
    exploration_fraction=0.7,
)

# Evaluation: every method sees the same scenarios (same reset seeds).
EVAL_SEED_BASE = 10_000
SHIELD_TAUS = (1.0, 1.5, 2.0, 2.5, 3.0)
