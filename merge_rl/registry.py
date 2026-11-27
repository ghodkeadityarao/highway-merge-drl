"""Method names -> how to train / load them.

Method names:
  random, idm_mobil                 non-learning baselines
  dqn_<density>                     DQN trained at low | medium | heavy | random | randomwide | randomheavy
  dqn_<density>_<reward>            same, with a reward preset (reward study)
"""
import os
from pathlib import Path

from . import config as C
from .baselines import IDMMOBILPolicy, ModelPolicy, RandomPolicy

# Set MERGE_RL_RUN=pilot (or anything else) to keep separate sets of models. Without it, the
# rebuilt study (runs/v2) is used if it exists, otherwise the original one (runs/final).
RUN_NAME = os.environ.get("MERGE_RL_RUN") or ("v2" if (C.ROOT / "runs" / "v2").exists() else "final")
MODELS_DIR = C.ROOT / "runs" / RUN_NAME / "models"
BASELINES = ("random", "idm_mobil")


def parse_method(method):
    """Return (train_density, reward) for a DQN method name."""
    parts = method.split("_")
    if parts[0] != "dqn" or len(parts) not in (2, 3):
        raise ValueError(f"unknown method '{method}'")
    density = parts[1]
    reward = parts[2] if len(parts) == 3 else "balanced"
    if density not in tuple(C.load_levels()) + tuple(C.RANDOM_VARIANTS):
        raise ValueError(f"unknown training density '{density}'")
    if reward not in C.REWARD_PRESETS:
        raise ValueError(f"unknown reward preset '{reward}'")
    return density, reward


def model_path(method, seed) -> Path:
    """Where train.py writes a model."""
    return MODELS_DIR / method / f"seed{seed}" / "model.zip"


# Copies of the final models for hosting the app (made by scripts/export_models.py).
APP_MODELS_DIR = C.ROOT / "app_models"


def find_model(method, seed):
    """First existing model file in runs/ or app_models/, else None."""
    for base in (MODELS_DIR, APP_MODELS_DIR):
        p = base / method / f"seed{seed}" / "model.zip"
        if p.exists():
            return p
    return None


def available_models():
    """{method: [seeds]} for every trained model that can be found."""
    found = {}
    for base in (MODELS_DIR, APP_MODELS_DIR):
        for p in sorted(base.glob("*/seed*/model.zip")) if base.exists() else []:
            seed = int(p.parent.name.replace("seed", ""))
            found.setdefault(p.parent.parent.name, set()).add(seed)
    return {m: sorted(s) for m, s in found.items()}


def load_policy(method, seed=0):
    if method == "random":
        return RandomPolicy(seed)
    if method == "idm_mobil":
        return IDMMOBILPolicy()
    from stable_baselines3 import DQN
    path = find_model(method, seed)
    if path is None:
        raise FileNotFoundError(f"no model for {method} seed {seed}; train it with scripts/train.py")
    # Evaluation runs one observation at a time, so the CPU is faster than the GPU here.
    return ModelPolicy(DQN.load(str(path), device="cpu"), name=method)
