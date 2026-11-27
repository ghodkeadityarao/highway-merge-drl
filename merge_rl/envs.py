"""Environment construction and wrappers."""
import warnings

import gymnasium as gym
import numpy as np

from . import config as C


def _register():
    import highway_env  # noqa: F401  (registers the environments)
    try:  # gymnasium >= 1.0 needs an explicit call
        gym.register_envs(highway_env)
    except AttributeError:
        pass


class RandomDensity(gym.Wrapper):
    """Domain randomization: sample the number of highway vehicles each episode."""

    def __init__(self, env, low, high, bias="uniform"):
        super().__init__(env)
        self.low, self.high = int(low), int(high)
        self._counts, self._probs = C.density_probs(self.low, self.high, bias)
        self._rng = np.random.default_rng()

    def reset(self, *, seed=None, options=None):
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        n = int(self._rng.choice(self._counts, p=self._probs))
        self.env.unwrapped.config["vehicles_count"] = n
        return self.env.reset(seed=seed, options=options)


class SlowSpeedPenalty(gym.Wrapper):
    """Optional extra penalty when the ego car is slower than a threshold.

    HighwayEnv's speed reward is only a bonus, so driving slowly is not
    punished directly. This adds -weight * (threshold - speed) / threshold.
    """

    def __init__(self, env, weight=0.1, threshold=C.SLOW_SPEED_THRESHOLD):
        super().__init__(env)
        self.weight, self.threshold = float(weight), float(threshold)

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        speed = float(self.env.unwrapped.vehicle.speed)
        if speed < self.threshold:
            reward -= self.weight * (self.threshold - speed) / self.threshold
        return obs, reward, terminated, truncated, info


class ShieldWrapper(gym.Wrapper):
    """Run the TTC shield inside the environment (stretch goal: shield in the loop)."""

    def __init__(self, env, shield):
        super().__init__(env)
        self.shield = shield
        self.interventions = 0

    def reset(self, **kw):
        self.interventions = 0
        return self.env.reset(**kw)

    def step(self, action):
        from .shield import snapshot_from_env
        action, changed = self.shield.filter(snapshot_from_env(self.env), action)
        self.interventions += int(changed)
        obs, reward, terminated, truncated, info = self.env.step(action)
        info["shield_changed"] = bool(changed)
        return obs, reward, terminated, truncated, info


def apply_reward_preset(env, preset):
    """Set reward weights on the environment config; skip unknown keys."""
    cfg = env.unwrapped.config
    for key, value in C.REWARD_PRESETS[preset].items():
        if key in cfg:
            cfg[key] = value
        else:
            warnings.warn(f"reward key '{key}' not in env config, skipped")


def make_env(vehicles_count, reward="balanced", slow_penalty=0.0, randomize=None,
             shield=None, render_mode=None, max_steps=C.MAX_EPISODE_STEPS,
             render_cfg=None):
    """Build merge-generic-v1.

    vehicles_count: number of highway vehicles (the traffic density).
    reward: key of C.REWARD_PRESETS (training only; evaluation uses "balanced").
    slow_penalty: weight of the optional slow-speed penalty (0 = off).
    randomize: (low, high) or (low, high, bias) to sample the vehicle count every episode.
    shield: a TTCShield to run inside the environment (training with shield).
    """
    _register()
    cfg = {
        "vehicles_count": int(vehicles_count),
        "observation": dict(C.OBSERVATION),
        "action": {"type": "DiscreteMetaAction"},
    }
    if render_cfg:  # e.g. screen_width, screen_height, scaling (only used when rendering)
        cfg.update(render_cfg)
    env = gym.make(C.ENV_ID, render_mode=render_mode, config=cfg)
    cfg_keys = env.unwrapped.config
    if "vehicles_count" not in cfg_keys:
        warnings.warn("'vehicles_count' not in env config: density will not change")
    apply_reward_preset(env, reward)
    env = gym.wrappers.TimeLimit(env, max_episode_steps=max_steps)
    if randomize is not None:
        env = RandomDensity(env, *randomize)
    if slow_penalty:
        env = SlowSpeedPenalty(env, weight=slow_penalty)
    if shield is not None:
        env = ShieldWrapper(env, shield)
    return env
