"""Non-learning baselines. Every policy is a callable policy(env, obs) -> action."""
import numpy as np

from .shield import LANE_LEFT, IDLE, LANE_RIGHT, FASTER, SLOWER


class RandomPolicy:
    name = "random"

    def __init__(self, seed=0):
        self.rng = np.random.default_rng(seed)

    def reset(self, seed=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)

    def __call__(self, env, obs):
        return int(self.rng.integers(0, 5))


class ModelPolicy:
    """Wraps a Stable-Baselines3 model (greedy actions)."""

    def __init__(self, model, name="dqn"):
        self.model, self.name = model, name

    def reset(self, seed=None):
        pass

    def __call__(self, env, obs):
        action, _ = self.model.predict(obs, deterministic=True)
        return int(action)


class IDMMOBILPolicy:
    """Rule-based driver: the same IDM + MOBIL models the other cars use.

    At every step we copy the ego vehicle into a temporary IDMVehicle (not added
    to the road), let it decide, and translate the decision into one of the five
    discrete actions:
      * MOBIL wants another lane      -> LANE_LEFT / LANE_RIGHT
      * IDM acceleration >  +thr      -> FASTER
      * IDM acceleration <  -thr      -> SLOWER
      * otherwise                     -> IDLE
    """
    name = "idm_mobil"

    def __init__(self, desired_speed=25.0, accel_threshold=0.5):
        self.desired_speed = desired_speed
        self.accel_threshold = accel_threshold

    def reset(self, seed=None):
        pass

    def __call__(self, env, obs):
        from highway_env.vehicle.behavior import IDMVehicle

        ego = env.unwrapped.vehicle
        sim = IDMVehicle.create_from(ego)
        sim.target_speed = self.desired_speed
        sim.enable_lane_change = True
        # MOBIL only evaluates when its timer has run out; make it run each call.
        sim.timer = getattr(sim, "LANE_CHANGE_DELAY", 1.0)
        # The copy sits exactly where the real ego car is. Leave the real car out of
        # the road while the copy decides, otherwise the copy sees it as a car
        # directly ahead and brakes at full strength every step.
        road = ego.road
        all_vehicles = road.vehicles
        road.vehicles = [v for v in all_vehicles if v is not ego]
        try:
            sim.act()
        finally:
            road.vehicles = all_vehicles
        acc = float(sim.action["acceleration"])

        ego_lane = ego.target_lane_index[2]
        new_lane = sim.target_lane_index[2]
        if sim.target_lane_index[:2] == ego.target_lane_index[:2] and new_lane != ego_lane:
            return LANE_LEFT if new_lane < ego_lane else LANE_RIGHT
        if acc > self.accel_threshold:
            return FASTER
        if acc < -self.accel_threshold:
            return SLOWER
        return IDLE
