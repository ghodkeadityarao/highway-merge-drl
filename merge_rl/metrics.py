"""Episode metrics, collision classification and bootstrap confidence intervals."""
from dataclasses import dataclass, asdict
from typing import Optional

import numpy as np

# Node names of the main highway in HighwayEnv's merge road. A crashed car whose
# lane starts at any other node is on the ramp.
MAIN_NODES = {"a", "b", "c", "d"}
# Ramp: edges j->k and k->b, then lane 2 of edge b->c (the extra merge lane) until
# the car merges into the main road.
RAMP_NODES = {"j", "k"}
MERGE_LANE = ("b", "c", 2)
# A lane change takes about one step, so only count a collision as a lane-change
# collision if the ego car changed lane in the last step or is still changing.
RECENT_LANE_CHANGE_STEPS = 1


def is_ramp_lane(lane_index) -> bool:
    return lane_index[0] in RAMP_NODES or tuple(lane_index) == MERGE_LANE

COLLISION_TYPES = ("merge_zone", "lane_change", "rear_end", "front_end", "other")


@dataclass
class EpisodeResult:
    episode_seed: int
    ret: float
    length: int
    crashed: bool
    reached_end: bool
    timed_out: bool
    mean_speed: float
    lane_changes: int
    interventions: int
    collision_type: str  # "" if no collision

    def as_dict(self):
        d = asdict(self)
        d["merge_success"] = int(not self.crashed)
        return d


def classify(on_ramp: bool, recent_lane_change: bool, relation: Optional[str]) -> str:
    """Collision type from three simple facts (see describe_collision)."""
    if on_ramp:
        return "merge_zone"
    if recent_lane_change:
        return "lane_change"
    if relation == "rear":
        return "rear_end"      # another car hit us from behind
    if relation == "front":
        return "front_end"     # we ran into the car ahead
    return "other"


def describe_collision(env, steps_since_lane_change: int) -> str:
    """Work out what kind of collision just happened (ego vehicle crashed)."""
    u = env.unwrapped
    ego = u.vehicle
    others = [v for v in u.road.vehicles if v is not ego and getattr(v, "crashed", False)]
    if not others:
        return "other"
    other = min(others, key=lambda v: np.linalg.norm(v.position - ego.position))
    on_ramp = is_ramp_lane(other.lane_index)
    s_o, l_o = ego.lane.local_coordinates(other.position)
    s_e, l_e = ego.lane.local_coordinates(ego.position)
    if abs(l_o - l_e) > 2.0:
        relation = "side"
    else:
        relation = "front" if s_o > s_e else "rear"
    changing = tuple(ego.target_lane_index) != tuple(ego.lane_index)
    recent = changing or steps_since_lane_change <= RECENT_LANE_CHANGE_STEPS
    return classify(on_ramp, recent, relation)


def bootstrap_ci(values, n_boot=2000, alpha=0.05, seed=0):
    """Percentile bootstrap CI of the mean. Returns (mean, lo, hi)."""
    x = np.asarray(values, dtype=float)
    if len(x) == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(n_boot, len(x)))
    means = x[idx].mean(axis=1)
    return float(x.mean()), float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))
