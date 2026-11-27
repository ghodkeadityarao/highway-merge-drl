"""Exercise rollout.py, the shield adapter and collision typing on a tiny fake
highway (no highway-env needed). It only checks our own logic against the
simulator attributes we rely on; scripts/preflight.py checks the real thing."""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from merge_rl.rollout import run_episode
from merge_rl.shield import FASTER, TTCShield, snapshot_from_env


class Lane:
    def local_coordinates(self, pos):
        return float(pos[0]), float(pos[1])


class Veh:
    LENGTH = 5.0

    def __init__(self, x, speed, lane_id=0):
        self.position = np.array([x, 4.0 * lane_id])
        self.speed = speed
        self.lane_index = ("a", "b", lane_id)
        self.target_lane_index = self.lane_index
        self.lane = Lane()
        self.crashed = False

    def lane_distance_to(self, other, lane=None):
        lane = lane or self.lane
        return lane.local_coordinates(other.position)[0] - lane.local_coordinates(self.position)[0]


class Road:
    def __init__(self):
        self.vehicles = []
        self.network = SimpleNamespace(get_lane=lambda idx: Lane(), graph={"a": {"b": [0, 1]}})

    def neighbour_vehicles(self, v, lane_index=None):
        lane_index = lane_index or v.lane_index
        same = [o for o in self.vehicles if o is not v and o.lane_index == lane_index]
        s = v.position[0]
        front = min((o for o in same if o.position[0] > s), key=lambda o: o.position[0], default=None)
        rear = max((o for o in same if o.position[0] < s), key=lambda o: o.position[0], default=None)
        return front, rear


class FakeEnv:
    """Ego drives at 25 m/s toward a slow car 60 m ahead."""

    def __init__(self):
        self.unwrapped = self
        self.t = 0

    def reset(self, seed=None, options=None):
        self.road = Road()
        self.vehicle = Veh(0.0, 25.0)
        self.lead = Veh(60.0, 12.0)
        self.road.vehicles = [self.vehicle, self.lead]
        self.t = 0
        return np.zeros(3), {}

    def step(self, action):
        self.t += 1
        if action == FASTER:
            self.vehicle.speed += 1
        elif action == 4:
            self.vehicle.speed = max(self.vehicle.speed - 3, 0)
        for v in (self.vehicle, self.lead):
            v.position[0] += v.speed * 0.5
        gap = self.lead.position[0] - self.vehicle.position[0] - 5.0
        crashed = gap <= 0
        if crashed:
            self.vehicle.crashed = self.lead.crashed = True
        return np.zeros(3), 1.0, crashed, self.t >= 40, {"crashed": crashed}


def policy_fast(env, obs):
    return FASTER


def test_snapshot_values():
    env = FakeEnv()
    env.reset()
    snap = snapshot_from_env(env)
    assert snap.ego_speed == 25.0
    assert abs(snap.front.gap - 55.0) < 1e-9 and snap.front.speed == 12.0
    assert snap.rear is None and not snap.has_left and snap.has_right


def test_no_shield_crashes_into_lead_car():
    r = run_episode(FakeEnv(), policy_fast, 1)
    assert r.crashed and r.collision_type == "front_end" and not r.reached_end
    assert r.interventions == 0


def test_shield_prevents_the_crash():
    r = run_episode(FakeEnv(), policy_fast, 1, shield=TTCShield(2.0))
    assert not r.crashed and r.timed_out
    assert r.interventions > 0 and r.collision_type == ""


class SegmentEnv(FakeEnv):
    """Ego crosses road segments a->b->c->d without changing lane, then changes lane once."""

    def step(self, action):
        out = super().step(action)
        ego = self.vehicle
        ego.lead_dummy = None
        seq = {5: ("b", "c", 0), 10: ("c", "d", 0), 15: ("c", "d", 1)}
        if self.t in seq:
            ego.lane_index = seq[self.t]
            ego.target_lane_index = ego.lane_index
        return out

    def reset(self, seed=None, options=None):
        out = super().reset(seed=seed, options=options)
        self.lead.position[0] = 10_000.0  # nothing to crash into
        return out


def test_segment_changes_are_not_lane_changes():
    r = run_episode(SegmentEnv(), lambda env, obs: 1, 1)
    assert r.lane_changes == 1  # only the (c,d,0) -> (c,d,1) move


def test_same_seed_same_result():
    a = run_episode(FakeEnv(), policy_fast, 5)
    b = run_episode(FakeEnv(), policy_fast, 5)
    assert a == b
