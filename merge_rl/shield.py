"""Time-to-collision (TTC) safety shield.

The shield sits outside the learned policy. Before an action is executed it
checks the action against the cars around the agent. If the time to collision
would drop below ``tau`` seconds, the action is replaced by a safer one.

The decision logic works on a small ``Snapshot`` object so it can be tested
without the simulator. ``snapshot_from_env`` builds a snapshot from HighwayEnv.

This is a hand-written rule, not a formally verified shield. It gives no
guarantee, and it only looks at cars in the same or the neighbouring lanes
(not at a car on the ramp that has not joined the highway yet).
"""
from dataclasses import dataclass
from typing import Optional

LANE_LEFT, IDLE, LANE_RIGHT, FASTER, SLOWER = 0, 1, 2, 3, 4
ACTION_NAMES = {0: "LANE_LEFT", 1: "IDLE", 2: "LANE_RIGHT", 3: "FASTER", 4: "SLOWER"}
INF = float("inf")


@dataclass
class Neighbour:
    gap: float    # bumper-to-bumper distance along the lane, metres
    speed: float  # speed of that vehicle, m/s


@dataclass
class Snapshot:
    ego_speed: float
    front: Optional[Neighbour] = None
    rear: Optional[Neighbour] = None
    left_front: Optional[Neighbour] = None
    left_rear: Optional[Neighbour] = None
    right_front: Optional[Neighbour] = None
    right_rear: Optional[Neighbour] = None
    has_left: bool = False
    has_right: bool = False


def ttc(gap: float, closing_speed: float) -> float:
    """Time to collision = gap / closing speed. Infinite if not approaching."""
    if closing_speed <= 1e-6:
        return INF
    return max(gap, 0.0) / closing_speed


def front_ttc(nb: Optional[Neighbour], ego_speed: float) -> float:
    """TTC with a car ahead (we approach it when we are faster)."""
    return INF if nb is None else ttc(nb.gap, ego_speed - nb.speed)


def rear_ttc(nb: Optional[Neighbour], ego_speed: float) -> float:
    """TTC with a car behind (it approaches us when it is faster)."""
    return INF if nb is None else ttc(nb.gap, nb.speed - ego_speed)


class TTCShield:
    def __init__(self, tau: float = 1.5, speed_step: float = 1.0):
        self.tau = float(tau)
        self.speed_step = float(speed_step)

    def is_safe(self, snap: Snapshot, action: int) -> bool:
        v, tau = snap.ego_speed, self.tau
        if action == IDLE:
            return front_ttc(snap.front, v) >= tau
        if action == FASTER:
            return front_ttc(snap.front, v + self.speed_step) >= tau
        if action == SLOWER:
            return rear_ttc(snap.rear, max(v - self.speed_step, 0.0)) >= tau
        if action == LANE_LEFT:
            if not snap.has_left:  # no lane there, behaves like IDLE
                return self.is_safe(snap, IDLE)
            return min(front_ttc(snap.left_front, v), rear_ttc(snap.left_rear, v)) >= tau
        if action == LANE_RIGHT:
            if not snap.has_right:
                return self.is_safe(snap, IDLE)
            return min(front_ttc(snap.right_front, v), rear_ttc(snap.right_rear, v)) >= tau
        raise ValueError(f"unknown action {action}")

    def filter(self, snap: Snapshot, action: int):
        """Return (action_to_run, was_changed)."""
        action = int(action)
        if self.is_safe(snap, action):
            return action, False
        # Cancel an unsafe lane change first; otherwise brake first.
        if action in (LANE_LEFT, LANE_RIGHT):
            fallbacks = (IDLE, SLOWER, FASTER)
        else:
            fallbacks = (SLOWER, IDLE, FASTER)
        for alt in fallbacks:
            if alt != action and self.is_safe(snap, alt):
                return alt, True
        return SLOWER, action != SLOWER  # nothing is safe: brake


# ---------------------------------------------------------------------------
# HighwayEnv adapter
# ---------------------------------------------------------------------------
def _neighbour(ego, other, lane) -> Optional[Neighbour]:
    if other is None:
        return None
    dist = abs(ego.lane_distance_to(other, lane))
    gap = dist - 0.5 * (ego.LENGTH + other.LENGTH)
    return Neighbour(gap=gap, speed=float(other.speed))


def snapshot_from_env(env) -> Snapshot:
    """Build a Snapshot of the cars around the ego vehicle."""
    u = env.unwrapped
    ego, road = u.vehicle, u.road
    net = road.network

    def pair(lane_index):
        lane = net.get_lane(lane_index)
        front, rear = road.neighbour_vehicles(ego, lane_index)
        return _neighbour(ego, front, lane), _neighbour(ego, rear, lane)

    snap = Snapshot(ego_speed=float(ego.speed))
    snap.front, snap.rear = pair(ego.lane_index)

    _from, _to, _id = ego.lane_index
    n_lanes = len(net.graph[_from][_to])
    if _id > 0:  # lane ids grow to the right, so left is id - 1
        snap.has_left = True
        snap.left_front, snap.left_rear = pair((_from, _to, _id - 1))
    if _id < n_lanes - 1:
        snap.has_right = True
        snap.right_front, snap.right_rear = pair((_from, _to, _id + 1))
    return snap
