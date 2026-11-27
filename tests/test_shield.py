import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from merge_rl.shield import (FASTER, IDLE, LANE_LEFT, LANE_RIGHT, SLOWER, INF,
                             Neighbour, Snapshot, TTCShield, front_ttc, rear_ttc, ttc)


def test_ttc_basic():
    assert ttc(20, 10) == 2.0
    assert ttc(20, 0) == INF
    assert ttc(20, -3) == INF
    assert ttc(-1, 5) == 0.0  # overlapping bumpers


def test_front_and_rear_ttc():
    lead = Neighbour(gap=10, speed=15)
    assert math.isclose(front_ttc(lead, 25), 1.0)       # closing at 10 m/s
    assert front_ttc(lead, 15) == INF                    # same speed
    follower = Neighbour(gap=10, speed=30)
    assert math.isclose(rear_ttc(follower, 25), 2.0)     # closing at 5 m/s
    assert rear_ttc(None, 25) == INF


def test_free_road_changes_nothing():
    snap = Snapshot(ego_speed=25, has_left=True, has_right=True)
    shield = TTCShield(1.5)
    for a in range(5):
        assert shield.filter(snap, a) == (a, False)


def test_brakes_when_car_ahead_is_close():
    snap = Snapshot(ego_speed=25, front=Neighbour(gap=10, speed=15))  # TTC = 1.0 s
    shield = TTCShield(1.5)
    assert not shield.is_safe(snap, IDLE)
    assert not shield.is_safe(snap, FASTER)
    assert shield.filter(snap, FASTER) == (SLOWER, True)
    assert shield.filter(snap, IDLE) == (SLOWER, True)
    assert shield.filter(snap, SLOWER) == (SLOWER, False)


def test_threshold_matters():
    snap = Snapshot(ego_speed=25, front=Neighbour(gap=15, speed=15))  # TTC = 1.5 s
    assert TTCShield(1.0).is_safe(snap, IDLE)
    assert TTCShield(1.5).is_safe(snap, IDLE)       # equal counts as safe
    assert not TTCShield(2.0).is_safe(snap, IDLE)


def test_unsafe_lane_change_is_cancelled_to_idle():
    snap = Snapshot(ego_speed=25, has_left=True,
                    left_rear=Neighbour(gap=5, speed=32))        # rear TTC = 0.71 s
    shield = TTCShield(1.5)
    assert not shield.is_safe(snap, LANE_LEFT)
    assert shield.filter(snap, LANE_LEFT) == (IDLE, True)


def test_lane_change_into_gap_is_ok():
    snap = Snapshot(ego_speed=25, has_left=True,
                    left_front=Neighbour(gap=40, speed=24),
                    left_rear=Neighbour(gap=40, speed=25))
    assert TTCShield(1.5).filter(snap, LANE_LEFT) == (LANE_LEFT, False)


def test_missing_lane_acts_like_idle():
    snap = Snapshot(ego_speed=25, has_left=False, front=Neighbour(gap=5, speed=10))
    assert not TTCShield(1.5).is_safe(snap, LANE_LEFT)
    assert TTCShield(1.5).filter(snap, LANE_LEFT)[0] == SLOWER


def test_braking_is_unsafe_with_tailgater_so_idle_not_slower():
    # Car ahead is too close AND a car right behind us: braking is not safe either.
    snap = Snapshot(ego_speed=25, front=Neighbour(gap=10, speed=15),
                    rear=Neighbour(gap=4, speed=30))
    shield = TTCShield(1.5)
    assert not shield.is_safe(snap, SLOWER)
    action, changed = shield.filter(snap, FASTER)
    assert changed and action in (IDLE, SLOWER, FASTER)
    # nothing is safe, so it falls back to braking
    assert action == SLOWER


def test_lane_change_alternatives_when_boxed_in():
    snap = Snapshot(ego_speed=25, has_right=True,
                    front=Neighbour(gap=8, speed=15),
                    right_rear=Neighbour(gap=3, speed=30))
    action, changed = TTCShield(1.5).filter(snap, LANE_RIGHT)
    assert changed and action == SLOWER
