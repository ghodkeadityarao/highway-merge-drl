import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from merge_rl.metrics import EpisodeResult, bootstrap_ci, classify


def test_classify_priority():
    assert classify(True, True, "rear") == "merge_zone"
    assert classify(False, True, "rear") == "lane_change"
    assert classify(False, False, "rear") == "rear_end"
    assert classify(False, False, "front") == "front_end"
    assert classify(False, False, "side") == "other"
    assert classify(False, False, None) == "other"


def test_ramp_lanes():
    from merge_rl.metrics import is_ramp_lane
    assert is_ramp_lane(("j", "k", 0))
    assert is_ramp_lane(("k", "b", 0))
    assert is_ramp_lane(("b", "c", 2))       # merge lane: ramp car after the junction
    assert not is_ramp_lane(("b", "c", 1))
    assert not is_ramp_lane(("a", "b", 1))
    assert not is_ramp_lane(("c", "d", 0))


def test_bootstrap_ci_contains_mean_and_shrinks():
    rng = np.random.default_rng(0)
    small = rng.integers(0, 2, 30)
    large = rng.integers(0, 2, 3000)
    m1, lo1, hi1 = bootstrap_ci(small)
    m2, lo2, hi2 = bootstrap_ci(large)
    assert lo1 <= m1 <= hi1 and lo2 <= m2 <= hi2
    assert (hi2 - lo2) < (hi1 - lo1)


def test_bootstrap_ci_degenerate():
    m, lo, hi = bootstrap_ci([1, 1, 1, 1])
    assert m == lo == hi == 1.0
    assert all(np.isnan(v) for v in bootstrap_ci([]))


def test_episode_result_merge_success():
    r = EpisodeResult(1, 5.0, 40, True, False, False, 22.0, 1, 0, "front_end")
    assert r.as_dict()["merge_success"] == 0
    r = EpisodeResult(1, 5.0, 40, False, True, False, 22.0, 1, 0, "")
    assert r.as_dict()["merge_success"] == 1
