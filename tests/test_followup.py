"""Density sweep and the new randomized training variants (no simulator needed)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from merge_rl import config as C, sweep
from merge_rl.registry import parse_method


def test_expand_densities():
    assert C.expand_densities(["low", "3-5", "9"]) == ["low", "3", "4", "5", "9"]
    assert C.vehicles_for("heavy") == C.load_levels()["heavy"] and C.vehicles_for("12") == 12


def test_new_methods_parse_and_ranges():
    assert parse_method("dqn_randomwide") == ("randomwide", "balanced")
    assert parse_method("dqn_randomheavy") == ("randomheavy", "balanced")
    with pytest.raises(ValueError):
        parse_method("dqn_veryheavy")
    low, high, bias = C.random_spec("random")
    lw, hw, bw = C.random_spec("randomwide")
    assert (lw, hw, bw) == (low, high + 5, "uniform")
    assert C.random_spec("randomheavy") == (low, high, "linear")
    assert C.random_range() == (low, high)


def test_density_probs():
    counts, p = C.density_probs(4, 13, "uniform")
    assert counts == list(range(4, 14)) and abs(sum(p) - 1) < 1e-9 and len(set(p)) == 1
    counts, p = C.density_probs(4, 13, "linear")
    assert abs(sum(p) - 1) < 1e-9 and p[-1] == pytest.approx(10 * p[0])
    mean_u = np.dot(*C.density_probs(4, 13, "uniform"))
    mean_l = np.dot(*C.density_probs(4, 13, "linear"))
    assert mean_u == pytest.approx(8.5) and mean_l > mean_u + 1.0
    with pytest.raises(ValueError):
        C.density_probs(4, 13, "weird")


def test_random_density_wrapper_samples_in_range():
    gym = pytest.importorskip("gymnasium")
    from merge_rl.envs import RandomDensity

    class Inner(gym.Env):
        observation_space = gym.spaces.Box(0, 1, (1,))
        action_space = gym.spaces.Discrete(1)

        def __init__(self):
            self.config = {"vehicles_count": 0}

        def reset(self, *, seed=None, options=None):
            return np.zeros(1, dtype=np.float32), {}

    env = RandomDensity(Inner(), 4, 13, "linear")
    seen = []
    for i in range(3000):
        env.reset(seed=0 if i == 0 else None)
        seen.append(env.unwrapped.config["vehicles_count"])
    seen = np.array(seen)
    assert seen.min() == 4 and seen.max() == 13
    assert (seen == 13).mean() > (seen == 4).mean() * 4


def synthetic_sweep(path):
    rng = np.random.default_rng(1)
    rows = []
    for m, slope in [("idm_mobil", 0.01), ("dqn_low", 0.06), ("dqn_heavy", 0.02), ("dqn_randomwide", 0.015)]:
        for seed in ([0] if m == "idm_mobil" else [0, 1, 2]):
            for n in range(3, 19):
                p = min(0.95, slope * n)
                for e in range(30):
                    c = int(rng.random() < p)
                    rows.append(dict(method=m, seed=seed, test_density=str(n), vehicles_count=n, tau=0.0,
                                     crashed=c, mean_speed=rng.normal(25, 1)))
    pd.DataFrame(rows).to_csv(path, index=False)


def test_sweep_pipeline(tmp_path):
    csv = tmp_path / "s.csv"
    synthetic_sweep(csv)
    df = sweep.load(csv)
    cv = sweep.curves(df)
    assert set(cv["method"]) == {"idm_mobil", "dqn_low", "dqn_heavy", "dqn_randomwide"}
    assert cv["vehicles_count"].min() == 3 and cv["vehicles_count"].max() == 18
    assert (cv["lo"] <= cv["mean"]).all() and (cv["mean"] <= cv["hi"]).all()
    t = sweep.region_table(df, 4, 13)
    assert t.loc["dqn_low", "beyond"] > t.loc["dqn_heavy", "beyond"]
    assert t.loc["dqn_low", "worst_count"] >= 16
    assert not np.isnan(t.loc["dqn_heavy", "inside_seed_min"]) and np.isnan(t.loc["idm_mobil", "inside_seed_min"])
    fig = tmp_path / "f.png"
    sweep.fig_curves(df, fig, levels={"low": 4, "medium": 9, "heavy": 13})
    assert fig.exists() and fig.stat().st_size > 5000
    assert "dqn_randomwide" in sweep.report(df, 4, 13)
