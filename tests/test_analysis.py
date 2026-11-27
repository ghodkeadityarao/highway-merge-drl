"""Check the analysis pipeline on synthetic results (no simulator needed)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from merge_rl import analysis

FIELDS = ["method", "seed", "test_density", "vehicles_count", "tau", "episode_seed", "ret", "length",
          "crashed", "merge_success", "reached_end", "timed_out", "mean_speed", "lane_changes",
          "interventions", "collision_type"]


def synthetic(path, n=40):
    rng = np.random.default_rng(0)
    base = {"low": 0.05, "medium": 0.15, "heavy": 0.35}
    counts = {"low": 3, "medium": 6, "heavy": 10}
    rows = []
    methods = ["random", "idm_mobil", "dqn_low", "dqn_medium", "dqn_heavy", "dqn_random",
               "dqn_medium_efficiency", "dqn_medium_safety"]
    for m in methods:
        seeds = [0] if m in ("random", "idm_mobil") else [0, 1, 2]
        for s in seeds:
            for d in base:
                for tau in (0.0, 1.0, 1.5, 2.0):
                    p = base[d] * (0.5 if tau else 1.0)
                    for e in range(n):
                        crashed = int(rng.random() < p)
                        rows.append(dict(method=m, seed=s, test_density=d, vehicles_count=counts[d], tau=tau,
                                         episode_seed=10000 + e, ret=rng.normal(10, 2), length=rng.integers(20, 60),
                                         crashed=crashed, merge_success=1 - crashed, reached_end=1 - crashed,
                                         timed_out=0, mean_speed=rng.normal(24 - 2 * (tau > 0), 1),
                                         lane_changes=rng.integers(0, 4), interventions=rng.integers(0, 5) if tau else 0,
                                         collision_type=rng.choice(["rear_end", "front_end", "merge_zone"]) if crashed else ""))
    pd.DataFrame(rows, columns=FIELDS).to_csv(path, index=False)


def test_pipeline(tmp_path):
    csv = tmp_path / "episodes.csv"
    synthetic(csv)
    out = tmp_path / "analysis"
    summary = analysis.run_all(csv, out)
    assert {"collision_rate", "ci_lo", "ci_hi", "seed_std"} <= set(summary.columns)
    assert (summary["ci_lo"] <= summary["collision_rate"]).all()
    assert (summary["collision_rate"] <= summary["ci_hi"]).all()
    for f in ["summary.csv", "hypotheses.md", "fig_robustness_collision.png", "fig_robustness_return.png",
              "fig_shield_tradeoff.png", "fig_reward_study.png", "fig_collision_types.png"]:
        assert (out / f).exists(), f
    report = (out / "hypotheses.md").read_text()
    assert "H1" in report and "H2" in report and "H3" in report
    # density ordering of the synthetic data should show up
    s0 = summary[(summary["method"] == "dqn_medium") & (summary["tau"] == 0)].set_index("test_density")
    assert s0.loc["heavy", "collision_rate"] > s0.loc["low", "collision_rate"]
