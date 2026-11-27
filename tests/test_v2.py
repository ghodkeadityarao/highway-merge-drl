"""Five traffic levels, six shield settings, parallel helpers (no simulator needed)."""
import csv
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from merge_rl import analysis, config as C  # noqa: E402

LEVELS = {"low": 4, "medium": 9, "busy": 11, "heavy": 13, "extreme": 16}
TAUS = (0.0, 1.0, 1.5, 2.0, 2.5, 3.0)
FIELDS = ["method", "seed", "test_density", "vehicles_count", "tau", "episode_seed", "ret", "length",
          "crashed", "merge_success", "reached_end", "timed_out", "mean_speed", "lane_changes",
          "interventions", "collision_type"]


@pytest.fixture
def levels_file(tmp_path, monkeypatch):
    f = tmp_path / "levels.json"
    f.write_text(json.dumps({"heavy": 13, "low": 4, "extreme": 16, "medium": 9, "busy": 11}))
    monkeypatch.setattr(C, "LEVELS_FILE", f)
    return f


def test_levels_are_sorted_by_vehicle_count(levels_file):
    assert list(C.load_levels().items()) == list(LEVELS.items())
    assert C.level_names() == ["low", "medium", "busy", "heavy", "extreme"]
    assert C.random_spec("random") == (4, 13, "uniform") and C.random_spec("randomwide")[1] == 18


def test_missing_required_level(levels_file):
    levels_file.write_text(json.dumps({"low": 4, "heavy": 13}))
    with pytest.raises(ValueError):
        C.load_levels()


def test_default_levels_and_shield_grid():
    assert list(C.DEFAULT_LEVELS.values()) == sorted(C.DEFAULT_LEVELS.values())
    assert C.SHIELD_TAUS == (1.0, 1.5, 2.0, 2.5, 3.0)
    from merge_rl.registry import parse_method
    for name in ("dqn_busy", "dqn_extreme", "dqn_randomwide"):
        assert parse_method(name)[0] == name.split("_")[1]


def synthetic(path, n=30):
    rng = np.random.default_rng(0)
    rows = []
    methods = ["random", "idm_mobil"] + [f"dqn_{d}" for d in LEVELS] + ["dqn_random", "dqn_randomwide", "dqn_randomheavy"]
    for m in methods:
        for s in ([0] if m in ("random", "idm_mobil") else [0, 1, 2]):
            for d, count in LEVELS.items():
                for tau in TAUS:
                    p = min(0.9, 0.02 * count) * (1 - 0.1 * tau)
                    for e in range(n):
                        crashed = int(rng.random() < p)
                        rows.append(dict(method=m, seed=s, test_density=d, vehicles_count=count, tau=tau,
                                         episode_seed=10000 + e, ret=rng.normal(10, 2), length=rng.integers(12, 17),
                                         crashed=crashed, merge_success=1 - crashed, reached_end=1 - crashed,
                                         timed_out=0, mean_speed=rng.normal(25, 1), lane_changes=rng.integers(0, 3),
                                         interventions=rng.integers(0, 4) if tau else 0,
                                         collision_type="rear_end" if crashed else ""))
    pd.DataFrame(rows, columns=FIELDS).to_csv(path, index=False)


def test_analysis_with_five_levels(tmp_path, levels_file):
    csv_path = tmp_path / "e.csv"
    synthetic(csv_path)
    out = tmp_path / "a"
    summary = analysis.run_all(csv_path, out)
    assert set(summary["test_density"]) == set(LEVELS)
    assert set(summary["tau"]) == set(TAUS)
    for f in ["summary.csv", "hypotheses.md", "fig_robustness_collision.png", "fig_shield_tradeoff.png",
              "fig_collision_types.png"]:
        assert (out / f).exists(), f
    report = (out / "hypotheses.md").read_text()
    assert "dqn_extreme" in report and "dqn_randomwide" in report and "harder levels" in report
    assert "easier levels" in report and "2.5" in report and "3" in report
    m = analysis._matrix(summary, "collision_rate")
    assert list(m.columns) == list(LEVELS) and list(m.index)[:2] == ["random", "idm_mobil"]
    assert list(m.index).index("dqn_busy") < list(m.index).index("dqn_heavy")


def test_merge_parts(tmp_path):
    import evaluate_parallel as ep
    parts = []
    for i, m in enumerate(["a", "b"]):
        f = tmp_path / f"{m}.csv"
        with open(f, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=["method", "x"])
            w.writeheader()
            w.writerows([{"method": m, "x": 1}, {"method": m, "x": 2}])
        parts.append(f)
    out = tmp_path / "all.csv"
    assert ep.merge(parts + [tmp_path / "missing.csv"], out) == 4
    assert len(pd.read_csv(out)) == 4


def test_parallel_runner(tmp_path):
    from parallel import run_jobs
    jobs = [(f"j{i}", [sys.executable, "-c", f"print({i})"]) for i in range(4)]
    jobs.append(("bad", [sys.executable, "-c", "raise SystemExit(3)"]))
    failed = run_jobs(jobs, 2, tmp_path, label="test")
    assert failed == ["bad"]
    assert (tmp_path / "j2.log").read_text().strip() == "2"


def test_resume_drops_unfinished_cells(tmp_path):
    import evaluate
    path = tmp_path / "e.csv"
    rows = []
    for density, n in (("3", 5), ("4", 2)):          # cell "4" was interrupted after 2 of 5 episodes
        for i in range(n):
            rows.append({"method": "m", "seed": 0, "test_density": density, "tau": 0.0, "x": i})
    pd.DataFrame(rows).to_csv(path, index=False)
    done = evaluate.load_complete(path, 5)
    assert done == {("m", "0", "3", "0.0")}
    left = pd.read_csv(path)
    assert len(left) == 5 and set(left["test_density"].astype(str)) == {"3"}
    assert evaluate.load_complete(tmp_path / "missing.csv", 5) == set()
