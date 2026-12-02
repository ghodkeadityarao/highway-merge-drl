"""Make the LaTeX tables for the final report from the evaluation CSVs.

    python scripts/report_tables.py                      # uses results/ in this project
    python scripts/report_tables.py --episodes X.csv ...  # other locations

Writes ../report/tables/*.tex and ../report/tables/stats.txt (outside the repo) (numbers quoted in the text).
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
LEVELS = ["low", "medium", "busy", "heavy", "extreme"]
ORDER = ["random", "idm_mobil", "dqn_low", "dqn_medium", "dqn_busy", "dqn_heavy", "dqn_extreme",
         "dqn_random", "dqn_randomwide", "dqn_randomheavy"]
NAMES = {"random": "Random", "idm_mobil": "IDM/MOBIL", "dqn_low": "DQN, trained on low",
         "dqn_medium": "DQN, trained on medium", "dqn_busy": "DQN, trained on busy",
         "dqn_heavy": "DQN, trained on heavy", "dqn_extreme": "DQN, trained on extreme",
         "dqn_random": "DQN, random 4--13", "dqn_randomwide": "DQN, random 4--18",
         "dqn_randomheavy": "DQN, random 4--13 (heavy-biased)",
         "dqn_medium_efficiency": "DQN medium, efficiency reward", "dqn_medium_safety": "DQN medium, safety reward"}
rng = np.random.default_rng(0)


def pct(x, d=1):
    return f"{100 * x:.{d}f}"


def ci(values, n=2000):
    values = np.asarray(values, dtype=float)
    b = rng.choice(values, (n, len(values))).mean(axis=1)
    return np.percentile(b, 2.5), np.percentile(b, 97.5)


def write(out, name, text):
    """Rows are written without the final line break: the report adds it after \\input
    (a table file that ends in a line break confuses booktabs' \\bottomrule)."""
    text = text.rstrip()
    if text.endswith("\\\\"):
        text = text[:-2].rstrip()
    (out / name).write_text(text + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", default=str(ROOT / "results" / "episodes_v2.csv"))
    ap.add_argument("--out", default=str(ROOT.parent / "report" / "tables"))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    d = pd.read_csv(a.episodes)
    off = d[d.tau == 0]
    stats = []

    def cell(m, lv, tau=0.0):
        return d[(d.method == m) & (d.test_density == lv) & (d.tau == tau)]

    def per_scn(df):
        return df.groupby("episode_seed").crashed.mean()

    def paired(x, y, n=5000):
        diff = (x - y).values
        b = rng.choice(diff, (n, len(diff))).mean(axis=1)
        return diff.mean() * 100, np.percentile(b, 2.5) * 100, np.percentile(b, 97.5) * 100

    def avg_scn(m, tau=0.0):
        x = d[(d.method == m) & (d.tau == tau) & d.test_density.isin(LEVELS)]
        return x.groupby("episode_seed").crashed.mean()

    # ---- main table: collision rate by level, average, seed range, average speed ------
    rows = []
    for m in ORDER:
        vals = [off[(off.method == m) & (off.test_density == lv)].crashed.mean() for lv in LEVELS]
        x = off[(off.method == m) & off.test_density.isin(LEVELS)]
        seeds = x.groupby("seed").crashed.mean() * 100
        spread = f"{seeds.min():.1f}--{seeds.max():.1f}" if len(seeds) > 1 else "n/a"
        rows.append(f"{NAMES[m]} & " + " & ".join(pct(v) for v in vals)
                    + f" & {pct(np.mean(vals))} & {spread} & {x.mean_speed.mean():.1f} \\\\")
        if m == "idm_mobil":
            rows.append("\\midrule")
    write(out, "tab_main.tex", "\n".join(rows) + "\n")

    # ---- shield table ---------------------------------------------------------------
    taus = [0.0, 1.0, 1.5, 2.0, 2.5, 3.0]
    rows = []
    for m in ["dqn_low", "dqn_medium", "dqn_busy", "dqn_heavy", "dqn_extreme", "dqn_random", "dqn_randomwide", "idm_mobil"]:
        coll, spd, itv = [], [], []
        for t in taus:
            x = d[(d.method == m) & (d.tau == t) & d.test_density.isin(LEVELS)]
            coll.append(x.crashed.mean())
            spd.append(x.mean_speed.mean())
            itv.append(x.interventions.mean())
        low, high = paired(avg_scn(m, 3.0), avg_scn(m, 0.0))[1:]
        rows.append(f"{NAMES[m]} & " + " & ".join(pct(c) for c in coll) + f" & {spd[-1] - spd[0]:+.2f} & {itv[-1]:.2f} \\\\")
        stats.append(f"shield {m}: 3.0 vs off paired diff {paired(avg_scn(m, 3.0), avg_scn(m, 0.0))[0]:.1f} pts [{low:.1f}, {high:.1f}]")
    write(out, "tab_shield.tex", "\n".join(rows) + "\n")

    # ---- paired comparisons ---------------------------------------------------------
    comps = [("dqn_extreme", "idm_mobil", "extreme"), ("dqn_extreme", "idm_mobil", "heavy"),
             ("dqn_heavy", "idm_mobil", "heavy"), ("dqn_heavy", "idm_mobil", "extreme"),
             ("dqn_extreme", "dqn_heavy", "extreme"), ("dqn_randomwide", "dqn_heavy", "extreme"),
             ("dqn_randomwide", "dqn_random", "extreme"), ("dqn_randomwide", "dqn_random", "heavy")]
    rows = []
    for x, y, lv in comps:
        diff, lo, hi = paired(per_scn(cell(x, lv)), per_scn(cell(y, lv)))
        rows.append(f"{NAMES[x]} vs {NAMES[y]} & {lv} & {diff:+.1f} & [{lo:+.1f}, {hi:+.1f}] \\\\")
    rows.append("\\midrule")
    for x, y in [("dqn_extreme", "idm_mobil"), ("dqn_heavy", "idm_mobil"), ("dqn_extreme", "dqn_heavy"),
                 ("dqn_heavy", "dqn_busy"), ("dqn_randomwide", "dqn_heavy"), ("dqn_randomwide", "dqn_random"),
                 ("dqn_randomheavy", "dqn_random")]:
        diff, lo, hi = paired(avg_scn(x), avg_scn(y))
        rows.append(f"{NAMES[x]} vs {NAMES[y]} & average of 5 & {diff:+.1f} & [{lo:+.1f}, {hi:+.1f}] \\\\")
    write(out, "tab_paired.tex", "\n".join(rows) + "\n")

    # ---- reward study -------------------------------------------------------------
    rows = []
    for m, lab in [("dqn_medium_efficiency", "Efficiency"), ("dqn_medium", "Balanced (default)"), ("dqn_medium_safety", "Safety")]:
        x = cell(m, "medium")
        per_seed = x.groupby("seed").crashed.mean() * 100
        seeds = ", ".join(f"{v:.0f}" for v in per_seed)
        lo, hi = ci(x.crashed.values)
        rows.append(f"{lab} & {100 * x.crashed.mean():.1f} ({100 * lo:.1f}--{100 * hi:.1f}) & {seeds} & "
                    f"{x.mean_speed.mean():.1f} & {x.lane_changes.mean():.2f} & {x.length.mean():.1f} \\\\")
    write(out, "tab_reward.tex", "\n".join(rows) + "\n")

    # ---- numbers used in the text ---------------------------------------------------------
    stats.append(f"episodes {len(d)}; cells {d.groupby(['method', 'seed', 'test_density', 'tau']).ngroups}; models "
                 f"{d.groupby(['method', 'seed']).ngroups - 0}")
    stats.append(f"mean episode length {d.length.mean():.1f} steps, range {d.length.min()}-{d.length.max()}; timed out {d.timed_out.mean():.4f}")
    (out / "stats.txt").write_text("\n".join(stats) + "\n")
    print("wrote tables to", out)


if __name__ == "__main__":
    main()
