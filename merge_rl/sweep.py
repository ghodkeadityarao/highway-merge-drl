"""Density sweep: collision rate and speed against the number of vehicles.

Input is the per-episode CSV written by scripts/evaluate.py with numeric densities
(e.g. --densities 3-18). Only rows without the shield (tau = 0) are used.
"""
import pandas as pd

from . import config as C
from .metrics import bootstrap_ci

ORDER = ["random", "idm_mobil", "dqn_low", "dqn_medium", "dqn_busy", "dqn_heavy", "dqn_extreme",
         "dqn_random", "dqn_randomwide", "dqn_randomheavy"]


def load(path, tau=0.0):
    df = pd.read_csv(path)
    df = df[df["tau"].astype(float) == float(tau)].copy()
    df["crashed"] = df["crashed"].astype(float)
    df["vehicles_count"] = df["vehicles_count"].astype(int)
    return df


def methods_in(df):
    present = list(df["method"].unique())
    return [m for m in ORDER if m in present] + sorted(m for m in present if m not in ORDER)


def curves(df, column="crashed"):
    """Long table: method, vehicles_count, mean, lo, hi (bootstrap CI over pooled episodes)."""
    rows = []
    for (m, n), g in df.groupby(["method", "vehicles_count"]):
        mean, lo, hi = bootstrap_ci(g[column].values)
        rows.append(dict(method=m, vehicles_count=n, mean=mean, lo=lo, hi=hi, episodes=len(g)))
    return pd.DataFrame(rows).sort_values(["method", "vehicles_count"]).reset_index(drop=True)


def region_table(df, low, heavy):
    """Collision rate below / inside / beyond the range of traffic the DQN agents trained on.

    inside = low..heavy. beyond = more than heavy. seed range = lowest and highest
    per-seed collision rate inside the trained range.
    """
    rows = []
    for m in methods_in(df):
        d = df[df["method"] == m]
        parts = {"below": d[d["vehicles_count"] < low], "inside": d[d["vehicles_count"].between(low, heavy)],
                 "beyond": d[d["vehicles_count"] > heavy]}
        row = {"method": m}
        for name, g in parts.items():
            row[name] = float(g["crashed"].mean()) if len(g) else float("nan")
        ins = parts["inside"]
        if len(ins) and ins["seed"].nunique() > 1:
            per_seed = ins.groupby("seed")["crashed"].mean()
            row["inside_seed_min"], row["inside_seed_max"] = float(per_seed.min()), float(per_seed.max())
        else:
            row["inside_seed_min"] = row["inside_seed_max"] = float("nan")
        row["worst_count"] = int(d.groupby("vehicles_count")["crashed"].mean().idxmax())
        row["speed"] = float(d["mean_speed"].mean())
        rows.append(row)
    return pd.DataFrame(rows).set_index("method")


def fig_curves(df, path, column="crashed", ylabel="Collision rate", levels=None, heavy=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    levels = levels or C.load_levels()
    heavy = heavy if heavy is not None else levels["heavy"]
    cv = curves(df, column)
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    ax.axvspan(heavy + 0.5, cv["vehicles_count"].max() + 0.5, color="0.92", zorder=0)
    ax.text(heavy + 0.7, ax.get_ylim()[1] * 0.97, "heavier than any\ntest level", va="top", fontsize=8, color="0.4")
    styles = {"random": ":", "idm_mobil": "--"}
    for m in methods_in(df):
        g = cv[cv["method"] == m]
        ax.plot(g["vehicles_count"], g["mean"], styles.get(m, "-"), marker="o", ms=3, lw=1.6, label=m)
        if m.startswith("dqn"):
            ax.fill_between(g["vehicles_count"], g["lo"], g["hi"], alpha=0.12)
    for name, n in levels.items():
        ax.axvline(n, color="0.6", lw=0.8, ls=":")
        ax.text(n, -0.02, name, ha="center", va="top", fontsize=8, color="0.4", transform=ax.get_xaxis_transform())
    ax.set_xlabel("Vehicles on the highway")
    ax.set_ylabel(ylabel)
    ax.legend(fontsize=8, ncol=2, frameon=False)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def report(df, low, heavy):
    t = region_table(df, low, heavy)
    f = lambda x: "-" if pd.isna(x) else f"{x:.3f}"
    lines = ["# Density sweep (shield off)", "",
             f"Collision rate by traffic region. Trained range of the DQN agents: {low}..{heavy} vehicles.", "",
             "| method | below range | inside range (seed min-max) | beyond range | worst count | speed |",
             "|---|---|---|---|---|---|"]
    for m, r in t.iterrows():
        seeds = "" if pd.isna(r["inside_seed_min"]) else f" ({f(r['inside_seed_min'])}-{f(r['inside_seed_max'])})"
        lines.append(f"| {m} | {f(r['below'])} | {f(r['inside'])}{seeds} | {f(r['beyond'])} | "
                     f"{int(r['worst_count'])} | {r['speed']:.1f} |")
    lines += ["", "Reading guide: H1 says the fixed-density agents get worse away from their training density, "
              "so look at the curve of each dqn_low / dqn_medium / dqn_heavy. H2 says randomized training "
              "reduces the drop; compare dqn_random, dqn_randomwide and dqn_randomheavy with dqn_heavy, "
              "especially in the 'beyond range' column.", ""]
    return "\n".join(lines)
