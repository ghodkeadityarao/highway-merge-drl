"""Turn results/episodes.csv into summary tables, figures and a hypothesis report."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from . import config as C  # noqa: E402
from .metrics import COLLISION_TYPES, bootstrap_ci  # noqa: E402

RANDOM_METHODS = ["dqn_random", "dqn_randomwide", "dqn_randomheavy"]


def densities():
    """Traffic levels from the fewest to the most vehicles."""
    return C.level_names()


def row_order():
    return ["random", "idm_mobil"] + [f"dqn_{d}" for d in densities()] + RANDOM_METHODS


def present_densities(summary):
    seen = set(summary["test_density"].astype(str))
    return [d for d in densities() if d in seen]


def load(path):
    df = pd.read_csv(path)
    df["collision_type"] = df["collision_type"].fillna("")
    df["crashed"] = df["crashed"].astype(int)
    return df


def summarize(df, by=("method", "test_density", "tau")):
    """One row per condition. CI is a bootstrap over all episodes pooled across seeds;
    seed_std is the spread of the per-seed collision rates."""
    rows = []
    for key, g in df.groupby(list(by)):
        mean, lo, hi = bootstrap_ci(g["crashed"].values)
        per_seed = g.groupby("seed")["crashed"].mean()
        row = dict(zip(by, key if isinstance(key, tuple) else (key,)))
        row.update(
            n_episodes=len(g), n_seeds=g["seed"].nunique(),
            collision_rate=mean, ci_lo=lo, ci_hi=hi,
            seed_std=float(per_seed.std(ddof=0)) if len(per_seed) > 1 else 0.0,
            merge_success=1 - mean,
            ret=g["ret"].mean(), mean_speed=g["mean_speed"].mean(),
            lane_changes=g["lane_changes"].mean(), length=g["length"].mean(),
            interventions=g["interventions"].mean(),
        )
        rows.append(row)
    return pd.DataFrame(rows)


def _matrix(summary, metric, tau=0.0):
    s = summary[summary["tau"] == tau]
    m = s.pivot(index="method", columns="test_density", values=metric)
    order = row_order()
    rows = [r for r in order if r in m.index] + [r for r in m.index if r not in order]
    return m.loc[rows, [d for d in densities() if d in m.columns]]


def fig_robustness(summary, metric, path, title, fmt="{:.2f}", cmap="viridis_r"):
    m = _matrix(summary, metric)
    fig, ax = plt.subplots(figsize=(1.0 * m.shape[1] + 2.6, 0.6 * len(m) + 1.4))
    im = ax.imshow(m.values, cmap=cmap, aspect="auto")
    ax.set_xticks(range(m.shape[1]), m.columns)
    ax.set_yticks(range(m.shape[0]), m.index)
    ax.set_xlabel("test traffic density")
    ax.set_ylabel("method (training density)")
    ax.set_title(title)
    for i in range(m.shape[0]):
        for j in range(m.shape[1]):
            v = m.values[i, j]
            ax.text(j, i, "" if np.isnan(v) else fmt.format(v), ha="center", va="center",
                    color="white" if im.norm(v) > 0.5 else "black", fontsize=9)
    fig.colorbar(im, ax=ax, shrink=0.8)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def fig_shield(summary, path, methods=("dqn_medium", "dqn_heavy", "dqn_random", "idm_mobil")):
    dens_list = present_densities(summary)
    fig, axes = plt.subplots(1, len(dens_list), figsize=(3.6 * len(dens_list), 3.4), sharey=True, squeeze=False)
    axes = axes[0]
    for ax, dens in zip(axes, dens_list):
        for meth in methods:
            s = summary[(summary["method"] == meth) & (summary["test_density"] == dens)].sort_values("tau")
            if s.empty:
                continue
            ax.plot(s["mean_speed"], s["collision_rate"], marker="o", label=meth)
            for _, r in s.iterrows():
                ax.annotate("off" if r["tau"] == 0 else f"{r['tau']:g}s", (r["mean_speed"], r["collision_rate"]),
                            textcoords="offset points", xytext=(4, 4), fontsize=7)
        ax.set_title(f"{dens} traffic")
        ax.set_xlabel("mean speed (m/s)")
    axes[0].set_ylabel("collision rate")
    axes[0].legend(fontsize=7)
    fig.suptitle("TTC shield: collision rate vs speed (labels = threshold tau)")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def fig_reward(df, path, density="medium"):
    methods = {"dqn_medium_efficiency": "efficiency", "dqn_medium": "balanced", "dqn_medium_safety": "safety"}
    d = df[(df["test_density"] == density) & (df["tau"] == 0) & (df["method"].isin(methods))]
    fig, ax = plt.subplots(figsize=(4.8, 3.6))
    for meth, label in methods.items():
        g = d[d["method"] == meth]
        if g.empty:
            continue
        per_seed = g.groupby("seed").agg(c=("crashed", "mean"), v=("mean_speed", "mean"))
        ax.errorbar(per_seed["v"].mean(), per_seed["c"].mean(), xerr=per_seed["v"].std(ddof=0),
                    yerr=per_seed["c"].std(ddof=0), marker="o", capsize=3, label=label)
        ax.scatter(per_seed["v"], per_seed["c"], s=12, alpha=0.4)
    ax.set_xlabel("mean speed (m/s)")
    ax.set_ylabel("collision rate")
    ax.set_title(f"Reward study ({density} traffic, bars = seed spread)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def fig_collision_types(df, path, density="heavy"):
    d = df[(df["test_density"] == density) & (df["tau"] == 0) & (df["crashed"] == 1)]
    if d.empty:
        return
    counts = d.groupby(["method", "collision_type"]).size().unstack(fill_value=0)
    counts = counts.reindex(columns=[c for c in COLLISION_TYPES if c in counts.columns])
    share = counts.div(counts.sum(axis=1), axis=0)
    ax = share.plot(kind="bar", stacked=True, figsize=(6.5, 3.6))
    ax.set_ylabel("share of collisions")
    ax.set_xlabel("")
    ax.set_title(f"Collision types ({density} traffic, no shield)")
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    plt.savefig(path, dpi=200)
    plt.close()


def hypothesis_report(summary):
    """Plain-text numbers for H1, H2 and H3."""
    s0 = summary[summary["tau"] == 0]
    levels = densities()
    counts = C.load_levels()
    lines = ["# Hypothesis check (collision rate, no shield unless stated)", ""]

    def rates(method):
        return s0[s0["method"] == method].set_index("test_density")["collision_rate"]

    lines += ["## H1: a policy trained at one density gets worse on unseen densities", "",
              "'easier' = test levels with fewer vehicles than the training level, 'harder' = more vehicles.", ""]
    for d in levels:
        m = f"dqn_{d}"
        r = rates(m)
        if d not in r.index or len(r) < 2:
            continue
        easier = [r[x] for x in r.index if x in counts and counts[x] < counts[d]]
        harder = [r[x] for x in r.index if x in counts and counts[x] > counts[d]]
        others = easier + harder
        text = f"- {m}: {r[d]:.3f} at its own density, {np.mean(others):.3f} on the others " \
               f"(difference {np.mean(others) - r[d]:+.3f})"
        if easier:
            text += f"; easier levels {np.mean(easier):.3f}"
        if harder:
            text += f"; harder levels {np.mean(harder):.3f}"
        lines.append(text)
    lines.append("")

    lines += ["## H2: randomized density training reduces that drop", ""]
    fixed = [rates(f"dqn_{d}") for d in levels]
    fixed = [f for f in fixed if len(f)]
    if fixed:
        lines.append(f"- fixed-density agents: mean {np.mean([f.mean() for f in fixed]):.3f}, "
                     f"average worst density {np.mean([f.max() for f in fixed]):.3f}")
    for m in RANDOM_METHODS:
        r = rates(m)
        if len(r):
            lines.append(f"- {m}: mean {r.mean():.3f}, worst density {r.max():.3f}")
    lines.append("")

    lines += ["## H3: the shield lowers collisions but costs speed", ""]
    for m in ("dqn_medium", "dqn_heavy", "dqn_random", "idm_mobil"):
        s = summary[summary["method"] == m]
        if s.empty or (s["tau"] > 0).sum() == 0:
            continue
        by_tau = s.groupby("tau").agg(collision=("collision_rate", "mean"), speed=("mean_speed", "mean"),
                                      steps_changed=("interventions", "mean"))
        lines.append(f"{m} (averaged over the test densities):")
        lines.append("")
        lines.append("```")
        lines.append(by_tau.round(3).to_string())
        lines.append("```")
        lines.append("")
    return "\n".join(lines)


def run_all(csv_path, out_dir):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    df = load(csv_path)
    summary = summarize(df)
    summary.to_csv(out / "summary.csv", index=False)
    fig_robustness(summary, "collision_rate", out / "fig_robustness_collision.png",
                   "Collision rate (train vs test density)")
    fig_robustness(summary, "ret", out / "fig_robustness_return.png",
                   "Average return (train vs test density)", fmt="{:.1f}", cmap="viridis")
    fig_robustness(summary, "mean_speed", out / "fig_robustness_speed.png",
                   "Mean speed, m/s", fmt="{:.1f}", cmap="viridis")
    fig_shield(summary, out / "fig_shield_tradeoff.png")
    fig_reward(df, out / "fig_reward_study.png")
    fig_collision_types(df, out / "fig_collision_types.png")
    (out / "hypotheses.md").write_text(hypothesis_report(summary))
    return summary
