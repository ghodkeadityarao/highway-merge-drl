"""Everything the app shows that does not need Gradio: story scenarios, evaluation context,
the density-curve figure, the findings text and the progress bar. Kept separate so it can be tested."""
import html as _html
import math
import time

import pandas as pd

from . import config as C

# Story scenarios. Each is a real episode from the evaluation (model seed 0, scenario seed
# 10000 + i), so the outcome described is what the evaluation recorded for it.
EXAMPLES = [
    dict(label="1. Trained on easy traffic, heavy traffic",
         method="dqn_low", seed=0, density="heavy", shield="off", scenario=10005,
         note="The driver trained only on low traffic (4 cars) meets 13 cars and rear-ends the car in front."),
    dict(label="2. Same traffic, trained on the hardest",
         method="dqn_extreme", seed=0, density="heavy", shield="off", scenario=10005,
         note="Same scenario, driver trained on extreme traffic (16 cars). It copes and changes lane."),
    dict(label="3. Same traffic, easy driver + shield",
         method="dqn_low", seed=0, density="heavy", shield="2 s", scenario=10005,
         note="The weak driver again, with the TTC shield at 2 s. Watch the log for the shield stepping in."),
    dict(label="4. Rule-based driver: safe but slow",
         method="idm_mobil", seed=0, density="medium", shield="off", scenario=10006,
         note="IDM/MOBIL finishes safely but slowly and never changes lane."),
    dict(label="5. Rule-based driver, extreme traffic",
         method="idm_mobil", seed=0, density="extreme", shield="off", scenario=10000,
         note="At 16 cars the rule-based driver crashes in about half of all episodes. This is one of them."),
    dict(label="6. Same traffic, DQN trained on extreme",
         method="dqn_extreme", seed=0, density="extreme", shield="off", scenario=10000,
         note="Same extreme scenario as the previous button; the DQN gets through."),
    dict(label="7. Even the best driver crashes sometimes",
         method="dqn_extreme", seed=0, density="extreme", shield="off", scenario=10004,
         note="Around one in five episodes still ends in a crash at 16 cars, often within a few seconds."),
]

HYPOTHESES = [
    dict(tag="H1", status="Half supported", color="#d97706",
         claim="An agent trained at one traffic density gets worse on other densities.",
         evidence="It gets much worse on harder traffic (30-55% crashes) but stays fine on easier traffic (1-2%)."),
    dict(tag="H2", status="Partly supported", color="#d97706",
         claim="Training on randomized density reduces that drop.",
         evidence="It beats the weak fixed agents, but randomizing over 4-18 cars (9.9%) only matches training on "
                  "heavy (10.0%). Randomizing over 4-13 cars does not help."),
    dict(tag="H3", status="Supported", color="#16a34a",
         claim="The TTC shield lowers collisions but costs speed.",
         evidence="Collisions drop and the speed cost is small. Strong agents gain nothing clear."),
]

FINDINGS = [
    ("Train on hard traffic",
     "Collision rate by training level: low 44.7%, medium 19.3%, busy 13.5%, heavy 10.0%, extreme 5.7%. "
     "Agents trained on easy traffic break when it gets denser; the extreme-trained agent copes with everything easier."),
    ("Best DQN vs the rule-based driver",
     "IDM/MOBIL crashes 13.4% overall and 50% at 16 cars. The extreme-trained DQN crashes 20% at 16 cars "
     "(difference -30 points, 95% CI -40 to -20) and drives faster (24.5 vs 22.2 m/s). In light traffic "
     "IDM/MOBIL is perfectly safe (0% at 4 and 9 cars) but slow."),
    ("Randomizing needs dense traffic in its range",
     "Randomized over 4-13 cars: 14.5%. Over 4-18 cars: 9.9%. Biased to heavy within 4-13: 14.0%. "
     "None beat training directly on extreme traffic (5.7%)."),
    ("The shield helps weak drivers most",
     "The low-trained agent drops from 44.7% to 21.0% collisions with a 3 s shield, costing about 1.4 m/s. "
     "For the extreme-trained agent the change is within noise, and in heavy traffic a 3 s shield slightly "
     "raises its collisions (3.0% to 5.0%)."),
    ("Reward shaping trades speed for safety (medium traffic)",
     "Efficiency reward: 29.1 m/s, 7.3% collisions. Balanced: 26.3 m/s, 2.7%. Safety: 23.6 m/s, 4.3%. "
     "The safety variant is slower without being clearly safer than balanced."),
    ("How agents fail",
     "About 77% of DQN collisions are front-end hits and about 21% happen during a lane change. "
     "Rear-end hits are almost absent (0.3%)."),
    ("Limits",
     "Beyond the 4-13 cars most agents trained on, every agent degrades (see the Density curve). Even the best "
     "crashes 20% at 16 cars. Differences of a few points between neighbouring agents are within noise "
     "(3 seeds x 100 episodes per cell). The shield is a hand-written filter, not a proof of safety."),
]

LEVELS_NOTE = ("Traffic levels are the number of vehicles in the scene (low 4, medium 9, busy 11, heavy 13, "
               "extreme 16), spread over the highway lanes and the ramp. They are test levels, "
               "not a claim about typical real traffic.")

_CSS = """<style>
.rs-wrap{--rs-b:var(--border-color-primary,#d1d5db);--rs-bg:var(--background-fill-secondary,#f9fafb);max-width:1100px}
.rs-h{font-size:1.1rem;font-weight:700;margin:22px 0 10px}
.rs-h:first-child{margin-top:4px}
.rs-sub{font-size:.85rem;opacity:.7;margin:-4px 0 10px}
.rs-grid{display:grid;grid-template-columns:repeat(3,1fr);gap:12px}
.rs-card{border:1px solid var(--rs-b);border-top-width:4px;border-radius:10px;padding:14px 16px;background:var(--rs-bg)}
.rs-top{display:flex;justify-content:space-between;align-items:center;margin-bottom:8px}
.rs-tag{font-weight:800;font-size:1.15rem}
.rs-badge{color:#fff;font-size:.72rem;font-weight:700;padding:2px 9px;border-radius:999px}
.rs-claim{font-weight:600;margin-bottom:6px}
.rs-text{font-size:.9rem;opacity:.85;line-height:1.45}
.rs-stats{display:grid;grid-template-columns:repeat(4,1fr);gap:12px}
.rs-stat{border:1px solid var(--rs-b);border-radius:10px;padding:14px 16px;background:var(--rs-bg);text-align:center}
.rs-big{font-size:2rem;font-weight:800;line-height:1.1}
.rs-lab{font-size:.85rem;opacity:.8;margin-top:4px}
.rs-list{border:1px solid var(--rs-b);border-radius:10px;overflow:hidden}
.rs-item{display:flex;gap:14px;padding:14px 16px;border-top:1px solid var(--rs-b)}
.rs-item:first-child{border-top:none}
.rs-num{flex:none;width:26px;height:26px;border-radius:50%;background:#2563eb;color:#fff;font-size:.8rem;
 font-weight:700;display:flex;align-items:center;justify-content:center;margin-top:1px}
.rs-note{font-size:.82rem;opacity:.7;margin-top:14px;line-height:1.4}
@media (max-width:760px){.rs-grid,.rs-stats{grid-template-columns:1fr 1fr}}
@media (max-width:480px){.rs-grid,.rs-stats{grid-template-columns:1fr}}
</style>"""

STATS = [
    ("67.2%", "Random policy", "#6b7280"),
    ("13.4%", "IDM/MOBIL (rule-based)", "#6b7280"),
    ("10.0%", "DQN trained on heavy traffic", "#2563eb"),
    ("5.7%", "DQN trained on extreme traffic", "#16a34a"),
]


def overview_html():
    cards = "".join(
        f'<div class="rs-card" style="border-top-color:{h["color"]}">'
        f'<div class="rs-top"><span class="rs-tag">{h["tag"]}</span>'
        f'<span class="rs-badge" style="background:{h["color"]}">{h["status"]}</span></div>'
        f'<div class="rs-claim">{h["claim"]}</div><div class="rs-text">{h["evidence"]}</div></div>'
        for h in HYPOTHESES)
    stats = "".join(
        f'<div class="rs-stat"><div class="rs-big" style="color:{c}">{v}</div><div class="rs-lab">{t}</div></div>'
        for v, t, c in STATS)
    finds = "".join(
        f'<div class="rs-item"><span class="rs-num">{i}</span>'
        f'<div><div class="rs-claim">{t}</div><div class="rs-text">{x}</div></div></div>'
        for i, (t, x) in enumerate(FINDINGS, 1))
    return (f'{_CSS}<div class="rs-wrap">'
            f'<div class="rs-h">Hypotheses</div><div class="rs-grid">{cards}</div>'
            f'<div class="rs-h">Collision rate at a glance</div>'
            f'<div class="rs-sub">Average over five traffic levels (4 to 16 vehicles), shield off. Lower is better.</div>'
            f'<div class="rs-stats">{stats}</div>'
            f'<div class="rs-h">Key findings</div>'
            f'<div class="rs-sub">30 trained models, 78,600 test episodes, 5 traffic levels</div>'
            f'<div class="rs-list">{finds}</div>'
            f'<div class="rs-note">{LEVELS_NOTE}</div></div>')


TABLE_MD = """Collision rate (%) of each fixed-density agent, by test level, shield off:

| Agent | low | medium | busy | heavy | extreme | average |
|---|---|---|---|---|---|---|
| trained on low | 1.7 | 19.3 | 41.3 | 69.3 | 92.0 | 44.7 |
| trained on medium | 0.7 | 2.7 | 6.0 | 26.0 | 61.0 | 19.3 |
| trained on busy | 1.3 | 1.7 | 5.0 | 13.3 | 46.0 | 13.5 |
| trained on heavy | 2.7 | 2.3 | 2.3 | 9.0 | 33.7 | 10.0 |
| trained on extreme | 2.0 | 1.7 | 1.7 | 3.0 | 20.3 | 5.7 |
| IDM/MOBIL | 0.0 | 0.0 | 2.0 | 15.0 | 50.0 | 13.4 |

IDM/MOBIL looks safer than DQN in the earlier three-level study (5% average over low, medium, heavy) only because
extreme traffic was not tested there."""


def find_summary(run_name):
    """summary.csv of the results, from the run's analysis folder or from app_results/."""
    for d in (C.ROOT / "results" / f"analysis_{run_name}", C.ROOT / "app_results"):
        if (d / "summary.csv").exists():
            return pd.read_csv(d / "summary.csv")
    return None


def eval_context(summary, method, density, tau):
    """One sentence on how this driver did across the whole evaluation, or '' if unknown."""
    if summary is None:
        return ""
    t = 0.0 if not tau else float(tau)
    row = summary[(summary["method"] == method) & (summary["test_density"].astype(str) == str(density))
                  & (summary["tau"].astype(float) == t)]
    if row.empty:
        return ""
    r = row.iloc[0]
    seeds = int(r["n_seeds"])
    who = f"{seeds} model seed{'s' if seeds > 1 else ''}, " if seeds > 1 else ""
    shield = "shield off" if t == 0 else f"shield {t:g} s"
    return (f"*One episode is an example, not a result. Across the whole evaluation ({int(r['n_episodes'])} episodes, "
            f"{who}{density} traffic, {shield}) this driver crashed **{100 * r['collision_rate']:.1f}%** of the time "
            f"(95% CI {100 * r['ci_lo']:.1f}-{100 * r['ci_hi']:.1f}%) at an average of {r['mean_speed']:.1f} m/s.*")


def find_sweep(run_name):
    for d in (C.ROOT / "results" / f"analysis_{run_name}_sweep", C.ROOT / "app_results"):
        if (d / "sweep_collision.csv").exists():
            return d / "sweep_collision.csv"
    return None


DEFAULT_CURVES = ["idm_mobil", "dqn_low", "dqn_heavy", "dqn_extreme", "dqn_randomwide"]


def sweep_methods(path):
    return sorted(pd.read_csv(path)["method"].unique()) if path else []


def sweep_figure(path, methods, levels=None):
    """Collision rate against number of vehicles for the chosen methods."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    df = pd.read_csv(path)
    levels = levels or C.load_levels()
    fig, ax = plt.subplots(figsize=(8, 4.4))
    heavy = levels["heavy"]
    ax.axvspan(heavy + 0.5, df["vehicles_count"].max() + 0.5, color="0.93", zorder=0)
    for m in methods:
        g = df[df["method"] == m].sort_values("vehicles_count")
        if g.empty:
            continue
        ax.plot(g["vehicles_count"], g["mean"], "--" if m in ("idm_mobil", "random") else "-", marker="o", ms=3, label=m)
        if m.startswith("dqn"):
            ax.fill_between(g["vehicles_count"], g["lo"], g["hi"], alpha=0.12)
    for name, n in levels.items():
        ax.axvline(n, color="0.65", lw=0.8, ls=":")
        ax.text(n, 1.02, name, ha="center", va="bottom", fontsize=7, color="0.4")
    ax.set_xlabel("Vehicles on the highway")
    ax.set_ylabel("Collision rate")
    ax.set_ylim(0, 1.0)
    ax.set_title("Collision rate vs traffic (shaded: heavier than the 4-13 cars most agents trained on)", fontsize=9, pad=16)
    ax.legend(fontsize=8, frameon=False)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    return fig


def sweep_image(path, methods):
    """The density curve as an RGB array (works with any Gradio version)."""
    import matplotlib.pyplot as plt
    import numpy as np

    fig = sweep_figure(path, methods)
    fig.canvas.draw()
    img = np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()
    plt.close(fig)
    return img


# --------------------------------------------------------------------------------------
# Progress bar while a clip is simulated and rendered
# --------------------------------------------------------------------------------------
PROGRESS_HINT = "Longer episodes and slower playback take longer to render."


class ProgressView:
    """What the app shows while a clip is being made: the current stage, a bar and the time left.

    Feed it the worker's items with update(). Between updates the time left keeps counting down
    from the last estimate, and the bar never moves backwards."""

    def __init__(self, clock=time.time):
        self.clock = clock
        self.t0 = clock()
        self.label = "Starting the simulator"
        self.left, self.at = None, self.t0      # last estimate of the time left, and when it came
        self.frac = 0.0

    def update(self, item):
        if "progress" in item:
            p = item["progress"]
            self.label, self.left, self.at = p["label"], max(float(p["left"]), 0.0), self.clock()
        elif item.get("waiting"):
            self.label = "Waiting for the simulator to be ready"

    def state(self):
        """(seconds elapsed, seconds left or None, fraction done)."""
        now = self.clock()
        elapsed = now - self.t0
        left = None if self.left is None else max(self.left - (now - self.at), 0.0)
        if left is not None and elapsed + left > 0:
            self.frac = max(self.frac, min(elapsed / (elapsed + left), 0.99))
        return elapsed, left, self.frac

    @staticmethod
    def eta_text(left):
        if left is None:
            return "estimating the time..."
        if left < 1:
            return "almost done"
        s = math.ceil(left)
        return f"about {s} s left" if s < 60 else f"about {s // 60} min {s % 60:02d} s left"

    def html(self):
        """A card the size of the video (1280x360), so the layout does not jump when it appears."""
        elapsed, left, frac = self.state()
        pct = int(frac * 100)
        label, eta = _html.escape(self.label), self.eta_text(left)
        return (
            '<div style="aspect-ratio:1280/360;width:100%;box-sizing:border-box;display:flex;align-items:center;'
            'justify-content:center;padding:0 8%;border-radius:8px;'
            'border:1px solid var(--border-color-primary,#d1d5db);background:var(--block-background-fill,#f9fafb);'
            'color:var(--body-text-color,#111827)">'
            '<div style="width:100%">'
            '<div style="display:flex;justify-content:space-between;gap:12px;margin-bottom:10px;font-size:.95rem">'
            f'<span style="font-weight:600">{label}</span><span style="white-space:nowrap">{eta}</span></div>'
            '<div style="height:12px;border-radius:999px;overflow:hidden;background:var(--border-color-primary,#e5e7eb)">'
            f'<div style="height:100%;width:{pct}%;border-radius:999px;background:var(--color-accent,#f97316);'
            'transition:width .25s linear"></div></div>'
            '<div style="display:flex;justify-content:space-between;gap:12px;margin-top:8px;font-size:.8rem;'
            'color:var(--body-text-color-subdued,#6b7280)">'
            f'<span>{pct}% &middot; {elapsed:.0f} s elapsed</span><span>{PROGRESS_HINT}</span></div>'
            '</div></div>')

    def markdown(self, width=24):
        """Plain-text version for the image viewer used when ffmpeg is missing."""
        elapsed, left, frac = self.state()
        k = int(frac * width)
        return (f"**{self.label}** &middot; {self.eta_text(left)}\n\n"
                f"`{'█' * k}{'░' * (width - k)}` {int(frac * 100)}% &middot; {elapsed:.0f} s elapsed")
