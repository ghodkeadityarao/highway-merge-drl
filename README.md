# Robust and Safety-Aware Highway Merging with DQN

CSCE 642 Deep RL course project. We train DQN agents on HighwayEnv's `merge-generic-v1`
and ask how they behave when the traffic density changes, and whether domain randomization
and a time-to-collision (TTC) shield help.

Hypotheses: **H1** a policy trained at one density gets worse on unseen densities,
**H2** randomizing the density in training reduces that drop, **H3** the TTC shield
lowers collisions at some cost in speed.

## Setup and run

```bash
conda activate merge-rl
python -m pip install -r requirements.txt
pytest tests                           # no simulator needed
bash run_all.sh smoke                  # tiny end-to-end check
WORKERS=4 bash run_all.sh v2           # full study (see "v2 study" below)
python scripts/record_failures.py --method dqn_heavy --seed 0 --density heavy   # collision GIFs
MERGE_RL_RUN=v2 python app.py          # live simulator
```

## Layout

```
merge_rl/
  config.py      density levels (configs/levels.json), reward presets, DQN settings, shield grid
  envs.py        make_env + wrappers (RandomDensity, SlowSpeedPenalty, ShieldWrapper)
  shield.py      TTC shield (pure logic + HighwayEnv adapter)
  baselines.py   random policy, IDM/MOBIL driver, SB3 model wrapper
  rollout.py     run one episode (also a step-by-step version for the app), collect metrics
  metrics.py     episode result, collision typing, bootstrap CI
  analysis.py    tables, figures, hypothesis report
  sweep.py       collision curve over many vehicle counts
  registry.py    method names and model paths
  visual.py      own renderer for the app (Pillow): road, cars, HUD, smooth clip
  live.py        plays an episode and renders it as one clip, in a worker process
scripts/
  train.py, train_many.py          train one model / many in parallel
  evaluate.py, evaluate_parallel.py  evaluate one model / many in parallel
  analyze.py, analyze_sweep.py     tables and figures
  preflight.py                     check every vehicle count works, time an episode
  record_failures.py               GIFs of collisions
  export_models.py                 copy models for hosting the app
  parallel.py                      helper that runs jobs a few at a time
app.py           live simulator (Gradio)
run_all.sh       whole pipeline (v2 | smoke | preflight; pilot and final are the original study)
tests/           unit tests (no simulator needed)
```

## How the proposal maps to the code

| Proposal item | Where |
|---|---|
| DQN, small MLP | `scripts/train.py`, `config.DQN_KWARGS` (2x256, SB3) |
| Baselines: random, IDM/MOBIL | `baselines.py` |
| Robustness matrix (H1) | one DQN per traffic level, each tested on every level |
| Domain randomization (H2) | `dqn_random`, `dqn_randomwide`, `dqn_randomheavy`, `envs.RandomDensity` |
| TTC shield (H3) | `shield.py`, `--taus` in `evaluate.py`; no retraining |
| Reward study | `dqn_medium_efficiency`, `dqn_medium` (balanced), `dqn_medium_safety` |
| Failure analysis | collision types in the CSV, `record_failures.py` |
| Stretch: shield in the loop | `train.py --shield-tau 1.5` |
| Stretch: observation noise, road geometry | not implemented |

## Evaluation protocol

- Every method is tested on the same scenarios: episode `i` uses reset seed
  `10000 + i`, so all methods start from the same traffic.
- Evaluation always uses the environment's default reward, so returns are comparable
  across the reward study. Training uses the preset.
- Metrics per episode: return, collision, merge success (finished without a
  collision), mean speed, lane changes, length, shield interventions, collision type.
- `analyze.py` reports the mean with a bootstrap 95% CI over pooled episodes, and the
  spread of per-seed collision rates. Outputs go to `results/analysis_<run>/`.

## v2 study (rebuild with more traffic levels and shield settings)

Everything is retrained from scratch into its own run folder, so the original results
(`runs/final/`, `results/episodes_final.csv`, `results/analysis_final/`) stay untouched.

| | v2 |
|---|---|
| Traffic levels (5) | low 4, medium 9, busy 11, heavy 13, extreme 16 vehicles |
| Density-specific agents (5 x 3 seeds) | dqn_low, dqn_medium, dqn_busy, dqn_heavy, dqn_extreme |
| Randomized agents (3 x 3 seeds) | dqn_random (4-13 uniform), dqn_randomwide (4-18 uniform), dqn_randomheavy (4-13, heavier more often) |
| Reward study (2 x 3 seeds) | dqn_medium_efficiency, dqn_medium_safety (medium traffic) |
| **Trained models** | **30** (all with 100,000 steps) |
| Not trained | random driver, IDM/MOBIL |
| Shield settings (6) | off, 1.0, 1.5, 2.0, 2.5, 3.0 s (applied at test time to the same models) |
| Evaluation | every model at every level, 100 episodes per cell |

busy (11) and extreme (16) were added because difficulty rises fastest between 9 and 13 vehicles
and because 16 is heavier than anything in the original study.

```bash
bash run_all.sh smoke              # a few minutes: tiny end-to-end check (delete runs/smoke etc. afterwards)
bash run_all.sh preflight          # does every vehicle count 3-18 work? how long is one episode?
WORKERS=4 bash run_all.sh v2       # train 30 models, evaluate, make tables and figures
WORKERS=4 bash run_all.sh v2 sweep # optional: collision curve for every count from 3 to 18
MERGE_RL_RUN=v2 python app.py      # live app with the v2 models
```

`WORKERS` is how many models train or evaluate at once (each uses one CPU core; check your core
count with `sysctl -n hw.ncpu` and leave one free). The scripts can be re-run: finished models
and finished evaluation rows are skipped. Per-job logs are in `logs/v2/`.
Results go to `results/episodes_v2.csv` and `results/analysis_v2/`.

## Live simulator (Gradio app)

Runs the real HighwayEnv merge scenario with the trained models. Pick the driver
(random, IDM/MOBIL or any DQN), traffic density, shield threshold and scenario seed,
then watch the episode with a log of every decision (shield interventions are marked).
The episode is simulated first and then drawn by our own renderer (`merge_rl/visual.py`) from the
recorded vehicle poses, interpolated to 30 frames per second, and played as one animated image, so
there are no gaps between decision steps. Rendering takes a few seconds per episode.
There is also a Results tab with sub-tabs: overview and findings, training vs test density, the density curve (pick which drivers to plot), the shield, reward and crash types, and the full table.

```bash
pip install gradio
python app.py              # http://127.0.0.1:7860
python app.py --share      # adds a temporary public link (about 72 hours)
```

### Hosting it permanently (free Hugging Face Space)

1. `MERGE_RL_RUN=v2 python scripts/export_models.py` copies the trained models into `app_models/`
   and the figures into `app_results/` (about a few MB each, fine for a Space).
2. Create a Space at huggingface.co/new-space, SDK **Gradio**, hardware CPU basic.
3. Upload these: `app.py`, `merge_rl/`, `configs/`, `app_models/`, `app_results/`,
   and `requirements.txt`.
4. The Space builds and gives you a public URL. The renderer needs no display or pygame window.

## Notes and limits

- **Slow driving.** HighwayEnv's speed reward is a bonus that scales from 0 at 20 m/s
  to full at 30 m/s; there is no direct penalty for slow driving (only the penalty
  when the merging car is forced to go slowly). `SlowSpeedPenalty` adds one:
  `python scripts/train.py --method dqn_medium --slow-penalty 0.1`.
- **Shield limits.** The shield looks at cars in the same and neighbouring lanes. It
  does not see a car still on the ramp, and it is a hand-written rule with no formal
  guarantee. Report it as an empirical safety filter.
- **Shield fallback order.** An unsafe lane change is cancelled to IDLE; any other
  unsafe action is replaced by SLOWER first. If nothing is safe it brakes.
- Models and results are not committed (`runs/`, GIFs are in `.gitignore`).
