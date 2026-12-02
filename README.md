# Robust and Safety-Aware Highway Merging with DQN

CSCE 642 Deep RL course project. We train DQN agents on HighwayEnv's `merge-generic-v1` and
test how they behave when the traffic density changes.

**Live app:** https://ghodkeaditya-highway-merge-drl.hf.space

## Hypotheses

- **H1:** A policy trained at one traffic density gets worse on densities it has not seen.
- **H2:** Randomizing the density during training reduces that drop.
- **H3:** A time-to-collision (TTC) shield lowers collisions at some cost in speed.

## Main results

Collision rate averaged over five traffic levels (4, 9, 11, 13 and 16 vehicles), shield off:

| Driver | Collisions |
|---|---|
| Random policy | 67.2% |
| IDM/MOBIL (rule-based) | 13.4% |
| DQN trained on low traffic | 44.7% |
| DQN trained on heavy traffic | 10.0% |
| DQN trained on extreme traffic | 5.7% |
| DQN trained on random 4-18 vehicles | 9.9% |

- H1 holds for denser traffic only. Agents stay safe on lighter traffic than they trained on.
- H2 holds only in part. Random 4-13 (14.5%) is no better than training on heavy traffic, and random 4-18 (9.9%) only matches it.
- H3 holds for weak agents (low-trained: 44.7% to 21.0% with a 3 s shield) and is within noise for the strongest.

## Quick start

The 30 trained models are in `app_models/`, so no training is needed to run the app.

```bash
git clone https://github.com/ghodkeadityarao/highway-merge-drl
cd highway-merge-drl
python -m pip install -r requirements.txt
python app.py                          # http://127.0.0.1:7860
```

## Run the study

```bash
conda activate merge-rl
python -m pip install -r requirements.txt
pytest tests                           # a few tests skip without the simulator
bash run_all.sh smoke                  # tiny end-to-end check
WORKERS=4 bash run_all.sh v2           # full study: train 30 models, evaluate, make tables and figures
```

`WORKERS` is how many models train or evaluate at once (one CPU core each). Finished models and
evaluation rows are skipped on a re-run. Results go to `results/episodes_v2.csv` and
`results/analysis_v2/`.

## Study design

| | |
|---|---|
| Traffic levels | low 4, medium 9, busy 11, heavy 13, extreme 16 vehicles (`configs/levels.json`) |
| Density-specific agents | `dqn_low`, `dqn_medium`, `dqn_busy`, `dqn_heavy`, `dqn_extreme` |
| Randomized agents | `dqn_random` (4-13), `dqn_randomwide` (4-18), `dqn_randomheavy` (4-13, heavy more often) |
| Reward variants | `dqn_medium_efficiency`, `dqn_medium_safety` (medium traffic) |
| Models | 30 in total (10 types x 3 seeds), 100,000 training steps each |
| Baselines | random policy, IDM/MOBIL |
| Shield | off, 1.0, 1.5, 2.0, 2.5, 3.0 s, applied at test time to the same models |
| Evaluation | every model at every level, 100 episodes per cell |

Every method is tested on the same scenarios (episode `i` uses reset seed `10000 + i`), with the
environment's default reward so returns are comparable. Per episode we record return, collision,
merge success, mean speed, lane changes, length, shield interventions and collision type.
`analyze.py` reports means with bootstrap 95% confidence intervals and the spread across seeds.

## Live app

`app.py` runs the real HighwayEnv merge scenario with the trained models. Pick a driver, model
seed, traffic density, shield threshold, scenario seed and playback speed, then press Run episode.
Seven story buttons set up evaluation episodes that show the main findings. The Results tab has the
figures and the full table.

```bash
python app.py --share      # adds a temporary public link
```

## Layout

```
merge_rl/
  config.py      density levels, reward presets, DQN settings, shield grid
  envs.py        make_env and wrappers
  shield.py      TTC shield
  baselines.py   random policy, IDM/MOBIL, SB3 model wrapper
  rollout.py     run one episode and collect metrics
  metrics.py     episode result, collision typing, bootstrap CI
  analysis.py    tables, figures, hypothesis report
  sweep.py       collision curve over many vehicle counts
  registry.py    method names and model paths
  visual.py      renderer and video writer for the app
  live.py        plays an episode and renders a clip in a worker process
  appdata.py     text, story scenarios and result lookups for the app
scripts/         train, evaluate, analyze, export models, record collision GIFs, report tables
app.py           live simulator (Gradio)
app_models/      the 30 trained models
app_results/     figures and summary table shown in the app
configs/         traffic levels
results/         episode CSVs, tables and figures for each run
tests/           unit tests
run_all.sh       whole pipeline (v2, smoke, preflight; pilot and final are the earlier 3-level study)
```

## Notes

- The shield looks at cars in the same and neighbouring lanes. It does not see a car still on the
  ramp, and it is a hand-written rule with no formal guarantee.
- An unsafe lane change is cancelled to IDLE. Any other unsafe action is replaced by SLOWER, and if
  nothing is safe the car brakes.
- `runs/`, `logs/` and `live_cache/` (training folders, logs, generated clips) are not in the repository.
