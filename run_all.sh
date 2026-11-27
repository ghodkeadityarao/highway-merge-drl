#!/usr/bin/env bash
# Full pipeline.
#   bash run_all.sh pilot                 # 1 seed, 50k steps, 30 eval episodes (original 3 levels)
#   bash run_all.sh final                 # original study: 3 levels, 3 seeds, 100k steps
#   bash run_all.sh v2                    # rebuilt study: 5 levels, 6 shield settings (see below)
#   bash run_all.sh v2 sweep              # optional: density sweep 3-18 vehicles for the v2 models
#   bash run_all.sh smoke                 # a few minutes: tiny version of v2 to check the scripts work
#   bash run_all.sh preflight             # check every traffic level works and time one episode
# Set WORKERS=n to choose how many models train/evaluate at once (default 4).
# Safe to re-run: finished models and finished evaluation rows are skipped.
#
# v2 study
#   traffic levels : low 4, medium 9, busy 11, heavy 13, extreme 16 vehicles (configs/levels.json)
#   trained models : 8 density types x 3 seeds = 24 (dqn_low dqn_medium dqn_busy dqn_heavy dqn_extreme
#                    dqn_random dqn_randomwide dqn_randomheavy) + 2 reward variants x 3 seeds = 6  -> 30
#   shield         : off, 1.0, 1.5, 2.0, 2.5, 3.0 s (applied at test time, no extra training)
#   evaluation     : every model at every level, 100 episodes per cell
set -euo pipefail
cd "$(dirname "$0")"

MODE="${1:-pilot}"
WORKERS="${WORKERS:-4}"

if [ "$MODE" = "preflight" ]; then
  python scripts/preflight.py --counts 3-18
  exit 0
fi

DENS_ARGS=""   # evaluation levels: default = every level in configs/levels.json
if [ "$MODE" = "pilot" ]; then
  STEPS=50000; SEEDS="0"; EPISODES=30
  DENSE="dqn_low dqn_medium dqn_heavy dqn_random"; TAUS="0 1.0 1.5 2.0"
  DENS_ARGS="--densities low medium heavy"
elif [ "$MODE" = "final" ]; then
  STEPS=100000; SEEDS="0 1 2"; EPISODES=100
  DENSE="dqn_low dqn_medium dqn_heavy dqn_random"; TAUS="0 1.0 1.5 2.0"
  DENS_ARGS="--densities low medium heavy"
elif [ "$MODE" = "v2" ]; then
  STEPS=100000; SEEDS="0 1 2"; EPISODES=100
  DENSE="dqn_low dqn_medium dqn_busy dqn_heavy dqn_extreme dqn_random dqn_randomwide dqn_randomheavy"
  TAUS="0 1.0 1.5 2.0 2.5 3.0"
elif [ "$MODE" = "smoke" ]; then
  STEPS=2000; SEEDS="0"; EPISODES=3
  DENSE="dqn_low dqn_busy dqn_randomwide"; TAUS="0 2.0"
else
  echo "usage: bash run_all.sh [pilot|final|v2|smoke|preflight]"; exit 1
fi
export MERGE_RL_RUN="$MODE"
CSV="results/episodes_${MODE}.csv"
REWARD="dqn_medium_efficiency dqn_medium_safety"
[ "$MODE" = "smoke" ] && REWARD="dqn_medium_efficiency"

if [ "${2:-}" = "sweep" ]; then
  [ "$MODE" = "v2" ] || { echo "sweep is only set up for v2"; exit 1; }
  SWEEP="results/episodes_v2_sweep.csv"
  echo "== density sweep, 3-18 vehicles, no shield"
  python scripts/evaluate_parallel.py --methods random idm_mobil $DENSE --seeds $SEEDS \
      --densities 3-18 --taus 0 --episodes 50 --workers "$WORKERS" --out "$SWEEP"
  python scripts/analyze_sweep.py --csv "$SWEEP" --out results/analysis_v2_sweep
  exit 0
fi

if [ "$MODE" = "v2" ] || [ "$MODE" = "smoke" ]; then
  echo "== preflight (do all vehicle counts 3-18 work?)"
  python scripts/preflight.py --counts 3-18
fi

echo "== training ($WORKERS at a time)"
python scripts/train_many.py --methods $DENSE $REWARD --seeds $SEEDS --steps "$STEPS" --workers "$WORKERS"

echo "== evaluation: baselines"
python scripts/evaluate_parallel.py --methods random idm_mobil $DENS_ARGS --taus $TAUS \
    --episodes "$EPISODES" --workers "$WORKERS" --out "$CSV"

echo "== evaluation: robustness matrix, randomization, shield"
python scripts/evaluate_parallel.py --methods $DENSE --seeds $SEEDS $DENS_ARGS --taus $TAUS \
    --episodes "$EPISODES" --workers "$WORKERS" --out "$CSV"

echo "== evaluation: reward study (medium traffic, no shield)"
python scripts/evaluate_parallel.py --methods $REWARD --seeds $SEEDS --densities medium --taus 0 \
    --episodes "$EPISODES" --workers "$WORKERS" --out "$CSV"

echo "== tables and figures"
python scripts/analyze.py --csv "$CSV" --out "results/analysis_${MODE}"
echo "done: results/analysis_${MODE}/"
