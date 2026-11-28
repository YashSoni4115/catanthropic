#!/usr/bin/env bash
# Spec P1: Phi v2 full retrain pipeline. Stops on first error.
# Full run (about 2h):  scripts/notify_run.sh P1_phi -- scripts/phi_full.sh
# Env overrides (smoke tests): GAMES SEED_BASE N WORKERS TRUTH TRUTH_N OUT_ROOT TRAIN_ONLY MAX_ITER FRACS BASE_PHI PY POLICY TRUTH_POLICY TAG
set -euo pipefail
cd "$(dirname "$0")/.."

PY=${PY:-.venv-rl/bin/python}
GAMES=${GAMES:-12000}
SEED_BASE=${SEED_BASE:-400000}
N=${N:-16}
WORKERS=${WORKERS:-8}
TRUTH=${TRUTH:-1000}
TRUTH_N=${TRUTH_N:-200}
OUT_ROOT=${OUT_ROOT:-runs/winprob}
TRAIN_ONLY=${TRAIN_ONLY:-}
MAX_ITER=${MAX_ITER:-1000}
FRACS=${FRACS:-0.25,0.5,1.0}
MODEL=${MODEL:-hgb_A_nobelief}
BASE_PHI=${BASE_PHI:-runs/winprob/phi/phi_v1_pilot.pkl}
TAG=${TAG:-v2_full}
POLICY=${POLICY:-weighted_random}
TRUTH_POLICY=${TRUTH_POLICY:-weighted_random}

DATA=$OUT_ROOT/full
MODELS=$OUT_ROOT/full_models
EVAL=$OUT_ROOT/full_eval
TRUTHD=$OUT_ROOT/full_truth
LC=$OUT_ROOT/full_lc
PHI=$OUT_ROOT/phi/phi_$TAG.pkl
CMP=$OUT_ROOT/full_compare

# never clobber an existing full run
for d in "$DATA" "$MODELS" "$EVAL" "$TRUTHD" "$LC" "$CMP"; do
  if [[ -e "$d" ]]; then echo "refusing to overwrite existing $d" >&2; exit 1; fi
done
if [[ -e "$PHI" ]]; then echo "refusing to overwrite existing $PHI" >&2; exit 1; fi

step() { echo "=== [$(date '+%F %T')] $*"; }

step "1/7 build_dataset games=$GAMES seed_base=$SEED_BASE n=$N"
$PY -m catan_rl.winprob.build_dataset --games "$GAMES" --seed-base "$SEED_BASE" --n "$N" \
    --policy "$POLICY" --workers "$WORKERS" --out "$DATA"

step "2/7 label_study truth=$TRUTH truth_n=$TRUTH_N (test split only)"
$PY -m catan_rl.winprob.label_study --data "$DATA" --truth "$TRUTH" --truth-n "$TRUTH_N" \
    --policy "$TRUTH_POLICY" --workers "$WORKERS" --out "$TRUTHD"

step "3/7 train"
$PY -m catan_rl.winprob.train --data "$DATA" --out "$MODELS" --workers "$WORKERS" \
    --max-iter "$MAX_ITER" ${TRAIN_ONLY:+--only "$TRAIN_ONLY"}

step "4/7 eval"
$PY -m catan_rl.winprob.eval --data "$DATA" --models "$MODELS" --truth "$TRUTHD" --out "$EVAL"

step "5/7 learning curve fracs=$FRACS"
$PY -m catan_rl.winprob.learning_curve --data "$DATA" --truth "$TRUTHD" --model "$MODEL" \
    --fracs "$FRACS" --max-iter "$MAX_ITER" --out "$LC"

step "6/7 phi build tag=$TAG"
$PY -m catan_rl.winprob.phi build --model "$MODEL" --data "$DATA" --models "$MODELS" --eval "$EVAL" \
    --tag "$TAG" --out "$PHI"

step "7/7 paired compare vs $BASE_PHI"
$PY -m catan_rl.winprob.phi compare --phi "$PHI" --base "$BASE_PHI" --data "$DATA" --truth "$TRUTHD" --out "$CMP"

step "done"
