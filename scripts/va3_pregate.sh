#!/usr/bin/env bash
# Spec VA3 teacher pre-gate (docs/voice.md "VA3 pre-gate", recorded before any run): intent games 523900-523999
# (the first 50 give the 200 intents, 4 per game), then for each candidate teacher the sequential best of 3 with
# prompt v3 and the pre-gate scores. One model at a time; the blind A/B file is built afterwards for the qualifiers:
#   .venv-rl/bin/python -m catan_rl.voice.va3 ab --lines runs/VA3/pregate/<q1>.jsonl runs/VA3/pregate/<q2>.jsonl \
#       --out-dir runs/VA3/pregate
# Launch (worktree root, nothing else heavy running): scripts/notify_run.sh VA3_pregate -- bash scripts/va3_pregate.sh
set -euo pipefail
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1   # the candidates must already be in the HF cache
cd "$(dirname "$0")/.."
PY="$PWD/.venv-rl/bin/python"
OUT="${OUT:-$PWD/runs/VA3/pregate}"
SEED_BASE="${SEED_BASE:-523900}"
GAMES="${GAMES:-100}"
TARGET="${TARGET:-200}"
PER_GAME="${PER_GAME:-4}"
MODELS="${MODELS:-qwen25_7b qwen35_9b gemma3_12b}"
# reserved (docs/baselines.md): the VA3 teacher pre-gate uses games 523900-523999 only
if (( SEED_BASE < 523900 || SEED_BASE + GAMES > 524000 )); then
  echo "seed guard: the pre-gate games must stay in 523900-523999"; exit 2
fi
if [[ "${GUARDS_ONLY:-0}" == 1 ]]; then echo "seed guards ok"; exit 0; fi   # tests: check the guard, run nothing
git -C "$PWD" rev-parse --short HEAD
DIRTY=$(git -C "$PWD" status --porcelain --untracked-files=no)
if [[ -n "$DIRTY" ]]; then
  echo "$DIRTY"
  echo "VA3 STOP: uncommitted changes; a gated run needs a committed state"; exit 4
fi
mkdir -p "$OUT"
echo "== intents: games $SEED_BASE + $GAMES"
"$PY" -m catan_rl.voice.va3 intents --seed-base "$SEED_BASE" --games "$GAMES" --out "$OUT/pool.jsonl"
"$PY" -m catan_rl.voice.va3 select --pool "$OUT/pool.jsonl" --per-game "$PER_GAME" --target "$TARGET" \
    --out "$OUT/intents.jsonl"
for m in $MODELS; do
  echo "== teacher $m"
  # 16 GB M4 (dev, before the run): the 12B's weights plus a batch-16 KV cache without a shared prefix would page
  b=16; if [[ "$m" == gemma3_12b ]]; then b=8; fi
  # PM 15:40: a teacher under 0.3 kept lines/s after its first 40 lines stops there and does not qualify
  if ! "$PY" -m catan_rl.voice.va3 teacher --model "$m" --intents "$OUT/intents.jsonl" --out "$OUT/$m.jsonl" \
      --stop-below 0.3 --batch "$b"; then
    echo "VA3: teacher $m failed; it does not qualify"; continue
  fi
  "$PY" -m catan_rl.voice.va3 pregate --lines "$OUT/$m.jsonl" --out "$OUT/$m.json" | tail -20
done
echo "== summary"
"$PY" - "$OUT" $MODELS <<'EOF'
import json, os, sys
out = sys.argv[1]
for m in sys.argv[2:]:
    if not os.path.exists(f"{out}/{m}.json"):
        print(f"{m}: QUALIFIES=False (the teacher run failed)")
        continue
    r = json.load(open(f"{out}/{m}.json"))
    print(f"{m}: QUALIFIES={r['QUALIFIES']} pass {r['pass_rate']:.3f} {[round(x, 3) for x in r['pass_rate_ci95']]} "
          f"single {r['single_sample_pass_rate']:.3f} refusals {r['refusal_rate']:.3f} markers {r['marker_rate']:.3f} "
          f"swears {r['swear_rate']:.3f} kept/s {r['kept_per_s']:.2f} tries {r['tries_per_kept_line']:.2f} "
          f"design {r['design_ok']} early-stopped {r.get('stopped_slow', False)}")
EOF
