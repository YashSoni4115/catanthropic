#!/usr/bin/env bash
# Spec VA3 teacher pre-gate (docs/voice.md "VA3 pre-gate", recorded before any run), attempt 3 (PM decision
# 2026-12-11 16:55; attempts 1 and 2 spent 523900-523999 and 524500-524599, outputs in runs/VA3/pregate and
# runs/VA3/pregate2): intent games 524600-524699 (the first 50 give the 200 intents, 4 per game), then Qwen2.5-7B's
# sequential best of 3 with prompt v3.2 (swear-free lines; a candidate that swears is not kept) and the same scores
# and thresholds. A single candidate, so no A/B file (with two or more qualifiers it would be built with
#   .venv-rl/bin/python -m catan_rl.voice.va3 ab --lines <out>/<q1>.jsonl <out>/<q2>.jsonl --out-dir <out>).
# Launch (worktree root, nothing else heavy running): scripts/notify_run.sh VA3_pregate3 -- bash scripts/va3_pregate.sh
set -euo pipefail
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1   # the candidates must already be in the HF cache
cd "$(dirname "$0")/.."
PY="$PWD/.venv-rl/bin/python"
OUT="${OUT:-$PWD/runs/VA3/pregate3}"
SEED_BASE="${SEED_BASE:-524600}"
GAMES="${GAMES:-100}"
TARGET="${TARGET:-200}"
PER_GAME="${PER_GAME:-4}"
MODELS="${MODELS:-qwen25_7b}"
# reserved (docs/baselines.md): pre-gate attempt 3 uses games 524600-524699 only (523900-523999 and 524500-524599 are spent)
if (( SEED_BASE < 524600 || SEED_BASE + GAMES > 524700 )); then
  echo "seed guard: the pre-gate games must stay in 524600-524699"; exit 2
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
  rm -f "$OUT/$m.json" "$OUT/$m.stats.json"   # a crash must never report an older result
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
