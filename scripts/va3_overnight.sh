#!/usr/bin/env bash
# Spec VA3 overnight chain (docs/voice.md): intent games (VA2 director, chat context) -> teacher (prompt v3.2, sequential
# best of 3, swear-free) -> SFT data (v3 student prompt) -> LoRA SFT of the 0.5B student -> held-out eval (G1-G6; G4 served through
# the director) -> gates.json, plus Yash's G7 file (eval/g7/g7_pairs.md, key apart).
# Launch (worktree root; Mac plugged in, lid open, nothing else heavy; only after the PM's go):
#   scripts/notify_run.sh VA3_overnight -- env TEACHER=<pre-gate pick> bash scripts/va3_overnight.sh
# Exactly ONE attempt: retries are never automatic (confirmation range 524250-524499, later session, by hand).
# Every size is an env override, so the same script runs the smoke with tiny sizes (SMOKE=1).
set -euo pipefail
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1   # teacher and student must already be in the HF cache
cd "$(dirname "$0")/.."
REPO="$PWD"
PY="$REPO/.venv-rl/bin/python"
OUT="${OUT:-$REPO/runs/VA3/overnight}"
TEACHER="${TEACHER:?set TEACHER to the pre-gate pick: qwen25_7b, qwen35_9b or gemma3_12b}"
BASE="${CATAN_LLM_BASE:-Qwen/Qwen2.5-0.5B-Instruct}"
DATA_SEED_BASE="${DATA_SEED_BASE:-523000}"         # VA3 data games 523000-523899
DATA_GAMES="${DATA_GAMES:-900}"
HELD_SEED_BASE="${HELD_SEED_BASE:-524000}"         # held-out gate games 524000-524249, used once
HELD_GAMES="${HELD_GAMES:-250}"
HELD_PER_GAME="${HELD_PER_GAME:-8}"                # 250 x 8 = 2000 held-out intents
G4_GAMES="${G4_GAMES:-50}"                         # G4: the student served in held-out games 524000-524049
GEN_WORKERS="${GEN_WORKERS:-8}"
TARGET_INTENTS="${TARGET_INTENTS:-12000}"          # teacher prompts (balanced by type); the 3 h cap usually ends it
PER_GAME="${PER_GAME:-14}"
TEACHER_BATCH="${TEACHER_BATCH:-16}"
TEACHER_MAX_S="${TEACHER_MAX_S:-10800}"            # at most 3 h of teacher time
MIN_KEPT="${MIN_KEPT:-4000}"                       # fewer kept lines -> stop and report
EPOCHS="${EPOCHS:-2}"
ITERS="${ITERS:-0}"                                # 0 = EPOCHS x train lines / BATCH
BATCH="${BATCH:-8}"
LR="${LR:-1e-4}"
LORA_LAYERS="${LORA_LAYERS:-16}"
LORA_RANK="${LORA_RANK:-16}"
MAX_SEQ="${MAX_SEQ:-640}"                          # v3 prompts carry 6 chat lines (token check below)
EVAL_EVERY="${EVAL_EVERY:-200}"
VAL_BATCHES="${VAL_BATCHES:-25}"
WARMUP="${WARMUP:-50}"
EVAL_LIMIT="${EVAL_LIMIT:-0}"
SMOKE="${SMOKE:-0}"                                # 1 = smoke: held-out stand-in 523880-523899, data below it
mkdir -p "$OUT"
stamp() { echo "== $(date '+%F %T') $*"; }

# reserved seed ranges (docs/baselines.md): VA3 data 523000-523899, pre-gate 523900-523999, held-out 524000-524249
# (first attempt only), retry confirmation 524250-524499 (never automatic)
if [[ "$SMOKE" == 1 ]]; then
  if (( DATA_SEED_BASE < 523000 || DATA_SEED_BASE + DATA_GAMES > 523880 || HELD_SEED_BASE < 523880 \
        || HELD_SEED_BASE + HELD_GAMES > 523900 || HELD_SEED_BASE + G4_GAMES > 523900 )); then
    echo "seed guard: a smoke uses data games 523000-523879 and the held-out stand-in 523880-523899"; exit 2
  fi
else
  if (( DATA_SEED_BASE < 523000 || DATA_SEED_BASE + DATA_GAMES > 523900 )); then
    echo "seed guard: data games must stay in 523000-523899"; exit 2
  fi
  if ! (( HELD_SEED_BASE == 524000 && HELD_GAMES == 250 && HELD_PER_GAME == 8 && EVAL_LIMIT == 0 && G4_GAMES == 50 )); then
    echo "seed guard: the first attempt is judged on all of 524000-524249 (8 intents a game, G4 on 50 games, no EVAL_LIMIT)"; exit 2
  fi
fi
if [[ "${GUARDS_ONLY:-0}" == 1 ]]; then echo "seed guards ok"; exit 0; fi   # tests: check the guards, run nothing
git -C "$PWD" rev-parse --short HEAD
DIRTY=$(git -C "$PWD" status --porcelain --untracked-files=no)
if [[ -n "$DIRTY" ]]; then
  echo "$DIRTY"
  if ! [[ "${SMOKE:-0}" == 1 ]]; then echo "VA3 STOP: uncommitted changes; a gated run needs a committed state"; exit 4; fi
fi

stamp "versions"
"$PY" -c "import mlx.core as mx, mlx_lm; print('mlx', mx.__version__, 'mlx_lm', mlx_lm.__version__)"
git -C "$REPO" rev-parse --short HEAD

stamp "(a) intents: data $DATA_SEED_BASE.. ($DATA_GAMES games), held-out $HELD_SEED_BASE.. ($HELD_GAMES games)"
"$PY" -m catan_rl.voice.va3 intents --seed-base "$DATA_SEED_BASE" --games "$DATA_GAMES" --workers "$GEN_WORKERS" --out "$OUT/pool_data.jsonl"
"$PY" -m catan_rl.voice.va3 intents --seed-base "$HELD_SEED_BASE" --games "$HELD_GAMES" --workers "$GEN_WORKERS" --out "$OUT/pool_heldout.jsonl"
"$PY" -m catan_rl.voice.va3 select --pool "$OUT/pool_data.jsonl" --per-game "$PER_GAME" --target "$TARGET_INTENTS" --out "$OUT/intents_data.jsonl"
"$PY" -m catan_rl.voice.va3 select --pool "$OUT/pool_heldout.jsonl" --per-game "$HELD_PER_GAME" --target 0 --out "$OUT/intents_heldout.jsonl"

stamp "(b) teacher $TEACHER (prompt v3.2, sequential best of 3, swear-free, batch $TEACHER_BATCH, at most ${TEACHER_MAX_S}s)"
"$PY" -m catan_rl.voice.va3 teacher --model "$TEACHER" --intents "$OUT/intents_data.jsonl" --out "$OUT/teacher_lines.jsonl" \
    --batch "$TEACHER_BATCH" --max-seconds "$TEACHER_MAX_S"

stamp "(c) SFT data (kept lines, v3 student prompt, split by game seed)"
"$PY" -m catan_rl.voice.va3_train sft --lines "$OUT/teacher_lines.jsonl" --out "$OUT/sft" --seed-base "$DATA_SEED_BASE"
KEPT=$("$PY" -c "import json; s=json.load(open('$OUT/sft/sft_stats.json')); print(s['train']+s['valid'])")
if (( KEPT < MIN_KEPT )); then
  echo "VA3 STOP: only $KEPT kept teacher lines (< $MIN_KEPT). Report to the PM; no student trained."
  exit 3
fi

stamp "(c2) token-length check vs MAX_SEQ $MAX_SEQ"
"$PY" - "$BASE" "$MAX_SEQ" "$OUT/sft/train.jsonl" "$OUT/sft/valid.jsonl" <<'PYEOF'
import json, sys
import numpy as np
from transformers import AutoTokenizer
base, max_seq, paths = sys.argv[1], int(sys.argv[2]), sys.argv[3:]
tok = AutoTokenizer.from_pretrained(base)
for path in paths:
    rows = [json.loads(l) for l in open(path)]
    texts = [tok.apply_chat_template([{"role": "user", "content": r["prompt"]}, {"role": "assistant", "content": r["completion"]}],
                                     tokenize=False) for r in rows]
    n = np.array([len(x) for x in tok(texts, add_special_tokens=False)["input_ids"]])
    over = int((n > max_seq).sum())
    print(f"{path}: rows {len(n)} tokens mean {n.mean():.1f} p95 {np.percentile(n, 95):.0f} max {n.max()} over_{max_seq} {over}")
    if over:
        sys.exit(f"token check FAILED for {path}")
PYEOF

N_TRAIN=$(wc -l < "$OUT/sft/train.jsonl" | tr -d ' ')
if (( ITERS == 0 )); then ITERS=$(( (EPOCHS * N_TRAIN + BATCH - 1) / BATCH )); fi
stamp "(d) LoRA SFT: $N_TRAIN train lines, iters $ITERS batch $BATCH lr $LR layers $LORA_LAYERS rank $LORA_RANK"
ADAPTER="$OUT/adapter"
cat > "$OUT/lora.yaml" <<YAML
model: "$BASE"
train: true
data: "$OUT/sft"
fine_tune_type: lora
optimizer: adam
mask_prompt: true
num_layers: $LORA_LAYERS
batch_size: $BATCH
iters: $ITERS
learning_rate: $LR
lr_schedule:
  name: cosine_decay
  warmup: $WARMUP
  warmup_init: 1e-6
  arguments: [$LR, $ITERS, 1e-6]
val_batches: $VAL_BATCHES
steps_per_report: ${STEPS_PER_REPORT:-25}
steps_per_eval: $EVAL_EVERY
save_every: $EVAL_EVERY
adapter_path: "$ADAPTER"
max_seq_length: $MAX_SEQ
grad_checkpoint: true
seed: 0
lora_parameters:
  rank: $LORA_RANK
  scale: 20.0
  dropout: 0.0
YAML
"$PY" -m mlx_lm lora -c "$OUT/lora.yaml" 2>&1 | tee "$OUT/train.log"

stamp "(d2) adapter by valid loss only (never by held-out gates); it serves with prompt v3"
SMOKE_ARGS=()
if [[ "$SMOKE" == 1 ]]; then SMOKE_ARGS=(--smoke); fi
"$PY" -m catan_rl.voice.va3_train pick --log "$OUT/train.log" --src "$ADAPTER" --dst "$OUT/adapter_best" --iters "$ITERS" \
    ${SMOKE_ARGS[@]+"${SMOKE_ARGS[@]}"}

stamp "(e) held-out student eval (one raw attempt per intent; G4 served in $G4_GAMES held-out games)"
LIMIT_ARGS=()
if (( EVAL_LIMIT > 0 )); then LIMIT_ARGS=(--limit "$EVAL_LIMIT"); fi
mkdir -p "$OUT/eval"
"$PY" -m catan_rl.voice.va3_train eval --adapter "$OUT/adapter_best" --heldout "$OUT/intents_heldout.jsonl" \
    --teacher "$OUT/teacher_lines.jsonl" --out "$OUT/eval" --base "$BASE" --games "$G4_GAMES" \
    --game-seed-base "$HELD_SEED_BASE" ${LIMIT_ARGS[@]+"${LIMIT_ARGS[@]}"} | tee "$OUT/eval/summary.txt"
"$PY" -m catan_rl.voice.va3_train g7 --student "$OUT/eval/student_lines.jsonl" --out "$OUT/eval/g7"
cp "$OUT/eval/gates.json" "$OUT/gates.json"
stamp "done: $OUT/gates.json (G7: $OUT/eval/g7/g7_pairs.md for Yash, key in g7_key.json)"
cat "$OUT/eval/summary.txt"
