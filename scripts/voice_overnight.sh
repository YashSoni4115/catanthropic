#!/usr/bin/env bash
# Spec VA1 overnight chain (docs/voice.md): intents -> 7B teacher lines -> validator -> SFT data -> LoRA SFT of
# the 0.5B student -> held-out student eval -> gates.json, ending with one PASS/FAIL line per gate.
# Launch (worktree root): scripts/notify_run.sh VA1_overnight -- bash scripts/voice_overnight.sh
# Exactly ONE attempt: pre-registered retries are never automatic (later session, fresh confirmation ranges).
# Every size is an env override, so the same script runs the smoke with tiny sizes.
set -euo pipefail
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1   # teacher and student must already be in the HF cache
cd "$(dirname "$0")/.."
REPO="$PWD"
PY="$REPO/.venv-rl/bin/python"
OUT="${OUT:-$REPO/runs/VA1/overnight}"
TEACHER="${TEACHER:-mlx-community/Qwen2.5-7B-Instruct-4bit}"
TEACHER_PROMPT="${TEACHER_PROMPT:-v2}"             # prompt revision that passed the pre-gate (Mistral: v1)
TEACHER_SYSTEM_FILE="${TEACHER_SYSTEM_FILE:-}"     # overrides TEACHER_PROMPT
BASE="${CATAN_LLM_BASE:-Qwen/Qwen2.5-0.5B-Instruct}"
DATA_SEED_BASE="${DATA_SEED_BASE:-520000}"         # VA1 data games 520000-521799 (ascending until the target)
DATA_GAMES="${DATA_GAMES:-1200}"
HELD_SEED_BASE="${HELD_SEED_BASE:-522000}"         # held-out gate range 522000-522249, used once
HELD_GAMES="${HELD_GAMES:-250}"
GEN_WORKERS="${GEN_WORKERS:-8}"
TARGET_INTENTS="${TARGET_INTENTS:-10000}"          # teacher prompts (balanced by type)
PER_GAME="${PER_GAME:-10}"
HELD_PER_GAME="${HELD_PER_GAME:-8}"                # 250 x 8 = 2000 held-out intents
TEACHER_BATCH="${TEACHER_BATCH:-16}"
TEACHER_MAX_S="${TEACHER_MAX_S:-10800}"            # at most 3 h of teacher time
TARGET_OK="${TARGET_OK:-8000}"                     # stop the teacher once this many lines pass the validator
MIN_OK="${MIN_OK:-4000}"                           # fewer passing lines -> stop and report
EPOCHS="${EPOCHS:-2}"
ITERS="${ITERS:-0}"                                # 0 = EPOCHS x train lines / BATCH
BATCH="${BATCH:-8}"
LR="${LR:-1e-4}"
LORA_LAYERS="${LORA_LAYERS:-16}"
LORA_RANK="${LORA_RANK:-16}"
MAX_SEQ="${MAX_SEQ:-512}"
EVAL_EVERY="${EVAL_EVERY:-200}"
VAL_BATCHES="${VAL_BATCHES:-25}"
WARMUP="${WARMUP:-50}"
EVAL_LIMIT="${EVAL_LIMIT:-0}"
SMOKE="${SMOKE:-0}"                                # 1 = smoke: its held-out stand-in must come from the data range
mkdir -p "$OUT"
stamp() { echo "== $(date '+%F %T') $*"; }

# reserved seed ranges (docs/baselines.md): data 520000-521799 (521850-521949: teacher pre-gates 2-3, PM decision
# 2026-12-10 02:45); held-out 522000-522249 (first attempt only, 522250-522499 and 522500-522749 for the
# pre-registered retries, never automatic)
if (( DATA_SEED_BASE < 520000 || DATA_SEED_BASE + DATA_GAMES > 521800 )); then
  echo "seed guard: data games must stay in 520000-521799"; exit 2
fi
if [[ "$SMOKE" == 1 ]]; then
  if (( HELD_SEED_BASE < 521950 || HELD_SEED_BASE + HELD_GAMES > 522000 )); then
    echo "seed guard: a smoke's held-out stand-in must stay in 521950-521999 (never the held-out or pre-gate ranges)"; exit 2
  fi
elif ! { (( HELD_SEED_BASE == 522000 && HELD_GAMES == 250 && HELD_PER_GAME == 8 && EVAL_LIMIT == 0 )); }; then
  echo "seed guard: the first attempt is judged on all of 522000-522249 (8 intents per game, no EVAL_LIMIT); retries are launched by hand"; exit 2
fi
if [[ "${GUARDS_ONLY:-0}" == 1 ]]; then echo "seed guards ok"; exit 0; fi   # tests: check the guards, run nothing

stamp "versions"
"$PY" -c "import mlx.core as mx, mlx_lm, sklearn; print('mlx', mx.__version__, 'mlx_lm', mlx_lm.__version__, 'sklearn', sklearn.__version__)"
git -C "$REPO" rev-parse --short HEAD

stamp "(a) intents: data seeds $DATA_SEED_BASE.. ($DATA_GAMES games), held-out $HELD_SEED_BASE.. ($HELD_GAMES games)"
"$PY" -m catan_rl.voice.gen_intents --seed-base "$DATA_SEED_BASE" --games "$DATA_GAMES" --workers "$GEN_WORKERS" --out "$OUT/pool_data.jsonl"
"$PY" -m catan_rl.voice.gen_intents --seed-base "$HELD_SEED_BASE" --games "$HELD_GAMES" --workers "$GEN_WORKERS" --out "$OUT/pool_heldout.jsonl"
"$PY" -m catan_rl.voice.gen_intents --select "$OUT/pool_data.jsonl" --target "$TARGET_INTENTS" --per-game "$PER_GAME" --out "$OUT/intents_data.jsonl"
"$PY" -m catan_rl.voice.gen_intents --select "$OUT/pool_heldout.jsonl" --per-game "$HELD_PER_GAME" --out "$OUT/intents_heldout.jsonl"

stamp "(b) teacher $TEACHER prompt $TEACHER_PROMPT + trim (batch $TEACHER_BATCH, at most ${TEACHER_MAX_S}s, stop at $TARGET_OK passing lines)"
SYS_ARGS=(--prompt "$TEACHER_PROMPT")
if [[ -n "$TEACHER_SYSTEM_FILE" ]]; then SYS_ARGS=(--system-file "$TEACHER_SYSTEM_FILE"); fi
# --trim: training data only (PM decision 2026-12-10 02:45); the student eval below scores raw outputs
"$PY" -m catan_rl.voice.teacher --intents "$OUT/intents_data.jsonl" --out "$OUT/teacher_lines.jsonl" --model "$TEACHER" \
    --batch "$TEACHER_BATCH" --max-seconds "$TEACHER_MAX_S" --target-ok "$TARGET_OK" --stats "$OUT/teacher_stats.json" \
    --trim "${SYS_ARGS[@]}"

stamp "(c) SFT data (validator-passing lines, split by game seed)"
"$PY" -m catan_rl.voice.sft_data --lines "$OUT/teacher_lines.jsonl" --out "$OUT/sft" --seed-base "$DATA_SEED_BASE"
OK_LINES=$("$PY" -c "import json; s=json.load(open('$OUT/sft/sft_stats.json')); print(s['train']+s['valid'])")
if (( OK_LINES < MIN_OK )); then
  echo "VA1 STOP: only $OK_LINES validator-passing teacher lines (< $MIN_OK). Report to Yash; no student trained."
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

stamp "(d2) adapter by valid loss only (never by held-out gates)"
"$PY" - "$OUT/train.log" "$ADAPTER" "$OUT/adapter_best" "$ITERS" <<'PYEOF'
import json, os, re, shutil, sys
log, src, dst, iters = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
vals = {int(m.group(1)): float(m.group(2)) for m in re.finditer(r"Iter (\d+): Val loss ([0-9.]+)", open(log).read())}
def ckpt(i):
    p = os.path.join(src, f"{i:07d}_adapters.safetensors")
    return p if os.path.exists(p) else (os.path.join(src, "adapters.safetensors") if i == iters else None)
cands = {i: v for i, v in vals.items() if ckpt(i)}
if not cands:  # tiny smoke: no saved checkpoint had a logged validation loss; use the final adapter
    cands = {iters: vals.get(iters, float("nan"))}
best = min(cands, key=lambda i: (cands[i], -i))
os.makedirs(dst, exist_ok=True)
shutil.copy(ckpt(best), os.path.join(dst, "adapters.safetensors"))
shutil.copy(os.path.join(src, "adapter_config.json"), os.path.join(dst, "adapter_config.json"))
json.dump({"val_loss": vals, "chosen_iter": best, "chosen_val_loss": cands[best]}, open(os.path.join(dst, "selection.json"), "w"), indent=2)
print(f"val losses {vals} -> chose iter {best} ({cands[best]})")
PYEOF

stamp "(e) held-out student eval (one raw attempt per intent)"
LIMIT_ARGS=()
if (( EVAL_LIMIT > 0 )); then LIMIT_ARGS=(--limit "$EVAL_LIMIT"); fi
mkdir -p "$OUT/eval"
"$PY" -m catan_rl.voice.student_eval --adapter "$OUT/adapter_best" --heldout "$OUT/intents_heldout.jsonl" --sft "$OUT/sft" \
    --out "$OUT/eval" --base "$BASE" ${LIMIT_ARGS[@]+"${LIMIT_ARGS[@]}"} | tee "$OUT/eval/summary.txt"
cp "$OUT/eval/gates.json" "$OUT/gates.json"
stamp "done: $OUT/gates.json"
cat "$OUT/eval/summary.txt"
