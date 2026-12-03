#!/usr/bin/env bash
# Spec E1 overnight chain: data gen -> LoRA SFT (mlx_lm) -> held-out agreement -> evals.
# Launch (pm): scripts/notify_run.sh E1_overnight -- bash scripts/llm_sft.sh
# Every size/seed is an env override so the same script can be smoke-tested with tiny sizes.
set -euo pipefail
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1   # base model must already be in the HF cache
cd "$(dirname "$0")/.."
REPO="$PWD"
PY="$REPO/.venv-rl/bin/python"
OUT="${OUT:-$REPO/runs/llm/E1}"
L2="${L2:-$REPO/runs/rl/L2_ab/final.pt}"
BASE="${CATAN_LLM_BASE:-Qwen/Qwen2.5-0.5B-Instruct}"
GEN_SEED_BASE="${GEN_SEED_BASE:-500000}"   # Spec E1 data range 500000-503999
GEN_GAMES="${GEN_GAMES:-4000}"
GEN_WORKERS="${GEN_WORKERS:-8}"
# Measured on M4 16GB (smoke, 2026-12-02): data gen ~1.1-1.5 games/s on 8 workers, ~59 examples/game,
# so 4000 games (the whole E1 range) is ~45-60 min and ~230k examples. SFT batch 4, 16 LoRA layers,
# grad checkpoint: ~4.2 s/iter (~680 tok/s); without grad checkpoint it OOMs. 3000 iters ~3.5h
# (~12k examples seen, all different). LLM eval ~0.34 s/decision effective at 2 workers.
ITERS="${ITERS:-3000}"
BATCH="${BATCH:-4}"
LR="${LR:-1e-4}"
LORA_LAYERS="${LORA_LAYERS:-16}"            # of 24 Qwen2.5-0.5B blocks (24: 4.8 s/iter, 8: 3.0 s/iter)
LORA_RANK="${LORA_RANK:-16}"
MAX_SEQ="${MAX_SEQ:-1536}"                  # prompt max ~1270 tokens measured
SAVE_EVERY="${SAVE_EVERY:-500}"
EVAL_EVERY="${EVAL_EVERY:-500}"
VAL_BATCHES="${VAL_BATCHES:-25}"
AGREE_LIMIT="${AGREE_LIMIT:-2000}"
EVAL_SEED_BASE="${EVAL_SEED_BASE:-16000}"  # Spec E1 eval range 16000-16099 / 16000-16049
VF_SEEDS="${VF_SEEDS:-100}"
WR_SEEDS="${WR_SEEDS:-50}"
LLM_WORKERS="${LLM_WORKERS:-2}"            # one MLX model per process; >2 contends for the GPU
PPO_WORKERS="${PPO_WORKERS:-8}"
export CATAN_LLM_BASE="$BASE"
mkdir -p "$OUT"
ADAPTER="$OUT/adapter"
LLM="llm:$ADAPTER"
stamp() { echo "== $(date '+%F %T') $*"; }

stamp "versions"
"$PY" -c "import mlx.core as mx, mlx_lm, transformers; print('mlx', mx.__version__, 'mlx_lm', mlx_lm.__version__, 'transformers', transformers.__version__)"

stamp "(a) gen_data seeds $GEN_SEED_BASE.. games $GEN_GAMES"
"$PY" -m catan_rl.llm.gen_data --seed-base "$GEN_SEED_BASE" --games "$GEN_GAMES" \
    --workers "$GEN_WORKERS" --l2 "$L2" --out "$OUT/data"

stamp "(a2) token-length check vs MAX_SEQ $MAX_SEQ"
"$PY" - "$BASE" "$MAX_SEQ" "$OUT/data/train.jsonl" "$OUT/data/valid.jsonl" <<'PYEOF'
import json, sys
import numpy as np
from transformers import AutoTokenizer
base, max_seq, paths = sys.argv[1], int(sys.argv[2]), sys.argv[3:]
tok = AutoTokenizer.from_pretrained(base)
for path in paths:
    rows = [json.loads(l) for l in open(path)]
    n = []  # exact count over ALL rows, batched to bound memory
    for b in range(0, len(rows), 2000):
        texts = [tok.apply_chat_template([{"role": "user", "content": r["prompt"]},
                                          {"role": "assistant", "content": r["completion"]}], tokenize=False)
                 for r in rows[b:b + 2000]]
        n += [len(x) for x in tok(texts, add_special_tokens=False)["input_ids"]]
    n = np.array(n)
    over = int((n > max_seq).sum())
    print(f"{path}: rows {len(n)} tokens mean {n.mean():.1f} p95 {np.percentile(n, 95):.0f} "
          f"max {n.max()} over_{max_seq} {over}")
    if n.max() < 50 or over:
        sys.exit(f"token check FAILED for {path}")
PYEOF

stamp "(b) LoRA SFT iters $ITERS batch $BATCH lr $LR layers $LORA_LAYERS rank $LORA_RANK"
cat > "$OUT/lora.yaml" <<YAML
model: "$BASE"
train: true
data: "$OUT/data"
fine_tune_type: lora
optimizer: adam
mask_prompt: true
num_layers: $LORA_LAYERS
batch_size: $BATCH
iters: $ITERS
learning_rate: $LR
lr_schedule:
  name: cosine_decay
  warmup: 100
  warmup_init: 1e-6
  arguments: [$LR, $ITERS, 1e-6]
val_batches: $VAL_BATCHES
steps_per_report: ${STEPS_PER_REPORT:-50}
steps_per_eval: $EVAL_EVERY
save_every: $SAVE_EVERY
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

stamp "(c) held-out top-1 agreement with L2 ($AGREE_LIMIT evenly spaced valid examples)"
"$PY" -m catan_rl.llm.agreement --adapter "$ADAPTER" --data "$OUT/data/valid.jsonl" \
    --limit "$AGREE_LIMIT" --out "$OUT/agreement.json"

stamp "(d) eval LLM vs 3 value_function"
"$PY" -m catan_rl.eval.run --agents "$LLM,value_function,value_function,value_function" \
    --seeds "$VF_SEEDS" --seed-base "$EVAL_SEED_BASE" --workers "$LLM_WORKERS" --out "$OUT/llm_vf"
stamp "(d) eval L2 vs 3 value_function"
"$PY" -m catan_rl.eval.run --agents "ppo:$L2,value_function,value_function,value_function" \
    --seeds "$VF_SEEDS" --seed-base "$EVAL_SEED_BASE" --workers "$PPO_WORKERS" --out "$OUT/l2_vf"
echo "== LLM - L2"
"$PY" -m catan_rl.eval.run --compare "$OUT/llm_vf" "$OUT/l2_vf" --slot 0
stamp "(d) eval LLM vs 3 weighted_random"
"$PY" -m catan_rl.eval.run --agents "$LLM,weighted_random,weighted_random,weighted_random" \
    --seeds "$WR_SEEDS" --seed-base "$EVAL_SEED_BASE" --workers "$LLM_WORKERS" --out "$OUT/llm_wr"

stamp "summary"
"$PY" - "$OUT" <<'PYEOF'
import json, os, sys
o = sys.argv[1]
ag = json.load(open(os.path.join(o, "agreement.json")))
print(f"agreement top1 {ag['top1_agreement']:.3f} {ag['top1_agreement_ci95']} (n={ag['examples']}, games {ag['games']}, invalid {ag['invalid_rate']:.4f})")
for d in ("llm_vf", "llm_wr"):
    m = json.load(open(os.path.join(o, d, "metrics.json")))
    w = m["per_slot"][0]["win_rate"]
    s = json.load(open(os.path.join(o, d, "llm_stats.json")))
    print(f"{d}: win {w['p']:.3f} [{w['ci95'][0]:.3f}, {w['ci95'][1]:.3f}]  invalid {s['invalid_rate']:.4f}  "
          f"tokens/decision {s['mean_prompt_tokens']:.0f}  sec/decision {s['sec_per_decision']:.3f}  "
          f"decisions/game {s['decisions_per_game']:.1f}  games/s {m['timing']['games_per_s']:.3f}")
PYEOF
stamp "done"
