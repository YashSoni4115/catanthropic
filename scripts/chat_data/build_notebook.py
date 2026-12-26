"""Writes notebooks/chat_data.ipynb: the Colab (free GPU) notebook that samples situations from simulated games, has an
open model write table-talk lines from your approved seeds, filters them with catan_rl/voice/chat_filter.py and saves
generated.jsonl. Nothing here runs the notebook; it only writes the file."""
import json
from pathlib import Path

CELLS = [
("md", """# Catan table-talk data (Colab, free GPU)
1. On your computer, in the repo folder (light, a few seconds): `zip -r catan.zip catan_rl engine scripts data/chat_seeds checkpoints/ppo_FINAL.pt`
2. Runtime > Change runtime type > T4 GPU. Upload `catan.zip` below, then run the cells in order.
3. Download `generated.jsonl` at the end."""),
("code", """from google.colab import files
import os
if not os.path.exists('catan.zip'):
    files.upload()  # choose catan.zip (skipped if it is already in the Files panel)
!unzip -q -o catan.zip -d /content/catan
%cd /content/catan
!pip -q install -e engine
!pip -q install flask numpy bitsandbytes accelerate transformers"""),
("md", "## 1. Sample situations from simulated games (CPU, a few minutes per 10 games)"),
("code", """!python scripts/chat_data/sample_situations.py situations.jsonl --games 80 --every 9 --seed0 5000
import json, collections
S = [json.loads(l) for l in open('situations.jsonl')]
print(len(S), 'situations; eligible per seed:', collections.Counter(e for r in S for e in r['eligible']))"""),
("md", "## 2. The lines (no GPU, no model): code fills the seed lines with the true facts. This saves and downloads right away."),
("code", """import json, random, re, sys, time, collections
sys.path.insert(0, '/content/catan')
from catan_rl.voice.chat_filter import check, check_rewrite
from catan_rl.voice.fill import fill
from google.colab import files
SEEDS = {s['id']: s for s in map(json.loads, open('data/chat_seeds/seeds.jsonl'))}
random.seed(0)
def fits(r, e):  # the robber must have just moved there, not merely sit on one of my tiles
    return e != 'robber_on_me' or any('moved the robber' in m for m in r['moves'][-3:])
by = collections.defaultdict(list)
for r in S:
    for e in r['eligible']:
        if e in SEEDS and fits(r, e):
            by[e].append((r, SEEDS[e]))
print({e: len(v) for e, v in by.items()})
LIMIT = 100  # situations per kind
todo = []
for e, items in by.items():
    random.shuffle(items)
    todo += items[:LIMIT]
random.shuffle(todo)
key = lambda r: f"{r['game']}-{r['step']}-{r['speaker']}"
filled, used, skipped = [], {}, 0
for rec, seed in todo:
    lines = [f for f in (fill(seed['id'], l, rec) for l in seed['lines']) if f]
    if not lines:
        skipped += 1; continue
    used[key(rec)] = rec
    for base in lines:
        filled.append({'situation': seed['id'], 'speaker': rec['speaker'], 'line': base, 'base': True, 'key': key(rec)})
with open('filled.jsonl', 'w') as f:
    for k in filled: f.write(json.dumps(k) + '\\n')
with open('used.jsonl', 'w') as f:
    for k, r in used.items(): f.write(json.dumps({'key': k, 'record': r}) + '\\n')
print(len(filled), 'filled lines from', len(used), 'situations;', skipped, 'skipped (no true value for a placeholder)')
for k in random.sample(filled, 25): print(k['situation'], '|', k['line'])
files.download('filled.jsonl'); files.download('used.jsonl')"""),
("md", "## 3. Optional, needs the GPU runtime: an open model rewords only the venting lines. It saves each line as it goes, stops after 20 minutes and downloads."),
("code", """import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
MODEL = 'Qwen/Qwen2.5-7B-Instruct'  # check its licence on Hugging Face before you publish anything trained on its output
tok = AutoTokenizer.from_pretrained(MODEL)
lm = AutoModelForCausalLM.from_pretrained(MODEL, device_map='auto',
        quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16))

RULES = '''You reword one line of Catan table talk. Style: informal, like a real player typing fast in a chat
(wtf, dam, lol, imma, caps for frustration are fine). Keep EXACTLY the same meaning, the same colour names and the same
numbers: do not add any new player, number, event or claim. At most 14 words. Say they/them for a player, never he/she.
Never write your own colour. No slurs. Make each version sound different from the others.'''

def write(base):
    msgs = [{'role': 'user', 'content': f"{RULES}\\n\\nLine: {base}\\n\\nWrite 4 different rewordings of this line, one per line, nothing else."}]
    chat = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
    enc = tok(chat, return_tensors='pt').to(lm.device)
    out = lm.generate(**enc, max_new_tokens=100, do_sample=True, temperature=0.9, top_p=0.95)
    text = tok.decode(out[0][enc['input_ids'].shape[1]:], skip_special_tokens=True)
    return [re.sub(r'^[-*\\d.\\s]+', '', l).strip().strip('"') for l in text.splitlines() if l.strip()]

VENT = {'robber_on_me', 'discard', 'i_lead'}  # only pure venting is reworded; lines that carry facts never are
REWORD_MAX, MAX_MIN = 40, 20
T0, seen, rejected, done, n = time.time(), set(), collections.Counter(), collections.Counter(), 0
out = open('rewords.jsonl', 'w')
try:
    for i, (rec, seed) in enumerate(todo):
        if seed['id'] not in VENT or done[seed['id']] >= REWORD_MAX: continue
        if time.time() - T0 > MAX_MIN * 60: break
        lines = [f for f in (fill(seed['id'], l, rec) for l in seed['lines']) if f]
        if not lines: continue
        done[seed['id']] += 1
        base = random.choice(lines)
        for line in write(base):
            bad = check_rewrite(line, base, rec, seen | {l.lower() for l in seed['lines']}, seed['id'])
            if bad: rejected.update(bad); continue
            seen.add(line.lower()); n += 1
            out.write(json.dumps({'situation': seed['id'], 'speaker': rec['speaker'], 'line': line, 'base': False,
                                  'base_line': base, 'key': key(rec)}) + '\\n'); out.flush()
        if sum(done.values()) % 5 == 0: print(f'{sum(done.values())} situations reworded, {n} lines, {(time.time()-T0)/60:.1f} min', flush=True)
finally:
    out.close()
    print(n, 'reworded lines kept; rejected:', rejected)
    files.download('rewords.jsonl')"""),
]

def cell(kind, src):
    base = {"cell_type": "markdown" if kind == "md" else "code", "metadata": {}, "source": src.splitlines(True)}
    if kind == "code":
        base.update(outputs=[], execution_count=None)
    return base

nb = {"cells": [cell(k, s) for k, s in CELLS], "metadata": {"accelerator": "GPU", "colab": {"provenance": []},
      "kernelspec": {"name": "python3", "display_name": "Python 3"}}, "nbformat": 4, "nbformat_minor": 5}
out = Path(__file__).resolve().parents[2] / "notebooks" / "chat_data.ipynb"
out.parent.mkdir(exist_ok=True)
out.write_text(json.dumps(nb, indent=1))
print("wrote", out)
