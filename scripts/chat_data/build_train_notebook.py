"""Writes notebooks/chat_train.ipynb: a Colab notebook that fine-tunes a small open model (LoRA, 4-bit) on
data/chat_train/{train,val}.jsonl. Run: python scripts/chat_data/build_train_notebook.py"""
import json
from pathlib import Path

CELLS = [
("md", """# Train the Catan table-talk model (Colab, free T4 GPU)
1. Runtime > Change runtime type > **T4 GPU**.
2. Upload `train.jsonl` and `val.jsonl` (from `data/chat_train/` in the repo) when the first cell asks, then run the cells in order.
3. Everything is saved to your **Google Drive** (folder `catan_chat_v3`): a checkpoint every 50 steps and the adapter at the end. If the laptop sleeps
   or Colab disconnects, open the notebook again, run the cells in order and it resumes from the newest checkpoint. Nothing depends on a browser download.
   The finished adapter is in Drive at `catan_chat_v3/chat_adapter` (download that folder from drive.google.com).

Model size: starts with `Qwen/Qwen2.5-1.5B-Instruct` (Apache 2.0, about 40 minutes). `-3B-Instruct` is better but takes about 2 hours and has the Qwen research licence; `-7B-Instruct` is too big to train on a free T4.
Check the licence of whatever you pick before you publish anything trained on it."""),
("code", """!pip -q install peft bitsandbytes accelerate transformers datasets
import os
from google.colab import files, drive
drive.mount('/content/drive')  # allow access when asked: checkpoints live here so a disconnect loses nothing
DIR = '/content/drive/MyDrive/catan_chat_v3'  # new folder: this run has new data and starts fresh
os.makedirs(DIR, exist_ok=True)
if not os.path.exists(DIR + '/train.jsonl'):
    files.upload()  # train.jsonl and val.jsonl, once
    os.system(f'cp train.jsonl val.jsonl {DIR}/')"""),
("code", """import json, random, torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, Trainer, TrainingArguments
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
MODEL = 'Qwen/Qwen2.5-1.5B-Instruct'  # a first run, about 40 min. For a bigger one: 'Qwen/Qwen2.5-3B-Instruct' (about 2 h, research licence)
MAXLEN = 1100
tok = AutoTokenizer.from_pretrained(MODEL)
tok.padding_side = 'right'
load = lambda p: [json.loads(l) for l in open(p)]
train_rows, val_rows = load(DIR + '/train.jsonl'), load(DIR + '/val.jsonl')

def encode(row):
    p = tok.apply_chat_template([{'role': 'user', 'content': row['prompt']}], add_generation_prompt=True, tokenize=False)
    pi = tok(p, add_special_tokens=False)['input_ids']
    ci = tok(row['completion'] + '<|im_end|>', add_special_tokens=False)['input_ids']
    if len(pi) + len(ci) > MAXLEN:
        return None
    return {'input_ids': pi + ci, 'labels': [-100] * len(pi) + ci}  # learn only the focus note and the line

train = [e for e in map(encode, train_rows) if e]
val = [e for e in map(encode, val_rows) if e]
print(len(train), 'train,', len(val), 'val examples; longest', max(len(e['input_ids']) for e in train), 'tokens')

def collate(batch):
    n = max(len(b['input_ids']) for b in batch)
    pad = tok.pad_token_id
    return {'input_ids': torch.tensor([b['input_ids'] + [pad] * (n - len(b['input_ids'])) for b in batch]),
            'attention_mask': torch.tensor([[1] * len(b['input_ids']) + [0] * (n - len(b['input_ids'])) for b in batch]),
            'labels': torch.tensor([b['labels'] + [-100] * (n - len(b['labels'])) for b in batch])}"""),
("code", """lm = AutoModelForCausalLM.from_pretrained(MODEL, device_map='auto', torch_dtype=torch.float16,
        quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16, bnb_4bit_quant_type='nf4'))
lm = prepare_model_for_kbit_training(lm, use_gradient_checkpointing=True)
lm = get_peft_model(lm, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, task_type='CAUSAL_LM',
        target_modules=['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj']))
lm.print_trainable_parameters()
args = TrainingArguments(output_dir=DIR + '/ckpt', per_device_train_batch_size=1, gradient_accumulation_steps=16,
        num_train_epochs=2, learning_rate=2e-4, lr_scheduler_type='cosine', warmup_steps=20, fp16=True,
        logging_steps=10, save_steps=50, save_total_limit=2, eval_strategy='steps', eval_steps=100,
        per_device_eval_batch_size=1, report_to='none', remove_unused_columns=False, gradient_checkpointing=True)
trainer = Trainer(model=lm, args=args, train_dataset=train, eval_dataset=val[:150], data_collator=collate)
# a checkpoint cut off by a disconnect is incomplete: use the newest one that has every file
NEEDED = ('adapter_model.safetensors', 'optimizer.pt', 'scheduler.pt', 'rng_state.pth', 'trainer_state.json')
last = None
if os.path.isdir(DIR + '/ckpt'):
    cks = sorted((d for d in os.listdir(DIR + '/ckpt') if d.startswith('checkpoint-')), key=lambda d: int(d.split('-')[1]), reverse=True)
    for d in cks:
        have = all(os.path.exists(os.path.join(DIR, 'ckpt', d, f)) for f in NEEDED)
        print(d, 'complete' if have else 'INCOMPLETE, skipped')
        if have and last is None:
            last = os.path.join(DIR, 'ckpt', d)
print('resuming from', last)
try:
    trainer.train(resume_from_checkpoint=last)
finally:
    if trainer.state.global_step > 0:  # never save an untrained adapter over a good one
        lm.save_pretrained(DIR + '/chat_adapter'); tok.save_pretrained(DIR + '/chat_adapter')
        print('adapter saved in Drive:', DIR + '/chat_adapter', 'at step', trainer.state.global_step)
    else:
        print('training did not run: nothing saved')"""),
("md", "## Look at what it writes (validation games it never trained on)"),
("code", """lm.eval()
random.seed(1)
def say(prompt):
    chat = tok.apply_chat_template([{'role': 'user', 'content': prompt}], add_generation_prompt=True, tokenize=False)
    enc = tok(chat, return_tensors='pt', add_special_tokens=False).to(lm.device)
    with torch.no_grad():
        out = lm.generate(**enc, max_new_tokens=70, do_sample=True, temperature=0.7, top_p=0.9)
    return tok.decode(out[0][enc['input_ids'].shape[1]:], skip_special_tokens=True).strip()
def greedy(prompt):
    chat = tok.apply_chat_template([{'role': 'user', 'content': prompt}], add_generation_prompt=True, tokenize=False)
    enc = tok(chat, return_tensors='pt', add_special_tokens=False).to(lm.device)
    with torch.no_grad():
        out = lm.generate(**enc, max_new_tokens=70, do_sample=False)
    return tok.decode(out[0][enc['input_ids'].shape[1]:], skip_special_tokens=True).strip()

# 1. reading what the user typed: exact match against the true reading (this is checked by code in the game)
reads = [r for r in val_rows if r.get('task') == 'read']
random.shuffle(reads)
ok, wrong = 0, []
for row in reads[:80]:
    got = greedy(row['prompt'])
    try:
        same = json.loads(got) == json.loads(row['completion'])
    except Exception:
        same = False
    ok += same
    if not same: wrong.append((row['prompt'].splitlines()[-1], got, row['completion']))
print(f'reading accuracy: {ok}/{min(80, len(reads))}')
for w in wrong[:12]: print('  WRONG', w[0], '\\n     got  ', w[1], '\\n     truth', w[2])

# 2. the reply lines: does the focus note keep the decision the code made?
print()
for row in random.sample([r for r in val_rows if r.get('task') == 'reply'], 14):
    print('[' + row['situation'] + ']  they typed:', row['prompt'].split('They typed: ')[1].splitlines()[0])
    print('  model:', say(row['prompt']).replace('\\n', '\\n         '))
    print('  truth:', row['completion'].replace('\\n', '\\n         '))

# 3. table talk lines on validation boards
print()
for row in random.sample([r for r in val_rows if r.get('task') is None], 12):
    print('[' + row['situation'] + ']')
    print('  model:', say(row['prompt']).replace('\\n', '\\n         '))
    print('  truth:', row['completion'].replace('\\n', '\\n         '))"""),
("code", """import shutil  # optional: a zip to download as well (the adapter is already safe in Drive)
shutil.make_archive('chat_adapter', 'zip', DIR + '/chat_adapter')
files.download('chat_adapter.zip')"""),
]

def cell(kind, src):
    base = {"cell_type": "markdown" if kind == "md" else "code", "metadata": {}, "source": src.splitlines(True)}
    if kind == "code":
        base.update(outputs=[], execution_count=None)
    return base

nb = {"cells": [cell(k, s) for k, s in CELLS], "metadata": {"accelerator": "GPU", "colab": {"provenance": []},
      "kernelspec": {"name": "python3", "display_name": "Python 3"}}, "nbformat": 4, "nbformat_minor": 5}
out = Path(__file__).resolve().parents[2] / "notebooks" / "chat_train.ipynb"
out.write_text(json.dumps(nb, indent=1))
print("wrote", out)
