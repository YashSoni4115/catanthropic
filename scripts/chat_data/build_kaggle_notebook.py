"""Writes notebooks/chat_train_kaggle.ipynb from the Colab training notebook (same training code, Kaggle paths).
Run build_train_notebook.py first, then: python scripts/chat_data/build_kaggle_notebook.py"""
import json
from pathlib import Path

root = Path(__file__).resolve().parents[2]
nb = json.loads((root / "notebooks" / "chat_train.ipynb").read_text())
src = lambda c: "".join(c["source"])
setsrc = lambda c, s: c.update(source=s.splitlines(True))

setsrc(nb["cells"][0], """# Train the Catan table-talk model (Kaggle, free GPU)
1. Add the data: **Add Input > Upload > New Dataset**, name it `catan-chat-data`, upload `train.jsonl` and `val.jsonl` (from `data/chat_train/`).
2. Settings (right panel): **Accelerator = GPU T4 x2** (one is used), **Internet = On** (needs a verified phone number).
3. Best: **Save Version > Save & Run All (Commit)**. It runs on Kaggle's side, so closing the laptop or the tab does not stop it.
   The adapter ends up under the version's **Output** tab (`chat_adapter/` and `chat_adapter.zip`): download it from there.
   Running it interactively also works but stops if the session idles.
Checkpoints are written every 50 steps. Kaggle gives about 30 GPU hours a week, so this run (about 2 h) fits comfortably.""")

setsrc(nb["cells"][1], """!pip -q install peft bitsandbytes accelerate transformers datasets
import os, glob
os.environ['CUDA_VISIBLE_DEVICES'] = '0'  # use one T4, not both
import torch
assert torch.cuda.is_available(), 'No GPU: set Accelerator to GPU T4 x2 in the right panel, then run again.'
print('GPU:', torch.cuda.get_device_name(0))
src = glob.glob('/kaggle/input/**/train.jsonl', recursive=True)
if not src:
    print('/kaggle/input holds:', [os.path.join(r, f) for r, _, fs in os.walk('/kaggle/input') for f in fs][:20] or 'nothing')
    raise SystemExit('train.jsonl not found: right panel > Input > + Add Input > Your Datasets > catan-chat-data (must show under Input), then run again.')
DIR = '/kaggle/working/catan_chat_v3'
os.makedirs(DIR, exist_ok=True)
for f in ('train.jsonl', 'val.jsonl'):
    os.system(f"cp {os.path.dirname(src[0])}/{f} {DIR}/")""")

c = nb["cells"][3]
s = src(c).replace("device_map='auto'", "device_map={'': 0}")
assert "device_map={'': 0}" in s
setsrc(c, s)

setsrc(nb["cells"][-1], """import shutil  # the adapter folder is already in the Output tab; the zip is for one-click download
shutil.make_archive('/kaggle/working/chat_adapter', 'zip', DIR + '/chat_adapter')
print('wrote /kaggle/working/chat_adapter.zip')""")

nb["metadata"] = {"kernelspec": {"name": "python3", "display_name": "Python 3"}, "language_info": {"name": "python"}}
out = root / "notebooks" / "chat_train_kaggle.ipynb"
out.write_text(json.dumps(nb, indent=1))
print("wrote", out)
