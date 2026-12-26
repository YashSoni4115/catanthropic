"""Convert a PEFT LoRA adapter (what the Colab/Kaggle training saves) to the folder mlx_lm loads with adapter_path.
Light: reads tensors and writes tensors, never loads the model.
usage: python scripts/convert_adapter_mlx.py models/chat_adapter_v3.zip models/chat_adapter_v3_mlx
"""
import json
import re
import sys
import tempfile
import zipfile
from pathlib import Path

import numpy as np
from safetensors import safe_open
from safetensors.numpy import save_file


def convert(src: Path, out: Path) -> dict:
    tmp = None
    if src.suffix == ".zip":
        tmp = tempfile.TemporaryDirectory()
        zipfile.ZipFile(src).extractall(tmp.name)
        src = Path(tmp.name)
    cfg = json.loads((src / "adapter_config.json").read_text())
    tensors, layers, keys = {}, set(), set()
    with safe_open(str(src / "adapter_model.safetensors"), "np") as f:
        for k in f.keys():
            m = re.match(r"base_model\.model\.(model\.layers\.(\d+)\.(.+?))\.lora_([AB])\.weight$", k)
            if not m:
                raise SystemExit(f"unexpected tensor name {k}")
            base, layer, mod, ab = m.group(1), int(m.group(2)), m.group(3), m.group(4)
            w = f.get_tensor(k).astype(np.float32)
            # PEFT: A (r, in), B (out, r).  mlx_lm: lora_a (in, r), lora_b (r, out).
            tensors[f"{base}.lora_{ab.lower()}"] = np.ascontiguousarray(w.T)
            layers.add(layer)
            keys.add(mod)
    rank, alpha = int(cfg["r"]), float(cfg["lora_alpha"])
    out.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(out / "adapters.safetensors"))
    mlx_cfg = {"fine_tune_type": "lora", "num_layers": max(layers) + 1,
               "lora_parameters": {"rank": rank, "scale": alpha / rank, "dropout": 0.0, "keys": sorted(keys)}}
    (out / "adapter_config.json").write_text(json.dumps(mlx_cfg, indent=2))
    (out / "base_model.txt").write_text(cfg["base_model_name_or_path"] + "\n")
    return mlx_cfg


if __name__ == "__main__":
    print(json.dumps(convert(Path(sys.argv[1]), Path(sys.argv[2])), indent=1))
