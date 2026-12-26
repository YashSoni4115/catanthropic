"""scripts/train_local.py: chunked training whose mode can change between chunks (no model is loaded)."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace

spec = importlib.util.spec_from_file_location("train_local", Path(__file__).resolve().parents[2] / "scripts" / "train_local.py")
T = importlib.util.module_from_spec(spec)
spec.loader.exec_module(T)


def _args(out):
    return SimpleNamespace(data="d", out=str(out), examples=400, chunk=200, model="m", layers=8, lr=1e-5)


def test_low_by_default_and_a_switch_applies_to_the_next_chunk(tmp_path):
    mode, cmds = tmp_path / "mode", []

    def call(cmd):
        cmds.append(cmd)
        mode.write_text("full")  # switched while the first chunk runs
        (tmp_path / "out" / "adapter").mkdir(exist_ok=True)
        (tmp_path / "out" / "adapter" / "adapters.safetensors").write_text("w")
        return SimpleNamespace(returncode=0)

    assert T.run(_args(tmp_path / "out"), call=call, mode_file=mode) == 0
    batch = [c[c.index("--batch-size") + 1] for c in cmds]
    iters = [c[c.index("--iters") + 1] for c in cmds]
    assert batch == ["1", "8"] and iters == ["200", "25"]
    assert "--resume-adapter-file" not in cmds[0] and "--resume-adapter-file" in cmds[1]


def test_a_failed_chunk_is_not_counted(tmp_path):
    assert T.run(_args(tmp_path), call=lambda c: SimpleNamespace(returncode=1), mode_file=tmp_path / "mode") == 1
    assert not (tmp_path / "progress.json").exists()
