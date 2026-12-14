"""More local TTS engines behind the same interface as tts.py's (Spec VA8 phase 2: accent research).

Not used by the game: the accent distribution stays as it is until Yash picks voices from the sample pack
(runs/VA8/samples/index.html). Each engine takes a ``tts.Voice`` whose first part names the voice in the engine's own
terms, and returns float32 mono samples at its ``sample_rate``, so ``TTSService`` (loudness, cache, endpoint) works with
it unchanged. Their packages live in the research venv (runs/VA8/venv-phase2), not in .venv-rl.

- ``PiperEngine`` (piper-tts, GPL-3.0; ONNX, CPU): voice ``"<model>"`` or ``"<model>:<speaker>"``, e.g.
  ``"en_GB-alba-medium"`` (Scottish) or ``"en_GB-vctk-medium:p251"`` (a VCTK speaker; the corpus lists each one's accent).
- ``MeloEngine`` (MeloTTS English through mlx-audio, MIT): voice ``"EN-US"``, ``"EN-BR"``, ``"EN_INDIA"``, ``"EN-AU"`` or
  ``"EN-Default"``.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import numpy as np

from catan_rl.voice.tts import Engine, Voice

PIPER_REPO = "rhasspy/piper-voices"
PIPER_PATHS = {  # model -> its path in the voices repo (licenses in docs/voice.md, VA8 phase 2)
    "en_GB-alba-medium": "en/en_GB/alba/medium",
    "en_GB-northern_english_male-medium": "en/en_GB/northern_english_male/medium",
    "en_GB-cori-high": "en/en_GB/cori/high",
    "en_GB-vctk-medium": "en/en_GB/vctk/medium",
}


class PiperEngine(Engine):
    name, module = "piper", "piper"
    sample_rate = 22_050

    def __init__(self):
        self._voices: Dict[str, Any] = {}

    def load(self) -> None:
        from piper import PiperVoice, SynthesisConfig
        self._cls, self._cfg = PiperVoice, SynthesisConfig

    def _voice(self, model: str):
        if model not in self._voices:
            from huggingface_hub import hf_hub_download
            path = hf_hub_download(PIPER_REPO, f"{PIPER_PATHS[model]}/{model}.onnx")
            hf_hub_download(PIPER_REPO, f"{PIPER_PATHS[model]}/{model}.onnx.json")
            self._voices[model] = self._cls.load(path)
        return self._voices[model]

    def synth(self, text: str, voice: Voice) -> np.ndarray:
        model, _, speaker = voice.names[0].partition(":")
        v = self._voice(model)
        sid = v.config.speaker_id_map[speaker] if speaker else None
        cfg = self._cfg(speaker_id=sid, length_scale=1.0 / voice.speed)
        chunks = list(v.synthesize(text, syn_config=cfg))
        self.sample_rate = chunks[0].sample_rate if chunks else self.sample_rate
        return np.concatenate([c.audio_float_array for c in chunks]) if chunks else np.zeros(0, np.float32)


class MeloEngine(Engine):
    name, module, uses_mlx = "melo", "mlx_audio", True
    REPO = "mlx-community/MeloTTS-English-MLX"
    sample_rate = 44_100

    def load(self) -> None:
        from huggingface_hub import snapshot_download
        from mlx_audio.tts.utils import load_model
        self.model = load_model(Path(snapshot_download(self.REPO)), model_type="melotts")
        self.sample_rate = int(self.model.sample_rate)
        self.synth("hello there", Voice("US", "female", (("EN-US", 1.0),), 1.0))  # the first call is slow

    def synth(self, text: str, voice: Voice) -> np.ndarray:
        out = [np.array(r.audio, dtype=np.float32).reshape(-1)
               for r in self.model.generate(text, voice=voice.names[0], lang_code=voice.names[0], speed=voice.speed)]
        return np.concatenate(out) if out else np.zeros(0, np.float32)
