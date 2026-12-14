# Third-party 3D assets

All models are CC0 1.0 (public domain dedication, https://creativecommons.org/publicdomain/zero/1.0/). Credit is not required but given anyway. Files live in `web/public/assets/models/` (about 1.1 MB total). They are rendered with the hologram shader only: textures are stripped at load (KayKit `.gltf` files had their palette-texture reference removed) and only geometry is used.

| File(s) | Used for | Pack | Author | Source | Licence |
|---|---|---|---|---|---|
| `mountain_A/B/C.gltf+.bin` | ore peaks | KayKit Medieval Hexagon Pack 1.0 | Kay Lousberg | https://github.com/KayKit-Game-Assets/KayKit-Medieval-Hexagon-Pack-1.0 (also https://kaylousberg.itch.io/kaykit-medieval-hexagon) | CC0 |
| `trees_A_medium`, `trees_B_medium`, `tree_single_A/B` (`.gltf+.bin`) | forest groves, single trees | same | Kay Lousberg | same | CC0 |
| `rock_single_A/B/C/E` (`.gltf+.bin`) | canyon boulders, scree, desert rocks | same | Kay Lousberg | same | CC0 |
| `hill_single_A/B`, `hills_A/B/C` (`.gltf+.bin`) | clay hills on the brick plateau | same | Kay Lousberg | same | CC0 |
| `Alpaca.glb` | pasture animals (no CC0 sheep was available; the alpaca is the closest woolly animal) | Ultimate Animated Animal Pack | Quaternius | https://quaternius.com/packs/ultimateanimatedanimals.html (fetched from the mirror https://github.com/trebeljahr/quaternius-showcase) | CC0 |
| `Sail_ship.glb` | port boats | Ships Pack | Quaternius | https://quaternius.com/packs/ships.html (same mirror) | CC0 |
| `Wheat.glb` | wheat stalks | Nature Pack | Quaternius | https://quaternius.com/packs/ultimatenature.html (same mirror) | CC0 |

Licence evidence: KayKit `LICENSE.txt` in the pack repo ("License: (Creative Commons Zero, CC0)"); Quaternius packs listed as CC0-1.0 in the mirror's `LICENSES.md` and on quaternius.com.

## Voices (Specs VA8 and VA8c)

None of these files are in the repo: when the bots' voices are on (`CATAN_TTS`, off by default), they download once into the Hugging Face cache (and g2p-en's NLTK data into `~/nltk_data`). The audio the app makes from them is resampled to 24 kHz and set to one loudness.

| Voices | Used for | Source | Licence |
|---|---|---|---|
| Kokoro-82M voices (af_*, am_*, bf_*, bm_*) | General American and British bots, and every bot's fallback voice | hexgrad/Kokoro-82M; mlx-community/Kokoro-82M-bf16 for the GPU engine | Apache-2.0 |
| VCTK speakers p297, p302 and p326, through Piper's `en_GB-vctk-medium` model | the New York woman, the Canadian man and the Australian man (accent set v2) | rhasspy/piper-voices, `en/en_GB/vctk/medium` | CC-BY 4.0 (see below) |
| MeloTTS English, speaker EN-AU | the Australian woman (accent set v2) | mlx-community/MeloTTS-English-MLX, an MLX port of myshell-ai/MeloTTS-English | MIT (notice below) |

**VCTK attribution.** The three Piper voices speak as speakers of the CSTR VCTK Corpus: Yamagishi, Junichi; Veaux, Christophe; MacDonald, Kirsten (2019). CSTR VCTK Corpus: English Multi-speaker Corpus for CSTR Voice Cloning Toolkit (version 0.92). University of Edinburgh, The Centre for Speech Technology Research (CSTR). https://doi.org/10.7488/ds/2645 (https://datashare.ed.ac.uk/handle/10283/3443). Licensed under CC BY 4.0, https://creativecommons.org/licenses/by/4.0/. Changes: Piper's model was trained on the corpus (fine-tuned from its Hi-Fi TTS reader 92 base model); this app synthesizes new speech with it, resampled to 24 kHz and loudness-normalized.

**Hi-Fi TTS attribution.** Piper's VCTK model was fine-tuned from its base model trained on reader 92 of the Hi-Fi Multi-Speaker English TTS Dataset (Hi-Fi TTS): Bakhturina, Evelina; Lavrukhin, Vitaly; Ginsburg, Boris; Zhang, Yang (2021). Hi-Fi Multi-Speaker English TTS Dataset. arXiv:2104.01497. https://www.openslr.org/109/. Licensed under CC BY 4.0, https://creativecommons.org/licenses/by/4.0/. Changes: as above (no Hi-Fi TTS recording is used directly).

**Code licences.** Piper (`piper-tts`) is GPL-3.0, like this project. kokoro and misaki are Apache-2.0, and mlx-audio (Copyright (c) 2024 Prince Canuma) is MIT.

**MeloTTS notice.** MeloTTS is MIT-licensed:

> Copyright (c) 2024 MyShell.ai
>
> Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:
>
> The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.
>
> THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
