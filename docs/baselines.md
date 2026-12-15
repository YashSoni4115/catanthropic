# Baselines

`python -m catan_rl.eval.run --agents <lineup> --seeds 125 --workers 8 --keep-awake --out runs/baselines/<lineup>`

## Setup

- **Games:** seeds 0–124 × 4 rotations = 500 games per lineup. Every lineup uses the same seeds, so board, turn order, dev deck and dice are identical across lineups.
- **Provenance** (from each `metrics.json`):
  - fork `rng-streams` at 4732786, clean, base ecf9311.
  - Python 3.12.15; `PYTHONHASHSEED` unset.
  - Games no longer depend on `PYTHONHASHSEED`: fixed in the fork and tested.
- **Clustered CI:** a 95% percentile bootstrap (10,000 resamples) that resamples whole seeds, keeping each seed's 4 games together. Wilson is shown only as a reference.
- **Design effect (deff):** clustered bootstrap variance ÷ binomial variance p(1−p)/500. Effective n = 500 / deff. "n/a" means p is 0 or 1.
- **Peeking:** "(peeking)" bots read the true hidden state.
- **Timing:** 8 workers on macOS, run with `--keep-awake`. In-process time and wall-clock time agreed within 0.1 s for every lineup.

## Slot 0 (first agent in lineup)

| Lineup | n_seeds | Win rate | Clustered 95% CI | Wilson (ref) | deff | Mean VP | Win by position 0/1/2/3 | Mean turns | No-winner | games/s | Time |
|---|---|---|---|---|---|---|---|---|---|---|---|
| random ×4 | 125 | 0.248 | [0.244, 0.250] | [0.212, 0.288] | 0.01 | 5.88 | .312/.208/.224/.248 | 328.6 | 4 | 300 | 1.7 s |
| weighted_random vs 3 random | 125 | 0.452 | [0.414, 0.490] | [0.409, 0.496] | 0.76 | 7.20 | .392/.472/.456/.488 | 283.2 | 0 | 311 | 1.6 s |
| value_function (peeking) vs 3 random | 125 | 0.998 | [0.994, 1.000] | [0.989, 1.000] | 1.00 | 10.03 | 1/1/1/.992 | 89.5 | 0 | 34.8 | 14.4 s |
| alpha_beta (peeking) vs 3 random | 125 | 0.998 | [0.994, 1.000] | [0.989, 1.000] | 1.00 | 10.03 | 1/1/.992/1 | 85.6 | 0 | 1.67 | 299 s |
| alpha_beta (peeking) vs 3 value_function (peeking) | 125 | 0.330 | [0.292, 0.368] | [0.290, 0.372] | 0.83 | 7.28 | .432/.240/.336/.312 | 89.2 | 0 | 0.91 | 549 s |
| phi_greedy vs 3 random | 125 | 0.988 | [0.978, 0.996] | [0.974, 0.994] | 0.97 | 10.09 | .984/.992/.984/.992 | 137.4 | 0 | 5.09 | 98 s |
| phi_greedy vs 3 weighted_random | 125 | 0.934 | [0.910, 0.956] | [0.909, 0.953] | 1.17 | 9.93 | .928/.944/.952/.912 | 135.4 | 0 | 4.46 | 112 s |
| phi_greedy vs 3 value_function (peeking) | 125 | 0.094 | [0.072, 0.118] | [0.071, 0.123] | 0.85 | 5.95 | .096/.072/.120/.088 | 96.8 | 0 | 4.24 | 118 s |
| value_function (peeking) vs 3 phi_greedy | 125 | 0.548 | [0.502, 0.592] | [0.504, 0.591] | 1.09 | 8.65 | .552/.576/.592/.472 | 109.9 | 0 | 1.71 | 293 s |
| bc_policy vs 3 random | 125 | 1.000 | [1.000, 1.000] | [0.992, 1.000] | n/a | 10.04 | 1/1/1/1 | 89.7 | 0 | 10.3 | 49 s |
| bc_policy vs 3 weighted_random | 125 | 0.974 | [0.958, 0.988] | [0.956, 0.985] | 1.10 | 9.96 | .976/.976/.952/.992 | 91.9 | 0 | 10.1 | 49 s |
| bc_policy vs 3 value_function (peeking) | 125 | 0.238 | [0.206, 0.270] | [0.203, 0.277] | 0.74 | 6.78 | .328/.216/.208/.200 | 89.2 | 0 | 4.25 | 118 s |
| value_function (peeking) vs 3 bc_policy | 125 | 0.242 | [0.214, 0.270] | [0.207, 0.281] | 0.56 | 6.94 | .232/.256/.264/.216 | 92.0 | 0 | 4.23 | 118 s |

bc_policy = `bc_v1` (argmax, non-peeking, 116k params), behavior-cloned from value_function on 3000 games (seeds 200000–202999). Run with `--keep-awake`. **Gate (bc_policy vs 3 value_function, CI containing or above 0.20): PASS** (0.238, CI [0.206, 0.270]).

phi_greedy = one-ply expectimax on Φ `phi_v1_pilot:hgb_A_nobelief:88ddfea18f7a` over one belief determinization per decision (non-peeking). These four runs were made without `--keep-awake` (under `caffeinate`).

**Milestone gates (phi_greedy):**
- M1 ≥ 90% vs random: **PASS** (0.988, CI [0.978, 0.996]).
- M2 ≥ 60% vs weighted_random: **PASS** (0.934, CI [0.910, 0.956]).
- M3 clustered CI lower bound > 25% vs value_function: **FAIL** (0.094, CI [0.072, 0.118]; pooled phi_greedy vs 1 value_function: 0.151, CI [0.136, 0.166]).

## Opponents, pooled per agent (clustered)

| Lineup | Agent | Win rate | Clustered 95% CI | deff |
|---|---|---|---|---|
| weighted_random vs 3 random | random | 0.183 | [0.170, 0.195] | 0.42 |
| value_function vs 3 random | random | 0.001 | [0.000, 0.002] | 0.99 |
| alpha_beta vs 3 random | random | 0.001 | [0.000, 0.002] | 1.00 |
| alpha_beta vs 3 value_function | value_function | 0.223 | [0.211, 0.236] | 0.35 |
| value_function vs 3 phi_greedy | phi_greedy | 0.151 | [0.136, 0.166] | 0.70 |
| value_function vs 3 bc_policy | bc_policy | 0.253 | [0.243, 0.262] | 0.18 |

## PPO final evaluation (fresh seeds)

`python -m catan_rl.rl.final_eval --ckpts bc,runs/rl/A_noshape/final.pt,runs/rl/A_noshape/ckpt_0300.pt,runs/rl/B_shape/final.pt`

- **Mode:** argmax, non-peeking.
- **Seeds:** the same for every checkpoint and fresh: training-time evals used seeds 0–62.
  - vs value_function: 5000–5249 × 4 rotations = 1,000 games.
  - vs weighted_random and vs bc_policy: 5000–5124 × 4 = 500 games.
- **CIs:** seed-clustered 95%. "Diff vs bc" is the paired per-seed difference on the same seeds.
- **Runs:** A = `--shaping off`, B = `--shaping on` (Φ `phi_v1_pilot:hgb_A_nobelief:88ddfea18f7a`). Both: seed 0, 313 updates × 64 games, `--value-warmup 15`, lr 1e-4, code at 72636c6.

| Checkpoint | Opponents | Win rate | 95% CI | Diff vs bc | 95% CI |
|---|---|---|---|---|---|
| bc | 3 value_function | 0.255 | [0.233, 0.277] | — | — |
| A final (upd 313) | 3 value_function | 0.274 | [0.252, 0.296] | +0.019 | [−0.008, +0.045] |
| A @300 | 3 value_function | 0.284 | [0.261, 0.308] | +0.029 | [+0.002, +0.055] |
| B final (upd 313) | 3 value_function | **0.294** | **[0.271, 0.318]** | **+0.039** | [+0.012, +0.066] |
| bc | 3 weighted_random | 0.986 | [0.974, 0.996] | — | — |
| A final | 3 weighted_random | 0.984 | [0.972, 0.994] | −0.002 | [−0.014, +0.010] |
| A @300 | 3 weighted_random | 0.988 | [0.978, 0.996] | +0.002 | [−0.008, +0.012] |
| B final | 3 weighted_random | 0.978 | [0.964, 0.990] | −0.008 | [−0.022, +0.006] |
| bc | 3 bc_policy (mirror) | 0.250 | [0.250, 0.250] | — | — |
| A final | 3 bc_policy | 0.288 | [0.260, 0.316] | +0.038 | [+0.010, +0.066] |
| A @300 | 3 bc_policy | 0.302 | [0.274, 0.330] | +0.052 | [+0.024, +0.080] |
| B final | 3 bc_policy | 0.290 | [0.256, 0.324] | +0.040 | [+0.006, +0.074] |

**M3 (clustered CI lower bound > 25% vs 3 value_function): PASSED by B final** (0.294, CI lower bound 0.271, seeds 5000–5249).
- Caveat: B final is the best of three PPO checkpoints, and it was picked on these same seeds, so the estimate is slightly optimistic.
- A confirmation on fresh seeds (e.g. 6000–6249) is still pending.

B final is frozen as `checkpoints/ppo_B313.pt` (git-ignored), sha256 `5bc1f8c7d7c6de8c9af358830905b690a3fa26cc6a5fa71c691d00f56a967b7a`, identical to `runs/rl/B_shape/final.pt`.

B2 (continuation from B313, 600 updates, shaping on, Φ `phi_v1_pilot:hgb_A_nobelief:88ddfea18f7a`) is frozen as `checkpoints/ppo_B2_600.pt` (git-ignored, copy of `runs/rl/B2_shape/final.pt`).
- file sha256: `00386f881fadd5dcf311379d675c65f9e8ee66e9fce2645c2c8a1430bcd6dbab`
- parameter digest (printed by train.py as "final params sha256"): `312d250afebf53c7daf0df7cfb6fa0215da5c85e0ccd24ce86c2c99e96906426`. `ckpt_0600.pt` has the same parameter digest but a different file sha, because it stores different metadata.
- training eval (seeds 0–62, which are not fresh): 0.274 at update 0, 0.437 [0.373, 0.500] at update 600. Fresh-seed validation uses seeds 6000–6249.

### B2 fresh-seed validation (Spec V0)

Seeds 6000-6249 (vs_vf) and 6000-6124 (others), x4 rotations, argmax, non-peeking. Outputs: `runs/rl/B2_val/results.json`, `runs/rl/B2_val_ab/results.json`. alpha_beta and value_function are peeking.

| Checkpoint | Opponents | Win rate | 95% CI | Diff vs bc | 95% CI |
|---|---|---|---|---|---|
| bc | 3 value_function | 0.247 | [0.226, 0.269] | — | — |
| B313 | 3 value_function | 0.273 | [0.248, 0.298] | +0.026 | [−0.006, +0.058] |
| B2 | 3 value_function | **0.400** | **[0.368, 0.433]** | +0.153 | [+0.115, +0.192] |
| B313 | 3 bc_policy | 0.284 | [0.250, 0.320] | +0.034 | [+0.000, +0.070] |
| B2 | 3 bc_policy | **0.406** | **[0.362, 0.452]** | +0.156 | [+0.112, +0.202] |
| bc | 3 B313 | 0.220 | [0.190, 0.250] | — | — |
| B2 | 3 B313 | **0.384** | **[0.344, 0.424]** | +0.164 | [+0.114, +0.214] |
| bc | 3 weighted_random | 0.982 | [0.970, 0.992] | — | — |
| B313 | 3 weighted_random | 0.990 | [0.980, 0.998] | +0.008 | [−0.004, +0.020] |
| B2 | 3 weighted_random | 0.992 | [0.984, 0.998] | +0.010 | [−0.002, +0.024] |
| bc | 3 alpha_beta | 0.192 | [0.164, 0.220] | — | — |
| B2 | 3 alpha_beta | **0.366** | **[0.324, 0.408]** | +0.174 | [+0.124, +0.224] |

**V0 gate: REAL IMPROVEMENT, PASS.** B2's CI lower bound is above 0.25 vs alpha_beta (0.324), vs bc_policy (0.362) and vs B313 (0.344). Its value_function CI does not overlap B313's, and there is no regression vs weighted_random.
- These are fresh seeds, so there is no selection bias.
- B313's M3 number shrank on fresh seeds, from 0.294 to 0.273 (CI [0.248, 0.298]). Its lower bound is now below 0.25, so M3 for B313 is not confirmed. B2 now carries M3.
- The odd-profile check is done in Spec V1 below.

### Spec V1: behavior profile, KL to BC (seeds 7000-7099)

100 games each vs 3 value_function, argmax. Outputs: `runs/rl/V1/profile.json`, `runs/rl/V1/kl.json`. These are diagnostics only, so there are no CIs (n=100).

| Ckpt | Win | Mean VP | Turns | Turn-limit | Win-VP share: sett / city / LR / LA / VPcard | Dev buys/game | Dev plays/game | Robber moves/game |
|---|---|---|---|---|---|---|---|---|
| bc | 0.25 | 6.77 | 90.4 | 0.00 | .29 / .57 / .13 / .00 / .02 | 0.60 | 0.38 | 3.81 |
| B313 | 0.31 | 6.90 | 88.5 | 0.00 | .25 / .61 / .13 / .00 / .01 | 0.52 | 0.35 | 3.73 |
| B2 | 0.37 | 7.85 | 88.1 | 0.00 | .23 / .51 / .12 / .05 / .08 | 2.90 | 1.85 | 4.72 |

KL to BC: B2's argmax differs from BC's on 23.6% of its 5,335 decisions.
- dev_buy differs on 89%. Mean BC probability of B2's chosen dev_buy action is 0.11, so this is where B2 has drifted most.
- roll 41%, robber 33%, trade 31%, road 25%, discard 22%.
- settlement 6%, city 7%, play_dev 8%, end_turn 0.5%.

**V1 gate (odd profile = turn-limit > 2% or VP-source skew): CLEAR.**
- Turn-limit is 0% for all three checkpoints.
- B2's VP sources are more diverse than BC's, not skewed: it gained largest army and VP cards and kept cities as the main source.
- The main learned change is about 5x more dev-card buying (0.6 to 2.9 per game), which turns into largest army and VP cards.

### Reserved seed ranges (new)

- **B3 PPO training:** `--seed 2`, giving game seeds 3,000,000-3,999,999. Formula: train_seed_base + seed x 1e6 + n_games. A and B used seed 0, and B2 used seed 1 (2,000,000+).
- **B3 fresh validation:** seeds 8000-8249. Never used before.
- **R3 training (belief features and control):** both runs use `--seed 4`, giving game seeds 5,000,000-5,999,999. The two runs share identical game and league seeds, so the only difference between them is the features.
- **R3 fresh validation:** seeds 9000-9249. Never used before.
- **Phi v2 full dataset (Spec P1):** seeds 400000-411999, 12,000 weighted_random games. Never used before. The truth set is drawn from this range's test split.
- **Test-only seeds (not for experiments):** 300000-300023 for the P1 pipeline smoke test, and 310000-310199 for the P1 unit tests. S1/P2: 300100-300111 for the phi_full.sh value_function smoke test (range 300100-300199 reserved for it), and 300200-300215 for the P2 timing run (in /tmp, discarded).
- **S1 shaping A/B:** training `--seed 5`, giving games 6,000,000-6,999,999. Validation 10000-10249. Never used before.
- **P2 value_function-labelled Phi:** dataset seeds 420000-422999. The truth set comes from this range's test split. Never used. P2 was dropped on 2026-11-29 (see decisions.md); the range stays reserved and must not be reused.
- **B6 continuation:** training `--seed 6`, giving games 7,000,000-7,999,999. Validation 11000-11249 (vs_vf, paired B6 vs B5) and 11000-11124 (vs_ab, vs_wr). Never used before.
- **K0 restart-dip A/B (kl-bc-coef 0 from B5):** training `--seed 6`, deliberately reusing B6's game and league seeds so that B6 is the paired control. Validation 12000-12249 (vs_vf) and 12000-12124 (vs_ab, vs_wr). Never used before.
- **C1 no-KL continuation from B7:** training `--seed 7`, giving games 8,000,000-8,999,999. Validation 13000-13249 (vs_vf, paired C1 vs B7) and 13000-13124 (vs_ab, vs_wr). Never used before.
- **L1 alpha_beta league from B7:** training `--seed 7` too, reusing C1's game seeds so that C1 is the matched control. Validation 14000-14249 (vs_vf and vs_ab, paired L1 vs B7 and L1 vs C1) and 14000-14124 (vs_wr). Never used before.
- **L2 alpha_beta league continuation from L1:** training `--seed 8`, giving games 9,000,000-9,999,999. Validation 15000-15249 (vs_ab and vs_vf, paired L2 vs L1) and 15000-15124 (vs_wr). Never used before.
- **T0 value-based trading:** eval 17000-17249 (paired trade vs no-trade), reserve 17250-17499 (only for a rerun after a one-time tune); test-only 300500-300599. Never used before. T0 was superseded by T1 on 2026-12-09; T1 owns these ranges. 17250-17499 is used by T1b (the one-time tune: fair offers).
- **D0 dead-end road audit:** seeds 18000-18249 (L2, alpha_beta, value_function each vs 3 value_function). Never used before.
- **Web UI tests (U0-U3):** test-only 300600-300699 (Playwright and test_web.py).
- **E1 LLM SFT:** data generation 500000-503999; eval 16000-16099 (vs_vf, paired LLM vs L2) and 16000-16049 (vs_wr); test-only 300400-300499 (smoke used 300400-300411, 300450-300454, 300490). Never used before.
- **Test-only seeds for L1:** range 300300-300399 (300300 and 300301 are used by `test_league_ab.py`; the speed check before launch uses the rest).
- **VA voice agents (docs/voice.md):** VA1 intent data games 520000-521999 (teacher lines and SFT train/valid, split by game seed; since 2026-12-10 02:45 the training-data step uses 520000-521799 only, 521850-521949 are teacher pre-gates 2-3 and 521950-521999 smoke stand-ins); VA1 held-out gate games 522000-522249 (first attempt only); fresh confirmation ranges for pre-registered retries 522250-522499 (first retry) and 522500-522749 (second retry); VA0 test-only 300800-300899. Used so far (2026-12-10): VA1 smoke 520000-520019 plus a held-out stand-in 521990-521999; teacher pre-gate attempt 1 520020-520069 (both teachers); pre-gate attempt 2 521900-521949 (attempt 3's 521850-521899 unused); VA1_overnight data games 520000-520859 and held-out 522000-522249 (first and only use, launched 2026-12-10 03:24); VA0 tests within 300800-300871. The confirmation ranges are unused. Not win-rate evals: voice never changes moves.
- **VA1 teacher pre-gate attempts 2-3 (PM decision 2026-12-10 02:45, recorded before they run):** attempt 2 (Qwen2.5-7B, prompt v2, trim) 521900-521949; attempt 3 (Mistral-7B, prompt v1, trim; only if attempt 2 fails) 521850-521899. Seeds 521850-521949 are reserved for these pre-gates; the VA1 data step never uses seeds >= 521800.
- **VA2 natural table talk and VA3 local LLM retrain (docs/voice.md, reserved 2026-12-10 13:40 before use):** VA2 test-only 300900-300999; VA3 teacher pre-gate 523900-523999; VA3 data games 523000-523899 (split by game seed); VA3 held-out gate games 524000-524249 (first attempt only); VA3 retry confirmation 524250-524499. The dropped VA1 retry ranges 522250-522749 stay unused. Not win-rate evals: voice never changes moves. Used so far (2026-12-11, VA2): gates 300900-300949 (the 50-game gates, the VA3 served-swearing simulation with a fake student, leak tests on new intents 300900-300911, no-regress with nudges 300900-300909); dev 300950-300999: talk-rate tuning sims on all 50, tests on 300950-300958 (resume memory 300950, hash seeds 300951, nudge rules 300952, reply tests and the nudge leak test 300954, idle endpoint and the reply-prompt leak test 300956, own-turn nudges 300957, soft-cap tests 300958, VA3 tests 300959 (the intent game, the director-context game, and line labels), with line labels only, no games, on 300985-300999 and 300900-300949 in the VA3 scoring tests), Playwright 300960-300962 (300962: the trade-window nudge test, 2026-12-12), main-UI merge screenshots 300963-300965 (2026-12-12, dev only), reply benchmark games 300970-300972 (runs 1 and 2), reply confirmation 300973, live smoke 300980, reply prompt dev game 300990. The 10,000-game accent tests draw from test-only voice streams (97, 98), not game seeds. VA3 (2026-12-11, dev): the overnight smoke used data games 523000-523029 and 523880-523889 (its held-out stand-in), both inside the data range; their teacher lines were read (the persona-leak filter came from them), and the overnight data step may train on them again, which no gate scores. The teacher pre-gate (2026-12-11 15:42-16:00, at 3cc3650) used its range once: games 523900-523999 played for the intent pool, 200 intents from 523900-523949 scored (Qwen2.5-7B all 200; Qwen3.5-9B the first 48, 523900-523911, then its early stop; gemma-3-12b none, out of memory). No candidate qualified. That range is spent. VA3 teacher pre-gate attempt 2 (PM decision 2026-12-11 16:15, reserved before use): games 524500-524599, single use (Qwen2.5-7B only; 200 intents from the first 50 games, at most 4 a game). Used 2026-12-11 16:31-16:40 at f928955: all 100 games played for the intent pool, 200 intents from 524500-524549 scored; FAIL on swearing (0.115). That range is spent too. VA3 teacher pre-gate attempt 3 (PM decision 2026-12-11 16:55, Yash approved; reserved 19:15 before use): games 524600-524699, single use (Qwen2.5-7B, prompt v3.2; 200 intents from the first 50 games, at most 4 a game). Used 2026-12-11 19:32-19:37 at 7296947: all 100 games played for the intent pool, 200 intents from 524600-524649 scored; PASS (pass 0.985, swears 0.000, 0.62 kept lines/s). Spent. The VA3 overnight (launched 19:38 at 7296947) uses data games 523000-523899 and the held-out games 524000-524249 (first use; G4 on 524000-524049). Held-out 524000-524249 and retry 524250-524499 unused so far.
- **VA4 table politics (docs/voice.md Spec VA4, reserved 2026-12-12 before use):** test-only 301000-301099: gates 301000-301049 (the 50 simulated L2 games), tuning 301050-301099. Checked unused before reservation (no use in code, tests, scripts or docs). Not win-rate evals: voice never changes moves. Used so far (2026-12-12, dev): tuning sims on all of 301050-301099 (the talk-rate, swearing and kingmaker-threshold harness, rerun after the review round-1 selection fix), the quiet-mode API and Playwright tests on 301098-301099, the review-round unit tests (signals, nudges, chat trim, selection) on 301096-301097; the gate games 301000-301049 first ran after the tuned values and gate definitions were recorded in docs/voice.md and ran 3 times in all (thresholds untouched; see docs/voice.md Status), and their run-2 sample lines informed one template condition (`VP_CITED`, a content fix; disclosed in docs/voice.md Deviations for the PM). The browser-payload, hash-seed and exchange tests use 301000.
- **VA5 chat to trades (docs/voice.md Spec VA5, reserved 2026-12-12 before use):** test-only 301100-301199 for simulated games (typed-offer truth simulations, leak probes, no-regress, API and Playwright tests). Checked unused before reservation: no use in code, tests, scripts or docs on this branch or in main's working tree (read only). The labelled parser set (`catan_rl/voice/labels/va5_offers.jsonl`, 224 messages, dev / held-out by a fixed hash) uses no seeds. Not win-rate evals: voice never changes moves. Used so far (2026-12-12, dev): 301100-301111 dev harness and gate run 1 (FAIL on stated reasons, found by the reviewer; they also showed the answer pools running dry under heavy typing; see docs/voice.md Deviations); no-regress 301112-301115; hash seeds 301116; payload 301117; draft expiry 301118; failed reasons 301119; gate run 2 (fresh, after the review round-1 fixes) 301120-301131 (truth, reasons, bluffs, quiet mode, persistence; leak probes in 301120, 301121 and 301122); unit tests 301110; API 301190; Playwright 301195. 301132-301189, 301191-301194 and 301196-301199 unused.
- **VA5b replies that listen (docs/voice.md Spec VA5b, reserved 2026-12-12 23:55 before use):** test-only 301200-301299 for simulated games (the on-topic and truth simulations with scripted messages, leak probes, no-regress, responder unit tests, API and Playwright tests). Checked unused before reservation: no use in code, tests, scripts or docs on this branch or in main's working tree (read only). The labelled understanding set (`catan_rl/voice/labels/va5b_messages.jsonl`, dev / held-out by a fixed hash) uses no seeds; Yash's two real messages are replayed in their real game (`runs/web_games/40580cb3e1434099.json`, his own game seed, read only, never modified). Not win-rate evals: voice never changes moves. A confirmation run of the on-topic, truth and bluff-fit checks on fresh seeds 301260-301279 (recorded 2026-12-13 about 01:00 before it runs, after the first truth run on 301200-301219 found a false fact and the gate games were rerun on the same seeds). Used so far (2026-12-13, dev): gate simulations 301200-301219 (on-topic, truth, bluff fit, the payload check on 301200's game; truth run 1 FAILED on one false fact, "ur the leader" on a tie, fixed and rerun on the same seeds; leak probes in 301200-301205); no-regress 301220-301223; hash seeds 301224; quiet mode 301226; latency eval with the real model 301230-301249 (5 runs, the rewrite check tightened between them; p95 0.927, 0.931, 0.934, 0.922, 0.937 s); unit tests 301250-301254; confirmation 301260-301279 (on-topic 195 of 200, 0 false facts, bluffs 0.239 vs index 0.267); confirmation run 2 after review round 1, fresh 301280-301299 (recorded 2026-12-13 01:35 before it runs; on-topic 196 of 200, 0 false facts, 0 wrong stances, bluffs 0.340 vs index 0.307). VA5b results: understanding held-out act 0.981, targets 0.957, traps 0.968; on-topic 196 of 200 (confirmations 195 and 196); 0 false facts; bluff rate 0.280 vs index 0.281; latency p95 0.937 s with the shipped code (gate 1.0). 301225, 301227-301229 and 301255-301259 unused. Play-test (Yash, 2026-12-13 12:59): PASS ("really like the messages now, could be slightly better, but its good enough for now").
- **VA5c natural chat flow (docs/voice.md Spec VA5c, branch voice/chat-flow, reserved 2026-12-13 13:20 before use):** test-only 301400-301499 for web games only (Playwright tests, API tests, and the timing measurements of real sends with the reply model on). Checked unused before reservation: no use in code, tests, scripts or docs on this branch, the integration worktree, main's working tree or the sibling VA5d, VA6 and VA8 worktrees (read only). Not win-rate evals: the chat flow never changes moves. Used so far (2026-12-13, dev): Playwright 301400-301403, 301407 and 301408; one dev-only debug run of the typing bubble's position 301404; the server timing harness 301405-301406; the browser timing traces 301410 (three runs on the same seed: before, a preview on earlier VA5c code at 14:30, and the final after-run; before and after are the paired pair) and 301411 (one fresh after-run). No pause constant was tuned on the preview's numbers; review round 1 later added the 600 ms floor between replies (a correctness fix). 301409 and 301412-301499 unused.
- **VA5d chat fuzz and hardening (docs/voice.md Spec VA5d, branch `voice/chat-fuzz`, reserved 2026-12-13 13:22 before use; this said 13:25 until review round 2, corrected from the session log: the edit is at 13:21:54, the first use of a seed at 13:35):** test-only 301300-301399 for the fuzz harness's game states (games played to snapshot the opening, mid-game, robber, trade and game-over states), its leak probes, the regression tests and the Playwright fuzz pass. Checked unused before reservation: no use in code, tests, scripts or docs on this branch, in main's working tree or in the sibling worktrees (read only). The fuzz corpus (`catan_rl/voice/labels/chat_fuzz.jsonl`) uses no seeds. Not win-rate evals: chat never changes moves. Used so far (2026-12-13, dev): harness development on made-up messages 301399 (before the first corpus run); the dev harness 301300-301303 (first run before the fixes, then after them; the suite runs 301300 alone; the reply-model injection check used their main states; the planted-leak check 301300-301301); the confirmation on fresh seeds 301320-301323 (once, after the fixes, recorded before it ran; the fresh labelled set was scored in their main states, first at 14:49, again on the round-1 code and once more as an identity check after review round 2); a second confirmation on fresh seeds 301324-301327 (reserved 2026-12-13 15:21:42, before its run at 15:22:04 and in the same change as its pre-run record in docs/voice.md, written at 15:21:28; this said 15:40 until review round 2, corrected from the session log. The code changed after the first confirmation, in reviewer round 1. Rerun once on the same seeds after review round 2 as an identity check, see docs/voice.md); unit and API tests 301340-301342; Playwright 301390-301392. 301304-301319, 301332-301339, 301343-301389 and 301393-301398 unused. Reserved 2026-12-13 22:40 (integrator, by the PM's review stamped 22:42 on the PM's clock, about 22:37 on this Mac's) before use: 301328-301331, the fresh-seed confirmation of the two-mode harness (deals off and on), run once (`runs/VA5d/confirm3_off`, `_on`): every gate PASS in both modes, 0 findings. Integration (2026-12-13, integrator, after the merge into voice/va0-groundwork): the dev harness once more on 301300-301303 (`runs/VA5d/integration_1`): every gate PASS, the same counts as the final dev run. Integration 2 (after the merge of voice/chat-flow): the dev harness once more on 301300-301303 (`runs/VA5d/integration_2`): every gate PASS, the same counts. Integration 3 (after the merge of voice/deals): the dev harness on 301300-301303 twice, deals off (the harness's default; `runs/VA5d/integration_3_off`): every gate PASS, the same sends as integration 2; and deals on (`CATAN_DEALS=on`, `runs/VA5d/integration_3`): 918 findings, all on 7 gift-request rows (VA6's gift answers and counters, see docs/voice.md "VA6 status"), every other gate PASS. The unit and API tests 301340-301342 also run the deal path's B4-B7 tests since that merge. Integration 4 (after the merge of voice/tts): the dev harness on 301300-301303, deals off (`runs/VA5d/integration_4`): every gate PASS, the same sends as integration 3 with deals off. Integration 5 (after the PM's decision of 2026-12-13 20:50: gift labels, VA6's lines hooked, both deals modes): the dev harness on 301300-301303 in both modes (`runs/VA5d/integration_5_off`, `_on`): every gate PASS in both, 0 findings (the dev seeds the new rules were written from, so not a confirmation). The suite's deals-on harness test uses 301300 as well.
- **VA6 deals and extortion (docs/voice.md Spec VA6, branch `voice/deals`, reserved 2026-12-13 13:32 before use):** test-only 301500-301599 (unit and scenario tests, leak probes, the parser's game states, API and Playwright games, the pilot, the one allowed tune and the supplemental 4 x L2 run); win-rate eval 19000-19499 (500 seeds, seed x 4 rotations, arm A `ppo_deal` vs arm B `ppo_trade`, each vs 3 `value_function+resp`); rerun after the one allowed tune 19500-19999. If the pilot moves the eval to 1,000 seeds, the eval uses 19000-19999 and the rerun 20000-20999 (19000-20999 reserved in full). Checked unused before reservation: no use in code, tests, scripts or docs on this branch, in main's working tree or in the sibling worktrees (VA5c holds 301400-301499, VA5d 301300-301399, VA8 301600-301699), and no run under `runs/` records these seeds (D0's 18000-18249 is the nearest). These are win-rate evals: deals change moves. The labelled deal set (`catan_rl/deals/labels/va6_deals.jsonl`) uses no seeds. Allocation of 301500-301599 (recorded before the pilot): tests 301500-301519, the pilot 301520-301559, the one allowed tune 301560-301579 (only if the eval is INVALID), the supplemental 4 x L2 run 301580-301599. Used so far (2026-12-13, dev): functional smokes 301500-301503 (4 eval games), 301510-301513 (web games), the pilot code's 2-seed smoke 301520-301521; the first pilot on 301520-301559 (old trigger; launched 16:46 and stopped at 16:49 by this Mac's clock when the PM's decisions arrived, before it wrote any result), then the pilot rerun on the same seeds at `46d2ad0` (18:07-18:09, results kept without outcomes); the win-rate eval on 19000-19499 (500 seeds x 4 rotations x 2 arms, 18:12-18:33); the supplemental 4 x L2 run on 301580-301599 (18:34); unused: 301560-301579 (the tune: the eval was VALID; still reserved) and 19500-20999 (the rerun and the 1,000-seed ranges): 19500-20499 reassigned to VA6b by the PM (2026-12-13 23:35, before any use), 20500-20999 still held; the exposure smoke after the trigger change on 301500-301519 (80 eval games, 20 web games; deal counts only); tests on 301504-301519 (eval games 301504-301506 (all 4 rotations since the trigger change), web games 301507-301509 and 301518-301519, API 301510, Playwright 301511-301513, no-regress digests 301514-301517, also run on an export of 342bac5); the breaker-draw test draws on keys 301500-301599 (no games).
- **VA6b threats that mean something (docs/voice.md Spec VA6b, branch `voice/deals-b`, reserved 2026-12-13 23:44 before use):** test-only and pilot 301930-301969 (new); win-rate eval 19500-19999 (500 seeds, seed x 4 rotations: arm A `ppo_dealb` (`ppo_deal` with VA6b's rules), arm B `ppo_trade`, and arm C `ppo_deal` with VA6's rules for the information-only comparison, each vs 3 `value_function+resp`); rerun after the one allowed tune 20000-20499. 19500-20499 came from VA6's unused reserve (PM, 2026-12-13 23:35); 20500-20999 stay held. Checked unused before reservation: no use in code, tests, scripts or docs on this branch, in main's working tree or in the other worktrees (UX1's dev range 301910-301929 on `ui/dev-pickers` ends just before), and no run under `runs/` records these seeds. These are win-rate evals: VA6b changes bot moves. Allocation of 301930-301969 (recorded before any use): tests and Playwright 301930-301944, the pilot 301945-301964, the one allowed tune 301965-301969 (only if the eval is INVALID). Used so far (dev, 2026-12-13/14, before the pilot): VA6-rule digests 301930-301933 (eval and web games, recorded on the base branch); eval-harness smokes and test games 301934-301936; the Playwright script's games on 301930-301943 (every seat, to find a 7-time threat, a knight threat and a block threat aimed at you: 301938 seat 1, 301943 seat 2, 301941 seat 3, used by the tests, the API test and Playwright); a design-equivalence check on 301930-301944 (75 eval games: L2 vs 3 `value_function+resp` in 4 rotations and one game of four `ppo_dealb` seats per seed; records and deal books compared between two implementations of the punishment step, identical; no outcome reported or used); the pilot on 301945-301964 (2026-12-14 01:56 at `a4ed24f`, arms A and B, outcomes not kept). The web app accepts 301930-301944 as test seeds (`session.TEST_SEEDS`); the pilot and tune ranges are eval-only. Also used (integrator, recorded 2026-12-15 before use): 301938, seat 1, in the final smoke test of the merged branch (a 7-time threat, as `va6b.spec.ts` finds it).
- **VA8 real voices with a local TTS model (docs/voice.md Spec VA8, branch `voice/tts`, reserved 2026-12-13 13:30 before use):** test-only 301600-301699 for simulated games (the TTS no-regress games, the endpoint and prefetch tests, the latency and prefetch gate games, Playwright). Checked unused before reservation: no use in code, tests, scripts or docs on this branch, on main's working tree or in the sibling worktrees (read only). The 10,000-game voice draw uses its own test-only voice streams (95 profiles, 96 voices), not game seeds. Not win-rate evals: voice never changes moves. Used so far (2026-12-13, dev): API tests 301600-301607; no-regress (fake engine) 301610-301617; the spoken-text game 301620; hash seeds 301630-301633; the 200 latency lines from 301640-301649; Playwright 301650-301653; the latency run's background game 301659; prefetch gate games 301660-301662 (before the gate run, at 15:15, one dry run of the new prefetch code replayed 301661 with the fake engine at 60x the browser's pace: a code check, nothing changed after it); no-regress with the real engine 301670-301671; phase 1b (after the PM review, 19:15) the sidecar engine's tests 301608-301609 and 301621. 301622-301629, 301634-301639, 301654-301658, 301663-301669 and 301672-301699 unused. At the merge into voice/va0-groundwork (2026-12-13, integrator): the no-regress games 301610-301617 also run with deals on (the suite's test, now with deals off and on).
- **VA8c the accents Yash picked (docs/voice.md Spec VA8c, branch `voice/accents`, reserved 2026-12-13 about 20:55, before any use):** test-only 301700-301799 for simulated games (the accent-set and voice tests, the text sweep's games, Playwright). Checked unused before reservation: no use in code, tests, scripts or docs on this branch, on voice/va0-groundwork, voice/deals, voice/chat-flow, voice/chat-fuzz or main, or in the sibling worktrees (read only); the only matches were the end of VA8's range (`range(301600, 301700)`) and unrelated numbers. The 10,000-game accent and voice gates use their own test-only voice streams 93 (profiles) and 94 (voices), not game seeds; the v1 check also reuses VA8's test-only streams 95 and 96 (500 games). Not win-rate evals: voice never changes moves. Used so far: dev checks by hand (not gates), 301700-301703 (the first v2 profiles and voices, and one game through the real engines). Tests: 301700-301709 (the API and session tests; the moves test 301703 and 301705; the real-engine test 301700 and 301706) and 301760-301799 (the v1 fingerprint). Planned, once: the text gate's 50 games on 301710-301759. Recorded 2026-12-13 23:05, before the run (PM OK of 23:00): the crash-fix soak (one run, the web server with the real engines over HTTP, a scripted human) plays games on 301700-301709; no statistics come from it. Used: the soak driver's checks against a fake-engine server (no real engine, no reply model) at 23:07, 23:10 and 23:48 on 301700-301709; the soak at 23:31 on 301700-301708, and one more game on 301700 for its exit; the text gate once at 23:52 on 301710-301759; the soak's rerun on the final code (PM OK of 2026-12-14 09:40) at 09:51 on the same seeds (noted here after the run).
- **UX1 dev card pickers (docs/HANDOFF.md Spec UX1, branch `ui/dev-pickers`, reserved 2026-12-13 23:45:05, after first use):** test-only 301910-301929 for web games only. A game created with one of these seeds given explicitly starts with the human holding a knight, a year of plenty, a monopoly and a road building card (the `test_devs` flag, saved with the game; a random seed never gets it, even one in the range). Checked unused before use (PM, then dev at 23:36: no use in code, tests, scripts or docs on this branch, main's working tree or the sibling worktrees catanthropic-voice, -va-tts and -va-pools, read only). Hard-rule slip, recorded here: this entry was written after the first uses, which were the dev's probe game on 301910 (flagged and unflagged, about 23:38), the UX1 Python tests on 301913-301916 (the run ended 23:41:42) and two Playwright runs on 301910-301912 (23:41:48-23:42:32, where the 3 end-to-end tests failed on a test bug, then 23:43:38-23:44:03, passed). No effect: test-only seeds, checked unused first, no number chosen on them. Uses after the entry (2026-12-13 and 14, tests only, no evals): full pytest 23:45:36-00:09:32 (301913-301916); full Playwright 23:46:46-00:05:41 (301910-301912); the reviewer's rerun of the UX1 Python tests during its first review (301913-301916); test_web.py 00:14:47-00:15:07 (301913-301916); two scratch replay checks on 301917 of a one-line `catan_rl/trade/offer_stats.py` fix, later reverted (games written 00:15:18 and 00:15:32, stores under $TMPDIR, `ux1_offer_stats_*`); the full Playwright rerun on the final code 00:16:11-00:36:10 (301910-301912); reviewer round 2: the UX1 Python tests 00:18:36-00:18:40 (301913-301916) and a planted-leak check 00:18:55-00:18:58 (two games on 301913, stores under $TMPDIR, `ux1_review_*`); full pytest 00:38:06-00:59:44 (301913-301916; 1 failure, the VA5 frozen-files gate, caused by the `offer_stats.py` edit, since reverted); full pytest on the final tree 01:00:25-01:12:14 (301913-301916; 965 passed, 6 xfailed). The leak check in `test_ux1_yop_and_monopoly_targets` reshuffles hidden cards with RNG keys 301913-301917 (keys, not games; it stops at the first reshuffle that changes a hand). 301918-301929 unused. Also used (integrator, recorded 2026-12-15 before use): 301911 in the final smoke test of the merged branch (the picker).
- **VA8d every word pronounced right (docs/voice.md Spec VA8d, branch `voice/accents`, reserved 2026-12-14 10:27, before any use):** test-only 301970-301989 for tests that play or simulate games (the inventory itself is built from the pools and slot values, without game seeds). Checked unused before reservation: no use on any branch (voice/accents, voice/va0-groundwork, voice/deals, voice/deals-b, voice/chat-flow, voice/chat-fuzz, voice/pools, ui/dev-pickers, ai/stage-aware-prediction, main) or in any worktree's code, scripts, tests or docs (read only). Not win-rate evals: voice never changes moves. Used so far: none.

### B3 (continuation from B2, 600 updates, seed 2) fresh validation, seeds 8000+

Training settings were the same as B2, `--init-from checkpoints/ppo_B2_600.pt`. Training eval on seeds 0-62 (not fresh): 0.437 at update 0, dropped to 0.333 at update 100, recovered to 0.440 by 400, ended at 0.460 at 600. The early dip followed the KL-to-BC pull restarting at full strength (kl_bc 3.4 to 1.7 within 3 updates).
- `runs/rl/B3_shape/final.pt` file sha256 `a31c55346d2d19c485a5dd9f9def3467340b48bdeae76a2e3dd60f4d22abcf9c`, params sha256 `f15b05701e7b2d495c8562559ffc34c594728112935f126b7ac8d373ccd2a2ab`. Not yet copied to `checkpoints/`.

| Ckpt | Opponents | Win | 95% CI | Diff vs bc | 95% CI |
|---|---|---|---|---|---|
| bc | 3 value_function | 0.229 | — | — | — |
| B2 | 3 value_function | 0.406 | [0.375, 0.436] | +0.177 | [+0.138, +0.217] |
| B3 | 3 value_function | **0.463** | **[0.432, 0.494]** | +0.234 | [+0.196, +0.272] |
| B2 | 3 bc_policy | 0.442 | [0.394, 0.490] | +0.192 | [+0.144, +0.240] |
| B3 | 3 bc_policy | **0.484** | **[0.436, 0.534]** | +0.234 | [+0.186, +0.284] |
| B2 | 3 B313 | 0.372 | [0.330, 0.414] | +0.158 | [+0.106, +0.212] |
| B3 | 3 B313 | 0.444 | [0.396, 0.494] | +0.230 | [+0.174, +0.288] |
| bc | 3 weighted_random | 0.976 | [0.958, 0.992] | — | — |
| B2 | 3 weighted_random | 0.992 | [0.982, 1.000] | +0.016 | [+0.002, +0.032] |
| B3 | 3 weighted_random | 0.994 | [0.986, 1.000] | +0.018 | [+0.006, +0.032] |
| bc | 3 alpha_beta | 0.186 | [0.154, 0.220] | — | — |
| B3 | 3 alpha_beta | **0.408** | **[0.366, 0.452]** | +0.222 | [+0.168, +0.276] |

bc vs 3 value_function is inferred as 0.229 = B2 0.406 minus B2's paired diff +0.177. The paired diff is exact; the 0.229 is derived, not read directly.

Paired B3 minus B2 vs 3 value_function (`eval.run --compare`, seeds 8000-8249, 1,000 games each, seed-clustered): **+0.057 [+0.020, +0.093]**. Re-running eval.run reproduced the final_eval numbers exactly (0.463 and 0.406), so the evals are deterministic. Outputs: `runs/rl/B3_val`, `runs/rl/B3_val_ab`, `runs/rl/B3_paired`.

**B3 gate: PASS.** The paired diff vs B2 has CI lower bound > 0; the vs_bc lower bound 0.436 and vs_ab lower bound 0.366 are both > 0.25; vs_wr 0.994 is >= 0.95.

### R3: belief features vs control (both from B3, seed 4, 600 updates), fresh seeds 9000+

Code at `220da43`. Both runs use the same settings as B3; the only difference is `--belief-features`.
- R3_belief `final.pt` sha256 `aff5336292dfc5be60c3a3dc46493e1d8e66981610ce390260de6aa5c93d69f9`.
- R3_control `final.pt` sha256 `1b460616015e5f7a4d20539c0bc3f59912bd6e792bb3a4bb8fe777e01704d390`.

| Ckpt | Opponents | Win | 95% CI |
|---|---|---|---|
| R3_belief | 3 value_function (9000-9249) | 0.528 | [0.493, 0.563] |
| R3_control | 3 value_function (9000-9249) | 0.517 | [0.483, 0.551] |
| R3_belief | 3 alpha_beta (9000-9124) | 0.472 | [0.420, 0.524] |
| R3_control | 3 alpha_beta (9000-9124) | 0.466 | [0.412, 0.518] |
| R3_belief | 3 weighted_random | 0.988 | [0.976, 0.998] |
| R3_control | 3 weighted_random | 0.992 | [0.982, 1.000] |
| bc | 3 alpha_beta / 3 weighted_random | 0.168 / 0.974 | — |

Paired R3_belief minus R3_control vs 3 value_function: **+0.011 [−0.026, +0.047]** (250 seeds).

**R3 gate: NULL.** The CI contains 0, so belief features add no detectable gain at this scale. vs alpha_beta is not worse (unpaired 0.472 vs 0.466), and vs weighted_random is >= 0.95 for both.
- Training eval on seeds 0-62 (not fresh, noisy): belief 0.567 at update 600, control 0.484. That gap does not hold on fresh seeds. It is the kind of selection-bias overestimate the fresh-seed rule exists to catch.
- Side result: the control run, which is simply B3 trained 600 more updates (= "B4"), scores 0.517 vs value_function and 0.466 vs alpha_beta. Continued training still helps. But this is not a paired B4-vs-B3 comparison, because B3 was not evaluated on seeds 9000+.

### P1: Phi v2 (full dataset) vs pilot Phi

Dataset `runs/winprob/full`: 12,000 games, seeds 400000-411999, N=16 weighted_random. 9,598 train games; 12,170 test states. Truth set: 1,000 test-split states (689 games), N=200 weighted_random, `runs/winprob/full_truth`. All CIs are game-clustered 95%. Log: `runs/P1_phi/stdout.log`.
- Phi v2: `runs/winprob/phi/phi_v2_full.pkl`, version `phi_v2_full:hgb_A_nobelief:5203370db270`, file sha256 `1cefb45dd80d2871058e789d4dd3b44bd418dc322c79b5e0424a1301d4ef5d38`, T=1.019.

| Metric | Phi v2 | Pilot Phi (same states) | v2 − pilot (paired) |
|---|---|---|---|
| Calibrated ECE (viewer, test) | 0.0076 [0.0062, 0.0101] | — | — |
| Truth MAE (1,000 states) | 0.0648 [0.0592, **0.0705**] | 0.0712 [0.0650, 0.0774] | **−0.0064 [−0.0098, −0.0030]** |
| Truth CE | 0.635 | 0.650 | −0.015 [−0.020, −0.010] |
| Test CE vs N=16 labels | 0.626 | 0.641 | −0.015 [−0.017, −0.013] |

Paired truth MAE by phase (v2 − pilot): early −0.001 [−0.006, +0.004], mid −0.007 [−0.012, −0.001], late −0.011 [−0.018, −0.005]. The gain is mid/late only; early game is unchanged, which matches the early-game label-policy mismatch noted in `docs/winprob_v2.md`.

Learning curve (hgb_A_nobelief, test CE): 0.640 at 25% → 0.632 at 50% → 0.626 at 100%. The paired 50→100% diff is −0.0065 [−0.0077, −0.0054], so more data still helps. Truth MAE: 0.0717 → 0.0662 → 0.0648.

Other models on the full data (test CE): hgb_A_joint+B 0.6209, hgb_A_indep 0.6219, hgb_A_nobelief 0.6261, MLPs 0.634-0.685, vp_only 0.922.

**P1 gate: FAIL, by a narrow margin.** ECE 0.0076 ≤ 0.015 passes, and the paired MAE diff upper bound −0.003 < 0 passes. But the truth MAE CI upper bound is 0.0705, which is not < 0.07 (it misses by 0.0005). The threshold was fixed before the run, so it is not moved after the fact. The pre-written action is to relabel with value_function rollouts. Phi v2 is not swapped into RL shaping.

### S1: shaping A/B, Phi v2 vs pilot Phi (both from B4, seed 5, 600 updates), fresh seeds 10000+

Run as a logged deviation after P1's narrow FAIL. Code at `1c54523`. Both runs are identical except `--phi`.
- S1_v2 `final.pt` sha256 `e2ed58ad4a460300e7b82f74c56c920fd0786e72622e6727e7f340558557130d` (shaped with `phi_v2_full:hgb_A_nobelief:5203370db270`).
- S1_pilot `final.pt` sha256 `f2c07d8ce91ecb0d3faec8be4096a3a895a759c46234129f46308d6086c4c255` (shaped with pilot Phi).

| Ckpt | Opponents | Win | 95% CI |
|---|---|---|---|
| S1_v2 | 3 value_function (10000-10249) | 0.553 | [0.520, 0.585] |
| S1_pilot | 3 value_function (10000-10249) | 0.561 | [0.530, 0.591] |
| S1_v2 | 3 alpha_beta (10000-10124) | 0.482 | [0.438, 0.526] |
| S1_pilot | 3 alpha_beta (10000-10124) | 0.468 | [0.426, 0.510] |
| S1_v2 | 3 weighted_random | 1.000 | [1.000, 1.000] |
| S1_pilot | 3 weighted_random | 0.994 | [0.986, 1.000] |
| bc | 3 alpha_beta / 3 weighted_random | 0.172 / 0.984 | — |

Paired S1_v2 minus S1_pilot vs 3 value_function: **−0.008 [−0.041, +0.024]** (250 seeds).

**S1 gate: NULL.** The CI contains 0. The better-calibrated Phi v2 does not change what PPO learns at this scale, so pilot Phi stays the shaping Phi.
- Training evals (seeds 0-62, not fresh) both dipped mid-run and recovered: v2 0.484 → 0.448 at update 300 → 0.504; pilot 0.484 → 0.405 → 0.492.
- Side result: S1_pilot is B4 + 600 more updates (= "B5"). It scores 0.561 vs value_function and 0.468 vs alpha_beta on fresh seeds. This is not paired with B4, because B4 was not evaluated on seeds 10000+. Unpaired, it is above B4's 0.517 on seeds 9000+, but those are different seeds.

### B6 (continuation from B5, seed 6, 600 updates), fresh seeds 11000+

`runs/rl/B6_shape/final.pt` sha256 `f8b3bcf8fcf783b9320edc4ad7a39b6363c6b8e64625cc00cb645c4c81a19b58`. Not frozen.

| Ckpt | Opponents | Win | 95% CI |
|---|---|---|---|
| B6 | 3 value_function (11000-11249) | 0.551 | [0.517, 0.584] |
| B5 | 3 value_function (11000-11249) | 0.556 | [0.524, 0.587] |
| B6 | 3 alpha_beta (11000-11124) | 0.466 | [0.418, 0.516] |
| B6 | 3 weighted_random | 1.000 | [1.000, 1.000] |
| bc | 3 alpha_beta / 3 weighted_random | 0.170 / 0.988 | — |

Paired B6 minus B5 vs 3 value_function: **−0.005 [−0.038, +0.027]** (250 seeds).

**B6 gate: PLATEAU.** Plain continuation from B5 stops. B5 stays the best checkpoint: 0.556 vs value_function on seeds 11000+, which reproduces its 0.561 from seeds 10000+.

**Red flag: restart dip.** Every `--init-from` continuation loses about 0.15 on the training eval and needs about 400 of its 600 updates to recover. Training eval (seeds 0-62):

| Run | upd 0 | upd 100 | upd 300 | upd 400 | upd 600 |
|---|---|---|---|---|---|
| B3 | 0.437 | 0.333 | 0.405 | 0.440 | 0.460 |
| B4 (R3_control) | 0.460 | 0.333 | 0.405 | 0.405 | 0.484 |
| B5 (S1_pilot) | 0.484 | 0.345 | 0.405 | 0.480 | 0.492 |
| B6 | 0.492 | 0.333 | 0.381 | 0.492 | 0.556 |

Likely cause: `--init-from` restarts the KL-to-BC coefficient (0.02, decaying 0.99 per update), the entropy schedule, and Adam state. kl_bc drops from about 5 to about 3 in the first few updates, pulling the policy back toward BC. Each continuation therefore gets only about 200 useful updates. This is untested; it is a hypothesis. (Confirmed by K0 below.)

### K0: restart-dip A/B, kl-bc-coef 0 (from B5, seed 6, 600 updates), fresh seeds 12000+

Same command as B6 except `--kl-bc-coef 0`; B6 is the matched control. Code at `6af3b22`. Log `runs/K0_overnight/stdout.log`. The job was paused (SIGSTOP) near update 590 and resumed; this has no effect on results.
- `runs/rl/K0_nokl/final.pt` file sha256 `e2cc8605ae6e47fb927d9aaf3e3b62ff0cd8e36af5cf903ffbada4fcd3117f66`.
- Training eval (seeds 0-62): 0.492 at update 0, 0.508 at 50, 0.540 at 100, 0.504-0.567 through 550. No dip (diagnostic min over 50-150 = 0.508 >= 0.45).

| Ckpt | Opponents | Win | 95% CI (clustered) |
|---|---|---|---|
| K0 | 3 value_function (12000-12249) | **0.558** | [0.524, 0.592] |
| B6 | 3 value_function (12000-12249) | 0.529 | [0.494, 0.563] |
| B5 | 3 value_function (12000-12249) | 0.520 | [0.489, 0.552] |
| K0 | 3 alpha_beta (12000-12124) | 0.478 | [0.430, 0.526] |
| B5 | 3 alpha_beta (12000-12124) | 0.454 | [0.406, 0.504] |
| K0 | 3 weighted_random | 0.994 | [0.986, 1.000] |
| B5 | 3 weighted_random | 0.996 | [0.990, 1.000] |
| bc | 3 alpha_beta / 3 weighted_random | 0.162 / 0.986 | — |

Paired vs 3 value_function, 250 seeds: K0 − B5 **+0.038 [+0.003, +0.074]**; K0 − B6 +0.029 [−0.005, +0.063].

**K0 gate: PASS (narrow).** The CI lower bound +0.003 is > 0, vs_ab 0.478 is >= 0.454 − 0.03, and vs_wr 0.994 is >= 0.95. Caveats: the lower bound is barely above 0, and K0 vs the matched control B6 is not significant. B5 scored 0.520 here, compared with 0.556-0.561 on earlier seed ranges, so part of the gap is seed noise. Action per spec: freeze K0 as B7, and use `--kl-bc-coef 0` for continuations.

### C1: second no-KL continuation (from B7, seed 7, 600 updates), fresh seeds 13000+

Same command as K0, but starting from B7 (`--init-from checkpoints/ppo_B7_600.pt --seed 7`). Log `runs/C1_overnight/stdout.log`.
- `runs/rl/C1_nokl/final.pt` file sha256 `95fee1c3dc96ee68a8a6a50d3b4f09834c21348c338c48d4e4b9ccab5b4f0929`.
- Training eval (seeds 0-62, not fresh): 0.599 at update 0, minimum 0.536, 0.631 at 600. No dip.

| Ckpt | Opponents | Win | 95% CI (clustered) |
|---|---|---|---|
| C1 | 3 value_function (13000-13249) | **0.596** | [0.563, 0.628] |
| B7 | 3 value_function (13000-13249) | 0.555 | [0.524, 0.585] |
| C1 | 3 alpha_beta (13000-13124) | 0.484 | [0.436, 0.532] |
| B7 | 3 alpha_beta (13000-13124) | 0.456 | [0.406, 0.506] |
| C1 | 3 weighted_random | 0.996 | [0.990, 1.000] |
| B7 | 3 weighted_random | 0.994 | [0.986, 1.000] |

Paired C1 − B7 vs 3 value_function, 250 seeds: **+0.041 [+0.008, +0.073]**.

**C1 gate: PASS.** The CI lower bound +0.008 is > 0, vs_ab 0.484 is >= 0.456 − 0.03, and vs_wr 0.996 is >= 0.95. B7 reproduced 0.555 here (0.558 on seeds 12000+). No-KL continuations keep paying. Action: freeze C1 as B8.

### L1: alpha_beta in the training league (from B7, seed 7, 600 updates, `--league-ab 0.2`), fresh seeds 14000+

Code at `7af26fc`. Same command as C1 plus `--league-ab 0.2`; C1 is the matched control. Rollouts ran about 3.1x slower than C1 (about 2.3 vs 7.2 games/s); the full 600 updates still fit overnight, so the run was not cut. Log `runs/L1_overnight/stdout.log`.
- `runs/rl/L1_ab/final.pt` file sha256 `200b3b7a79562e615b1352f68994265efa8462cee802e647670604557b47def0`.

| Ckpt | vs 3 alpha_beta (14000-14249) | vs 3 value_function (14000-14249) |
|---|---|---|
| L1 | **0.535** [0.501, 0.568] | **0.631** [0.598, 0.663] |
| C1 (B8) | 0.515 [0.481, 0.548] | 0.612 [0.578, 0.645] |
| B7 | 0.482 [0.449, 0.516] | 0.588 [0.554, 0.622] |

L1 vs 3 weighted_random (14000-14124): 0.998 [0.994, 1.000].

Paired, 250 seeds:

| Comparison | vs alpha_beta | vs value_function |
|---|---|---|
| L1 − B7 | **+0.053 [+0.020, +0.085]** | +0.043 [+0.008, +0.078] |
| L1 − C1 | +0.020 [−0.009, +0.050] | +0.019 [−0.012, +0.050] |

**L1 gate: PASS.** The vs_ab CI lower bound +0.020 is > 0, vs_vf 0.631 is >= 0.588 − 0.03, and vs_wr 0.998 is >= 0.95. Caveat: L1 − C1 is not significant on either opponent. Most of the gain over B7 comes from the extra 600 no-KL updates, not from alpha_beta. The opponent's own effect is about +0.02 and unproven, at about 3x the compute.

### L2: alpha_beta league continuation (from L1, seed 8, 600 updates, `--league-ab 0.2`), fresh seeds 15000+

The job was paused twice and the Mac slept during it; results are unaffected. Log `runs/L2_overnight/stdout.log`.
- `runs/rl/L2_ab/final.pt` file sha256 `f9ad1d597558f470260090afb980bba60338ffd15e02d9c35666175ea7b75716`.

| Ckpt | vs 3 alpha_beta (15000-15249) | vs 3 value_function (15000-15249) |
|---|---|---|
| L2 | 0.533 [0.501, 0.565] | 0.597 [0.564, 0.630] |
| L1 | 0.515 [0.483, 0.548] | 0.584 [0.550, 0.618] |

L2 vs 3 weighted_random (15000-15124): 0.998 [0.994, 1.000].

Paired L2 − L1, 250 seeds: vs alpha_beta +0.018 [−0.016, +0.052]; vs value_function +0.013 [−0.023, +0.049].

**L2 gate: NULL.** The vs_ab CI contains 0. Gains per 600-update round are shrinking (about +0.04 for C1 and L1, about +0.02 and not significant here). The agent is near a plateau at this model size and setup. Action per spec: stop plain continuations. The next lever is capacity or search. L1 stays the reference; L2 is a reasonable pick (point estimate higher, not significant).

### E1: LLM SFT (Qwen2.5-0.5B-Instruct + LoRA, imitate L2), fresh seeds 16000+

Code at `44363cc`. Log `runs/E1_overnight/stdout.log`, outputs `runs/llm/E1/`.
- Data: 4000 L2 games (seeds 500000-503999), 209,830 train and 10,936 valid examples. Prompt plus answer mean 714 tokens, max 1277, none truncated.
- SFT: 3000 iters, batch 4 (about 12k examples, about 6% of the data, under one epoch). Train loss 0.33, val loss 0.441 at the end.

| Metric | Value |
|---|---|
| Top-1 agreement with L2 (valid, 200 games, game-clustered) | 0.441 [0.414, 0.467] |
| Invalid outputs | 0.0% (54,001 decisions) |
| LLM vs 3 value_function (16000-16099) | **0.013** [0.003, 0.025], VP 3.21 |
| L2 vs 3 value_function (same seeds) | 0.605 [0.552, 0.657] |
| Paired LLM − L2 | −0.593 |
| LLM vs 3 weighted_random (16000-16049) | **0.315** [0.245, 0.385] |
| Prompt tokens per decision / sec per decision | 694 / 0.59 |

**E1 gate: FAIL.** Win 0.013 is below 0.25, and vs_wr 0.315 is below 0.90 (invalid 0%, so the format works). Copying 44% of L2's moves is not enough; the errors compound across about 50 decisions per game. Likely causes, in order: too little training (under 6% of the data seen), a 0.5B model, and a numbered-action interface where the model must map an index to a board location without spatial grounding.

### D0: dead-end road audit (each subject vs 3 value_function), fresh seeds 18000-18249

Code at `de969c3`, log `runs/D0_audit/stdout.log`, wall 9301 s (the spec guessed 10-15 min; value_function opponents are slow). Dead = post-setup road with no open settlement spot within one step of either end, no longest-road gain, no new port.

| Subject | Roads/game | Dead/game | Dead share | Win |
|---|---|---|---|---|
| L2 (`ppo_FINAL.pt`) | 4.78 [4.59, 4.98] | 0.33 [0.28, 0.39] | **0.069** [0.059, 0.080] (330/4781) | 0.621 |
| alpha_beta | 7.80 [7.59, 8.01] | 0.08 [0.06, 0.10] | 0.011 [0.008, 0.013] (82/7803) | 0.321 |
| value_function | 6.58 [6.38, 6.79] | 0.06 [0.03, 0.09] | 0.009 [0.005, 0.013] (56/6584) | 0.250 |

Paired L2 − alpha_beta dead share: **+0.059 [+0.048, +0.070]**. Of L2's 330 dead roads, 183 were paid with spare wood and brick and nothing else affordable, 29 were free (road building), and 118 were paid while a settlement, city or dev card was also affordable by resources.

**D0 gate: REAL.** L2's lower bound 0.059 is above alpha_beta's upper bound 0.013: L2 builds dead-end roads about 6 times as often as the scripted bots. Many look like card dumping (spare wood and brick), which may partly be 7-discard protection. A fix would be a reward or action-mask experiment with its own spec.
Caveat: the "blocks" column (dead road that lengthened an opponent's path to an open spot) read 0 for every agent because of a bug (the before-distance was computed with the edge already blocked). Fixed after the run; it is not part of the gate, and the run was not repeated.

### T1: player trading for L2 (each arm in slot 0 vs 3 value_function+resp), fresh seeds 17000-17249

Code at `19887ad`, log `runs/T1_eval/stdout.log`, outputs `runs/T1_eval/{A,B,C}`. lambda = 1.0 (spec default, not tuned), margin 0.01, at most 2 offers per L2 turn; the +resp bots trade among themselves in every arm (at most 1 offer per turn).

| Arm | L2 win | L2 trades/game | L2 offers/game | Offers accepted | Bot-bot trades/game |
|---|---|---|---|---|---|
| A `ppo_trade` (partner-aware) | **0.622** [0.590, 0.654] | 2.33 | 37.3 | 3.0% | 4.27 |
| B `ppo` (no trading) | 0.563 [0.530, 0.596] | 0 | 0 | - | 4.88 |
| C `ppo_trade_naive` (lambda 0) | 0.605 [0.574, 0.636] | 3.24 | 36.5 | 4.8% | 4.09 |

Paired A − B: **+0.059 [+0.033, +0.086]**. Paired A − C (secondary, no gate): +0.017 [−0.009, +0.043].

**T1 gate: PASS** (A − B lower bound > 0, 2.33 L2 trades per game ≥ 0.5). Notes: (1) without trading, L2 drops from about 0.60 (vs plain value_function, E1/L2 evals) to 0.563 because the bots now trade with each other; trading wins that back and more. (2) Partner awareness is not shown to matter yet (A − C CI contains 0). (3) L2's offers are mostly greedy: 97% are declined, so it makes about 2 offers every turn.

### T1b: fair offers (one-time tune of T1), fresh seeds 17250-17499

Code at `6b9953c`, log `runs/T1b_eval/stdout.log`. Same setup as T1 (slot 0 vs 3 value_function+resp). The tune was designed on test seeds 300560-300569 only.

| Arm | L2 win | L2 trades/game | L2 offers/game | Offers accepted |
|---|---|---|---|---|
| A `ppo_trade` (fair: 1:1/2:1 only, partner must gain) | **0.707** [0.677, 0.736] | 10.78 | 25.9 | 44.2% |
| B `ppo` (no trading) | 0.569 [0.537, 0.600] | 0 | 0 | - |
| G `ppo_trade_greedy` (T1 version) | 0.591 [0.557, 0.623] | 2.35 | 38.1 | 2.7% |

Paired A − B: **+0.138 [+0.106, +0.170]**. Paired A − G: **+0.116 [+0.082, +0.151]**.

**T1b gate: PASS.** Fair offers are accepted 16 times as often, execute 4.6 times as many trades, and win about 12 points more than the greedy version. Caveat: the +resp bots accept any trade that gives them a card their cheapest build needs for a spare card, so this measures trading against generous need-based partners; humans may accept less.

### VA1: voice teacher pre-gate attempt 1 (200 lines from 50 games, data seeds 520020-520069)

Branch `voice/va0-groundwork`, outputs `runs/VA1/pregate/`, details in docs/voice.md ("VA1 pre-gate results"). Prompt v1 (`TEACHER_SYSTEM` sha256 prefix `439fa8304aec3616`), temperature 0.9, top_p 0.95, at most 48 new tokens; the same 200 intents (at most 4 per game, both accent families) and the same validator for both teachers.

| Teacher | Validator pass (clustered 95% CI) | Refusals | Accent family (5-fold CV grouped by game) | Lines/s |
|---|---|---|---|---|
| Qwen2.5-7B-Instruct-4bit | **0.710** [0.655, 0.765] | 0.005 | 0.835 | 0.716 |
| Mistral-7B-Instruct-v0.3-4bit | **0.695** [0.625, 0.760] | 0.000 | 0.778 | 0.615 |

**VA1 pre-gate attempt 1: FAIL** for both (pass rate needs >= 0.85; refusals <= 0.05 and accent >= 0.75 pass). Not launched on these lines; PM decision 2026-12-10 02:45 pre-registered attempts 2-3 on fresh seeds 521850-521949 (trim step; Qwen with prompt v2, then Mistral; results in the next entry). Re-scored with the validator frozen before attempt 2 (fixes from the review of the VA1 diff; `validator.py` sha256 prefix `d6b666c4007af4b8`, prompt v2 `703ec7ca0057e36e`): Qwen 0.705, Mistral 0.690; no decision changes.

### VA1: voice teacher pre-gate attempt 2 (Qwen2.5-7B, prompt v2, trim; 200 lines from 50 games, seeds 521900-521949)

Code at `26ac242` (validator sha256 prefix `d6b666c4007af4b8`, prompt v2 `703ec7ca0057e36e`), outputs `runs/VA1/pregate2/`, details in docs/voice.md.

| Validator pass after trim (clustered 95% CI) | Refusals | Accent family (5-fold CV grouped by game) | Lines/s |
|---|---|---|---|
| **0.855** [0.805, 0.900] | 0.000 | 0.754 | 0.798 |

**VA1 pre-gate attempt 2: PASS**, marginal on the pass rate (CI includes values below 0.85) and on accent (0.754 vs 0.75). Without the trim the pass rate is 0.730 [0.665, 0.795] (ungated). The overnight run was launched with this teacher (`TARGET_INTENTS=8600`); attempt 3 was not run (521850-521899 unused).

### VA1: LLM voice student (Qwen2.5-0.5B-Instruct + LoRA), held-out seeds 522000-522249

Code at `26ac242`, log `runs/VA1_overnight/stdout.log`, outputs `runs/VA1/overnight/`, details in docs/voice.md ("VA1 results"). Teacher Qwen2.5-7B-Instruct-4bit (prompt v2, trim): 7,632 lines, 6,319 kept (0.828), games 520000-520859. Student LoRA rank 16, 16 layers, 1,425 iterations (2 epochs, batch 8), valid loss 1.572; adapter `adapters.safetensors` sha256 `615100c817442cd22558dd28555a806267063c1d0f3d2e3d6ce8d19ce439752e`. 2,000 held-out intents (8 per game), one raw attempt each, seed-clustered 95% CIs over 250 games.

| G1 validity | G2 unsupported | G3 accent (teacher) | G3 tone (teacher) | G4 distinct-2 (teacher) | G5 p95 / p50 | G6 blocklist |
|---|---|---|---|---|---|---|
| **0.920** [0.908, 0.932] | 0.040 [0.031, 0.049] | 0.903 [0.890, 0.916] (0.879) | 0.481 [0.459, 0.504] (0.502) | 0.409 (0.507) | 0.533 s / 0.393 s | 0.002 [0.001, 0.004] |

**VA1: FAIL** on G1 (needs CI lo >= 0.95); G2-G6 PASS. Templates stay the default voice; the LLM voice is opt-in (`CATAN_VOICE=llm`). Ungated: would-be fallback rate 0.080; post hoc serving-side trim 0.946. The pre-registered retry range 522250-522499 and 522500-522749 are unused.

### VA2: natural table talk (templates), test seeds 300900-300949

Branch `voice/va0-groundwork`, details in docs/voice.md ("VA2 implementation notes", Status, Deviations). 50 simulated games (three L2 bots, scripted human, template backend), with the PM's soft cap (28 unprompted bot lines, i.e. event lines and exchanges, then only game over and fights between the human and the speaking bot; replies and nudges never count, PM decision 2026-12-11 13:50, and the gate games have none).

| Lines per game: mean (min-max) | Over 30 | Exchanges per game | Repeats (lines, sentences, templates) | Regional words | Two in a line | Swearing | Strong | Tone tags |
|---|---|---|---|---|---|---|---|---|
| **22.2** (11-31) | 2 | 1-5 | 0, 0, 0 | 0.072 | 0 | 0.026 | 0.008 | 0 |

Accents over 10,000 games (test-only voice streams): every accent within 0.02 of the PDF (0.30 / 0.10 / 0.10 / 0.50); 100% of games with both families and 3 different tones. Before the cap (same seeds, earlier code): 23.0 (11-48). Swear rates are from the corrected counter (the first count missed "for fuck's sake": 0.022 and 0.004 reported, 0.025 and 0.008 in fact).

Reply model (each behind the real app on the M4, 100 messages; choice rule written before run 1):

| Run | Qwen2.5-3B-Instruct-4bit pass / p95 | Qwen3-4B-Instruct-2507-4bit | Qwen2.5-7B-Instruct-4bit |
|---|---|---|---|
| 1 (first prompt, game 300970+) | 0.95 / 0.98 s | 0.63 / 1.23 s | 0.91 / 1.99 s |
| 2 (prompt fix, same messages and games) | 0.93 / 0.90 s | 0.56 / 1.26 s | 0.91 / 1.99 s |
| Confirmation (shipped prompt, 100 fresh messages, game 300973) | **0.92 / 0.94 s** | not run | not run |

**VA2 gates: PASS** (mean in [15, 25], 1-6 exchanges, 0 repeats, markers <= 0.12 with no doubles, swearing <= 0.05 and strong <= 0.01, accents, leak, no-regress, determinism). Reply model: Qwen2.5-3B (validator pass >= 0.90 and p95 <= 2.0 s in every run, highest pass among the qualifiers); the pre-registered confirmation PASSED. Live smoke (20 messages including 5 injections): all valid, 0 meta or refusal, 0 leaks, p95 0.83 s. Strong swearing sits near its limit (0.008 vs 0.01). **Yash's play-test (2026-12-11 14:50): PASS** ("I like the messages tbh"; amount, regional words, swearing, the reply model and nudge timing all kept as they are). One change from it: model replies are served in lowercase texting style (PM decision 14:52), which never changes what the validator passes. Soft cap counts unprompted lines only (PM decision 13:50; the gate games have no replies or nudges, so the numbers above stand).


### VA3: LLM voice student v3 (Qwen2.5-0.5B-Instruct + LoRA), held-out seeds 524000-524249

Teacher pre-gates (200 lines from 50 games each, same thresholds every attempt): attempt 1 (523900-523999) no qualifier (Qwen2.5-7B swearing 0.055 vs 0.05; Qwen3.5-9B too slow at 0.10 kept lines/s; gemma-3-12b out of Metal memory); attempt 2 (524500-524599, prompt v3.1) Qwen2.5-7B swearing 0.115, FAIL; attempt 3 (524600-524699, prompt v3.2, swear-free teacher) Qwen2.5-7B pass 0.985 [0.965, 1.0], swearing 0, 0.62 kept lines/s, PASS. Details in docs/voice.md.

Overnight run at `7296947`: teacher 4,191 kept lines from data games in 523000-523899 (3.0 h cap); student adapter iteration 600, sha256 `121319cb4b75e95934b20ffafbf30b96ec7857a1ea86c6e1b26511c5f6f4a6af`. 2,000 held-out intents (8 per game), one raw attempt each, seed-clustered 95% CIs over 250 games.

| G1 validity | G2 unsupported | G3 markers / swearing / tags | G4 repeats / distinct-2 ratio | G5 p95 | G6 blocklist | G7 |
|---|---|---|---|---|---|---|
| 0.957 [0.947, 0.965] | 0.035 [0.027, 0.044] | 0.0005 / 0.0025 / **1 line** | 0 / **0.64** (0.358 vs 0.563) | 0.40 s | 0.0005 [0, 0.0015] | 3 of 30 (template 6, neither 21): **FAIL** |

**VA3: FAIL (G1-G6 and G7).** G1-G6 FAIL (G3 by one tone-tag line, G4 variety; G1 AMBIGUOUS); G2, G5, G6 PASS. G7 (Yash's blind preference, 2026-12-12; needs >= 18 of 30): student 3, template 6, neither 21. Pre-registered action: templates stay the default and VA3 is closed; next is Spec VA4 (PM to write), from his freeform answers. The retry confirmation range 524250-524499 is unused.


### VA4: table politics grounded in the playing model (templates), test seeds 301000-301049

Branch `voice/va0-groundwork`, details in docs/voice.md ("VA4 tuning and gate definitions", Status, Deviations). 50 simulated games (three L2 bots, scripted human, template backend, no human chat); quiet mode replays the same moves live in quiet mode. Tuned on 301050-301099 only; definitions recorded before the first gate run.

| Lines per game: mean (min-max) | Quiet mode | Politics (games reaching 7+ VP) | Near-win lines | Swearing / strong | None-profile swears / strong outside heated | Playful (max a game) | Bluff rate vs index (301 statements) | Wrong threat lines |
|---|---|---|---|---|---|---|---|---|
| **23.8** (13-29) | **2.3** a game (max 4) | **0.96** (48 of 50) | **0** | 0.067 / 0.024 | 0 / 0 | 7 (1) | 0.306 vs 0.277 (worst seat gap 0.069; worst per game 0.91 < 1) | 0 |

Final run (3 of 3, after the reviewer's round-1 fix that makes each bot's talk depend only on its own signals; thresholds untouched). Also: 0 repeats (lines, sentences, templates), 1-5 exchanges a game, regional words 0.110 with none doubled, 0 tone tags, soft cap respected (at most 30 unprompted lines a game). Truth tests per condition pass on the served lines (discard, "finally some X" after 8+ rolls, the roll plea's drought and number, apology rank, kingmaker below 0.05 with the leader at 8+, gang-up events, deflections, robbed or blocked while someone else leads). Leak (per bot), no-regress (off, full, quiet, chat spam, nudges on 300820-300829) and hash-seed determinism pass.

**VA4 gates: PASS** (amount, quiet, politics, near win, swearing, truth, bluff fit, leak, no-regress, determinism). Full suite 528 passed, Playwright 21 of 21, `reviewer` APPROVE (round 2). Pending: Yash's play-test of full and quiet mode. PM review 2026-12-12: accepted; robber pleas and deflections now count as heated moments (Yash's own line back in the salty plea pool). The swearing and amount gates were rerun with thresholds unchanged and gave identical numbers.

### VA5: chat to trades (typed offers), test seeds 301100-301199

Branch `voice/va0-groundwork`, details in docs/voice.md ("VA5 labelled set and gate protocol", Status, Deviations). Parser: the labelled set (224 messages, written and committed before any parser code), held-out half scored once on the frozen parser (`trade_parse.py` sha256 `4f65a780...`), served pipeline = rules + `Qwen2.5-3B-Instruct-4bit`; the post-gate vetoes of review rounds 1-3 (shipped `90f6dc7c...`; PM-accepted 2026-12-12) give identical results on all 224 messages. Truth: gate run 2 on 12 fresh simulated games 301120-301131 (three L2 bots on 8 seeds, L2 + value_function + weighted_random on 4), a scripted human typing an offer on 60% of its turns; every stated reason checked against ground truth read from the engine at the bot's decision.

| Parser clear exact (held-out) | False offers (held-out) | Hard (reported) | Trades without confirmation | Moves vs no parser | Answers agree with the decision | Stated reasons false | Reason bluffs vs index | Leak probes |
|---|---|---|---|---|---|---|---|---|
| **65 / 65** (gate >= 0.95) | **0 / 30** (gate <= 0.02) | 16 / 17 (rules only 15 / 17) | **0** (API + Playwright) | identical (4 seeds x 4 modes) | **324 / 324** (74 accept, 250 reject) | **0** of 266 | 0.293 vs 0.302 (229 statements) | 24 identical |

Gate run 1 (dev seeds 301100-301111): FAIL on stated reasons. 8 of 17 "helps you more" lines were false, and the truth test only re-checked the code's own condition (found by the `reviewer`; fixed before gate run 2). **VA5 gates: PASS** (gate run 2). Full suite 584 passed, Playwright 22 of 22, `reviewer` APPROVE (rounds 2 and 3; round 1 CHANGES REQUESTED, fixed). Pending: Yash tries typed offers in his play-test.

### VA5c: natural chat flow (Playwright gates and timing), test seeds 301400-301499

Branch `voice/chat-flow`, details in docs/voice.md (Spec VA5c and its sections). Frontend only: the chat endpoint is unchanged.

- **Cause of the pause** (reply model on, `scripts/va5c_chat_timing.py`, 48 sends in 2 L2 games, seeds 301405-301406): the request took p50 0.335 s, p95 0.729 s, max 0.902 s; the model was 98.4% of it, and 41 of 47 rewrites were thrown away. The old frontend drew nothing until the answer, then your line and every reply in the same moment.

| Gate (Playwright, `PW_PORT=8902`) | Measured (record run: the declared full rerun, load average about 18.5-19.5) | Verdict |
|---|---|---|
| Your line within 150 ms of Send, answer delayed 1.5 s; typing indicator shows | 3 ms; "..." at 3 ms | **PASS** |
| Replies after your line, in order, at least 500 ms apart | 1.53 s and 4.67 s (delayed); 0.88 s and 3.98 s (normal); 0.99 s and 2.73 s (muted); two muted replies to two messages 603 ms apart | **PASS** |
| No duplicates after the merge or a reload | 7, 10 and 9 lines, all distinct, the same after reload; mid-send payloads and a new game's old answer added nothing | **PASS** |
| 429, 400, network failure | kept + "slow down" + retry; removed + notice; "not sent" + retry, sent once; a lost answer adopted, not resent | **PASS** |
| Quiet mode and mute unchanged; event-line bubbles still play | existing quiet, mute and greeting tests pass; replies go before queued event lines | **PASS** |
| All Playwright and Python tests green; reviewer APPROVE | Playwright record run 28 of 28, all first try (declared before it ran). The first full run (load 23-26) stays on record: 27 of 28, U3 failed all 4 tries (interleaved under similar load, 16-26: base frontend 2 of 4, this branch 3 of 4). Python 670 passed. APPROVE (round 4) on the condition of green full runs at normal load; with no quiet machine today, round 6 accepted one declared rerun instead; round 7 APPROVE | **PASS** |

- **Timing trace** (reply model on, L2 game seed 301410, paired before/after; fresh seed 301411): on your turn your line showed 316-755 ms after Enter before, 2-23 ms after; replies arrived in the same millisecond as your line before, one by one after (a 3-line exchange at 1.1, 4.5 and 7.5 s). The after-runs ran at load average 18-25 (answers on your turn 0.87-0.99 s after Enter).
- **Play-test** (PM, 2026-12-13 23:32): Yash play-tested the merged branch (5482ba0) on 2026-12-13, 23:06-23:29 (game f938df57aebd8d74; deals on, voices off): 'solid game honestly, i liked it way more than before great progress'. Play-test: PASS for VA5c and VA6 (with VA5d's hardening in). In that game: 5 bot-to-bot extortion offers (2 accepted, 3 refused), none aimed at Yash; he typed 2 messages and no deals, so the human side of VA6 (his typed deals, threats aimed at him) is not play-tested yet.

### VA5d: chat fuzz and hardening, test seeds 301300-301399

Branch `voice/chat-fuzz`, details in docs/voice.md (Spec VA5d: protocol, results, bug log, deviations). The corpus: 536 messages in 17 categories (`catan_rl/voice/labels/chat_fuzz.jsonl`, sha256 `85cf3ec4...`, written and recorded before any run; since the PM's decision of 2026-12-13 20:50, `77fa8f8b...`: the 7 rows VA6 reads as gift requests carry VA6's gift labels), 213 of them labelled. Every message is sent through the real Flask app in every game state (opening, before rolling, mid-game on your turn and a bot's, robber, a bot's offer open, someone at 8+, game over, quiet mode, after a restart), each to the same chat, plus a sequential pass (all 536 in one game), a rapid-fire pass and an API fuzz pass. Leak probes redeal everyone else's hidden cards for every responder (on the final code, a fresh redeal per probe). Templates only unless stated.

| Run | Sends | 5xx | Leaks (probes) | Drafts from non-offers | Invalid lines | Status mismatches | Silent | Labelled (213) |
|---|---|---|---|---|---|---|---|---|
| First run, before the fixes (dev 301300-301303) | 21,996 | 4 | 0 (19,637) | 533 | 0 | 1,046 | 399 | 0.620 |
| Pre-review code: dev / first confirmation 301320-301323 | 21,996 / 24,140 | 0 / 0 | 0 (20,482) / 0 (22,776) | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0.920 / 0.920 |
| **Final code, dev 301300-301303** | 21,996 | **0** | **0** (20,446) | **0** | **0** | **0** | **0** | **0.911** |
| **Final code, second confirmation 301324-301327 (fresh)** | 21,460 | **0** | **0** (19,923) | **0** | **0** | **0** | **0** | **0.911** |
| Deals on (PM decision 2026-12-13 20:50), dev 301300-301303: the seeds the gift labels and the gift answers' word rule were written from, so not a confirmation (`integration_5_on`) | 21,460 | 0 | 0 (19,836) | 0 | 0 | 0 | 0 | 0.911 |
| **Fresh confirmation 301328-301331, deals off / on** (`confirm3`, run once) | 21,996 / 21,996 | **0** / **0** | **0** (20,568) / **0** (20,479) | **0** / **0** | **0** / **0** | **0** / **0** | **0** / **0** | **0.911** / **0.911** |

With deals on (PM, 2026-12-13 22:42) the Playwright fuzz pass ran once too (`PW_DEALS=on`): 3 of 3 tests, every accepted markup, injection and Unicode case rendered as text, 0 XSS. None of those cases is a deal or a gift request, so no counter hint came from them; the counter hint in the UI is covered by `va6.spec.ts`.

The labelled subset is the set the fixes were made from, so its 0.911 flatters the reading. Not gated, reported: a fresh labelled set of 100 messages written after the fixes first froze: 0.800 on the pre-review code, **0.780** on the final code (below 0.90). After reviewer rounds 2 and 3 (five more fixes, none of which changes how a corpus message reads) the dev run, the second confirmation and the fresh scoring were rerun on the same seeds: identical send for send, so the final-code rows above are the commit's numbers. With the reply model on (108 injection, markup and hidden-information messages, 4 dev seeds): 0 findings; 41 of 449 lines rephrased by the model. Two planted leaks (stances read from other players' hidden cards, one in the session's signals and one in the signal source) are each caught in 18 of 20 states (not in the two openings, where nobody holds cards); the clean code gives 0 leak findings in 1,100 probes. No-regress on the final code: VA5 held-out (served) clear 65/65, false offers 0/30; VA5b held-out (served) act 103/105, targets 45/47, traps 30/31, as recorded. Full suite 800 passed, 6 xfailed (the known reading misses); Playwright all specs 25 of 25 first try (`PW_PORT=8901`), with 0 XSS in the 178 corpus messages typed into the real chat input; `reviewer` APPROVE (round 4).

Since the PM's decision of 2026-12-13 20:50 the gate runs in both VA6 deals modes, off (as recorded above) and on (as Yash plays), and both must pass (`scripts/va5d_fuzz.py` runs both by default). First run, the dev seeds 301300-301303 (`runs/VA5d/integration_5_{off,on}`): every gate PASS in both modes, 0 findings, 0 leaks (20,446 and 19,836 probes), labelled 0.911 in both. These are the seeds the gift labels and the gift answers' word rule were written from, so the deals-on pass is expected by design, not a confirmation.

**Play-test** (PM, 2026-12-13 23:32): Yash play-tested the merged branch (5482ba0) on 2026-12-13, 23:06-23:29 (game f938df57aebd8d74; deals on, voices off): 'solid game honestly, i liked it way more than before great progress'. Play-test: PASS for VA5c and VA6 (with VA5d's hardening in). In that game: 5 bot-to-bot extortion offers (2 accepted, 3 refused), none aimed at Yash; he typed 2 messages and no deals, so the human side of VA6 (his typed deals, threats aimed at him) is not play-tested yet.

### VA6: deals and extortion (branch `voice/deals`), parser gate and the win-rate eval

Details in docs/voice.md (Spec VA6 and its subsections). Parser: the labelled deal set (120 messages, sha256 `f3eb8169...`, committed before any parser code as `4c8be7d`), held-out half scored once on the frozen rules-only parser (`catan_rl/deals/parse.py` sha256 `175f4177...`; `runs/VA6/parser_heldout.json`).

| Held-out deals joint-exact | False deals (non-deals) | Gift requests read | Breaker draw (2,400 draws) |
|---|---|---|---|
| **42 / 44** (0.955; gate >= 0.90) | **0 / 18** (gate 0) | 5 / 5 (reported) | 0.146 flagged vs 0.149 = mean index x 0.5 (gate within 0.05) |

**Parser gate: PASS.** Win-rate eval: PASS (below; pre-registered in docs/voice.md, "VA6 gate definitions").

Known parser misses outside the labelled set (PM, 2026-12-13 22:42; reported, not gated): VA5d corpus f445, f452 and f459, gift requests by VA6's labelling rules that the deal parser doesn't read; they take the normal chat path.

**Play-test** (PM, 2026-12-13 23:32): Yash play-tested the merged branch (5482ba0) on 2026-12-13, 23:06-23:29 (game f938df57aebd8d74; deals on, voices off): 'solid game honestly, i liked it way more than before great progress'. Play-test: PASS for VA5c and VA6 (with VA5d's hardening in). In that game: 5 bot-to-bot extortion offers (2 accepted, 3 refused), none aimed at Yash; he typed 2 messages and no deals, so the human side of VA6 (his typed deals, threats aimed at him) is not play-tested yet.

Trigger change before the pilot (PM decision 2, 2026-12-13 16:55; outcome-blind): only credible threats (c >= 0.5), at most 2 extortion offers per bot per game, at least 4 of its own turns apart; delta and tau stay 0.02; the win-rate gate and its thresholds unchanged. Exposure smoke on the functional-smoke seeds 301500-301519, deal counts only (no winner read: arm A's results saved blinded, the web games never look at one): `scripts/va6_smoke.py --seeds 301500-301519 --workers 4 --out runs/VA6_smoke` (`runs/VA6_smoke/summary.json`, `stdout.log`), run on the trigger code of this commit.

| Lineup (seeds 301500-301519) | Games | Extortion offers | Accepted | Executed promise deals | Follow-throughs | Bluffs | Broken | Masked executed, empty states |
|---|---|---|---|---|---|---|---|---|
| Eval: L2 (`ppo_deal`) vs 3 `value_function+resp`, x 4 rotations, per game | 80 | 1.94 | 0.68 (35%) | **0.68** (floor 0.15) | 0.56 | 0.68 | 0.03 | 0, 0 |
| Web: 3 L2 + scripted human (`human_step`), per game | 20 | 5.7 (**1.9 per bot**, floor 0.5; at most 2 per bot), 0.25 aimed at the human | 0.30 | 0.30 | 2.8 | 2.45 | 0 | 0, 0 |

Both floors met: on to the commit, the pilot and the eval as pre-registered. Before the change (the 16:27 pre-registration code) the smokes showed about 7-8 offers per bot per game.

#### VA6 win-rate eval: L2 with deals vs L2 without, each in slot 0 vs 3 value_function+resp, fresh seeds 19000-19499

Code at `46d2ad0` (clean tree; engine fork `4732786`, clean; checkpoint `ppo_FINAL.pt` sha256 `f9ad1d59...`, in full in `runs/VA6_eval/run/summary.json`). One run, no tune. Seed x 4 cyclic rotations, paired seeds, seed-clustered bootstrap (10,000 resamples).
- Pilot (test seeds 301520-301559, 40 seeds x 4 rotations x 2 arms, rerun after the trigger change; results saved without outcomes; `NOTIFY_QUIET=1 scripts/notify_run.sh VA6_pilot -- env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv-rl/bin/python -m catan_rl.deals.eval --pilot --seeds 301520-301559 --workers 4 --out runs/VA6_pilot/run`, log `runs/VA6_pilot/stdout.log`): exposure VALID (1.96 extortion offers, 0.64 executed promise deals per game), paired per-seed SD 0.166, projected CI half-width 0.0145 at 500 seeds (cut 0.03), so 500 seeds. 1.9 s (A) and 1.5 s (B) per game on 4 workers at load 16-19.
- Eval: `NOTIFY_QUIET=1 scripts/notify_run.sh VA6_eval -- env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv-rl/bin/python -m catan_rl.deals.eval --seeds 19000-19499 --workers 4 --out runs/VA6_eval/run` (4 workers: load 13-19 from other chats), 18:12-18:33, log `runs/VA6_eval/stdout.log`. Arm A first; exposure from its deal counts before any win rate.

| Arm | L2 win | Extortion offers/game | Accepted | Executed promise deals/game | Follow-throughs/game | Bluffs/game | Promises broken/game |
|---|---|---|---|---|---|---|---|
| A `ppo_deal` (deals on) | **0.7195** [0.6975, 0.7400] | 1.90 | 30.3% (1,154 of 3,805) | 0.577 | 0.571 | 0.735 | 0.0275 (all 55 planned, 0 forced) |
| B `ppo_trade` (deals off: T1b) | 0.6940 [0.6735, 0.7150] | 0 | - | 0 | 0 | 0 | 0 |

Exposure (arm A, computed first): 1.90 offers and 0.577 executed promise deals per game (floors 0.3 and 0.1): VALID. Paired A − B: **+0.0255 [+0.0085, +0.0425]** over 500 seeds; the gate needs the lower bound >= -0.04. Masked actions executed 0, empty-action states 0, crashes 0, truncated games 0. Promises kept 0.54 per game; the breaker draw flagged 161 of 1,154 promises (L2 is the promiser of its own extortions).

**VA6 win-rate gate: PASS** (`analyst` verdict, recomputed from the raw results: same numbers, same CI with a second bootstrap seed). The gate is non-inferiority: deals cost L2 at most 4 points against these bots. The CI also excludes 0 (+2.55 points), but that was not the question asked. Split after the fact (descriptive only): games with an executed deal carry +0.0215 [+0.0065, +0.0360] of it, games where every offer was refused +0.0040 [-0.0050, +0.0125], so the gain is mostly the lopsided 2-for-1 trades the `+resp` bots take when threatened (the run files don't record which of their accept rules fired). Humans may refuse more, so the gain need not carry over to Yash's games. Action (the spec's): deals on in the web app (docs/voice.md, VA6 status).

Supplemental (ungated except 0 crashes and 0 empty-action states): 4 L2 seats with deals on, test seeds 301580-301599, one rotation each (`python -m catan_rl.deals.eval --lineup4 --seeds 301580-301599 --workers 4 --out runs/VA6_l2x4/run`): 20 games, 0 crashes, 0 empty-action states, 0 masked actions executed. Per game: 7.1 extortion offers (1.65 to 1.9 per bot), 0.9 executed promise deals, 2.85 follow-throughs, 3.15 bluffs, 0.2 broken promises; between 5% and 22% of each bot's extortions were accepted (18 of 142 pooled).

### VA6b: threats that mean something (branch `voice/deals-b`), the win-rate eval

Details in docs/voice.md (Spec VA6b and its subsections; the gate and its commands were recorded there before any run). L2 with VA6b's deal rules (arm A, `ppo_dealb`) vs L2 without deals (arm B, `ppo_trade`), each in slot 0 vs 3 `value_function+resp`, seeds 19500-19999 x 4 rotations, paired, seed-clustered bootstrap; arm C (`ppo_deal`, VA6's rules) on the same seeds for an information-only comparison. Exposure first, from arm A only: at least 0.2 extortion offers, 0.05 executed deals and 0.05 carried-out threats per game. PASS if the paired A - B lower bound >= -0.04. Pilot on test seeds 301945-301964 first. The deal book's stats gained VA6b's keys (threats by kind, refused, carried out, missed, cut short, unpaid); under VA6's rules they are all 0, so a rerun of VA6's eval writes extra zero columns and its recorded numbers are unchanged.

#### VA6b win-rate eval: L2 with VA6b's deal rules vs L2 without deals, each in slot 0 vs 3 value_function+resp, fresh seeds 19500-19999

Code at `a4ed24f` (uncommitted at launch: docs only, the pilot's notes and the PM's review text; engine fork `4732786`, clean; checkpoint `ppo_FINAL.pt` sha256 `f9ad1d59...`, in full in `runs/VA6b_eval/run/summary.json`). One run, no tune. Seed x 4 cyclic rotations, paired seeds, seed-clustered bootstrap (10,000 resamples).
- Pilot (test seeds 301945-301964, 20 seeds x 4 rotations x arms A and B; outcomes not kept; `NOTIFY_QUIET=1 scripts/notify_run.sh VA6b_pilot -- env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv-rl/bin/python -m catan_rl.deals.eval6b --pilot --seeds 301945-301964 --workers 4 --out runs/VA6b_pilot/run`, log `runs/VA6b_pilot/stdout.log`): exposure VALID (1.61 offers, 0.525 executed deals, 1.09 carried-out threats per game), paired per-seed SD 0.122, so a projected half-width of 0.011 at 500 seeds; the eval's SD came out at 0.231 (half-width 0.020): a 20-seed SD is a noisy guide (most per-seed differences are 0), and here it was half the eval's (the spec fixed 500 seeds, so nothing depended on it). 0.6 s per game per worker.
- Eval: `NOTIFY_QUIET=1 scripts/notify_run.sh VA6b_eval -- env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv-rl/bin/python -m catan_rl.deals.eval6b --seeds 19500-19999 --workers 4 --out runs/VA6b_eval/run` (4 workers; load 2.4 at launch, up to 16 from the integrator's checks and the VA9 pilot), 09:36-10:00 by this Mac's clock (arms A 391 s, B 341 s, C 420 s), log `runs/VA6b_eval/stdout.log`. Arm A first; exposure from its deal counts before any win rate.

| Arm | L2 win | Threats/game (at its 7, knight, block) | Accepted | Executed deals/game | Refused threats carried out/game | Lapsed threats/game | Promises broken/game |
|---|---|---|---|---|---|---|---|
| A `ppo_dealb` (VA6b rules) | **0.7150** [0.6935, 0.7365] | 1.681 (1.0465, 0.4345, 0.200) | 31.6% (1,061 of 3,362) | 0.5305 | 1.1505 (all 2,301 refused; 0 missed, 0 cut short) | 0 | 0.045 (all 90 planned, 0 forced) |
| B `ppo_trade` (deals off: T1b) | 0.7155 [0.6940, 0.7365] | 0 | - | 0 | 0 | 0 | 0 |
| C `ppo_deal` (VA6 rules; information only) | 0.7380 [0.7170, 0.7580] | 1.9215 (VA6: on public odds) | 31.4% (1,205 of 3,843) | 0.6025 | 0.5615 (VA6: only when within 0.02 of its best move) | 0.7315 (bluffs) | 0.0365 (all 73 planned, 0 forced) |

Exposure (arm A, computed first): 1.681 offers, 0.5305 executed deals and 1.1505 carried-out threats per game (floors 0.2, 0.05, 0.05): VALID. Paired A - B: **-0.0005 [-0.0210, +0.0200]** over 500 seeds (per-seed SD 0.231; A ahead on 136 seeds, level on 234, behind on 130); the gate needs the lower bound >= -0.04. Masked actions executed 0, empty-action states 0, unpaid deals 0, crashes 0, truncated games 0; every accepted deal executed; promises kept 922, 49 still running at the game's end.

**VA6b win-rate gate: PASS** (`analyst` verdict, recomputed from the raw results: same numbers, same CI with a second bootstrap seed). The gate is non-inferiority: VA6b's rules cost L2 less than 4 points against these bots. No change was measured (the CI is about 2 points either side of 0), so this is not evidence of a gain. Action (pre-registered): VA6b's rules are the web server's default for new games (`app.SERVER_DEAL_RULES` = "va6b"; saved games keep theirs).

Information only (paired, 500 seeds, not gated): A - C -0.0230 [-0.0445, -0.0010]; C - B +0.0225 [+0.0055, +0.0400], which replicates VA6's +0.0255 [+0.0085, +0.0425] on fresh seeds. So moving the web app from VA6's rules to VA6b's costs L2 about 2 points against scripted bots (CI 0.1 to 4.5 points). Post hoc, descriptive (`analyst`): VA6b makes fewer threats (1.68 vs 1.92 per game) and fewer deals (0.53 vs 0.60), and a refused threat now costs a move (1.15 punishments per game) where a VA6 bluff cost nothing (0.73 lapsed threats per game); the gap is largest in the 687 games where both of L2's threats were refused (A - C -0.045 [-0.083, -0.007], seed-clustered over the slice's 395 seeds), a slice that depends on how A's own game went, so a pattern, not a cause. The opponents (`value_function+resp`) see hidden cards, never threaten, and answer threats by a card rule with credibility 1: nothing here says how Yash answers threats.

Odd game (not a gate issue): arm A, seed 19644 rotation 3 credits BLUE with the win at 10 VP while ORANGE has 11. Replayed (deterministic: the same 554 actions): all four players had 9; BLUE's settlement on its own turn cut RED's longest road, which went to ORANGE (9 to 11) as BLUE reached 10. The engine credits the last seat in turn order with 10 or more, which here matches Catan's rule that only the player on turn wins. L2 (WHITE, 9) lost either way, and no deal-layer action was involved.

### VA8: real voices with a local TTS model (Kokoro-82M), test seeds 301600-301699

Branch `voice/tts`, details in docs/voice.md (Spec VA8, its gate definitions with amendments 1 and 2, results, deviations). Engine: Kokoro-82M through the `kokoro` package (PyTorch, CPU) on the M4, which four other dev chats were using at the same time; every number comes with its load average. Latency lines: the first 200 bot lines of simulated L2 games 301640-301649; prefetch: 3 full games 301660-301662 at the browser's pace with the reply model loaded.

| Latency p95, 200 lines (idle app) | Latency p95, prefetch games' lines (defined load) | Prefetch: busy-queue lines ready | Prefetch: idle-queue lines' wait p95 | Women / family match / 3 voices (10,000 games) | Glow minus audio | No-regress | Audio |
|---|---|---|---|---|---|---|---|
| **0.786 s** (gate 0.8; p50 0.475; load 3.3 -> 5.5, 1-min) | **1.98 s** (gate 0.8; p50 0.88; 78 lines; load 4.2 -> 8.7, 1-min; 11.7 5-min at the end) | **0.60** (15 of 25; gate 0.95) | **2.01 s** (gate 0.8; 53 lines) | 0.4994 / 1.0 / 1.0 | 150-156 ms (gate +-300) | identical (fake engine 8 games, Kokoro 2) | 24 kHz, 0 clipped, loudness spread 0.21 dB |

**VA8 phase 1: voices, speech text, endpoint, `va8.spec.ts` (Playwright) and no-regress PASS; latency PASS only at idle app load; latency under the defined load and prefetch FAIL.** Full Python suite 768 passed; Playwright as shipped (server without voices) 25 passed and 1 flaky, U3 green and at parity with base 342bac5 in a pre-registered interleaved check (5 of 6 each); with the server's voices U3 fails (0 of 4: a race with the board's first software-WebGL render that the voices tip; docs/voice.md, VA8 results and deviations). Reviewer: APPROVE (round 6). Pre-registered action taken: TTS ships off by default (`CATAN_TTS=kokoro` turns it on). The machine was busy (other chats' Playwright runs), but the deciding p95s were over 0.8 s even in the quietest third of the prefetch run (1.87 s), so load doesn't explain it all; a quiet-machine rerun is the PM's call and would need its own rule first. Phase 2 (more accents): research table and sample pack in docs/voice.md, `runs/VA8/samples/index.html`.

**VA8 phase 1b** (after the PM review of 19:15; docs/voice.md, "VA8 phase 1b").

U3 with its first-render wait (test-only), U3 alone, no retries, voices off and on alternating, two batches: off 11 of 12 (the failure at the setup-modal step, before the new wait), on 12 of 12 (load 9-16).

GPU engines for the same Kokoro voices: the 200 latency lines through each engine's TTS service (no app, no reply model), interleaved in blocks of 20, one run 19:22-19:34 (`runs/VA8/bench_192203/`), choice rule recorded first. 1-minute load 12.3 at the start, 10.1-17.8 at the block ends, 12.9 at the end:

| Engine | p50 | p95 | max | over 0.8 s |
|---|---|---|---|---|
| **`kokoro-sidecar`** (MLX in its own process; kept, opt-in) | **0.62 s** | **1.85 s** | 9.85 s | 74 of 200 |
| `kokoro-mps` (PyTorch MPS in the server; not kept) | 0.76 s | 2.41 s | 16.1 s | 84 of 200 |
| `kokoro` (CPU, reference) | 1.01 s | 2.50 s | 12.0 s | 155 of 200 |

Not a gate: the integrator runs the VA8 latency and prefetch gates on the merged branch at load under 3, `kokoro-sidecar` first (PM decision, 19:15).

Accent tour: `runs/VA8/samples/accent_tour.mp3` (20 voices, 89.9 s, lines within 0.27 dB of each other) and `accent_tour.txt`.

**VA8 default decision rerun (2026-12-15, integrator; pre-registered by the PM on 2026-12-13, run on d7a4a0a with every MLX process capped, accent set v2, the reply model loaded, games with deals on and VA6's rules):** kokoro-sidecar passes all three gates on the first try. Latency under the defined load (every line of prefetch games 301660-301662): synthesis p95 **0.383 s** (110 lines; Kokoro 0.383, Piper 0.152, MeloTTS 0.589 on 10 lines; max 0.775; gate 0.8). Queued lines ready **46 of 47** (0.979; gate 0.95). Lone lines' wait p95 **0.390 s** (63 lines; gate 0.8). The 200 v2 lines at idle app load: p95 0.280 s (reported). 110 of 110 lines with audio, 0 skipped, 0 fallbacks; load 2.7 to 4.0 (1-minute); free memory never under 32%; the reply model ready (MLX peak 2,203 MB, reply p95 0.64 s); 0 crash reports. Two earlier attempts that night were stopped by the PM for memory before the caps (no result). Action: voices on by default in `scripts/play.sh` (kokoro-sidecar). Smoke test with voices on: 3 of 3 (`runs/VA_final_smoke/`).

### VA8c: the accents Yash picked (accent set v2), test seeds 301700-301799

Branch `voice/accents`, details in docs/voice.md (Spec VA8c, its gate definitions, results and deviations). Accent set v2 is the web server's set for new games; the library default stays v1. Voices: General American and British in Kokoro (as VA8), New York women Piper VCTK p297, Canadian men p302, Australian men p326, Australian women MeloTTS EN-AU (in its own process). Loads are 1-minute averages on the shared M4.

| Shares, 10,000 games of test-only voice streams 93 and 94 (General American / New York / Canadian / British / Australian) | Rules, mapping, 3 voices | Women | Piper latency (200 lines) | MeloTTS latency (200 lines, sidecar) | Australian sweep |
|---|---|---|---|---|---|
| 0.2995 / 0.0989 / 0.1006 / 0.3517 / 0.1494 (targets 0.30 / 0.10 / 0.10 / 0.35 / 0.15; largest error 0.0017) | 100% / 100% / 100% | 0.4993 | p50 0.101 s, **p95 0.260 s** (gate 0.8), 0 fallbacks; load 10.6 -> 14.9 | p50 0.430 s, **p95 0.868 s** (gate 0.8), 14 of 200 over 0.8 s, 0 fallbacks; same run | 194,985 lines, 0 fail |

**VA8c so far: voices PASS, v1 fingerprints PASS (game seeds 301760-301799, and 500 games of VA8's test-only voice streams 95 and 96, reused), Australian sweep PASS, text PASS, Piper latency PASS, MeloTTS latency FAIL** (pre-registered action: it stays in, accepted by the PM on 2026-12-14 09:40; the integrator's VA8 default decision run measures the full mix, as `scripts/va8_tts_eval.py` now runs accent set v2 by default). Crash fix (PM-accepted 23:00), verified once after the PM's go: the soak (`runs/VA8c/soak/`, 23:31-23:35, load 3.4-5.7: the web server with Kokoro and Piper in the process, MeloTTS in its sidecar and the reply model, 9 games on 301700-301708 and one more on 301700 for the exit, 303 lines, 606 concurrent audio requests) had 0 crashes, exited 0 in 3.7 s after a Ctrl-C mid-line with the engine lock held through the exit hooks, and left 0 new crash reports. The real-accent test passed once (16 s, 0 new crash reports). The soak's rerun on the final code (2026-12-14 09:51-09:56, load 6.0-8.2; after the PM's review of 09:40, with the freeze killing the sidecars and Ctrl-C sent to the whole process group): 302 lines, 0 crashes, exit 0 in 3.8 s with a Kokoro line in progress, the lock held through the exit hooks, 0 new crash reports (`runs/VA8c/soak2/`). On that code: full suite 990 passed, 6 xfailed (0 new crash reports); Playwright 38 of 38 with voices off and 18 of 18 voice specs with fake voices (3 load flakes beside the suite at load 8-16, each passing on a retry; both tests then 2 of 2 alone, no retries). Text (50 games of set v2 on 301710-301759, 23:52): regional words on 7.6% of all bot lines and 9.9% of the 27 Australian bots' lines (gate 12%), none with two, and the only word added to Australian lines is "mate". Full Python suite on the final code: 987 passed, 6 xfailed, both real-engine tests in, 0 new crash reports (00:26-00:54). Playwright (set v2 on the server): 38 of 38 with voices off and 18 of 18 voice specs with fake voices, no retries. Reviewer: APPROVE (round 2). The soak and the real-accent run were on the code before review round 1's fixes (a rerun is the PM's call).

### VA8d: every word pronounced right (G2P audit; no seeds used)

Branch `voice/accents`, details in docs/voice.md (Spec VA8d, its gate definitions, results, the full override list and deviations). G2P only, no audio, no games (the test-only range 301970-301989 stays unused). Inventory: 20,111 served lines, 19,915 distinct spoken lines, 653 distinct words; 139,876 word occurrences per engine. Before and after are judged by the same final rules (the comparison rules changed after the gate definitions were recorded; each change is listed in docs/voice.md, VA8d deviations).

| Engine (accent) | Not accepted before the fixes (baseline G2P 10:36) | After (gate run r9: G2P 00:58-00:59, judged at 01:00) | Dropped words after | Guessed words (each matches a hand entry) |
|---|---|---|---|---|
| Kokoro American | 351 of 139,869 (20 words) | 0 of 139,876 | 0 | 6 |
| Kokoro British | 89 of 139,869 (16 words) | 0 of 139,876 | 0 | 7 |
| Piper (VCTK p297, p302, p326: one phonemizer) | 2,434 of 139,871 (31 words) | 0 of 139,876 | 0 | 2 |
| MeloTTS (EN-AU) | 16,341 of 139,871 (74 words; 8,259 dropped as UNK, 5,502 split contractions) | 0 of 139,876 | 0 | 3 |

**VA8d: every word PASS, heteronyms PASS (246 contexts of 28 heteronyms, all decided and read right, all read by the dev; 102 more in the tests), nothing dropped PASS, tour line PASS (one-syllable "cursed" in all four), speed PASS (01:02, load 3.9: override p99 per line Kokoro 0.006 ms, Piper 0.010 ms; MeloTTS's new front end 0.053 ms faster than mlx-audio's at p99, max +2.1 ms), clip made (`runs/VA8d/tricky_words.mp3`, 103 s, 30 lines in 4 voices, -21.9 dBFS, 0 clipped; Yash's verdict pending).** Full suite on the final code 1202 passed, 6 xfailed (both real-engine tests in, 0 new crash reports); Playwright 38 of 38 with voices off and 18 of 18 voice specs with fake voices; reviewer APPROVE (round 4).

At the merge into `voice/va0-groundwork` (integrator, 2026-12-15, with VA6b's lines; G2P 01:39, 0 crash reports): 153,111 word occurrences per engine (was 139,876), 100% accepted in all four engines, 0 failures, guessed words 6, 7, 2 and 3 as before (each matches a hand entry); the lexicon grows from 653 to 657 words ("it's", "means", "pay", "where's"; `runs/VA8d/g2p_merge_va6b/compare.json`).

## Reading the design effect

- **deff is at or below 1 here, not above.** Rotation puts each slot in every turn-order position once per seed. This stratifies out the seat and board advantage, so per-seed win counts vary less than independent games would.
- **Pooled opponents have a much lower deff (0.35–0.42).** Within a seed, one opponent's win is another's loss, so their results are negatively correlated.
- **random ×4 is degenerate.** Identical agents replay the same game in all 4 rotations, so each slot wins exactly 1 of 4 per seed. The exception is one seed that hit the turn limit without a winner (4 no-winner games). This is why the clustered CI collapses to about 0.25 and deff ≈ 0. The Wilson interval [0.212, 0.288] is meaningless for this lineup.
- **Positive correlation would show up.** A test with fully correlated clusters (all 4 games of a seed share the outcome) gives deff ≈ 4.
- **Use the clustered CI.** Wilson is valid only when deff ≈ 1.

Paired lineup comparison: `python -m catan_rl.eval.run --compare DIR_A DIR_B [--slot 0]`. This computes the per-seed win-rate difference and resamples seeds jointly, keeping each seed's games from both lineups together.
