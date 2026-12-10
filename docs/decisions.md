# Decisions (append-only)

One entry per decision. Never edit or delete past entries; append corrections as new entries.

Format:
```
## YYYY-MM-DD: <decision>
Evidence: <gate/run/number that drove it>
Alternatives rejected: <...>
Source gate: <spec id>
```

## 2026-11-29: Drop P2 (value_function-labelled Phi). Keep pilot Phi for shaping. Next: B6 continuation, then roadmap 2.
Evidence: S1 NULL. Paired v2-shaped minus pilot-shaped vs 3 value_function, seeds 10000-10249: −0.008 [−0.041, +0.024], even though Phi v2 had clearly lower truth MAE (paired −0.0064 [−0.0098, −0.0030]). Phi accuracy is not the bottleneck for PPO shaping. Meanwhile each continuation has improved the agent: B2 0.400, B3 0.463, B4 0.517, B5 0.561 vs value_function, each on its own fresh seeds.
Alternatives rejected: P2 (about 9h of compute, and its best case is another shaping A/B that S1 suggests would be NULL); a P1 threshold retro-pass (no post-hoc thresholds).
Source gate: S1, P1.

## 2026-12-02: Stop plain PPO continuations; start the LLM stage (roadmap 5) now, skipping roadmap 3-4
Evidence: L2 NULL. Paired L2 − L1 vs alpha_beta +0.018 [−0.016, +0.052], down from about +0.04 per round (C1, L1). L1/L2 are well above the engine bots (about 0.53 vs 3 alpha_beta, about 0.60 vs 3 value_function).
Alternatives rejected: bigger network or decision-time search for the small policy (deferred). Analytic helpers and the ISMCTS baseline (llm-stage prerequisites 3-4) are waived by Yash; the LLM's gates are against L2, value_function and weighted_random for now.
Source gate: L2.

## 2026-12-03: Redefine the LLM stage. L2 decides everything; the LLM only talks and listens. Add player trading first (T0, no LLM). No lying for now.
Evidence: E1 FAIL. A 0.5B LLM imitating L2 won 0.013 vs 3 value_function and 0.315 vs 3 weighted_random (L2 0.605). Yash wants the LLM to talk and listen to opponents, with everything it says or agrees to grounded in the game model's values.
Design: trades use the engine's own OFFER/ACCEPT/CONFIRM flow (no fork patch). A trade executes when one side proposes and the other accepts, the structured form of both saying yes. Open solicitations ("I have wheat, what do you want?") are supported. Opponent bots get a marginal-value trade responder.
Alternatives rejected: an LLM choosing moves (E1 path: longer SFT, 1.5B on Kaggle); a resource-swap wrapper outside the engine (the engine already supports domestic trades).
Lying: deferred. Starting with it risks the agent overfitting to deceiving fixed bots. Planned later as an explicit, gated feature.
Source gate: E1.

## 2026-12-09: Close the project with L2 as the final agent. Defer T0 (trading) and T1 (LLM talk layer).
Evidence: L2 NULL vs L1 (plateau); L2 is 0.533 vs 3 alpha_beta and 0.597 vs 3 value_function on fresh seeds 15000+. E1 FAIL. T0 had no code yet.
Alternatives rejected: a cut-down E1 rerun (would reuse eval seeds 16000+ and repeat a failed approach); building T0 now (several hours of dev work).
Source gate: L2, E1.

## 2026-12-09: Start voice agents (VA0 groundwork, VA1 LLM voice training) on branch voice/va0-groundwork. Lying allowed in talk.
Evidence: Yash's request 2026-12-09: the bots should talk to him in different, random voices; text now, local TTS and STT later. L2 and trading are live in the web app (T1, T1b PASS). The talk layer deferred on 2026-12-09 now has a concrete product goal.
Design: talk is output only and never changes moves. A line is a function of the speaker-listener shared view, a random per-game voice profile (bimodal US/UK accent) and a voice RNG separate from the game. Lying is allowed in talk as bluffs about the speaker itself, generated without reading its hidden state (this replaces "No lying for now" from 2026-12-03 for talk only; trades stay binding through the engine). Natural profanity is allowed; personal insults are not. Templates are the offline fallback; a local 7B teacher writes lines that are LoRA-distilled into Qwen2.5-0.5B.
Alternatives rejected: running the 7B teacher at play time (about 2 s per line and 4.5 GB of RAM next to the game); a cloud LLM (game text leaves the Mac, API cost); audio now (Yash: text first; later TTS and STT use off-the-shelf local models with no training); Colab or Kaggle for tonight (only the teacher step would speed up; kept as an optional script).
Source gate: VA0, VA1 (docs/voice.md).
