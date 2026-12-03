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
