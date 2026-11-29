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
