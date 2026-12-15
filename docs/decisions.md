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

## 2026-12-10: VA1 continues past the failed teacher pre-gate with pre-registered attempts 2-3 (trim step, prompt v2 for Qwen, then Mistral). No launch on attempt 1's lines.
Evidence: VA1 teacher pre-gate attempt 1 FAIL for both teachers on validator pass rate (Qwen2.5-7B 0.710 [0.655, 0.765], Mistral-7B 0.695 [0.625, 0.760]; needs 0.85), mostly lines over 25 words or 3 sentences and wrong stats (Qwen copied the prompt's numeric example). Refusals and grouped accent CV passed. Yash approved an overnight LoRA run; the 85% pre-gate is the PM's early-stop screen for data quality, and the student gates G1-G6 and the held-out seeds 522000-522249 are unaffected.
Design: a data-only trim (keep the longest prefix of whole sentences with at most 3 sentences and 25 words; the line fails if the first sentence alone is over 25 words; the validator runs after the trim; student evals and serving never trim). Attempt 2: Qwen2.5-7B with prompt v2 (numeric example dropped, brevity stressed) + trim on fresh seeds 521900-521949. Attempt 3 only if attempt 2 fails: Mistral-7B with its attempt-1 prompt + trim on fresh seeds 521850-521899. PASS launches the overnight run with that teacher (data target what fits in 3 h at the measured rate, floor 4,000 passing lines, no launch below 0.6 lines/s); attempt 3 FAIL stops VA1. Thresholds unchanged (85% pass, <= 5% refusals, >= 0.75 grouped accent CV). This amends the VA1 rule "if both fail, stop and report".
Alternatives rejected: launching on attempt 1's lines (a failed gate); stopping VA1 now (Yash approved the overnight run); judging attempts 2-3 on attempt 1's seeds (post hoc trim numbers on those lines, Mistral 0.88 and Qwen 0.785, are biased and informational only).
Source gate: VA1 teacher pre-gate (docs/voice.md).

## 2026-12-10: Keep template voices as the default after VA1 FAIL (G1). The LLM voice stays opt-in; the next VA step is Yash's call.
Evidence: VA1 student (Qwen2.5-0.5B + LoRA on 6,319 teacher lines) on held-out games 522000-522249: raw validity 0.920 [0.908, 0.932], needs CI lo >= 0.95. Grounding 0.040 [0.031, 0.049], accent 0.903, tone 0.481 (teacher 0.502), diversity 0.81 x teacher, p95 latency 0.533 s and safety 0.002 all pass. Ungated: 8% of served lines would fall back to templates.
Design: the pre-registered action. Templates stay the default; `CATAN_VOICE=llm` serves validator-checked LLM lines with template fallback for anyone who opts in.
Alternatives rejected: switching the default on 0.920 (a failed gate); launching the pre-registered 1.5B retry unattended (it needs Yash's go, and the PM expects it to trade the G1 failure for a G5 latency failure).
Source gate: VA1 (docs/voice.md, "VA1 results").

## 2026-12-10: Rework the bots' talk after Yash's play-test (VA2 templates today, VA3 local LLM retrain tonight). Local and free only.
Evidence: Yash played a full game on the branch and was not a fan. In that game: "Sorry, not sorry" 6 times and six other stock phrases 3 times each (no memory of what was said); mate 6, pal 7, bloody 4 (accent shown through tacked-on words); all three bots British (1 in 8 under the VA0 profile); canned replies to his messages. VA1's accent gate rewarded marker words, which pushed the student the same way (accent 0.903, above its teacher).
Design: his answers (docs/voice.md): game-night vibe, light accents from a 4-accent PDF (General American 0.30, New York 0.10, Canadian 0.10, British London 0.50) with at least one American and one British bot per game, rare swearing, 15-25 lines a game with bot-to-bot exchanges, no repeats, hidden labels, idle nudges, real replies from a local model. VA3 drops the accent-marker gate and adds Yash's blind preference (G7) as the deciding gate.
Alternatives rejected: the VA1 1.5B retry (same stiff style); a cloud teacher or live cloud model (Yash: local and free only); keeping accents in the words (Yash: light; the accent will come from TTS).
Source gate: VA1 (FAIL), Yash's play-test; VA2, VA3 (docs/voice.md).

## 2026-12-12: Close VA3 (templates stay) and build VA4: table politics grounded in the playing model, rules and templates, talk only.
Evidence: VA3 FAIL on G1-G6 and on G7: in Yash's 30 blind pairs he preferred the student 3 times, the template 6 times and neither 21 times, writing what a real player would say instead (table politics, silence on boring moments, lines that fire only when true).
Design: Spec VA4 (docs/voice.md): the bots' talk reads each bot's own playing model (L2's value head for its own odds and its ranking of the threats, the trade valuer's needs), read-only and leak-tested; a hidden per-bot bluff index (Beta(2, 5)); gang-ups, robber deflection, kingmaker talk, near-win quiet, truth conditions, heated and playful swearing, and a quiet-mode toggle. Moves never change. Roadmap after it: VA5 chat to trades, VA6 trust beliefs, VA7 acting on talk, each with its own gated spec.
Alternatives rejected: another LLM retrain now (Yash: rules and templates first, an LLM maybe later trained on this style); changing moves in VA4 (that is VA7, with win-rate gates).
Source gate: VA3 (FAIL, G1-G6 and G7); Yash's answers after VA3 (docs/voice.md).

## 2026-12-12: VA5b, replies that listen: game logic plans the reply, templates (and optionally the local model) phrase it.
Evidence: Yash's play-test of VA4/VA5 (2026-12-12 23:44): "I dont like the responses I am getting to my messages". In `runs/web_games/40580cb3e1434099.json`, "get this guy orange bro" got Orange's canned "copy that" (the colour was read as the addressee, not the target), and "chill Im not winning", after Orange and Red ganged up on him, got a random Blue's off-topic model reply.
Design: Spec VA5b (docs/voice.md): understand the message (act, targets, addressee; rules first, the local model as a strict-JSON fallback), plan the responders (1-2 bots: the target pushes back, another says whether it's in; the recent accusers answer a defence), take each stance from the bot's own VA4 threat ranking (bluffable per its index) and cite only true public facts, phrase with templates in Yash's style (the 3B model may rephrase under hard constraints, template fallback). His claims are stored for VA6. Moves never change.
Alternatives rejected: a bigger or retrained reply model (the problem is what to say, not how; the plan decides that); letting the model choose responders or stances (that is what went off-topic).
Source gate: Yash's play-test and answers (2026-12-12); VA5b gates (docs/voice.md).

## 2026-12-13: Accept VA5d (chat fuzz and hardening) as is, without a reading follow-up; merge it first.
Evidence: every pre-registered VA5d gate passes on the final code (536 messages through the real app in every game state, on the dev seeds and a fresh confirmation: 0 server errors, 0 leaks, 0 drafts from non-offers, 0 invalid lines, 0 status mismatches, 0 silent replies; labelled subset 0.911). That subset is the one the fixes came from; a fresh labelled set written after the fixes scores 0.78 (typos, slang, sarcasm). In the VA5b play-test (2026-12-13 12:59, before VA5d started) Yash said "really like the messages now, could be slightly better, but its good enough for now".
Design: merge voice/chat-fuzz into voice/va0-groundwork first (the parallel branches merge in completion order, deals last). The no-reply notice stays until Yash answers the VA5b repeat question; "wood 4 sheep?" makes no draft (the safe side).
Alternatives rejected: a reading follow-up now (the misses are in the obscure end of the corpus); it goes on Yash's questions list, and any future fix is scored on a new fresh set.
Source gate: VA5d gates and the PM review of 2026-12-13 17:50 (docs/voice.md, Spec VA5d).

## 2026-12-13: Accept VA5c (natural chat flow); after VA8, mute means audio off only.
Evidence: every VA5c gate passes (your line 3 ms after Enter with the answer held 1.5 s; replies one by one, at least 500 ms apart; no duplicates; the 429, 400 and network paths; quiet and mute unchanged; Playwright 28 of 28 first try in the declared rerun; suite 670; reviewer APPROVE in round 7). The one failure under load was U3, the known dice-overlay flake (VA0, VA2), not a regression.
Design: the chat panel shows your line at once and sends through an outbox (one a second, at most 3 waiting), and one speech queue paces the replies. When VA8 lands, VA8's meaning of mute wins (audio off; bubbles, glow and pacing stay), as Spec VA8 says. The VA5b model rephrasing stays, since the chat flow hides its wait.
Alternatives rejected: refusing a second message within a second in the page (VA5d's test now checks the outbox instead, and the server's 429 at the API); turning rephrasing off now (revisit if TTS and the reply model contend).
Source gate: VA5c gates and the PM review of 2026-12-13 18:35 (docs/voice.md, Spec VA5c).

## 2026-12-13: Accept VA6 (deals and extortion) and turn deals on in the web app; merge it after VA5d and VA5c.
Evidence: every VA6 gate passes: parser held-out 42/44 with 0/18 false deals; masking, breaker draw (0.146 vs 0.149), leak and deals-off tests; win rate on 19000-19499, paired A - B +0.0255 [+0.0085, +0.0425] (gate: lower bound >= -0.04; the analyst confirmed it). Most of the gain comes from scripted bots taking 2-for-1 deals when threatened (30% accepted), so it is an upper bound for Yash, not a result about humans.
Design: Spec VA6 (docs/voice.md): a lopsided legal trade plus a no_rob or no_block promise, both ways (you extort or pay for protection, and so do the bots: only credible threats, at most 2 a game, one every 4 turns); the L2 promise overlay; a typed deal is a draft that goes out only with Offer; a gift request gets an answer and, when the bot has one, a counter. The pre-registered PASS action: deals on by default in the web app (`CATAN_DEALS=off scripts/play.sh` plays without them). At the merge the deal path took VA5d's hardening (folded text, nothing after game over, and the odd-count and not-in-game vetoes).
Alternatives rejected: talk mode or deals off by default (the FAIL actions; the gate passed); 7-8 extortion offers per bot per game (the PM's 16:55 frequency rules cut it to credible threats, at most 2 a game).
Source gate: VA6 gates and the PM review of 2026-12-13 19:45 (docs/voice.md, Spec VA6).

## 2026-12-13: Accept VA8 (bot voices with a local Kokoro TTS model), off by default until the decision run after VA8c; merge it after VA6.
Evidence: VA8 phase 1 passes its voices (49.94% women, family match 100%, 3 voices in every game over 10,000 games), speech-text, endpoint-access, no-regress and va8.spec gates, but on the shared M4 latency under the defined load (p95 1.98 s) and prefetch (queued lines ready 0.60, idle-queue wait p95 2.01 s) fail, so by the pre-registered action the voices ship off. Phase 1b: kokoro-sidecar (kokoro-mlx in its own process) is the fastest engine in the bench (p50 0.62 s, p95 1.85 s at load 10-18; not a gate).
Design: Spec VA8 (docs/voice.md): Kokoro-82M (Apache-2.0) voices by accent family and gender (American and British, with blends; New York and Canadian bots sound General American), a tested table that turns texting into speakable text, synthesis on the server right after each bot line is made, `GET /api/games/<id>/tts/<line_id>` (bot lines of that game only, at most 2 s), and `AudioSpeechOutput` in the browser through VA5c's speech queue. With voices on, mute silences the audio only (PM, 18:35). `CATAN_TTS=kokoro-sidecar` (or `kokoro`) turns the voices on. The default decision (pre-registered 19:15) runs once on the final code: after voice/accents (VA8c, Yash's accent picks) is merged (PM amendment 21:05).
Alternatives rejected: a cloud TTS (Yash: local and free); kokoro-mlx inside the server process (it shares MLX's global random state with the reply model); kokoro-mps (slower than the sidecar in the bench); a pitch shift for variety (costs quality).
Source gate: VA8 gates, the PM reviews of 2026-12-13 19:15 and 20:20 and the amendment of 21:05 (docs/voice.md, Spec VA8).

## 2026-12-13: Run the chat fuzz harness with deals on as well as off (VA5d, PM decision 20:50).
Evidence: with deals on (the web app's default since VA6), the VA5d harness flagged 918 findings at the VA6 merge, all of them VA6's intended gift answers and counters on 7 corpus rows that VA6 reads as gift requests; every other gate passed, with 0 leaks in 19,836 probes.
Design: those 7 rows carry VA6's gift labels (the corpus's new sha and the reason are recorded); VA6's `say` is hooked like the director's `_say`, so every deal and gift line is revalidated and 0 unvalidated lines stays the gate; a gift answer may name only the resources public then (in your own message, or in the counter shown with it), and nothing else is relaxed; `scripts/va5d_fuzz.py` runs both modes by default and both must pass. Also: a bot's counter hint now shows with that bot's answer. `/parse` stays a known limit (it doesn't know deals; the page never calls it).
Alternatives rejected: keeping deals off as the only harness gate (it wouldn't measure the game as Yash plays it); relabelling alone (it clears only the 142 counter drafts, not the unhooked lines or hidden words).
Source gate: VA5d gates and the PM decision of 2026-12-13 20:50 (docs/voice.md, Spec VA5d).

## 2026-12-14: Accept UX1 (Year of Plenty and Monopoly pickers like colonist.io) and merge it.
Evidence: every UX1 gate passes (unit 7, Playwright 3 new and 48 of 48 on the final code, suite 965 passed, reviewer APPROVE round 3). On the merged branch: suite 965 passed, 6 xfailed; Playwright 47 of 48 first try and 1 flaky (va8's load-sensitive glow timing, passed on retry); reviewer APPROVE.
Design: Spec UX1 (docs/HANDOFF.md): the Play dev menu lists one entry per playable card type; Year of plenty and Monopoly open a picker of resource cards with slots (Take is enabled only when the pick is a legal action), built from the legal action list only, with structured targets from `describe_action` so the client never parses labels. A 1-card Year of Plenty only when no pair is possible. A test-only hook gives the human one of each playable dev card (knight, year of plenty, monopoly, road building), only in games created with an explicit seed in 301910-301929.
Alternatives rejected: the old menu with one button per legal pair (up to 15; Yash: "make it like u can pick up to 2 cards like colonist.io"); the one-line `offer_stats` fix (reverted: VA5's frozen trade directory wins).
Source gate: UX1 gates and the PM review of 2026-12-14 09:40 (docs/HANDOFF.md, Spec UX1).

## 2026-12-14: Accept VA8c (the accents Yash picked, accent set v2 for new games on the server) and merge it.
Evidence: voices over 10,000 games PASS, v1 unchanged, Australian sweep 0 failures, Piper p95 0.260 s, MeloTTS p95 0.868 s at load 10.6-14.9 kept per its pre-written action, crash-fix soak 303 lines and 0 crashes, suite 987, Playwright 38/38 and 18/18 (the PM's review of 2026-12-14 13:55).
Design: Spec VA8c (docs/voice.md): accent set v2 with Yash's picks from the accent tour (Kokoro American and British; Piper VCTK Canadian man, New York woman and Australian man; MeloTTS's Australian woman in its own process), a Kokoro voice of the bot's family and gender as the fallback for a missing engine, and exit-safe synthesis (one engine lock per process, synthesis frozen before the exit hooks, sidecars killed at exit). v2 is the web server's default for new games (`SERVER_ACCENTS`, `--accents`, `CATAN_ACCENTS`); the library's stays v1. Voices stay off by default until the VA8 default decision run.
Alternatives rejected: set v2 as the library default (it would change every recorded test and seeded game); dropping MeloTTS after its latency miss (its pre-written action keeps it, and the decision run measures the full mix on a quiet machine).
Source gate: VA8c gates and the PM review of 2026-12-14 13:55 (docs/voice.md, Spec VA8c).

## 2026-12-14: Accept VA6b (bots threaten only what they can do at once) and make its rules the server default; merge it.
Evidence: the pre-registered win-rate gate passes (the analyst's verdict): L2 with VA6b's rules against L2 without deals, paired A - B -0.0005 [-0.0210, +0.0200] over 500 fresh seeds (gate: lower bound >= -0.04), exposure VALID (1.681 extortion offers and 0.5305 executed deals per game); every refused threat was carried out at once (2,301 of 2,301); the unit, scenario, leak and Playwright gates pass; suite 994 and Playwright 42 of 42 on its branch (the PM's review of 2026-12-14 13:55). Information only: against VA6's rules, VA6b's cost L2 about 2 points against the scripted bots (A - C -0.0230 [-0.0445, -0.0010]), the edge VA6's rules got from bots that accept threats on odds.
Design: Spec VA6b (docs/voice.md): a robber threat only at the bot's own 7 (you answer in a popup before the robber moves) or with a knight it can play now; a block threat only when it can build the piece now; every refused threat is carried out at once; no bluff threats; VA6's frequency caps stay. VA6b's rules are the web server's default for new games (`SERVER_DEAL_RULES`, `--deal-rules`, `CATAN_DEAL_RULES`); the library's default stays VA6's rules, and saved games keep theirs.
Alternatives rejected: VA6's threats on public odds (Yash, 2026-12-13: "the extortions should mean something, sometimes the bot would extort, the guy says no and the bot wouldnt do anything, it needs to have rolled a 7 or like have a knight in hand at least before making extrotion comments"); turning bot threats off (the FAIL action; the gate passed).
Source gate: VA6b gates and the PM review of 2026-12-14 13:55 (docs/voice.md, Spec VA6b).

## 2026-12-15: Accept VA8d (every word pronounced right) and merge it; one owner for the MLX caps in each process.
Evidence: 100% of 139,876 word occurrences accepted in all four engines (before: 351, 89, 2,434 and 16,341 not accepted), 0 dropped words, the tour line fixed ("not gonna lie", a one-syllable "cursed"), MLX memory caps in every voice process; full suite 1202 passed, Playwright 38 of 38 and 18 of 18 with fake voices, 0 crash reports (the PM's review of 2026-12-15 01:40). On the merged branch, with VA6b's lines: 153,111 word occurrences per engine, 100% accepted.
Design: Spec VA8d (docs/voice.md): an inventory of every line the bots can say, each engine's phonemes checked against references and hand entries, fixes in the speech table and per-engine overrides, MeloTTS's English front end fixed; a lexicon test catches new words, and the audit reruns at merges. MLX caps: the web server's process by `mlx_caps.apply` (4 GB), each MLX voice process by `tts.cap_mlx_memory` (2 GB); if both ever met in one process, the stricter limits would win.
Alternatives rejected: listening checks alone (they don't cover 20,000 lines); one shared cap helper tonight (the two never share a process, and the stricter-wins rule covers it if they ever do).
Source gate: VA8d gates and the PM review of 2026-12-15 01:40 (docs/voice.md, Spec VA8d).

## 2026-12-15: Turn the bots' voices on by default with kokoro-sidecar (VA8 default decision).
Evidence: the pre-registered decision rerun on the merged branch with every MLX process capped passed all three gates with the first engine, kokoro-sidecar: latency under the defined load p95 0.383 s (gate 0.8), queued lines ready 46 of 47 (gate 0.95), lone lines' wait p95 0.390 s (gate 0.8); 110 of 110 lines with audio, 0 crash reports, free memory never under 32% (the PM's review of 2026-12-15 02:57). Smoke test with voices on: 3 of 3.
Design: `scripts/play.sh` exports `CATAN_TTS=kokoro-sidecar` unless set (`CATAN_TTS=off` plays text-only); the library default stays off, so tests and other servers are unchanged. Kokoro runs on MLX in its own sidecar, MeloTTS in another, Piper in the server; every MLX process is capped (`mlx_caps` in the server, `tts.cap_mlx_memory` in each voice process).
Alternatives rejected: kokoro on the CPU (not needed: the first engine passed); voices opt-in (the gates passed). The two runs stopped for memory before the caps are not results.
Source gate: VA8 gates with amendment 2, the PM's pre-registration of 2026-12-13 and the review of 2026-12-15 02:57 (docs/voice.md, Spec VA8).
