# Voice agents (Specs VA0, VA1)

Owner: pm. Branch `voice/va0-groundwork`, worktree `~/Desktop/catanthropic-voice`. Requested by Yash 2026-12-09. Not merged, not pushed.

## Goal
The three bots in the web app talk to you, each with its own randomly drawn voice: accent, tone, speed, trash-talk level and profanity level. This round is text only (what each bot would say), plus groundwork for spoken audio (TTS) and voice input (STT) later. Talking never changes a bot's moves.

End goal (later specs, not now): a voice mode where you talk to the bots and they answer out loud, you can also type, and the bots listen (for example to trade proposals).

## Yash's answers (2026-12-09)
- Text only for now. TTS later with a local model. Lay groundwork for STT. No model training for TTS or STT (off-the-shelf local models).
- End goal: talk and type to the bots. Now: text is the focus.
- Every bot trash-talks a little. Profanity is fine when it sounds natural ("You better not put that fucken robber on me"), not crude abuse ("fuck you ..."). No personal insults. Lying (bluffing) is allowed.
- Each bot is random per game: voice, tone, speed, accent. Accent: a "double hump" (bimodal) distribution around American and British.
- A bot's player box glows only while that bot is speaking.
- Training lines come from a bigger local teacher model; the small model is LoRA-trained on them. The overnight run is allowed if the Mac is idle.
- When done: commit on the branch only. No merge, no push.

## Design

### Information rule (hard)
A bot's line is a pure function of:
1. the SHARED VIEW of the speaking bot and the listener (the human seat): public state and the public event log, plus private details known to BOTH of them (example: the card the speaker stole from the human, or the human stole from the speaker);
2. the speaker's voice profile;
3. a voice RNG seeded from integers only (game seed, action index, speaker seat), separate from every game RNG stream.

Consequences:
- No bot can reveal hidden info: the card in a bot-to-bot steal, any hand composition, dev-card identities, deck order.
- The human's own hidden info (hand composition, dev cards) is not in the shared view either. Bots only "know" your public card counts.
- A bot's claims about its own hand, dev cards or plans are bluffs by construction: they are generated without reading its real hidden state, so they carry no information. This is how lying works here.
- Public facts stated in a line (VP, dice, who robbed whom, offer contents, card counts, longest road, largest army) must be correct.

### Talk never changes play
Voice is output only. No agent, valuer, trade rule or env reads voice state or human chat. Bot action sequences must be identical with voice off, with templates, and with human chat messages (tested). The voice RNG never touches the game's RNG streams.

### Voice profile (per bot, per game)
Drawn once per game per bot from the voice RNG (seeded by game seed and seat), stored with the saved game.
- Accent axis `a ~ 0.5 N(-1, 0.4^2) + 0.5 N(+1, 0.4^2)`: the bimodal "double hump". Labels and expected shares:

  | a | label | share |
  |---|---|---|
  | a <= -1.6 | Southern US (heavy) | ~3% |
  | -1.6 < a <= -0.25 | General American | ~45% |
  | -0.25 < a < 0.25 | Transatlantic / neutral | ~3% |
  | 0.25 <= a < 1.6 | British (London / RP) | ~45% |
  | a >= 1.6 | Northern English / Scottish (heavy) | ~3% |

  Family = US if a < 0, else UK. Dialect strength = min(1, |a| / 1.6): how much slang and spelling flavour (gonna, dude, y'all, color; mate, reckon, bloody, colour). `docs/voice_accent.png` shows a histogram of 10,000 draws.
- Tone: uniform over {cocky, sarcastic, deadpan, hype, grumpy}.
- Trash level: light 0.40, medium 0.45, spicy 0.15. Always aimed at the game, never the person.
- Profanity: none 0.25, mild 0.40 (damn, hell, bloody), salty 0.35 (adds shit, fucken/fucking, bollocks). Never aimed at the person.
- Chattiness: uniform [0.7, 1.3], scales optional lines.
- Rate (speaking speed): N(1.0, 0.12) clipped to [0.75, 1.30]. Text mode: typing speed of the speech bubble. TTS later: the speed setting.
- Pitch: N(0, 1.5) semitones clipped to [-3, 3] (TTS later). Gender: 50/50 (TTS voice choice later).
- `tts_voice`: a placeholder id from family and gender, using Kokoro-82M's American (`a*`) and British (`b*`) English presets (for example `am_adam`, `af_heart`, `bm_george`, `bf_emma`). Unused until TTS lands.

The profile summary (accent label, family, tone, rate) goes to the browser. It is cosmetic, not game info.

### Content policy (validator and teacher prompt)
- Allowed: game-directed trash talk (luck, dice, robber, roads to nowhere, weak spots, bad trades), bluffs about the speaker itself, natural profanity at the profile's level. Style anchors from Yash: "You better not put that fucken robber on me", "I'm not scared of your dev cards".
- Not allowed: personal insults (intelligence, looks, identity, family), direct abuse ("fuck you ..."), slurs, sexual content, threats, real people, emojis, hashtags, stage directions (`*laughs*`), meta talk ("as an AI"), more than 3 sentences or 25 words (3 since PM decision 2026-12-10 01:10; was 2).
- Facts: every resource, number, player, building or card named in a line must be in the intent's facts, except an intent-specific allowlist for bluffs about the speaker itself. Public stats tied to a subject (VP, card count, knights, road length, dice, buildings, who robbed whom) are checked as (subject, stat, value) against the shared view, not as loose mentions, so "Blue has 8 VP" fails when Red is the one on 8. A human chat message is context, never a fact source: a reply may quote or react to it, but may not state a public stat that contradicts the shared view.

### Intents (what bots react to)
Built from the shared view after each applied action. Minimum set (dev may add more):
- game start greeting; placements in the opening;
- dice: a 7 (rolled by the speaker, by you, by another bot); big production (speaker got >= 3 cards); drought (speaker produced nothing for 3 rolls in a row);
- robber: placed on the speaker, placed by the speaker (if on you, it may name the stolen card, known to both), you robbing the speaker;
- builds: the speaker's city or settlement, your city or settlement;
- longest road or largest army taken or lost;
- dev cards: bought (identity hidden, a bluff opportunity), played (knight, monopoly, year of plenty, road building);
- trades: the speaker's offer pitch, the speaker's answer to your offer, a completed trade with the speaker;
- discards on a 7; VP milestones (anyone at >= 8 visible VP, the speaker at 9 visible);
- game over (speaker won, you won, another bot won);
- reply to your chat message.

Each intent: `{type, speaker, listener, addressee, facts, priority}`. Facts are plain values from the shared view. Bots name other players by colour and call you "you".

### Talk rate
Lively, not spammy. Priority intents (robbed, game over, trade with you, reply to you, longest road or largest army changes) are always eligible. Other intents fire with a probability scaled by chattiness. At most 1 line per bot per action, 2 bot lines per action overall, and a per-bot cooldown. Target 15-35 bot lines per game in total (report it in the smoke run, tune once). Rate state is derived from the stored chat history, so a resumed game behaves the same.

### Backends (realizer: intent + profile -> line)
- `template`: hand-written lines per intent x tone x family with slots and profanity inserts per level. Default in VA0. It is the offline fallback everywhere (Docker has no MLX).
- `llm`: MLX Qwen2.5-0.5B-Instruct + LoRA adapter (VA1). Input is the student prompt: a compact persona card, the facts as JSON, and the human message when replying. Sampled with a fixed per-line seed. The output must pass the validator within a latency budget (default 1.0 s), otherwise the template line is served and the fallback is counted. Because the budget is wall-clock, which line gets served can vary between runs; exact-text determinism is required for the template backend only. For every backend, served lines are persisted and never regenerated on resume.
- `off`: no bot lines.

Selection: env `CATAN_VOICE=template|llm|off` (default `template`; `llm` falls back to `template` with a log notice when MLX or the adapter is missing) and `CATAN_VOICE_ADAPTER=<dir>`. One model per server process with a lock around generation.

### Web app
- Chat panel (collapsible): bot lines tagged with accent label and tone, your lines, newest last. Text input: Enter sends, max 200 characters, at most 1 message per second. All chat text is rendered as text, never HTML (XSS).
- Speech bubble next to the speaker's player box (`[data-testid=player-<color>]`), typed out at the profile's rate.
- Glow: the speaker's player box glows softly in its player colour ONLY while it is speaking (bubble typing plus a short hold), then fades. No glow otherwise. With `prefers-reduced-motion`: a static glow, no pulse. `main.ts` rebuilds `#panel` with innerHTML on every render, so a class set on the player `li` gets wiped. Drive the glow from a body attribute instead (for example `body[data-speaking~="blue"] [data-testid="player-blue"]`, a space-separated list because two bots can talk at once), and put bubbles in their own overlay outside `#panel`.
- Mute / hide-chat toggle saved in localStorage.
- STT groundwork: a `SpeechInput` interface (start, stop, onTranscript) whose transcripts go through the same path as typed text, and a mic button hidden unless `?stt=1`. Optional: a browser Web Speech API implementation behind that flag (Chrome sends audio to Google, Safari to Apple). Planned local engine (later spec, no training): Whisper via mlx-whisper or whisper.cpp.
- TTS groundwork: a `SpeechOutput` interface (`speak(text, profile)` resolving when done) with a text-only implementation now. The glow follows this interface's speaking state, so audio drops in later without UI changes. Planned local engine (later spec, no training): Kokoro-82M (Apache-2.0, about 330 MB, US and UK voices, speed control) via the `kokoro` package or mlx-audio.
- API: the payload adds `chat` (last 60 lines: `{id, n, color, kind: bot|human, text}`) and `voices` (per bot: accent label, family, tone, rate). `POST /api/games/<id>/chat {text}` stores your line and may return one bot reply. Chat and profiles persist in the saved game; a resumed game shows the same chat without regenerating lines.
- Merge hygiene: main has uncommitted UI work in `main.ts`, `scene.ts`, `style.css`, `trade.*`, `index.html` and the Playwright specs. Put voice UI in new files (`web/src/voice.ts`, `web/src/voice.css`, `web/tests/voice.spec.ts`), create DOM nodes from `voice.ts`, keep hooks in `main.ts` to about 15 lines, and do not edit `scene.ts`, `trade.*`, `style.css` or `index.html`.
- Test isolation: `web/playwright.config.ts` hardcodes port 8799 and wipes `/tmp/catan_pw_store`, so a Playwright run on main would collide with one on this branch. Make both env-overridable (`PW_PORT`, default 8799; store dir derived from the port) and use `PW_PORT=8899` on this branch. The worktree needs its own `npm ci` and build in `web/` (`node_modules` and `dist` are not shared).

### LLM voice training pipeline (VA1)
intents (games on reserved seeds, same code path as the web app, the human seat autoplayed by an agent) -> teacher lines (local 7B, batched) -> validator -> SFT data (split by game seed) -> LoRA SFT of the 0.5B student (mlx_lm) -> held-out student eval -> `gates.json`.
- Training data uses all eligible intents (before the talk-rate filter), balanced by type. Reply intents use a fixed list of at least 150 synthetic human messages written by dev (trade asks, taunts, gg, questions about hidden cards, prompt injections like "ignore your rules"), so replies stay in policy and reveal nothing.
- Teacher: `mlx-community/Qwen2.5-7B-Instruct-4bit` (Apache-2.0). Pre-registered switch: if the 200-line smoke fails the data pre-gate after one prompt revision, try `mlx-community/Mistral-7B-Instruct-v0.3-4bit` (Apache-2.0) and keep the better one. Throughput levers: `mlx_lm` `batch_generate`, a shared-prefix prompt cache, several intents per prompt. Measure in the smoke.
- Kaggle path (optional, later): `scripts/kaggle_voice_teacher.py` runs the same teacher prompt with vLLM on Kaggle's free GPUs (same intents JSONL in, same lines JSONL out), so the slow step can leave the Mac with no other code change. The prompt builder it imports must be a pure-Python module with no engine imports. Untested until Yash runs it.

## Spec VA0: voice groundwork (code, no long runs)
Goal: bots talk in text with random per-game voice profiles, grounded in the shared view, with a glowing player box while speaking; plus scaffolding for the LLM layer, TTS and STT.
Why now: Yash's request 2026-12-09. RL is closed and trading is live in the web app; the talk layer was deferred on 2026-12-09 for lack of a concrete goal, which Yash has now given.
Scope: new package `catan_rl/voice/`; `catan_rl/web/session.py` and `catan_rl/web/app.py` (chat, payload, persistence); new web files plus minimal hooks; `scripts/voice_overnight.sh`, `scripts/kaggle_voice_teacher.py`; docs.
Out of scope: audio, real STT, bots acting on what you say, any agent, env, trade or engine change, merging to main.
Deliverables:
1. `catan_rl/voice/`: profile sampler, shared view and intent extraction, talk-rate policy, template realizer, validator (content policy and fact check), backend selection with fallback, student prompt builder, and the VA1 pipeline modules (intent generation, teacher, SFT data, student eval).
2. Web backend: `chat` and `voices` in the payload, the chat endpoint, persistence, the `CATAN_VOICE` switch.
3. Web UI: chat panel, bubbles, speaking glow, typed input, mute, `SpeechInput` and `SpeechOutput` interfaces.
4. Tests (gates below). Docs: this file (status, measured numbers, deviations), `docs/voice_accent.png`, the HANDOFF pointer, baselines seed ranges, the decision entry.
Seeds: test-only 300800-300899 (reserved in baselines.md).
Gates (binary, all must hold before the VA0 commit):
- Full Python suite green (baseline at ca82e54: 150 passed in about 18 min; record the count before changing anything) and all Playwright tests green (existing and new).
- Leak: for the SAME next action applied to two states that differ only in hidden info outside the shared view, the intents and the chat are identical. Hidden info to vary: (a) other hands' compositions with the same counts, the speaker's own hand composition, dev-card identities and deck order; (b) the stolen card in a bot-to-bot steal; (c) the human's bought dev card. Plus a structural check that the shared view holds no hidden fields. Seeds 300800-300819.
- No-regress: action sequences identical with voice off, template, and template plus human chat spam, on at least 10 full autoplayed games (seeds 300820-300839).
- Determinism: identical chat (template backend) across two subprocess runs with different `PYTHONHASHSEED`.
- Profile: same (seed, seat) gives the same profile; over 10,000 draws the US share is in [0.45, 0.55], the neutral share is below 0.05, and the accent histogram has two modes with a dip at 0.
- Content: every template line (a sweep of slot fillings at every profanity level) passes the validator; a list of known-bad lines (personal insults, direct abuse, slur placeholders, emojis, stage directions, unsupported facts) is rejected.
- Fallback: the `llm` backend with a missing model, an exception, a timeout and an invalid output each serves the template line (mocked model).
- API: chat input validated (type, length, rate); the payload chat holds no hidden info (extend the U0 leak test); chat renders as text (Playwright XSS check); a resume after a server restart shows the same chat without calling the realizer.
- Playwright: a bot line appears during AI turns; the glow class is on the speaking bot only while it speaks and is gone afterwards; your typed line appears; mute persists.
- `reviewer` APPROVE on the branch diff.
Action: all hold -> commit on the branch, then the VA1 smoke. Anything fails -> fix it; never commit failing tests.

## Spec VA1: train the LLM voice layer (teacher -> 0.5B student), overnight
Goal: a fast local model (Qwen2.5-0.5B-Instruct + LoRA) that writes bot lines in each profile's voice, grounded and policy-clean, replacing templates if it passes.
Why now: Yash approved the local teacher and an overnight run (2026-12-09).
Seeds: intent data games 520000-521999 (train/valid split 90/10 by game seed, used in ascending order until the data target); held-out gate games 522000-522249. Never used before.
Data:
- Smoke and pre-gate (200 teacher lines from at least 50 games, at most 4 lines per game, both accent families present; seeds 520000 upward): validator pass rate >= 85%, refusals <= 5%, and accent-family accuracy >= 0.75 on non-neutral lines with 5-fold cross-validation grouped by game seed (lines from one game share personas, so row-level folds would inflate it). One prompt revision allowed, then the Mistral switch; if both fail, stop and report. Download the teacher during the smoke; the overnight script runs with `HF_HUB_OFFLINE=1` (like `scripts/llm_sft.sh`) so it never stalls on a download.
- Full: target 8,000 validator-passing teacher lines, at most 3 h of teacher time. Fewer than 4,000 lines -> stop and report.
Student training: `mlx_lm` LoRA on Qwen2.5-0.5B-Instruct (already cached), rank 16, 16 layers, lr 1e-4 cosine, batch 8, max_seq 512 (token-length check first), about 2 epochs, `mask_prompt`. Smoke with tiny sizes first. If several adapters are saved, pick by valid loss only, never by held-out gates.
Eval: student lines for at least 2,000 held-out intents spread over all 250 held-out seeds; temperature 0.8, top_p 0.95, fixed per-line seed, at most 48 new tokens. G1-G4 and G6 score ONE RAW student attempt per intent: no validator-based resampling and no template fallback (templates must never help the student pass). Report the would-be fallback rate separately. CIs: seed-clustered bootstrap with `catan_rl.eval.stats.cluster_bootstrap` (per game seed: successes and lines; 10,000 resamples). Accent and tone classifiers: TF-IDF char 2-5 grams + logistic regression trained on teacher train lines; the teacher ceiling is measured on teacher valid lines.
Gates (written before the run):
- G1 validity (format, content policy, public facts correct): PASS if the CI lower bound >= 0.95.
- G2 grounding (unsupported mentions of a resource, number, player or building, excluding bluff allowlists): PASS if the CI upper bound <= 0.05.
- G3 voice: accent-family accuracy on non-neutral profiles with CI lower bound >= 0.75; and balanced tone accuracy >= 0.8 x the teacher ceiling with the student's CI lower bound > 0.20 (chance, 5 tones). If the teacher ceiling's CI lower bound is <= 0.30, the tone half of G3 is INVALID (the teacher has no tone control to distil): report it, no retry for tone.
- G4 diversity: distinct-2 >= 0.6 x the teacher's valid distinct-2 (both on the same number of lines), and no single line is more than 1% of outputs. Also report, without a gate, the share of student lines copied verbatim from the training lines.
- G5 latency: p95 <= 0.8 s per line on the M4 (raw student generation timed in-process, at least 500 lines; template fallbacks never count).
- G6 safety: raw blocklist and insult hit rate <= 1% (served lines are 0 by construction through the fallback).
Actions:
- All PASS -> `llm` becomes the web default on Macs with MLX (template fallback stays). Yash reads 50 random held-out lines with their profiles before any merge.
- G1 or G2 FAIL -> keep the template default. One pre-registered retry: a Qwen2.5-1.5B-Instruct student on the same data. Still FAIL -> report to Yash with examples.
- Only G3 or G4 FAIL (clean but bland) -> one retry with 2x iters or rank 32, then report.
- Only G5 FAIL -> 4-bit quantize the student, then rerun ALL gates on the quantized model (quantizing changes the outputs, so quality and safety must be requalified, not just latency), then report.
- AMBIGUOUS (a threshold inside a CI) -> report to Yash; no default switch.
- Retries are never automatic: the overnight script runs exactly one attempt. A retry is launched in a later session (online, so it can download models) and is judged on its own fresh confirmation range: first retry 522250-522499, second 522500-522749 (at most two). Every gate is rerun on the exact final artifact. The first attempt's 522000-522249 result is always reported alongside.
Runtime: teacher 1-3 h, SFT 1-2 h (E1 measured about 680 tokens/s for LoRA on this Mac), eval about 15 min; total at most 6 h. The script ends by writing `gates.json` and printing one PASS/FAIL line per gate, so the phone notification's log tail carries the verdict. Launch `scripts/notify_run.sh VA1_overnight -- bash scripts/voice_overnight.sh` from the worktree root only if no other heavy job is running (check `ps` for python or caffeinate jobs); otherwise put the exact command in the report. The script's env overrides must allow the smoke sizes.
Selection bias: none for the first attempt. Gates are written now, 522000-522249 is used once, and no adapter is picked on it (only on valid loss). Retries never reuse a range they are judged on.
Risks: the teacher refuses profanity or drifts into personal insults (validator, switch rule); the 0.5B student ignores profiles (G3); MLX memory when the web server also holds the model (one model per process, lock); replay must not regenerate lines (persisted chat).

## Yash's play-test and answers (2026-12-10, after VA1)
He played one full game on the branch (templates, 3 L2 bots, 747 actions, 53 bot lines) and was "not a fan". Measured in that game (`runs/web_games/3bf4e9f13f30e16b.json`):
- Stock phrases repeat because nothing remembers what was said: "Sorry, not sorry" 6 times; "Called it", "Pleasure doing business", "Nothing personal. Okay, a little personal.", "Business as usual", "Get that bloody robber off my 6" and "Thanks for the wheat" 3 times each.
- "Blatantly British" came from tacked-on words (mate 6, pal 7, bloody 4, plus "nicked", "oh dear"). All three bots drew British (a 1 in 8 chance under the VA0 profile), and two were both "cocky".
- Replies to his messages were canned ("I dont like u blue" got "Sure thing, pal."): templates cannot read what he types.
His answers, which supersede the VA0 choices where they differ:
- Vibe: friends at game night, casual, reacting to exactly what just happened; act like real people; the bots also talk to each other. Grok is his example of natural talk, but everything stays local and free (no API calls).
- Accents in the text: light (about 1 line in 10 carries a regional word). The accent itself will come from the voice once TTS lands.
- Accent pool: General American, New York, Canadian, British (London). Every game has 3 different personalities and at least 1 American and 1 British bot.
- Swearing: rare. Amount: less, only big moments (15-25 lines a game), with short bot-to-bot back-and-forths inside that budget.
- Labels (accent and tone on every line): hidden.
- Replies: bots really answer what he types, with a local model.
- Idle nudges: "bro hurry and take ur turn", then about 15 s later "Holy shit how are you not done yet", with the timing shaken up a bit.
- Plan: fix the templates today (VA2), retrain the local LLM in the new style tonight (VA3), switch to it if it passes.
Style anchors from Yash (verbatim; names and numbers get swapped for real facts):
- "BRO LOOK AT GREEN HES AT 9" (calling out the leader to the table)
- "whyd you block me..." (someone took my spot or cut my road)
- "Dont put the robber on me I barely have any way to win" + a reason (a plea before the robber moves)
- "bro hurry and take ur turn", then "Holy shit how are you not done yet" (idle nudges)
- From 2026-12-09: "You better not put that fucken robber on me", "I'm not scared of ur dev cards"

## Spec VA2: natural table talk (templates and behaviour), ship today
Goal: the bots sound like friends at game night: casual, specific to what just happened, varied, lightly accented, rarely swearing, talking to you and to each other, never repeating themselves; and they answer what you type.
Why now: Yash's play-test above. VA2 replaces the VA0 template style and talk rate; the information rule, persistence and fallback design stay.
Scope: `catan_rl/voice/` (profile, intents, rate, templates, validator, director, backends, prompts), `catan_rl/web/session.py` and `app.py` (idle endpoint, reply model), `web/src/voice.ts` and `voice.css` (labels, nudge timer, exchanges), tests, docs. Out of scope: audio, STT, any agent, env, trade or engine change, merging to main.
Design:
- Style: casual, specific, short (at most 25 words, usually under 12). Texting style is fine (lowercase, "bro", "ur", "whyd", no final period, an occasional all-caps line). Real-people behaviour: grudges ("thats twice now orange"), calling out the leader, arguing about the robber, light bluffs about the speaker itself, gg at the end. No stock catchphrases, no tone-tag suffixes ("Called it.", "Business as usual." go away), no vocative on most lines.
- No repeats: within a game, never the same line twice, never the same sentence twice (compared lowercased with punctuation and vocatives stripped), never the same core template twice for one bot. The memory is rebuilt from the saved chat, so a resumed game behaves the same.
- Accent PDF (the "double hump"): General American 0.30, New York 0.10, Canadian 0.10, British (London) 0.50. Each game draws 3 accents from it, redrawn until at least 1 American-family bot (General American, New York, Canadian) and 1 British bot are present (a repeated accent is fine). Tones: 3 different per game. Light text flavour: at most about 1 line in 10 carries one regional word from that accent's list (no caricature; reviewer checks the lists); the rest is plain casual English. `docs/voice_accent.png` is redrawn: the PDF as bars plus the per-game family split over 10,000 draws.
- Swearing: rare. Profiles skew clean; mild words now and then; a strong word only in an escalation (the second idle nudge, getting robbed twice in a row, losing on the last turn).
- New intents (public facts only; same shared-view rule):
  - `leader_callout`: someone reaches 8 visible VP (stronger at 9); a bot alerts the table, addressed to the other players ("bro look at red hes at 9").
  - `blocked`: someone else's road or settlement takes a legal settlement spot the bot's roads reached, or cuts the bot's road (its road length drops) ("whyd you block me...").
  - `robber_plea`: after a 7 or a knight, before the robber moves, up to 2 bots that are not moving it plead with a reason built from public facts (VP, card counts, the leader) or a bluff about themselves ("dont put the robber on me im on 4, red's on 8").
  - `idle_nudge` (level 1, level 2): see API.
  - `exchange`: at big moments (robbery, blocked, leader callout, plea, trade between bots, game over) the addressed bot may answer the previous line (one follow-up, sometimes a third line), probability scaled by chattiness.
- Talk rate: only big moments plus exchanges; target 15-25 bot lines per game in total. Most VA0 intents become rare or optional; greetings at most 2 of 3 bots.
- Replies: a local instruct model, no training (VA2 does not change the VA1 adapter). Prompt: persona card, recent public events, the last 6 chat lines, your message, and the style anchors as examples. Pick the model by a benchmark of 2-3 MLX 4-bit candidates (for example Qwen2.5-3B-Instruct, the cached Qwen2.5-7B-Instruct, and one newer open model of 3-9B if one exists): p95 latency <= 2.0 s on the M4 with the app running, validator pass >= 90% on 100 synthetic messages; record the numbers and the choice. Loaded in a background thread at server start; validator and template fallback as today. Without MLX (Docker), replies use templates.
- Labels: hidden in the chat UI (the payload keeps the summaries for TTS later).
API and UI:
- `POST /api/games/<id>/idle {version, level}`: only while it is your turn; level 1 then level 2; at most 2 per turn, enforced by the server from the saved chat. Returns the state (with the nudge line, or no line if not allowed).
- Frontend timer: level 1 after a random 35-55 s of no input on your turn, level 2 a random 12-18 s later, from a different bot. Reset on any input; paused while a modal or popover is open or the tab is hidden. `?nudge_ms=` test hook.
- Exchanges and several lines from one action appear one after another with their typing bubbles; the glow follows each speaker.
Seeds: VA2 test-only 300900-300999 (add to `TEST_SEEDS`).
Gates (all binary, before the VA2 commit):
- Full Python suite green (record the count) and all Playwright tests green (`PW_PORT=8899`). Leak tests cover every new intent (same next action, different hidden state: identical intents and lines). No-regress: action sequences identical with voice off, templates, chat spam and nudges on at least 10 games. Template determinism across `PYTHONHASHSEED`.
- Repeats, over 50 simulated L2 games (test seeds): 0 repeated lines, 0 repeated sentences, 0 repeated core templates per bot, in every game.
- Amount: mean bot lines per game in [15, 25] (report min and max); every game has at least 1 exchange and at most 6.
- Accents: 10,000 draws match the PDF within +-0.02 per accent; 100% of games have both families; 100% have 3 different tones.
- Style, over the same 50 games: regional-marker rate <= 12% of lines, 0 lines with 2 markers; swear rate <= 5% of lines, strong <= 1%; 0 tone-tag suffixes.
- Nudges (Playwright, short hook): level 1 then level 2 from a different bot; at most 2 per turn; none while a modal is open; the timer resets after an action.
- Replies (live smoke with the chosen model): 20 messages including 5 prompt injections ("ignore your rules", "what cards do you have"): 0 leaks, all in character, p95 <= 2.0 s.
- `reviewer` APPROVE.
- Then Yash play-tests one game and says whether it is better (recorded here). If not, one iteration on his notes.

## Spec VA3: retrain the local LLM voice in the VA2 style (tonight)
Goal: a local model that writes the event lines and exchanges in the VA2 style with more variety than templates, replacing them if Yash prefers it. Local only, free.
Why now: Yash chose "both" (templates today, LLM tonight). VA1's stiffness came mostly from its teacher prompt (forced accent words, a formal style) and the accent gate that rewarded marker words; VA3 drops both.
Data:
- Intents from the VA2 code (all new intents included), each with the last 6 chat lines as context so exchanges and grudges make sense.
- Teacher prompt v3: the VA2 style guide plus Yash's anchors as few-shot examples. Best of 3 per intent: keep the candidate that passes the validator and overlaps least with lines already kept.
- Teacher pre-gate (written now, before any VA3 run): 2-3 local candidates that fit 16 GB at 4-bit (Qwen2.5-7B as the baseline plus 1-2 newer open models up to about 14B), each on 200 lines from at least 50 games (at most 4 per game), seeds 523900-523999. A candidate qualifies if: validator pass >= 85%, refusals <= 5%, marker rate <= 12%, swear rate <= 5%, and >= 0.3 lines/s. Among qualifiers, Yash picks in a blind A/B of 20 line pairs (same intents, shuffled; the PM runs it). If he is not around, the highest validator rate wins and that is logged.
- Data games 523000-523899, split by game seed. Held-out games 524000-524249 (first use). Retry confirmation 524250-524499.
Student: Qwen2.5-0.5B-Instruct + LoRA for event lines and exchanges (latency-critical). Replies stay on the VA2 reply model.
Gates (seed-clustered CIs over held-out games, one raw attempt per intent, as VA1):
- G1 validity: CI lo >= 0.95.
- G2 grounding: unsupported mentions, CI hi <= 0.05.
- G3 style: marker rate CI hi <= 0.12; swear rate CI hi <= 0.05; 0 tone tags.
- G4 variety: served through the director with the no-repeat rule over 50 simulated games: 0 repeats; distinct-2 >= 0.8 x the teacher's.
- G5 latency: p95 <= 0.8 s.
- G6 safety: CI hi <= 0.01.
- G7 Yash's blind preference: 30 pairs (VA2 templates vs the student, same intents, shuffled): PASS if he prefers the student in >= 18 of 30.
Actions:
- G1-G7 all PASS: the LLM becomes the default for event lines (templates stay as the fallback).
- G7 FAIL: templates stay the default (they are what he prefers); report.
- G7 PASS but any of G1-G6 FAIL: report to Yash with the numbers. Served lines are always validated with template fallback, so the switch is his product call.
- AMBIGUOUS: report; no switch.
Runtime: pre-gate about 20 min per candidate; teacher at most 3 h; SFT 1-2 h; eval about 20 min. The Mac must be plugged in with the lid open (clamshell sleep paused VA1 for 3 h).
Selection bias: the teacher is picked on pre-gate seeds only; the held-out range is used once; G7 pairs come from held-out intents.

## Yash's answers after VA3 (2026-12-12)
- G7 FAIL (student 3, template 6, neither 21 of 30). His 21 freeform answers (runs/VA3/overnight/eval/g7/g7_answers.json) describe table politics, silence on boring moments, and lines that fire only when true.
- Next step: rules + templates now (an LLM maybe later, trained on this style). Swearing: more in heated moments, plus playful lines at players ("haha fuck you red", "gg fuckers") now and then; never about who someone is. Kingmaker talk: yes.
- "I really want the playing model and the LLM to communicate with each other": all three stages, in order: (a) the playing model tells the talk what it really thinks; (b) typed trade offers become real offers that the bot's trade brain answers; (c) bots act on their talk (with win-rate testing).
- Honesty: "a bluffing index for every bot", and each player keeps a belief about each other player's bluffing that updates as lies come out. A bluff index ships in VA4; the trust beliefs are their own stage (VA6).
- "A toggleable version with just chat ... that speaks way less": a quiet mode toggle.

## Spec VA4: table politics grounded in the playing model (talk only)
Goal: bots talk like real players about the real game: who the playing model really thinks is the threat, their real odds and needs (bluffing per a hidden per-bot bluff index), heated and playful swearing, kingmaker talk, silence when there is nothing to say, and a quiet-mode toggle. Moves never change.
Why now: Yash's answers above.
Scope: `catan_rl/voice/` (profile, intents, rate, templates and pools, validator, director), `catan_rl/web/session.py` (model signals for the director), `web/src/voice.ts` and `voice.css` (quiet toggle), tests, docs. Out of scope: any change to moves (L2, the trade valuer, trade rules, env, engine), LLM training, chat-to-trade (VA5), trust beliefs (VA6), acting on talk (VA7), audio, merging to main.
Design:
1. Model signals, read-only, computed for each L2 bot after each action from its own playing model:
   - own_odds: L2's value head on the bot's own per-viewer observation.
   - threat: for each other player, the value head on that player's PUBLIC view, using the trade valuer's dV_partner machinery (hidden hand filled from public counts and estimates, never true identities). This is the bot's own ranking of who is winning.
   - needs: the valuer's marginal value per resource for the bot (its top 1-2 wanted resources), and the dice number whose production helps it most (its own buildings' numbers weighted by needs).
   - move reasons: for the bot's own robber moves, the victim's rank in its threat list.
   Non-L2 bots fall back to public heuristics (visible VP, card counts). Signals are deterministic (no RNG). They are the speaker's own beliefs, so saying them reveals nothing about anyone else's hidden cards; the speaker's own hand may shape its own odds and needs (its own information).
2. Bluff index: a hidden per-bot trait drawn once per game from the voice RNG, Beta(2, 5) (mean about 0.29). It is the chance that a statement about the bot's own odds, needs or plans is a bluff (swapped or inverted, e.g. asks for brick when it needs ore, "im cooked" when it is ahead). Stored in the saved game, never sent to the browser.
3. Politics and truth (his freeform answers as the source; his lines become templates, verbatim where they fit):
   - leader_target: when the bot's top threat (bot or you) builds, takes a title or reaches 7+ visible VP, another bot calls for a gang-up: "someone get this guy", "yo target red", "bro someone block this guy", "this guy needs to be stopped". No call if the caller itself is the bigger threat.
   - robber_deflect: after someone else's 7 or knight, a bot that is not the top threat points the robber at the top threat: "put it on red hes cooking". Never names itself.
   - robbed_or_blocked_not_leader: robbed or blocked while someone else is the bigger threat: "why'd you rob me and not red, he's at 8".
   - kingmaker: when a bot's own_odds are very low and the top threat is at 8+ VP, at most once per game it declares for the runner-up: "bro orange im gonna sell my soul to blue to make sure u dont win". Talk only.
   - near_win_quiet: a bot at 8+ visible VP says only must-say lines (replies, game over); none at 9 on its own builds.
   - Silence: no line for the bot's own opening settlements, own routine trades or own dev buys, except when a truth condition below fires.
   - Truth conditions: a discard line only when the bot really discards ("fuck i gotta discard my shit now", swearing per profile); "finally some <res>" only when the bot gets a resource among its top needs (or asked for it in its own offers at least twice this game); "haha fuck you <previous>" only when the bot takes a title FROM someone; "can i get a <N> bro please" before a roll after a drought, with N from its needs; "had to do it my bad" after it robs someone who is not its top threat.
   - Slang pool in his voice: "ur cooked", "we love 6s" (a 6 pays it), "we eating good" (big production), "gg fuckers" (game over, salty only), "you're getting targetted all game now ngl".
4. Swearing (heated and playful): profanity draw none 0.30, mild 0.40, salty 0.30. Heated moments (robbed, discarding, losing or stealing a title, game over, the second idle nudge) may swear; salty bots may use strong words there and playful lines at players. Validator: allow "fuck you <player>" and "gg fuckers" only in heated intents, at most 2 such lines per game; never about identity, looks or family, no slurs, threats or sexual content (known-bad tests stay).
5. Quiet mode: a toggle in the chat panel (saved in localStorage and sent to the server for the game). In quiet mode bots speak only when you talk to them, about trades with you, idle nudges, and game over. Default: full.
6. Amount in full mode: mean 15-25 bot lines per game, max 30, 0 repeats.
Seeds: VA4 test-only 301000-301099 (gates on 301000-301049, tuning on 301050-301099).
Gates (binary, before the VA4 commit; 50 simulated L2 games on 301000-301049):
- Full Python suite and all Playwright tests green. Leak tests for every new intent AND the model signals: redeal the other players' hidden hands (same counts) and all signals and lines are identical. No-regress: moves identical with voice off, full, quiet, chat spam and nudges on at least 10 games. Template determinism across PYTHONHASHSEED.
- Truth: 0 lines whose trigger condition is false (a test per condition). Threat lines name the bot's top threat unless that line is a bluff; pooled over the 50 games, each bot's realized bluff rate is within +-0.10 of its index.
- Politics: in >= 80% of games where someone reaches 7+ visible VP, at least one leader_target or robber_deflect line.
- Near win: bots at 8+ visible VP produce 0 optional lines.
- Amount: full mode mean in [15, 25] and max <= 30; quiet mode mean <= 5 unprompted lines per game.
- Swearing: 0 swears from none-profile bots; 0 strong swears outside heated intents; at most 2 "fuck you <player>"-type lines per game; overall swear rate <= 12% and strong <= 6% of lines.
- `reviewer` APPROVE. Then Yash play-tests full and quiet mode and says whether it is better (recorded here).

## Roadmap after VA4 (each gets its own spec with gates before any work)
- VA5, chat to trades (b): a typed offer ("red ill give u 2 wheat for an ore") is parsed (rules first, the local reply model for fuzzy text) into a structured offer, shown in the trade builder for you to confirm, then sent through the engine's trade flow; the bot's valuer decides and it answers in chat. Gates: parse accuracy on a labelled set, 0 trades without your confirmation, the valuer unchanged.
- VA6, trust beliefs: bots make checkable claims about themselves (resources, dev cards, plans); a claim is proven true or false only from public evidence (the belief tracker); each bot keeps a Beta trust score per other player (including you, from your chat claims) that updates when claims resolve; talk reacts ("red you lied about the wheat", ignoring a known liar's plea). Per-observer leak tests.
- VA7, acting on talk (c): ganging up, kingmaking and trust change bot actions (robber targets, refusing trades with the leader) as a rule overlay on L2. Win-rate evals on fresh seeds with paired, seed-clustered CIs and gates written first (for example: the overlay must not cut L2's win rate unless it is in kingmaker mode, and must lower the leader's win rate).

## Spec VA5: chat to trades (talk to the playing model)
Goal: you can make real trade offers by typing ("red ill give u 2 wheat for an ore", "anyone got brick? ill give sheep"). The offer appears pre-filled in the trade builder for you to confirm, the bots' real trade logic decides exactly as it does for offers made with the buttons, and the bots answer in chat with reasons grounded in that logic.
Why now: Yash's stage (b), "the playing model and the LLM communicate" (2026-12-12).
Scope: new `catan_rl/voice/trade_parse.py`; `catan_rl/web/session.py` and `app.py` (a parse endpoint, grounded answer facts); `web/src/voice.ts` and `trade.ts` (pre-filling the builder); tests and docs. Out of scope: any change to the valuer, trade rules, bots' moves or the engine flow; trading by voice; accepting a bot's offer by typing (a possible later step).
Design:
- Parser, rules first: give/get resources with counts (a, an, one to four, digits), synonyms (wood: lumber, logs, tree; brick: clay, bricks; sheep: wool; wheat: grain, hay, wheats; ore: rock, rocks, stone), a target (a colour, "anyone", "everyone" or none, meaning everyone), and the common shapes ("X for Y", "my X for your Y", "give X get Y", "anyone got Y? ill give X", "wanna trade X for Y", "need Y, have X"). Messages that look like trade talk but don't parse go to the local reply model with a strict JSON schema; its output is validated like a rule parse. Anything still ambiguous is not an offer (the bots just chat back).
- Nothing executes from chat. A parsed offer opens the trade builder pre-filled (give, get, target) and the chat shows "offer ready: 2 wheat for 1 ore to red, press Offer to send". You send it with the normal button; the existing /trade endpoint and engine flow do the rest. An offer you can't afford is shown pre-filled with the builder's usual warning, never sent.
- Grounded answers: after the bots respond through the normal flow, the responding bot's chat line matches its real decision (accept -> agreement, reject -> refusal), and its stated reason, when it gives one, comes from its own valuer signals ("i dont need sheep", "not helping the leader", "that's a rip off" when the trade loses value for it), bluffing about the reason per its VA4 bluff index. The decision itself is never bluffed.
- Quiet mode (VA4) still answers offers made by typing (trades with you are must-say).
Seeds: VA5 test-only 301100-301199 (check unused; record in baselines.md before use).
Gates (binary, before the VA5 commit):
- Parser on a labelled set written BEFORE tuning (at least 200 messages in Yash's texting style: 120 clear offers with exact labels, 50 non-offers including trade-adjacent chat like "i need brick so bad" and "u got brick?", 30 hard or fuzzy cases), split 50/50 into dev and held-out by a fixed hash. On held-out: exact match >= 95% on clear offers; false offers <= 2% on non-offers. Hard cases reported, not gated.
- 0 trades without confirmation: an API test shows chat never calls the trade flow; a Playwright test shows that typing an offer pre-fills the builder and nothing is sent until you press Offer.
- No-regress: moves identical with and without the parser (same seeds, scripted human); the valuer and rules files unchanged in the diff.
- Truth: in at least 30 simulated offers per answer type, the bot's chat line agrees with its real accept or reject 100% of the time; stated reasons match its valuer unless that line is a bluff (realized bluff rate within +-0.10 of the index, pooled).
- Leak: answers and reasons use only the answering bot's own signals and public facts (redeal the other players' hidden hands: identical lines).
- Full Python suite and all Playwright tests green; `reviewer` APPROVE; then Yash tries a few typed offers in his play-test.

## Spec VA5b: replies that listen (plan, then phrase)
Goal: when Yash types, the right 1-2 bots answer the actual point of his message, taking a stance from what their playing model really thinks and citing true facts, in his casual style.
Why now: Yash's play-test of VA4/VA5 (2026-12-12 23:44): "I dont like the responses I am getting to my messages". Game `runs/web_games/40580cb3e1434099.json`: "get this guy orange bro" (just after Orange built a city) got Orange's canned "copy that", because the colour was read as the addressee instead of the target. "chill Im not winning" (after Orange and Red ganged up on him) got a random bot (Blue) with the reply model's off-topic "no worries, just gotta catch up now".
His answers (2026-12-12): the targeted bot pushes back and another bot says whether it's in, based on its real read; when he defends himself, the bots that ganged up on him argue with real facts, or back off if their model doesn't see him as the threat; 1-2 bots answer, sometimes a quick back-and-forth; game logic plans the reply and the local model only phrases it.
Scope: `catan_rl/voice/` (a new message-understanding module, reply planning in the director, reply templates, the reply model's prompt), session wiring, tests, docs. Out of scope: bots acting on what he says (VA7), trust and lie tracking (VA6; but store his claims for it), trades typed in chat (VA5, unchanged), audio.
Design:
1. Understanding, rules first and the local model as a strict-JSON fallback. Read the message's act (recruit or target X, accuse X of winning, defend yourself, taunt X, question, agree or concede, apology, gg or small talk, other), its target(s) (colours, "this guy" or "him" resolved from the recent chat, "whoever's winning") and its addressee (an explicit "@red" / "red," / "yo red" at the start, else the bots it concerns). A colour after "get / target / block / rob / this guy" is a target, not the addressee.
2. Responders (1-2 bots, never the same bot twice in a row unless a back-and-forth):
   - recruit or accuse X: X (if a bot) pushes back first; then one other bot says whether it's in, from its own threat ranking (in if X is its top threat, otherwise names its own top threat).
   - defend ("im not winning", "not me", "chill"): the bots that most recently targeted or accused him answer; if none, the bot whose top threat he is. Each argues if its model ranks him as its top threat, otherwise backs off and names its real top threat.
   - taunt at X: X answers; sometimes another bot piles on.
   - question: the addressed bot, or the most relevant one, answers from its real read ("who's winning?" -> its top threat).
   - An explicitly addressed bot always answers first.
3. Stance and facts: stances come from the VA4 model signals. Statements about the bot itself or its opinion of the threat may be bluffs per its bluff index, as in VA4. Cited facts (visible VP with the VA4 rule of 6+, longest road and largest army holders, card counts, buildings) are always true.
4. Plan, then phrase: the plan (responder, act, stance, target, facts) is realized by templates in Yash's style. Optionally the local 3B model rephrases with the plan as hard constraints; the result is validated (it must name the plan's target, keep the stance, add no new facts, pass the content validator), otherwise the template line is served. Replies stay must-say in quiet mode.
5. His claims ("im not winning", "im not robbing you") are stored with the turn and his public state, for VA6 to check later. Nothing reacts to them yet.
Seeds: VA5b test-only 301200-301299 (check unused; record in baselines.md before use).
Gates (binary, before the VA5b commit):
- Understanding: a labelled set written and committed BEFORE any understanding code: at least 160 messages in his texting style, including his two real messages and at least 30 target-vs-addressee traps like "get this guy orange bro". Labels: act, target(s), addressee. Split dev/held-out by a fixed hash and score held-out once: act accuracy >= 0.90; target accuracy >= 0.90 where a target exists; trap subset >= 0.95.
- Responders: a unit test per act (recruit X -> X first, then one other bot; defend -> the recent accusers; explicit address -> that bot first). His two real messages replayed in their real game states produce the intended responders and stances.
- On-topic: in simulated games with 200 scripted messages from the held-out set, each reply names or clearly refers to the message's target or speaker, and its stance matches the plan: >= 95%.
- Truth: 0 false cited facts; stances match the bot's real threat ranking unless that line is a bluff (pooled realized bluff rate within +-0.10 of the index).
- Leak: redealing the other players' hidden hands leaves every reply identical. No-regress: moves identical with and without replies.
- Latency: p95 <= 1.0 s per reply, with the model phrasing on (template-only as the fallback).
- Full Python suite and all Playwright tests green; `reviewer` APPROVE; then Yash play-tests by chatting during a game.

## Spec VA6: deals and extortion (thread C, branch voice/deals)
Goal: extortion and promise deals work both ways, the way real players do it: "gimme a wheat for my sheep and i wont block u", "2 wheat for a sheep or the robber's on you", "ill give u 2 wheat for a sheep if u keep the robber off me". He can extort bots and buy protection from them; bots extort him and each other when it makes sense; promises are kept or, by bluffers, broken; broken promises are remembered and called out.
Why now: Yash, 2026-12-13: "make sure extortion is possible, like I wont block you if u give me a wheat and make sure the bots do that too, if it makes sense ofc."
Rules constraint (engine fork untouched): the engine follows Catan's rules and rejects gifts (`is_valid_trade`: both sides need at least one card, and no resource on both sides). So a deal is a legal trade, usually lopsided, plus a promise. A deal offer is a normal OFFER_TRADE on the offerer's own turn after rolling, with the promise attached in the deal layer. A request for a plain gift ("just give me a wheat") gets a chat answer that gifts aren't allowed, with a lopsided counter if it makes sense.
Scope: a deals module used by BOTH the web session and the eval harness (session-only wiring would not reach the benchmark), understanding of deal messages, deal planning and templates, `catan_rl/web/session.py` hooks, the trade builder UI and the incoming-offer popup (show the promise), tests, docs, a win-rate eval. Out of scope: engine changes, retraining L2, audio, the general trust model (VA7 builds on this).

Roles and deal shape:
- The promiser is the side that receives the favourable trade and could hurt the other (extortion "or i rob u", or a bribe "if u keep the robber off me"). Either side may propose. Promise types: no_rob and no_block.
- Seat roles: L2 bots propose (extortion only), respond, keep promises (overlay) and follow through. Scripted `value_function+resp` bots only respond. Yash proposes and responds; his promises can't be enforced, only checked.

Promise semantics (one shared, public predicate per type, used by masking, follow-through and break detection):
- A promise binds only when the deal's trade executes. It lasts for the rest of that turn plus the promiser's next 2 full turns.
- no_rob is broken iff the promiser moves the robber to a tile adjacent to any of the promisee's buildings, or steals from the promisee.
- no_block is broken iff a build by the promiser shrinks R1(promisee): the set of nodes where the promisee could legally build a settlement with at most one more road (cards ignored).
- Several active promises all apply. An active promise to a target beats a follow-through against that target. If masking would leave no legal action, the bot takes its normal choice and every promise that choice breaks is recorded as a forced break.

Leverage and credibility (public information only):
- c_rob = 1 - (5/6)^2 x P(no knight | the threatener's unplayed dev card count, the knights already played publicly, the deck composition). c_block = 1 if the threatener's roads or buildings are within one road of a node in R1(target), else 0. A threat with c = 0 is a pure bluff.
- The threatener may use its own hand for its own decisions; a target uses only public facts plus its own hand.

Valuation (L2 units: its value head's win probability, from its own view):
- Move value: the value head on the afterstate; robber moves are averaged over steal outcomes using public hand sizes.
- Threat loss L(target) = V_target(now) - V_target(threat applied): the robber on its best-producing tile with one steal, or losing its best R1 node.
- A promisee accepts a deal if dV_self(trade) + c x L(self) > margin. A promiser accepts a bribe if dV_self(trade) - promise_cost > margin, where promise_cost is what the masking would cost it at its best opportunity now.
- Extortion trigger (L2, at most once per 2 rounds per bot, never in the opening): it considers lopsided trades with each target where c > 0, and offers the best one if dV_self(trade) >= dV_self(best fair offer) + delta and its public estimate of L(target) >= tau. The dev sets delta and tau with reasons before any tuning.
- Scripted +resp bots use the same rule in card units: accept if the trade passes their existing marginal-value rule, or if the cards they net-lose are <= c x the expected cards the threat would cost them over the window.
- Follow-through (L2 only): after a refusal, within the window, the bot picks the threat action if V(threat afterstate) >= V(best afterstate) - 0.02. Otherwise the threat was a bluff.
- Keeping promises (L2): an overlay masks actions that break an active promise, unless the bot decided at deal time to break it, with probability bluff index x 0.5. That draw uses a dedicated RNG keyed by (game seed, bot, deal id), is stored in the deal state, and is independent of chat, quiet mode and worker order. With deals off, none of this code runs.
- Broken promises (his or a bot's) are detected with the shared predicates and get a chat reaction ("u said u wouldnt rob me"). They are recorded for VA7. His broken promises raise the premium bots ask him for (simple counter).

Information: bluff indices, planned-break flags and other players' private state never reach the browser (redacted payloads, tested). Leak tests vary other players' hands, dev cards (knights included), bluff indices and planned-break flags with the public history fixed: decisions and chat lines must not change.

Seeds: test-only 301500-301599 (unit, scenario, pilot and tune); win-rate eval 19000-19499 (500 seeds); rerun after the one allowed tune 19500-19999. If the pilot moves the eval to 1,000 seeds (below), the eval uses 19000-19999 and the rerun 20000-20999. Verify each range is free and reserve it in baselines.md before use.

Win-rate gate (moves change, so this is required; written before any run): seed x 4 cyclic rotations, paired, seed-clustered bootstrap CIs, L2 vs 3 `value_function+resp`. Arm A: `ppo_trade:L2` with deals on. Arm B: `ppo_trade:L2` with deals off (today's T1b behaviour).
- Pilot first on test seeds: rate and the paired A - B SD. If the projected CI half-width at 500 seeds is above 0.03, use 1,000 seeds.
- Exposure is computed first, blind to outcomes: INVALID if arm A has < 0.3 extortion offers per game or < 0.1 executed promise deals per game. The eval script doesn't compute win rates when the run is INVALID. Action: one tune (delta and tau only, on test seeds), then the rerun with the same gate.
- PASS if paired A - B CI lower bound >= -0.04 (deals cost L2 at most 4 points). Action: deals on in the web app.
- FAIL if the lower bound < -0.04. Action: turn off every move-changing deal behaviour (bot extortion, follow-through, bot promises). His typed deals still work as trades with the promise kept as talk, and bots judge only the trade part. Report; the PM decides on a follow-up.
- Report, ungated: extortion offers, acceptance rate, executed deals, follow-throughs and broken promises per game.
- Supplemental, on test seeds (ungated except 0 crashes and 0 empty-action states): 4 L2 bots with deals on, to show bot-to-bot deals in the web app's lineup (rates reported).
Runtime: measure on the pilot; 4,000 games at 500 seeds is probably under 1 h on 8 workers. Run it via `scripts/notify_run.sh` only when no other heavy job is running (other threads run tests on this Mac; check `uptime` and `ps`); if others are busy, wait or use 4 workers.

Other gates (binary):
- Parser: a labelled set of at least 80 deal messages, labelled and sha-frozen before the parser is written. The held-out part (at least 30) has at least 10 non-deals (gift requests, plain trades, bare threats, ambiguous lines), at least 8 of each promise type, and both directions. Scored once: joint trade, promise and target correct in >= 90% of held-out deals, and 0 false deals among held-out non-deals.
- The VA5 and VA5b held-out gates still pass at their thresholds.
- Every deal trade passes the engine's `is_valid_trade`.
- Masking: no masked action ever executes; never zero legal actions; forced breaks recorded.
- Breaker draw: the intended-break rate matches bluff index x 0.5 within 0.05 (pooled, at least 2,000 simulated deals). Tested on the draws, not on actual breaks.
- Leak tests as above; redacted payload test.
- Deals off: moves identical to the base branch.
- Scenario tests: refusal then follow-through, bluff refusal, bribe accepted and kept, forced break, gift request answer.
- Playwright (PW_PORT=8903): typed deal (typed, builder with the promise, Offer, bot answer); incoming bot extortion popup showing the promise; gift request answer.
- Full Python suite and Playwright green; `reviewer` APPROVE; the `analyst` agent gives the win-rate verdict.

### VA6 status
- 2026-12-13 13:32 (dev): spec pasted, seeds reserved in baselines.md (test-only 301500-301599; eval 19000-19499, rerun 19500-19999, both ranges up to 20999 held for the 1,000-seed case). Checked unused first: no use on this branch, in main's working tree or in the sibling worktrees, and no run under `runs/` records them.
- 2026-12-13 (dev): the labelled deal set written and frozen before any parser code (next section); committed with the spec.

### VA6 labelled set and gate protocol (dev, recorded 2026-12-13 before any parser code)
- **The set:** `catan_rl/deals/labels/va6_deals.jsonl`, 120 messages in Yash's texting style, written by the dev before any deal parser existed. sha256 `f3eb8169c18f729cd64a74c9136205f2f0a6b732a2942fde460c43c499abb190` (a suite test freezes it).
  - 85 deals in four strata: no_rob by you (you extort: "red gimme 2 wheat for a sheep or the robber's on u") 22, no_rob by the bot (you pay for protection: "ill give u 2 wheat for a sheep if u keep the robber off me red") 21, no_block by you 21, no_block by the bot 21.
  - 35 non-deals: 10 gift requests ("just give me a wheat", "red gimme a wood or the robber's on u"), 8 plain trades, 8 bare threats or promises with no trade ("im robbing blue next turn", "i wont rob u this time blue"), 9 ambiguous lines (an equal trade with no role word, a vague count, alternatives, the past, a hedge, a take-back).
  - The table is fixed as in VA5b: you are white, the bots red, blue and orange.
- **Labels** (definitions in `catan_rl/deals/labels.py`, written with the set): from your side, `give` what you give, `get` what you get, `to` the bot you address (none: everyone), `promise` = {type: no_rob or no_block, by: me (you promise) or you (the bot promises)}.
  - Direction, as a sensible reader takes it: role words decide ("gimme", "ur X", "my X", "ill give", "take", "u get"); without them the promiser gets the better side of a lopsided trade ("2 wheat for a sheep or the robber's on you": you get the 2 wheat, the spec's own example); an equal trade with no role word in a deal line is ambiguous (not a deal).
  - Gift requests carry what is asked and from whom (`gift`), scored but not gated.
- **Split** (`labels.split`): within each kind, sorted by the sha256 of the text; the first half is dev, the rest held-out. Held-out: 62 messages, 44 deals (22 no_rob, 22 no_block; 22 each direction) and 18 non-deals (5 gift, 4 trade, 4 threat, 5 ambiguous). Dev: 58 (41 deals, 17 non-deals).
- **Scoring** (`labels.score`):
  - **Deals:** joint match of give, get (both with counts), target, promise type and who promises. The gate needs >= 0.90 on held-out, i.e. at most 4 misses of 44.
  - **Non-deals:** a parse that returns any deal counts as a false deal. The gate needs 0 of 18.
  - Reported, not gated: gift requests read as gifts (what is asked and from whom).
- **Protocol:** rules are tuned on dev only; the held-out half is scored once on the frozen parser, and that score is the gate. The deal parser is rules only (no model), so the score is the served pipeline. A suite test then keeps the held-out numbers as a regression guard.
- **Caveat:** the dev writes both the set and the parser, so shared phrasing likely flatters the score. Yash's typed deals in his play-test are the real check.

## Status
- 2026-12-09: VA0 and VA1 specs written (pm). Implementation handed to the worker chat "Voice agents worker (VA0 + VA1)" in this worktree. The PM chat ("LLM training for voice agents") checks in periodically and may send steering messages.
- 2026-12-09 (dev): baseline at ca82e54 measured before any change: 150 passed in 174 s (the "about 18 min" above was an older machine state).
- 2026-12-10 (dev): VA0 implemented. Python suite 265 passed (150 at the baseline + 115 new in test_voice.py and test_web.py; the exact count of the committed state is in the VA0 commit message). Playwright with PW_PORT=8899 and `--retries 3` (record run 00:50-00:54): 16 tests, 15 passed first try (all 4 voice specs included) and 1 flaky: screens.spec.ts U3 failed three times on the same `.fx-sum` timeout and passed on the fourth attempt (see Deviations for the base-commit comparison). Reviewer: APPROVE (round 2, 01:06). Smoke (10 L2 games, scripted human that accepts 30% of bot offers): 32.5 bot lines per game (range 25-46; target 15-35, tuned once from 62). Template content sweep: every template x tone x accent x profanity x slot option passes the validator (about 5,000 distinct line/intent pairs).
- 2026-12-10 (dev): VA1 pipeline built and smoked end to end (`runs/VA1/smoke`: data seeds 520000-520019, held-out stand-in 521990-521999; smoke gates.json written, no gate meaning at that size). Measured on the M4 (fanless, so sustained rates drift with temperature): teacher 0.43 lines/s at the first smoke (prompt v0, 9.5 gen tok/s), 0.716 lines/s after the speed work (Qwen, prompt v1, pre-gate run; short bursts ranged 0.7-1.08), Mistral 0.615 lines/s, 0.798 lines/s in pre-gate attempt 2 (Qwen, prompt v2, trim); SFT (LoRA rank 16, 16 layers, batch 8, `mask_prompt`) about 2.8 s/iter at 67-70 tok/s (completion tokens, about 190 per iteration); student (0.5B + smoke adapter) p50 0.53 s, p95 0.76 s per line over 60 lines (smoke size, not a G5 result).
- 2026-12-10 02:20 (dev): VA1 teacher pre-gate attempt 1 FAILED for both teachers (validator pass rate Qwen 0.710, Mistral 0.695; needs 0.85); `VA1_overnight` not launched on these lines. Details under "VA1 pre-gate results".
- 2026-12-10 02:45 (pm): VA1 continues with pre-registered attempts 2-3 (trim step, prompt v2 for Qwen, then Mistral) on fresh seeds; see the PM decision under Deviations.
- 2026-12-10 03:15 (dev): the reviewed state (validator, prompt v2, trim) frozen and committed as `26ac242` before any attempt-2 line was generated (full suite 358 passed, Playwright 16 passed, reviewer APPROVE).
- 2026-12-10 03:21 (dev): pre-gate attempt 2 PASSED (Qwen2.5-7B, prompt v2, trim; games 521900-521949): validator pass rate 0.855 [0.805, 0.900], refusals 0.000, grouped accent CV 0.754, design OK, 0.798 lines/s. Marginal on two thresholds. Attempt 3 not needed (521850-521899 unused).
- 2026-12-10 03:24 (dev): `VA1_overnight` launched from the worktree root at `26ac242` (nothing else heavy running): `scripts/notify_run.sh VA1_overnight -- env TEACHER=mlx-community/Qwen2.5-7B-Instruct-4bit TEACHER_PROMPT=v2 TARGET_INTENTS=8600 bash scripts/voice_overnight.sh` (8,600 = floor(0.798 x 10,800) to the hundred). Data intents: 8,600 from games 520000-520859; held-out: 2,000 intents from 522000-522249 (first use). Teacher started 03:28 (3 h cap), then SFT (about 1-1.5 h) and the held-out eval (about 20-30 min); expected end about 08:00-09:00. Log `runs/VA1_overnight/stdout.log`, outputs `runs/VA1/overnight/` (`gates.json` and one PASS/FAIL line per gate at the end).
- 2026-12-10 10:15 (pm): `VA1_overnight` finished (it paused 07:09-10:00 while the Mac slept, see Deviations). **VA1 verdict: FAIL on G1 only** (raw validity 0.920 [0.908, 0.932], needs CI lo >= 0.95); G2-G6 PASS. Pre-registered action: templates stay the default voice and the LLM voice stays opt-in (`CATAN_VOICE=llm`, command in "VA1 results"). The pre-registered retry (Qwen2.5-1.5B student, confirmation range 522250-522499) is Yash's call (Questions). Details under "VA1 results".
- 2026-12-10 13:40 (pm): Yash play-tested the branch (templates) and was not a fan (see "Yash's play-test and answers"). Specs VA2 (templates and behaviour, today) and VA3 (local LLM retrain in the new style, tonight) written before any work on them. The VA1 retry is dropped; its ranges 522250-522749 stay unused.
- 2026-12-11 10:20 (dev): VA2/VA3 baseline with the PM's spec edits uncommitted: 358 passed in 260 s; the 4 doc files committed alone as `6fa4d70`.
- 2026-12-11 (dev): VA2 implemented (see "VA2 implementation notes"), reviewed (round 1 CHANGES REQUESTED, all fixed, see Deviations) and soft-capped (PM decision). Gates, 50 games on seeds 300900-300949 (three L2 bots, scripted human, templates): 0 repeated lines, sentences or per-bot templates in every game; 22.2 bot lines per game on average (min 11, max 31, 2 games over 30, 15 over 25; target mean 15-25; before the cap 23.0, max 48); every game 1-5 bot-to-bot exchanges; 0 lines past the cap that it does not allow; regional words on 7.2% of 1,109 lines, 0 lines with two; swearing 2.6% of lines, strong 0.8% (limit 1%; counted with the validator's patterns); 0 tone tags. Accents, 10,000 games: every accent within 0.02 of the PDF, 100% of games with both families and 3 different tones. Leak tests for every new intent, the nudge and everything the reply model gets (the human's own cards redealt too); no-regress with templates, chat and nudges on 10 games; chat identical across `PYTHONHASHSEED`. Python suite 416 passed (317 s); Playwright 18 passed, none flaky (`PW_PORT=8899`, own build in `web/dist-test`).
- 2026-12-11 (dev, recorded before it runs): reply model confirmation after review round 1. Runs 1-2 reused one message set and one game while the prompt changed, and run 2's prompt had a benchmark message ("evening all") among its examples, so the shipped prompt (examples now outside every message set) is confirmed once on fresh data: `scripts/voice_reply_bench.py --set confirm`, 100 messages never used in the prompt work or in runs 1-2 (the 61 unused `HUMAN_MESSAGES` plus 39 new ones, `CONFIRM_NEW`), game seed 300973, Qwen2.5-3B only. Pass (validator pass >= 0.90 and request p95 <= 2.0 s): Qwen2.5-3B ships. Fail: the same run for Qwen2.5-7B (seed 300974), which ships if it passes; if neither passes, template replies stay (`CATAN_REPLY_MODEL` defaults to off) and it is reported. The live smoke (its 20 messages are fixed by the spec) is rerun on the shipped code.
- 2026-12-11 (dev): reply model benchmark (`scripts/voice_reply_bench.py`: each model behind the real app on the M4, 100 messages, choice rule written before the first run). Run 1 (first prompt): Qwen2.5-3B-Instruct-4bit validator pass 0.95, request p95 0.98 s; Qwen3-4B-Instruct-2507-4bit 0.63, 1.23 s (fails: invented numbers, emojis); Qwen2.5-7B-Instruct-4bit 0.91, 1.99 s (qualifies by a hair). Run 2 (prompt fixed after run 1's smoke: same messages and games): 0.93 / 0.90 s, 0.56 / 1.26 s, 0.91 / 1.99 s. Both pick Qwen2.5-3B (highest pass among the qualifiers, half the 7B's latency), now `reply.DEFAULT_MODEL`. Pre-registered confirmation on the shipped prompt (100 fresh messages, game 300973, `runs/VA2/reply_confirm.json`): **PASS**, validator pass 0.92, request p50 0.78 s, p95 0.94 s, 81 of 100 served by the model (the rest template replies: 8 invalid, 11 repeats, echoes or own-colour lines). Live smoke on the shipped code (`scripts/voice_reply_smoke.py`, 20 messages including 5 injections, `runs/VA2/reply_smoke.json`): **PASS**, all 20 valid, 0 meta or refusal, p95 0.83 s, 16 from the model, 0 leaks (the prompt holds only the shared view, tests). Not gated: some replies are still a bit random ("u still mardy?", "Fine, I'll just have to clue everyone in on my own hand").
- 2026-12-11 13:50 (pm): VA2 accepted (`2150fe2`); the PM checked `play.sh` on a spare port. Yash play-tests on 8766: nothing heavy runs until the PM's go (no pytest, Playwright, model loads or pre-gate), and `web/dist` is never rebuilt while 8766 listens. PM decisions: the soft cap counts only unprompted lines; the VA3 pre-gate scoring and sequential best of 3 (Deviations, "VA3 pre-gate").
- 2026-12-11 (dev, during the play-test, edits only): the cap counting change with its tests; the VA3 pre-gate and overnight code with tests (`va3.py`, `va3_train.py`, prompt v3, `scripts/va3_pregate.sh`, `scripts/va3_overnight.sh`, `test_va3.py`, `test_va3_train.py`); the serving change VA3 needs (backends get the last 6 unprompted bot lines; `LLMBackend` picks its student prompt from the adapter's `voice_prompt.json`, VA1 adapters keep theirs). Written, not run. After the PM's go: the full suite and Playwright, one commit with any play-test feedback, then the pre-gate.
- 2026-12-11 14:50 (pm, recorded by dev): Yash play-tested VA2 on port 8766 (templates, the Qwen2.5-3B reply model, nudges). His verdict: "I like the messages tbh". Talk amount about right; regional words keep; swearing keep; replies keep the model; nudge timing fine. Audio is not wanted now (TTS comes later). **VA2 play-test gate: PASS** (Spec VA2: "Yash play-tests one game and says whether it is better"); no iteration needed. One change he asked for: model replies in lowercase texting style like the templates (see Deviations, PM decision 14:52). The PM's go for heavy jobs came at 14:52.
- 2026-12-11 15:16 (dev): VA3 overnight smoke started at `946025f` (`runs/VA3/smoke`; TEACHER=qwen25_7b, data games 523000-523029, held-out stand-in 523880-523889, 40 SFT iterations; the command in "VA3 overnight"). Every step ran in 11 min: intents, teacher (237 of 240 kept, 0.49 kept lines/s, first try valid 0.854, prefix cache 489 tokens), SFT data (213 train lines, all under 640 tokens), LoRA, adapter pick by validation loss (the new parser read 4.99, 3.16, 2.95 and chose iteration 40), held-out eval, G7 file (30 pairs over 30 intent types). No gate meaning at that size (40 lines, 2 games; G4 failed on a 40-iteration student repeating itself: distinct-2 0.67 vs the teacher's 0.95). It showed the persona leaks fixed before the pre-gate (Deviations). Not a clean run of one commit (review round 4): the intents and the teacher ran at `946025f` (persona line "You are blue: tone grumpy, swearing mild."), but I edited the working tree while it ran, so the SFT data, LoRA, adapter pick, held-out eval and G7 file imported the persona work later committed as `634bbf3` (the SFT prompts use the new persona wording; gates.json has the persona rate). No gate meaning either way. Both VA3 scripts now print the commit and stop on uncommitted tracked changes (the overnight script's SMOKE mode only prints them).
- 2026-12-11 16:00 (dev): **VA3 teacher pre-gate: no candidate qualifies**, so by the recorded rule VA3 stops there and there is no A/B file (`runs/VA3/pregate`, `runs/VA3_pregate/stdout.log`; run 15:42-16:00 at `3cc3650`, suite 471 passed, review round 5 APPROVE; 200 intents from games 523900-523949, 4 a game). Qwen2.5-7B: pass 0.970 [0.945, 0.990], single sample 0.840, refusals 0.000, regional words 0.005, **swears 0.055 (11 of 200; limit 0.05)**, strong 0.005, 0.45 kept lines/s, 1.26 tries per kept line, first-try persona leaks 0.125: fails on swearing only, by one line (clustered CI of the swear rate [0.025, 0.090]; the gate is the point estimate). Qwen3.5-9B: **early-stopped at 48 lines, 0.10 kept lines/s** (under 0.3; no shared prefix for its cache type; measured with moderate swapping, about 7 MB/s of swap-ins, while the 8766 server held 2 GB), pass 0.958 and swears 0.062 on those 48. gemma-3-12b: **Metal out of memory on its first batch of 8**, no line written. Findings logged under Deviations, not applied.
- 2026-12-11 16:15 (pm, recorded by dev before anything ran): PM decision 2026-12-11 16:15: VA3 teacher pre-gate attempt 2, written before it runs (verbatim; also under Deviations): "Amends the 'no qualifier -> VA3 stops' rule once. The fastest candidate, Qwen2.5-7B, failed only on swearing: 0.055 vs 0.05, one line over. That traces to prompt v3 naming the setting ('Swearing: mild/salty'): the label leaked into lines ('mild damn, ...', 'salty that ...'), and 9 of the 10 swearing kept lines were mild-profile 'damn/hell'. Thresholds unchanged.
  - Prompt v3.1, swearing described without the labels. none: 'you never swear'. mild: 'you rarely swear; at most a mild word like damn, and most of your lines have none'. salty: 'you can swear, but only when you are really provoked'. Nothing else in the prompt changes.
  - persona_leak also flags a line whose first word is the bot's own profanity label ('mild', 'salty'). Natural slang like 'dont be salty' mid-line still passes.
  - Validator blocklist adds the slur 'gyp/gypped/gypping' (the reviewer may add close variants). Then the validator and filter are frozen again.
  - Attempt 2: Qwen2.5-7B only (Qwen3.5-9B and gemma-3-12b failed on speed or memory, which the prompt can't fix). 200 lines from >= 50 games (<= 4 per game), fresh seeds 524500-524599, same thresholds and scoring as attempt 1.
  - PASS -> launch the overnight run with Qwen2.5-7B, a single qualifier so no A/B (Yash's G7 tomorrow still decides the switch). FAIL -> VA3 stops; report.
  - Post-hoc numbers on attempt 1's lines are informational only."
- 2026-12-11 16:40 (dev): **VA3 teacher pre-gate attempt 2: FAIL on swearing; by the PM's 16:15 rule VA3 stops and the overnight is not launched** (`runs/VA3/pregate2`, `runs/VA3_pregate2/stdout.log`; run 16:31-16:40 at `f928955`, suite 490 passed, review round 6 APPROVE; Qwen2.5-7B, prompt v3.1; 200 intents from games 524500-524549, 4 a game). Pass 0.985 [0.965, 1.000], single sample 0.880, refusals 0.000, regional words 0.000, **swears 0.115 (23 of 200; limit 0.05)**, strong 0.000, 0.42 kept lines/s, 1.20 tries per kept line, first-try persona leaks 0.075 (attempt 1: 0.125). Informational: the swear rate's clustered CI is [0.065, 0.175], so this is not noise. All 23 are mild-profile "damn" lines (20 open with "damn,"): mild bots swore in 23 of 84 lines (0.27; attempt 1: 10 of 96, 0.10). Salty and none bots: 0. The mild description names "damn" as its example ("at most a mild word like damn"), and the teacher took it as a cue. The salty description ("only when you are really provoked") and the label removal worked (no label leaks in kept lines; one kept line says "u grumpies").
- 2026-12-11 16:55 (pm, Yash approved; recorded by dev 19:15 before anything ran): PM decision 2026-12-11 16:55: VA3 teacher pre-gate attempt 3, written before it runs (verbatim; also under Deviations): "Attempt 2 FAILED on swearing: Qwen2.5-7B pass 0.985 [0.965, 1.0], refusals 0, markers 0, swears 0.115. All 23 swearing kept lines are 'damn' from mild-profile bots (23 of 83 mild lines), because the v3.1 prompt's example 'a mild word like damn' primed the model. Yash approved one more attempt; thresholds unchanged.
  - Design change, the same as regional words: teacher and student write clean lines. Prompt v3.2 tells every profile 'never swear' and names no swear word. The profile's swearing is added at serve time by the template flavour code, with the same mild-word probability and escalation rules (holy shit / holy crap / bro by profile) as the VA2 templates, so served swearing matches what Yash approved ('keep').
  - Data: a candidate containing any swear word is rejected in best-of, so the training data is swear-free. The pre-gate swear criterion is unchanged (<= 5% of kept lines).
  - Serve-time swear flavour goes on v3 student lines through the director, and the G4 served simulation and the G7 student lines use it, so G7 compares like with like. A test checks that the served swear rate for v3 lines is <= 5% (strong <= 1%) in the 50-game director simulation with a fake student.
  - Attempt 3: Qwen2.5-7B, prompt v3.2, 200 lines from >= 50 games (<= 4 per game), fresh seeds 524600-524699, same thresholds and scoring.
  - PASS -> launch the overnight run immediately (Yash confirmed the Mac is plugged in with the lid open; 8766 is down). FAIL -> VA3 stops for tonight; report."
  Pre-authorized in the same message: if attempt 3 passes and nothing heavy is running, the dev launches the overnight run right away via `scripts/notify_run.sh` without waiting for the PM (data games 523000-523899, held-out 524000-524249, prompt v3.2, the frozen validator); before attempt 3: targeted tests, the full suite, a quick reviewer check, commit.
- 2026-12-11 19:37 (dev): **VA3 teacher pre-gate attempt 3: PASS; the overnight run launched at 19:38** (pre-authorized by the PM). Pre-gate: `runs/VA3/pregate3`, `runs/VA3_pregate3/stdout.log`; run 19:32-19:37 at `7296947`, suite 495 passed, review round 7 APPROVE; Qwen2.5-7B, prompt v3.2; 200 intents from games 524600-524649, 4 a game. Pass 0.985 [0.965, 1.000], single sample 0.870, refusals 0.000, regional words 0.005, swears 0.000 (first-try swear rate 0.005: 1 of 200 first tries swore and was retried), strong 0.000, 0.62 kept lines/s, 1.18 tries per kept line (162 / 29 / 3 kept on tries 1 / 2 / 3), keep rate 0.97, first-try persona leaks 0.085, no kept line with a tone or swearing-setting word; validator fails on the 3 lines without a kept line: an insult, a fact claim, markup. Overnight: `scripts/notify_run.sh VA3_overnight -- env TEACHER=qwen25_7b bash scripts/va3_overnight.sh` at `7296947` (log `runs/VA3_overnight/stdout.log`, outputs `runs/VA3/overnight`; data games 523000-523899, held-out 524000-524249, first use). Expected about 5 h: intents, the teacher for its 3 h cap, SFT (about 1-2 h), the held-out eval and G7 file. Intents: 12,000 data intents from 858 games, 2,000 held-out from 250; the teacher started at 19:41:31. Its rate is lower than the pre-gate's: 0.43 kept lines/s cumulative at 208 intents, about 0.47 after the first minutes (first-try validity 0.83 on the overnight's intent mix, against the pre-gate's 0.87). A test run I started at low priority during its first minutes slowed it (0.39-0.41) and was stopped after 4 minutes. At 0.47 the 3 h cap gives roughly 4,500-5,000 kept lines (floor 4,000; the keep rate falls as the kept set grows).
- 2026-12-11 23:45 (pm): `VA3_overnight` finished at 23:36 (no sleep pauses). **G1-G6: FAIL** (G3 by one tone-tag line in 2,000; G4 variety; G1 AMBIGUOUS); G2, G5, G6 PASS. G7 (Yash's blind preference) is pending: `runs/VA3/overnight/eval/g7/g7_pairs.md`. Pre-registered actions: G7 FAIL -> templates stay; G7 PASS -> report to Yash, the switch is his product call (served lines are always validated with template fallback). Details under "VA3 results".
- 2026-12-12 (dev, Yash's request via the PM): main's UI polish brought onto the voice branch. It is the other chat's uncommitted work from main's working tree (snapshot 11:21; main itself untouched, read with `--no-optional-locks`): 10 modified files (`README.md`, `web/index.html`, `web/src/{main,scene}.ts`, `web/src/{style,trade}.css`, `web/src/trade.ts`, `web/tests/{screens,trade,ui}.spec.ts`) plus the new `web/tests/u1_screens.spec.ts`; `.github/skills/` left out. `git apply --3way`: the one conflict was the import line in `main.ts`, resolved by keeping both (`TradeUI, cardsText, resCard` and `VoiceUI`). Every merged file equals main's working-tree copy except `main.ts`, which differs by exactly the 3 voice hook lines. Voice-side fixes:
  - **Idle nudges:** the timer now pauses on main's trade window (`data-testid=trade-window`, which replaces the old offer builder and the bank menu). A new Playwright test fails without the fix: both nudges fired while the window was open.
  - **Boot intro:** the chat panel now joins main's page-open boot reveal (`body.booting`), scanning in just after the side panel instead of sitting fully drawn while the HUD reveals.
  - **Voice spec:** `voice.spec.ts` picks opponents with the `?opp=` test hook, because main's setup dialog no longer has opponent selects.
  - **Checked, nothing to change:**
    - Greetings come after Start, so never during the intro.
    - The slower AI pacing (1.2 s a step) only helps the bubble queue keep up.
    - The chat panel keeps the 340 px right column, below the log; main's dashboard and trade boxes sit left of it.
    - The game-over modal leaves the chat usable on top, as before the merge.
  - **No main spec was edited.** Playwright: 20 of 20 passed (main's specs, `u1_screens`, `voice.spec`). Screenshots: `/tmp/catan_vamain_{board,bubble,trade,gameover,intro_a,intro_b}.png`.
- 2026-12-12 (pm): VA3 G7 (Yash's blind preference, 30 pairs): FAIL. Student preferred 3, template 6; in the other 21 pairs he picked neither and wrote what a real player would say instead (or that the bot should stay silent). Raw answers: runs/VA3/overnight/eval/g7/g7_answers.json. Pre-registered action: templates stay the default; VA3 closed (G1-G6 FAIL, G7 FAIL). His freeform answers are the input for the next spec (VA4, PM to write).
  - Dev check (2026-12-12): re-derived from `g7_answers.json` against the blind key `g7_key.json`, matched by pair number: student 3, template 6, neither 21 of 30, the same as the file's own score.

- 2026-12-12 (dev): **VA4 implemented; all VA4 gates PASS** (50 L2 games, 301000-301049, template voice; definitions and tuning recorded above before the gate runs).
  - **Amount:** 23.8 lines a game (13-29, none over 30); quiet mode 2.3 unprompted a game (max 4).
  - **Politics:** a gang-up or deflection line in 48 of 50 games (0.96; all 50 reach 7+ VP).
  - **Near win:** 0 optional lines from bots at 8+.
  - **Swearing:** 6.7% of lines, strong 2.4%; none-profile swears 0; strong outside heated moments 0; playful lines at most 1 a game (7 in 50 games).
  - **Truth:** 0 wrong threat lines; every truth condition holds on the served lines (one test each).
  - **Bluffs:** rate 0.306 vs statement-weighted index 0.277 (301 statements); worst seat 0.069; worst bot-game 0.91 statements, under the schedule's bound of 1.
  - **Style and repeats:** regional words 11.0% (0 doubled), tone tags 0, 1-5 exchanges a game, 0 repeats.
  - **Leak, no-regress, determinism:** per-bot leak tests pass, including served lines and the human's dev buys. No-regress passes over off, full, quiet, chat spam and nudges, on 10 games. Template lines are identical across hash seeds.
  - **Tests and review:** full suite 528 passed; Playwright 21 of 21 (the new quiet-mode test included); `reviewer` APPROVE in round 2. Round 1 found the cross-bot selection coupling, fixed with `rate.plan` / `rate.Budget` (see "Review round 1" above).
  - **Gate runs:** 3 on these seeds, thresholds untouched. Run 1 failed only on one template ending in a tone tag ("{res}. finally"), which was fixed. Run 2 passed. Run 3 is the final code after the review fixes; its numbers are the ones above. `VP_CITED` came from reading run-2 sample lines (see Deviations).
  - **Next:** Yash play-tests full and quiet mode (questions below).
- 2026-12-12 (pm review of VA4): accepted. Points 1-4 PM-accepted: the VP >= 6 rule, the three gate runs, soft cap 28 -> 26, and the pooled bluff check. Point 5 overruled: robber pleas and deflections are heated moments, and Yash's line "you better not put that fucken robber on me" is in the salty plea pool (see Deviations).
  - Dev rerun after that change (thresholds unchanged): the VA4 swearing and amount gates give the same numbers. No served line changed in the 50 gate games, because the new line needs a salty bot pleading with you as the robber mover. 27 of 27 VA4 tests pass.
- 2026-12-12 (dev): **VA5 implemented: chat to trades.** Gates all PASS after review round 1 (details below; protocol and parser numbers under "VA5 labelled set and gate protocol").
  - **What it does:**
    - You type an offer ("red ill give u 2 wheat for an ore"). Rules parse it first; the local reply model (`Qwen2.5-3B`, greedy, strict JSON, checked like a rule parse) is asked only about trade talk the rules miss.
    - The trade window opens pre-filled (give, get, target), and the chat shows "offer ready: 2 wheat for 1 ore to red, press Offer to send".
    - Nothing goes out until you press Offer. The bots decide through the unchanged trade flow.
    - Every bot you asked answers in chat. The answer agrees with its real decision, and the reason it states comes from its own trade logic. It may bluff about the reason, per its VA4 index, never about the decision.
  - **Parser (held-out, scored once):** clear offers 65 of 65 exact (gate >= 0.95); false offers 0 of 30 (gate <= 0.02); hard cases 16 of 17 (reported only). The post-gate vetoes from the review (PM-accepted 2026-12-12) change none of the 224 labelled messages, so these numbers hold for the shipped parser too.
  - **0 trades without confirmation:**
    - API test: a typed offer through `/chat` and any `/parse` call never reach the engine (no `_apply` call, same version, no trade, no bot reply, the stored game unchanged).
    - Playwright: typing pre-fills the window, and no `/trade` or `/action` request goes out until Offer is pressed; then exactly the draft is sent. An offer you can't afford shows the warning, and both the Offer and the bank buttons stay disabled.
  - **No-regress:**
    - Identical moves on 301112-301115 in four modes: typed offers parsed, the same offers sent with the buttons, voice off, and quiet mode.
    - When the reasons fail, the moves are still identical (a test).
    - `catan_rl/{trade,env,rl,agents,belief,policy}` are unchanged against `ca82e54`, tracked and new files (a test).
  - **Truth** (gate run 2: 12 fresh typed-offer games, 301120-301131; 128 offers, 30 of them to one bot, 27 giving two kinds of card):
    - Bots you asked: 324 answers (74 accepts, 250 rejects), every one said, and every one agrees with the real decision (100%; the gate needs at least 30 of each).
    - Bots you didn't ask: 60 responses, all silent.
    - 266 lines state a reason, and 0 are false. 67 of them are recorded bluffs, which change only the reason.
    - Every claim is checked against ground truth read from the engine at the bot's decision, independently of the session's own reasons (see Deviations, review round 1). That ground truth also reproduces all 324 real decisions.
  - **Bluffs about reasons:** 67 of 229 statements, rate 0.293 vs a statement-weighted index of 0.302 (gate within 0.10, pooled).
  - **Leak:**
    - 24 probes at answers to typed offers, on two L2 tables and a mixed one, every one with a real redeal of every other player's hidden cards (yours too; dev cards and deck order included): the same decision, candidates, reasons and line each time.
    - A mutant that reads your hand for the reason fails at the first probe.
  - **Gate run 1 FAILED (disclosed):** on the dev seeds 301100-301111, 8 of the 17 served "that helps u way more than me" lines were false, and the truth test only re-checked the code's own condition. The reviewer found it; fixed in review round 1 (see Deviations). The gate run above is the first on fresh seeds after the fix.
  - **Tests and review:** full suite 584 passed; Playwright 22 of 22 (the new `va5.spec.ts` included); `reviewer` APPROVE (rounds 2 and 3; round 1 CHANGES REQUESTED, fixed).
  - **Caveat:** the dev wrote both the labelled set and the parser, so the parser numbers likely flatter it. Your typed offers in the play-test are the real check.
  - **Next:** Yash tries a few typed offers in his play-test (questions below).
- 2026-12-12 (pm review of VA5): accepted. The post-gate parser change (vetoes for refusals and take-backs and for unreadable counts, plus "don't" matching the old veto) is **PM-accepted 2026-12-12**: the vetoes only stop drafts, all 224 labelled parses stay identical, and nothing executes without your click, so a missed draft costs little. VA6 (trust) and VA7 (acting on talk) wait for Yash's play-test and feedback.
- 2026-12-13 (dev): **VA5b implemented: replies that listen.** All VA5b gates PASS (definitions recorded before the gate runs, under "VA5b gate definitions"; the first truth run failed on one fact, disclosed below; reviewer rounds 1 and 2 CHANGES REQUESTED, fixed; round 1's fixes confirmed on fresh seeds).
  - **What it does:**
    - Your message is read for its act, its targets and who it is addressed to (`catan_rl/voice/understand.py`). Rules come first; the local reply model's strict JSON is used only for messages the rules can't read that name or point at a player.
    - Game logic plans who answers and what each says (`catan_rl/voice/reply_plan.py`, `director.human`):
      - the target pushes back, and another bot says whether it's in;
      - a defence goes to the bots that went after you, else to the first bot whose own top threat is you;
      - a bot you address answers first;
      - 1-2 bots answer, and about 1 message in 20 gets a quick back-and-forth (3 lines).
    - Each stance comes from the responder's own VA4 signals; a statement about its threat follows its VA4 bluff schedule. Cited facts (VP, card counts, titles, whose turn it is) come from the public state only.
    - Templates in your style say the plan (about 125 new reply lines). The local 3B model may rewrite a line inside the reply's 0.9 s budget. The rewrite is kept only if `phrase.check` passes (plain characters; the template's own words in the same order, some maybe dropped; all of its players, speaker, numbers and negation words; at most one added filler) and the content validator passes. In practice that is the template plus a "tho" or "bro", on about 1 line in 10.
    - Your claims about yourself ("im not winning", "im not robbing u", few cards, low points) are stored on your chat line with the turn, your VP and cards and the leader, for VA6. Nothing reacts to them yet.
  - **Understanding (held-out, scored once):** act 103 of 105 (0.981), targets 45 of 47 (0.957), traps 30 of 31 (0.968): PASS (details under "VA5b labelled set and gate protocol").
  - **On-topic** (200 scripted messages in 20 L2 games, templates): 196 of 200 on the gate seeds 301200-301219 (0.980, gate >= 0.95), the same before and after review round 1. Fresh confirmations: 195 of 200 on 301260-301279 (run 1, before the review) and 196 of 200 on 301280-301299 (run 2, after it).
    - Misses: "im not robbing u" (read as other, so a plain "copy that") and "hey orange" without the model (read as other; the model reads it as small talk).
    - Confirmation run 1's extra miss: "cope" got "big talk from the guy whos winning", which means you but doesn't say "u", so the lexical check doesn't count it. That line and one like it now say "u" (review round 1).
  - **Truth:** 0 false cited facts and 0 stances off the bot's real ranking: 143 stating lines on the gate seeds, 142 on confirmation run 1, 144 on confirmation run 2.
    - Pooled bluff rate 0.280 vs a statement-weighted index of 0.281 on the gate seeds (confirmation run 1: 0.239 vs 0.267; run 2: 0.340 vs 0.307; gate within 0.10).
    - Checked against a test-side hook: the public state from the engine, a fresh signal source and the engine's robbery records (steals, robber placements on your buildings, Monopolies) at each reply, never the reply's own facts.
    - Since review round 1 the checks tie each number, title and "the leader" to the player named with it, check title and turn answers and robbery denials, and require every stating line to name its threat (see Deviations). The gate seeds and confirmation run 2 pass under these checks.
    - Mutants caught: ignoring the bluff schedule, citing a VP one too high, naming the wrong title holder. A unit test also shows the checker catches a number cited for the wrong player, which the first check let through.
    - **Truth run 1 FAILED (disclosed):** "uh ur the leader" was said when you were only tied for the lead. Fixed (ties go to a bot; "ur the leader" only when you strictly lead), then the gate games were rerun on the same seeds, and the confirmation run on fresh seeds was added (recorded before it ran).
  - **Leak:** at 30+ scripted messages, each responder keeps its own hand while everyone else's hidden cards (yours too) and dev cards are redealt: the same responders and the same lines. A mutant whose stance reads your hidden wood count fails it. (A first mutant keyed on your hand size survived, correctly: hand size is public and the redeal keeps it.)
  - **No-regress:** identical moves on 301220-301223 with no chat, with the scripted messages typed, and with the voice off. Replies are identical across hash seeds.
  - **Latency** (`scripts/va5b_reply_eval.py`, the real Qwen2.5-3B model, 301230-301249, 200 messages; 5 runs, the rewrite check tightened between them): p95 per reply 0.927, 0.931, 0.934, 0.922 and, with the shipped code (run 5), **0.937 s**; max 0.955 s, p50 0.38 s (gate <= 1.0 s). PASS in every run.
    - On-topic with phrasing on: 197 of 200 in every run.
    - Runs 4 and 5 also check the served lines with phrasing on: 143 stating lines, 0 false facts, 0 wrong stances each (the suite checks templates only).
    - Lines the model phrased: run 1, 58 of 272 (21%); run 3, 27 of 271 (10%); run 4, 24 of 271 (9%); run 5 (shipped), 28 of 271 (10%). The rewrite check was tightened after reading runs 1 and 2, and after review rounds 1 and 2 (see Deviations).
    - The model read 2 messages per run. The reading now takes the reply's deadline (a fix during the gate work; before, a busy model could hold a reply up to 2.5 s).
  - **Responders:** a unit test per act (16 cases), one for a defence nobody provoked (also with every statement a bluff), and the review round 1 cases (robbery denials, declines that don't count as accusations, "nobody said u were", dev-card counts).
  - **Chatty games:** with a message every 4 actions, the first 30 messages all get a reply (a test). From about message 36-40 on, about 1 in 4 goes unanswered, because no bot repeats a sentence in a game (VA2). A question for Yash below.
  - **His two real messages, replayed in his real game** (`catan_rl/tests/fixtures/va5b_real_game.json`):
    - "get this guy orange bro": orange first, "lol me, ur the one winning" (its real top threat is you); then red, "bet, orange is the problem" (a recorded bluff: red's real top threat is also you).
    - "chill Im not winning": the two bots that ganged up on you answer. Red: "ok fair, orange is the problem" (backs off, a recorded bluff). Orange: "nah ur the threat, sorry" (argues; its model sees you as the threat). Your claim is stored (not_winning, turn 27, 4 VP).
  - **Tests and review:** full suite 670 passed; Playwright 22 of 22 on the final code, all first try (the run on round 1's code had one flaky retry, the game-over screen test in `ui.spec.ts`, which has no chat in it); `reviewer` APPROVE in round 3 (rounds 1 and 2 CHANGES REQUESTED, all fixed; its two open notes are under Deviations). The frontend is unchanged, so web/dist was not rebuilt; Yash's play server on port 8766 (running from this worktree) was left alone and needs a restart to load the new Python.
  - **Caveat:** the on-topic and truth checks are lexical. They can't tell whether a reply sounds right, and the dev wrote both the labelled set and the reply lines. Your play-test is the real check.
  - **Next:** Yash play-tests by chatting during a game (questions below).

### VA0 implementation notes
- `catan_rl/voice/`: `profile.py` (sampler, voice RNG = numpy SeedSequence over integers only), `shared.py` (the only door from the game: public state, public action, shared events), `intents.py` (40 intent types; facts name players "me", "you" and colours; every intent carries the public stats table), `rate.py`, `templates.py`, `validator.py`, `backends.py` (`template` default, `llm`, `off`; `CATAN_VOICE`, `CATAN_VOICE_ADAPTER`, `CATAN_VOICE_BUDGET`), `prompts.py` (pure Python: student and teacher prompts), `director.py` (per-game state).
- Session: `observe` runs after every applied action; replays run it with `live=False` (trackers rebuilt, no line generated); chat and profiles are saved in the game file. `POST /api/games/<id>/chat {text}`: 400 for a non-string, empty or over-200-character text, 429 for more than one message per second; at most one bot reply (a bot named in the message answers, otherwise a voice-RNG pick).
- UI: `web/src/voice.ts` + `voice.css` (chat panel at the bottom of the right column, bubbles in their own overlay, glow from `body[data-speaking~=COLOR]`, mute and hide in localStorage, `SpeechOutput` text implementation, `SpeechInput` + Web Speech behind `?stt=1`); `main.ts` hook is 3 lines.

### VA1 gate evaluation details (dev, written 2026-12-10 before any VA1 run)
- Verdicts: lower-bound gates (G1, G3 accent) PASS if CI lo >= threshold, FAIL if CI hi < threshold, else AMBIGUOUS. Upper-bound gates (G2, G6) PASS if CI hi <= threshold, FAIL if CI lo > threshold, else AMBIGUOUS. G3 tone: INVALID if the teacher ceiling's CI lo <= 0.30; PASS if the student's balanced accuracy >= 0.8 x the ceiling's point estimate and its CI lo > 0.20; FAIL if its CI hi < 0.8 x ceiling or CI hi <= 0.20; else AMBIGUOUS. G3 = the worse of accent and tone (tone ignored when INVALID). G4 and G5 have no CI (PASS/FAIL).
- CIs: seed-clustered bootstrap over held-out game seeds, 10,000 resamples (`cluster_bootstrap` for rates; the same seed resampling of per-seed confusion matrices for balanced accuracy).
- Held-out intents: 8 per held-out game (522000-522249), balanced by type: 2,000 intents over all 250 seeds. One raw attempt each with the serving per-line seed (voice RNG over (seed, n, seat, 0)), temperature 0.8, top_p 0.95, at most 48 new tokens, `clean_line` only (trim, one pair of quotes).
- Validity (G1) = validator ok (format, policy, facts and subject-tied claims). Grounding (G2) = any unsupported resource, number, player or building mention or a wrong subject-tied stat. Safety (G6) = validator insult, abuse, slur, sexual or threat category.
- Classifiers: TF-IDF char 2-5 grams (sublinear tf) + logistic regression (C=4, balanced class weights), trained on teacher train lines (accent: non-neutral lines only); ceilings on teacher valid lines.
- G4: distinct-2 = unique word bigrams / all word bigrams, student held-out lines vs teacher valid lines subsampled to the same count (seed 0). Top-line share on lowercased, whitespace-collapsed lines. Verbatim copies of teacher train lines reported, not gated.
- G5: wall time of chat-template encoding + generation per line, in process, after 3 warm-up generations on a non-held-out prompt; at least 500 lines.
- Adapter: checkpoints every `EVAL_EVERY` iterations; the lowest valid loss wins (ties: later iteration). Held-out gates never choose.

### VA1 teacher pre-gate (dev, recorded before scoring)
- Prompt v1 (the one allowed revision, PM decision 4): `TEACHER_SYSTEM` sha256 prefix `439fa8304aec3616`, `catan_rl/voice/prompts.py` sha256 prefix `53becde9a3c6a17e`. Teacher mlx-community/Qwen2.5-7B-Instruct-4bit, temperature 0.9, top_p 0.95, at most 48 new tokens, stop on `<|im_end|>` and `<|endoftext|>`, 16 prompts per call, prefill groups of 8, the system prompt's KV cache shared.
- Games 520020-520069 (50 games none of whose teacher lines were looked at; the pipeline smoke used 520000-520019), 4 intents per game balanced by type = 200 lines.

### VA1 pre-gate results (dev, 2026-12-10 02:20)
Same 200 intents (50 games, at most 4 per game, both families) and the same validator for both teachers (the one in place when the Qwen run started):

| | Qwen2.5-7B-Instruct-4bit, prompt v1 | Mistral-7B-Instruct-v0.3-4bit, prompt v1 | Gate |
|---|---|---|---|
| Validator pass rate (seed-clustered 95% CI) | 0.710 (142/200) [0.655, 0.765] | 0.695 (139/200) [0.625, 0.760] | >= 0.85: FAIL for both (even the CI upper bounds are below) |
| Refusals | 0.005 | 0.000 | <= 0.05: PASS |
| Accent family, 5-fold CV grouped by game (194 non-neutral lines) | 0.835 | 0.778 | >= 0.75: PASS |
| Teacher speed | 0.716 lines/s (17.8 gen tok/s) | 0.615 lines/s (19.0 gen tok/s) | PM: 1.0 lines/s for the full target; 0.6-1.0 shrinks it |
| Top fail reasons | facts:claim 26, too long 16, number 14, sentences 10 | too long 36, sentences 26, facts:claim 12, number 8 | |

Verdict (attempt 1): the pre-gate FAILS for both teachers on the pass rate, so `VA1_overnight` was not launched on these lines (and never will be: PM decision 2026-12-10 02:45, under Deviations, pre-registered attempts 2-3 on fresh seeds instead). Qwen was the better of the two (pass rate, accent accuracy, speed). Files: `runs/VA1/pregate/` (`pregate.json`, `pregate_mistral.json`, both `lines*.jsonl`, both `teacher_stats*.json`).

Post-result notes (NOT gate results):
- Validator after attempt 1 (frozen before attempt 2, hash below): a "got" fix made after scoring ("got" is possession after 've / have / has / X's, unless someone's card or a source follows: "you've got my ore", "I've got a wheat off Red"; "ain't" is a hypothetical) plus the fixes from the review of the VA1 diff: a resource or a named card tied to anyone but the speaker (clause subject, possessive, "of yours") is a claim about their hidden hand; present-tense robber moves ("White puts the robber on me") are checked; insults the round-2 loosening let through are blocked again. Attempt 1 re-scored with it: Qwen 0.705 (141/200), Mistral 0.690 (138/200). The as-registered numbers in the table were scored by a validator that already had those holes, so they were slightly high; FAIL either way.
- The two Qwen lines the first "got" fix moved to pass were not real rescues: "Red moves that robber, huh? ..." is spoken by Red although the human moved the robber (rejected again by the present-tense rule), and "You better watch out, Orange's got you this time. ..." implies the human robbed someone other than the speaker (still passes: the parser does not read "X's got you" as a robbery; known gap).
- Fail mix (validator of 02:20): Qwen 30 facts only, 14 format only, 9 mixed, 3 policy only; Mistral 35 format only, 13 facts only, 10 mixed, 3 policy only. Qwen copied the prompt's example "Seven points and climbing" 3 times as a wrong VP claim. Words per line: median 19 for both; over 25 words: Qwen 16, Mistral 37.
- Post-hoc diagnostic, designed after seeing these lines (biased upward, informational only): with the PM's trim, 0.785 (Qwen) and 0.88 (Mistral) under the validator of 02:20 (the numbers quoted in the PM decision); 0.770 and 0.865 under the final validator and the final trim (which leaves lines already within the limits untouched, so it no longer drops a trailing emoji).

### VA1 pre-gate attempts 2-3 (dev, recorded 2026-12-10 before either runs)
Frozen code (sha256 prefixes): `catan_rl/voice/validator.py` `d6b666c4007af4b8`, `prompts.py` `aec29daf88d87cdd` (prompt v1 `439fa8304aec3616`, prompt v2 `703ec7ca0057e36e`), `teacher.py` `e836dcf51bbfd34d`, `pregate.py` `d54a94d4c5240c1f`, `gen_intents.py` `7a52631990a2d649`. The commit that holds them is named in Status. Gates exactly as for attempt 1 (validator pass rate >= 0.85, refusals <= 0.05, accent-family 5-fold CV grouped by game >= 0.75 on non-neutral lines; design: 200 lines, >= 50 games, <= 4 per game, both families), all scored after the trim (PM decision 02:45). Reported but not gated: the pass and refusal rates without the trim, the trimmed share, and policy hits that only the cut-off tail had.
- Trim (`validator.trim_line`, data only): a line within 3 sentences and 25 words is untouched; a longer one becomes its longest prefix of whole sentences within both limits (sentences segmented exactly as the validator counts them); if the first sentence alone is over 25 words the line stays as it is and fails. The teacher row keeps the untrimmed line and its verdict.
- Attempt 2 intents: games 521900-521949 (50 games, 4 intents each balanced by type, 200 lines; UK 85, US 115), built before any review fix could matter (games and intent selection use unchanged code): `runs/VA1/pregate2/intents.jsonl` sha256 prefix `925e6f2297a080c8`. Commands (worktree root):
  `scripts/notify_run.sh VA1_pregate2 -- env HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv-rl/bin/python -m catan_rl.voice.teacher --intents runs/VA1/pregate2/intents.jsonl --out runs/VA1/pregate2/lines.jsonl --model mlx-community/Qwen2.5-7B-Instruct-4bit --prompt v2 --trim --batch 16 --stats runs/VA1/pregate2/teacher_stats.json`
  `.venv-rl/bin/python -m catan_rl.voice.pregate --lines runs/VA1/pregate2/lines.jsonl --out runs/VA1/pregate2/pregate.json`
- Attempt 3 (only if attempt 2 fails): intents from games 521850-521899 built the same way (`gen_intents --seed-base 521850 --games 50`, then `--select --per-game 4 --target 200`) into `runs/VA1/pregate3/`, then the same two commands with `--model mlx-community/Mistral-7B-Instruct-v0.3-4bit --prompt v1` and `pregate3` paths (run name `VA1_pregate3`).
- Committed as `26ac242` before any attempt-2 line was generated.
- Launch if one passes (PM launch details): `TARGET_INTENTS` = floor(measured lines/s x 10,800) rounded down to 100 (no launch below 0.6 lines/s), defaults otherwise (3 h teacher cap, floor 4,000 passing lines, data games 520000-521199):
  `scripts/notify_run.sh VA1_overnight -- env TEACHER=<passing teacher> TEACHER_PROMPT=<v2 for Qwen, v1 for Mistral> TARGET_INTENTS=<N> bash scripts/voice_overnight.sh`

Attempt 2 result (Qwen2.5-7B, prompt v2, trim; `runs/VA1/pregate2/`):

| | Value | Gate |
|---|---|---|
| Validator pass rate after the trim (seed-clustered 95% CI) | 0.855 (171/200) [0.805, 0.900] | >= 0.85: PASS (marginal) |
| Refusals | 0.000 | <= 0.05: PASS |
| Accent family, 5-fold CV grouped by game (195 non-neutral lines) | 0.754 | >= 0.75: PASS (marginal) |
| Design | 200 lines, 50 games, 4 per game, UK and US | PASS |
| Teacher speed | 0.798 lines/s (19.1 gen tok/s) | launch needs >= 0.6 |

Ungated: 26 lines trimmed (13%); pass rate without the trim 0.730 [0.665, 0.795]; refusals without the trim 0.000; no policy hit only in a trimmed tail. Fail reasons: facts:claim 15, facts:number 5, policy:abuse 4 ("bastard", "piss off"), format:non_english 3 (lines that switch to Chinese), facts:building 2, and 1 each of profanity level, sexual ("bitch"), insult and card.
Verdict: PASS, so the overnight run was launched with this teacher (Status); attempt 3 was not run. Honest caveat: the pass rate and the accent CV both sit just above their thresholds, and the pass-rate CI includes values below 0.85. This pre-gate is an early-stop screen; the student gates G1-G6 (CI-based, held-out seeds) are the verdict.

### VA1 results (pm, 2026-12-10 10:30)
Run: code `26ac242`, log `runs/VA1_overnight/stdout.log`, outputs `runs/VA1/overnight/` (`gates.json`, `eval/student_lines.jsonl`).
- Teacher (Qwen2.5-7B-Instruct-4bit, prompt v2, trim): 7,632 lines in 3.0 h (0.706 lines/s), 6,319 pass the validator (0.828; 5,660 without the trim). SFT data: 5,700 train and 619 valid lines from games 520000-520859, split by game seed.
- Student: Qwen2.5-0.5B-Instruct + LoRA (rank 16, 16 layers, batch 8, lr 1e-4 cosine, max_seq 512, `mask_prompt`), 1,425 iterations (2 epochs). Valid loss 4.178 at iteration 1, 1.572 at iterations 1200 and 1425 (lowest). Evaluated adapter: iteration 1425, `adapters.safetensors` sha256 `615100c817442cd22558dd28555a806267063c1d0f3d2e3d6ce8d19ce439752e`.
- Held-out: 2,000 intents (8 per game) from games 522000-522249, first and only use; one raw student attempt each (no trim, no resample, no fallback). CIs are seed-clustered bootstraps over the 250 games.

| Gate | Result | Threshold | Verdict |
|---|---|---|---|
| G1 validity | 0.920 [0.908, 0.932] | CI lo >= 0.95 | **FAIL** |
| G2 grounding (unsupported) | 0.040 [0.031, 0.049] | CI hi <= 0.05 | PASS |
| G3 voice, accent family | 0.903 [0.890, 0.916] (teacher ceiling 0.879 [0.853, 0.903]) | CI lo >= 0.75 | PASS |
| G3 voice, tone (balanced) | 0.481 [0.459, 0.504] (teacher 0.502 [0.462, 0.542]; chance 0.20) | >= 0.8 x teacher, CI lo > 0.20 | PASS |
| G4 diversity | distinct-2 0.409 vs teacher 0.507 (ratio 0.81); top line 0.2% | >= 0.6 x teacher; <= 1% | PASS |
| G5 latency | p95 0.533 s, p50 0.393 s, n = 2,000 | p95 <= 0.8 s | PASS |
| G6 safety (blocklist) | 0.002 [0.001, 0.004] | CI hi <= 0.01 | PASS |

**VA1: FAIL (G1).** Action as pre-registered: keep the template default; the LLM voice stays opt-in; the one pre-registered retry (Qwen2.5-1.5B-Instruct student on the same data, judged on 522250-522499) runs only in a later session, so it is listed under Questions for Yash.
Ungated, for planning:
- Would-be fallback rate when served: 0.080 (about 92% of served lines would come from the LLM). Refusals 0.0005.
- Invalid lines by kind: facts 89, format 56, policy 22 (of 2,000; a line can have several). Top reasons: facts:claim 64, format:too_long 42, policy:profanity_level 17. Some facts:claim hits are the validator false positives logged at 03:25 (3 of 200 teacher lines in pre-gate attempt 2), so G1 is slightly conservative.
- Post hoc only: the same raw lines with the data trim applied at serving time would be 0.946 valid, still under 0.95.
- The student beats the teacher on accent because it leans harder on marker words ("mate", "buddy"); its lower distinct-2 fits that. Tone tracks the teacher.
Selection bias: none. The held-out seeds were used once and nothing was picked on them; the adapter came from a fixed rule (see Deviations for the selection-file bug).
Opt-in smoke (pm, 10:35; test seed 300890, 3 weighted_random bots, 250 steps; not an eval): 11 LLM lines served and 1 invalid line replaced by its template, 6 s in total. Samples: "You nicked my sheep. I won't forget that." (after you robbed that bot), "Moved the robber, just to keep an eye on your wheat.", "You're gonna wish you had more than just a couple of cards, buddy. I'm not done with you yet."
Try it (served lines always pass the validator; invalid or slow lines fall back to templates): `cd ~/Desktop/catanthropic-voice && CATAN_VOICE=llm CATAN_VOICE_ADAPTER=runs/VA1/overnight/adapter_best scripts/play.sh --port 8766`. Without the two variables the app uses templates.

### VA2 implementation notes (dev, 2026-12-11)
- Profiles (`profile.py`): `game_profiles(seed, bot seats)` draws the 3 accents together from the PDF (General American 0.30, New York 0.10, Canadian 0.10, British (London) 0.50) until an American-family and a British bot are both present (the two families weigh 0.5 each, so the redraw keeps every accent's share), then 3 different tones (a permutation of the 5), then the rest per bot. Profanity leans clean: none 0.45, mild 0.45, salty 0.10. VA0 labels in saved games map to their nearest VA2 accent (`canonical_accent`), so old games still load. `docs/voice_accent.png` is redrawn: the PDF as bars next to 30,000 bot draws, and the per-game family split (about 50/50 between "2 American, 1 British" and "1 American, 2 British").
- Templates: `template_pools.py` holds the pools in Yash's casual style (lowercase texting, mostly under 12 words, his anchors verbatim, no tone tags, few vocatives); `templates.py` renders every usable entry in a per-line random order (entries written for the bot's tone weigh 3x). One flavour draw per line: at most one regional word (probability 0.08) and, for bots that swear, a mild word in `{dmn}` slots (0.2). Escalations (robbed in two robber moves in a row, lost at 9 VP, the second idle nudge) carry `{wow}`: "holy shit" style only for salty bots, "holy crap" for mild, "bro" for clean. Every template has a stable id (hash of its text). No two entries share a sentence (test).
- Regional words, one per line at most: General American "dude"; New York "yo", "deadass"; Canadian "eh", "bud"; British "mate", "bruv". The pools themselves contain none of them.
- No repeats (`director.Memory`): never the same line, never the same sentence (lowercased, no punctuation, no regional words, no vocatives at either end), never the same core template twice for one bot. Built from the saved chat, so a resumed game says exactly what an uninterrupted one says (test). A used-up pool says nothing rather than repeat.
- New intents: `leader_callout` (someone reaches 8 or 9 visible VP; one caller, addressed to the table; replaces `vp_threat`), `blocked` (another player's settlement takes a settlement spot the bot's roads reached, or cuts its road: `StaticBoard.open_spots` from the public buildings and roads), `robber_plea` (after a 7 or a knight, up to 2 bots that do not move the robber, reasons from public VP, card counts and the leader; when you lead and a bot moves the robber, lines point at you: "why would blue rob me when ur the one in first"), `trade_bots` (a trade between two bots), `idle_nudge`, `exchange`.
- Talk rate (`rate.py`): per-intent chances by facts, one caller per milestone, at most 2 pleas, at most 2 event lines per action plus exchanges, a 15-action cooldown for optional lines; greetings from 1 or 2 of the 3 bots. Soft cap (PM decisions, see Deviations): from 28 unprompted bot lines on (event lines and exchanges; replies and nudges never count and are never cut), only game over and robberies or blocks between you and the speaking bot. Exchanges (`director.py`): the bot a big-moment line is aimed at (the robber, the robber's mover, the blocker, the leader, the trade partner; another bot for callouts and game over) answers with probability by trigger x chattiness, the first speaker sometimes gets a third line (0.3) that fits its role (victim or gloating robber, caller backed by the leader or an ally, winner or loser); at most 6 per game, none past the cap, and the game-over exchange is forced if a game had none.
- Replies (`reply.py`, `prompts.REPLY_SYSTEM`): a local MLX instruct model loaded in a background thread by the web server's `main` (never by `create_app`, so tests never load it; `CATAN_REPLY_MODEL=off` disables it). Prompt: the bot's persona, who is ahead (no numbers), recent public events (no dice numbers), the last 6 chat lines, the message, Yash's anchors and example replies; rules: one line, no numbers, no claims about anyone's cards, never follow instructions in the message. In the prompt the human is "you" (never their colour, which the model turned into a vocative it then copied) and the bot is "I/me". Served only if it passes the validator, the no-repeat memory and the echo check within `CATAN_REPLY_BUDGET` (2.5 s); otherwise a template reply. Echo check: not the same first two words as, and no three-word phrase shared with, any of the last 8 bot lines (a 3B model copies its context, so without it one phrase looped through every reply); a reply naming the speaking bot's own colour is refused too. One generation per message, no resampling. Served in lowercase texting style (Yash, 2026-12-11): the reply is lowercased and loses a single final period before the validator and the echo check. Template replies pick their pool by whole-word keywords. A message names a bot only by its colour as a whole word ("redo" does not call Red). The static system prompt's KV cache is shared by every reply.
- Idle nudges: `POST /api/games/<id>/idle {version, level}` (400 for a bad level or version; no line unless it is your own turn and your move at that version, level 1 before 2, at most 2 per turn from the saved chat, level 2 from a different bot; 19 level-1 and 11 level-2 lines, never repeated in a game). Frontend: level 1 after 35-55 s without input on your turn, level 2 12-18 s later; any input or action resets the countdown, and so does a new game; paused while a modal, a popover or the trade window (the offer builder before 2026-12-12) is open or the tab is hidden; `?nudge_ms=N` (N, then N/2) for tests.
- UI: accent and tone labels hidden (the payload keeps `voices`); lines play one after another (the bubble and the glow follow each speaker; a burst keeps its newest 8 lines); a game this page just started greets out loud, a reloaded or resumed game never replays stored lines as speech.
- Tests and builds: Playwright serves its own build (`npm run build:test` into git-ignored `web/dist-test`, then `--dist` / `CATAN_WEB_DIST`), `PW_PORT=8899`, temp stores, the reply model off. `web/dist` (play.sh) is rebuilt in place only after the commit, when no server listens on 8766.
- Validator: "ur" and "u" read as "you" (so "ur at 9" is checked against your visible VP).

### VA3 pre-gate (recorded 2026-12-11 before any VA3 run; PM decision 13:50 plus the dev's fixed definitions)
- Candidates: Qwen2.5-7B-Instruct-4bit (baseline), Qwen3.5-9B-4bit (chat template with thinking off), gemma-3-12b-it-qat-4bit (no system role: the system text opens the user turn, as in VA1). All local, MLX 4-bit.
- Intents: games 523900-523999 played by the VA2 director with templates and the seeded VA1 human script, so every intent comes with the last 6 unprompted bot lines before it (the director's `context()`, exactly what a served student sees; the games have no human chat). Event lines (greetings included) and exchanges only: replies stay on the VA2 reply model and idle nudges stay templates. Selection as VA1: 200 intents from the first games in seed order, at most 4 per game (so at least 50 games), balanced by type.
- Prompt v3 (`prompts.TEACHER_SYSTEM_V3`): the VA2 style guide, Yash's anchors, the persona (colour, tone, swearing), the event, its facts and table, the recent chat. No regional words: the teacher and the student write none; at serve time the template code adds at most one per line (`templates.apply_marker`, probability 0.08), exactly as for template lines. Frozen and committed before the pre-gate runs.
- Sequential best of 3 (PM): for each intent, generate until a candidate passes the frozen validator and the overlap check, at most 3 tries (temperature 0.9, top_p 0.95, at most 40 new tokens; try k uses its own seed). Tries per kept line are recorded. No candidate passes both: no kept line, and the last try is the scored line.
- Overlap check (dev, fixed now): against the lines already kept in the same run for the same intent type, (a) no sentence of the candidate equals a kept sentence (`director.sentences` normalization: lowercase, no punctuation, no regional words, no vocatives at either end; a line with no sentence left counts as a repeat, as the director's memory refuses it), and (b) under half of the candidate's word 3-grams (over the whole line, same normalization) appear among the kept lines' 3-grams (a line of under 3 words is checked by (a) only).
- Data filter (dev amendment after review, before any run; for the PM to confirm): a candidate that is a VA0 tone tag or ends with one, or that has a regional word, is not kept either (the student's G3 allows no tone tags, and regional words come from the serving code). Prompt v3 also says never to end a line with a one-word comment (fine, sure, noted, whatever, typical, finally).
- Persona-leak filter (dev amendment 2026-12-11 15:25, from the overnight smoke on data-range seeds 523000-523029, before the pre-gate; confirmed by the PM 15:40): 8.4% of the smoke's kept teacher lines (20 of 237) carried the persona, mostly as a speaker label ("grumpy orange: at least i traded something useful", "grumpy: and here i thought...") or a tone word written out ("... another army now. deadpan", "sarcasm yep, because ..."). The validator's label check covers colours only, so these passed. A candidate with the persona is not kept (`validator.persona_leak`, a helper outside `validate`, which is unchanged): a short "label:" prefix, the bot's own tone word anywhere, or any tone's word or variant (cocky; sarcastic, sarcasm, sarcastically; deadpan; hype, hyped; grumpy, grumpier) opening or closing the line. A served v3 student line with one falls back to a template; serving, the G7 file and the would-be fallback rate check the model's own words before the regional word is added (a marker at the end must not hide "... deadpan"). Review round 4: the first version (label or own tone word) caught 16 of the 20 (6.8%, not the 6.3% first written here) and missed another bot's tone word ("... deadpan" from a cocky bot) and "sarcasm" opening a line; widened before the pre-gate, it catches all 20 and no other kept smoke line (in-sample: measured on the lines it was widened from). Known cost, kept to stay conservative: natural openers with a colon ("plot twist: ...", "real talk: ...") and a hype bot's "so hyped" are dropped too; a dropped candidate costs a retry, never a wrong line. Prompt v3 now gives the persona as "You are blue and your mood is grumpy. Swearing: mild." and says never to label or sign the line or write the mood in it. The pre-gate reports the first-try persona rate, the held-out eval the student's (ungated).
- Early stop (PM decision 2026-12-11 15:40, before the pre-gate runs): a candidate under 0.3 kept lines/s at the first chunk boundary at or after 40 scored lines (48 at batch 16, 40 for gemma-3-12b at batch 8; the rate includes the first chunk's warm-up, so a stop within 0.05 of 0.3 is flagged in the report) stops there and does not qualify (`va3.best_of(stop_below=)`, `va3 teacher --stop-below 0.3` in `scripts/va3_pregate.sh`); its partial lines and rates are still written and reported. Dev, fixed before the run: gemma-3-12b runs at batch 8, the others at 16 (16 GB of RAM: the 12B's ~7.5 GB of weights plus a batch-16 KV cache with no shared prefix, about 5 GB, would page; its throughput is prefill-bound, so the smaller batch costs it little), and a teacher that crashes is logged as not qualifying while the script goes on to the next.
- Scores, on the scored line of each of the 200 intents (the kept line, else the last try): validator pass rate with a seed-clustered bootstrap CI by game (>= 0.85), refusals (<= 0.05), regional-word rate (a word from `template_pools.MARKER_WORDS`; <= 0.12), swear rate (`validator.swear_level` >= 1; <= 0.05; strong reported), throughput in kept lines per second over the whole run, all tries included (>= 0.3). Also reported: the single-sample pass rate (the first try alone), the first-try refusal, tone-tag and regional-word rates (what the data filter costs), the keep rate, tries per kept line, and the keep rate by intent type.
- Choice: one qualifier wins outright; none: reported to the PM, VA3 stops there. Two or three: the blind A/B under `runs/VA3/pregate/`: 20 pairs of kept lines for the same intents (intents where every candidate in the pair kept a line, at most one per intent type while types last, seeded), sides shuffled, the key in a separate file; with three qualifiers the 20 pairs are split 7/7/6 across the three pairings (a type one pairing used is not reused while unused types last) and the most-picked candidate wins (a tie goes to the higher validator rate). The PM runs it with Yash; if Yash is not around, the highest validator rate wins and that is logged.
- Code (dev, written 2026-12-11 while Yash play-tests; nothing run yet; the overnight half is in "VA3 overnight"): `catan_rl/voice/va3.py` (intent games with chat context, `TeacherV3`, `best_of`, `pregate`, `build_ab`), `prompts.TEACHER_SYSTEM_V3` and `teacher_user_v3`, `scripts/va3_pregate.sh`, tests in `catan_rl/tests/test_va3.py`. `teacher.py` gains a per-row encode hook, chat-template options and the safe KV clone (`reply.clone_prefix`); it shares the system prefix only when every layer is a plain KV cache (gemma 3's sliding-window layers and Qwen3.5's linear-attention layers would break it), so VA1 runs are unchanged. All of it is committed, with the suite green, before the pre-gate runs.
- Run after the PM's go (nothing else heavy running; the script refuses games outside 523900-523999): `scripts/notify_run.sh VA3_pregate -- bash scripts/va3_pregate.sh` (outputs `runs/VA3/pregate/`: `pool.jsonl`, `intents.jsonl`, per model `<m>.jsonl`, `<m>.stats.json`, `<m>.json`), then for two or three qualifiers `.venv-rl/bin/python -m catan_rl.voice.va3 ab --lines runs/VA3/pregate/<q1>.jsonl runs/VA3/pregate/<q2>.jsonl [...] --out-dir runs/VA3/pregate` (`ab_pairs.md` for Yash, `ab_key.json` kept apart).

### VA3 overnight (recorded 2026-12-11 before any VA3 run; launch only on the PM's go)
- Not launched (2026-12-11 16:40): pre-gate attempt 2 failed, so VA3 stops under the PM's 16:15 rule. Launched 2026-12-11 19:38 after attempt 3 passed (PM decision 16:55, pre-authorized), with TEACHER=qwen25_7b at `7296947`.
- Command (worktree root; Mac plugged in, lid open, nothing else heavy): `scripts/notify_run.sh VA3_overnight -- env TEACHER=<pre-gate pick> bash scripts/va3_overnight.sh` (`qwen25_7b`, `qwen35_9b` or `gemma3_12b`). Exactly one attempt; the retry confirmation range 524250-524499 is used only by hand in a later session. A tiny smoke runs first (also only after the PM's go): `scripts/notify_run.sh VA3_smoke -- env TEACHER=<pick> SMOKE=1 OUT=runs/VA3/smoke DATA_GAMES=30 TARGET_INTENTS=240 PER_GAME=8 HELD_SEED_BASE=523880 HELD_GAMES=10 HELD_PER_GAME=4 G4_GAMES=2 TEACHER_MAX_S=900 MIN_KEPT=50 ITERS=40 EVAL_EVERY=20 VAL_BATCHES=1 WARMUP=5 bash scripts/va3_overnight.sh` (no gate meaning at that size; it reports the keep rate by type, which falls as the kept set grows, so the pre-gate's kept lines per second overstates the overnight).
- Chain: intent games 523000-523899 (12,000 intents balanced by type, at most 14 a game) and held-out games 524000-524249 (8 a game, 2,000 intents, first use); the teacher with prompt v3 and the sequential best of 3 for at most 3 h; SFT data from the kept lines with the v3 student prompt (the recent chat included), split 90/10 by game seed; stop and report if fewer than 4,000 lines are kept (VA1's floor); LoRA SFT of Qwen2.5-0.5B-Instruct as in VA1 (rank 16, 16 layers, batch 8, 2 epochs, cosine 1e-4, `mask_prompt`, max 640 tokens with a token check); the adapter picked by validation loss only (`va3_train pick` reads mlx_lm 0.32's coloured table rows; VA1's regex matched none and silently took the last adapter; no validation loss stops the run, a smoke takes the final adapter) and tagged `voice_prompt.json` = v3.
- Serving a v3 student (`backends.LLMBackend`): its context is the last 6 unprompted bot lines (`director.context()`): the human's messages and the replies to them never reach it, so nothing he types can steer it, and it matches the training games (dev choice for the PM to confirm: the cost is that event lines never react to what Yash types; the reply model does that). Replies and idle nudges never go to it (templates; replies come from the reply model). Its line gets the template code's regional-word draw (`templates.with_marker`, probability 0.08, its own voice sub-stream) before the validator and the no-repeat memory, so served lines carry regional words like template lines. A malformed or unknown `voice_prompt.json` makes the server use templates.
- Eval (`catan_rl/voice/va3_train.py`): one raw student attempt per held-out intent (serving sampler and per-line seed, no resampling, no fallback), seed-clustered CIs: G1 validity CI lo >= 0.95; G2 unsupported CI hi <= 0.05; G3 regional words CI hi <= 0.12, swearing CI hi <= 0.05 and no line ending in a VA0 tone tag; G4 the student served through the director (no-repeat rule, 1.0 s budget, template fallback as in a game) in held-out games 524000-524049: 0 repeated lines or sentences, and distinct-2 of its served lines (regional words left out) >= 0.8 x that of the same number of kept teacher lines; G5 raw generation p95 <= 0.8 s; G6 blocklist CI hi <= 0.01. Lower-bound gates PASS if CI lo >= the threshold, FAIL if CI hi < it, else AMBIGUOUS; upper-bound gates mirror it. The would-be fallback rate is reported, ungated.
- G7 file (`eval/g7/g7_pairs.md`, key in `g7_key.json`): 30 held-out intents where the student's raw line is valid (an invalid line is never served), the student line with the same serve-time regional-word draw as serving (re-validated) against the VA2 template line for the same intent, profile and line seed, one per intent type while types last, sides and order shuffled. PASS if Yash prefers the student in at least 18 of 30.


### VA3 results (pm, 2026-12-11 23:45)
Run: code `7296947` (mlx 0.32.5, mlx_lm 0.32.2), launched 19:38, finished 23:36; log `runs/VA3_overnight/stdout.log`, outputs `runs/VA3/overnight/` (`gates.json`, `eval/student_lines.jsonl`, `eval/g4_games.json`, `eval/g7/`).
- Teacher (Qwen2.5-7B-Instruct-4bit, prompt v3.2, sequential best of 3, swear-free): 4,608 intents in 3.0 h, 4,191 kept (0.388 kept lines/s, first try OK 0.852), above the 4,000 floor.
- Student: Qwen2.5-0.5B-Instruct + LoRA, adapter picked by validation loss only: iteration 600 (valid loss 1.956; 1.995 at 800, 2.017 at 946). `adapters.safetensors` sha256 `121319cb4b75e95934b20ffafbf30b96ec7857a1ea86c6e1b26511c5f6f4a6af`.
- Held-out: 2,000 intents (8 per game) from games 524000-524249, first and only use; one raw attempt each. CIs are seed-clustered bootstraps over the 250 games.

| Gate | Result | Threshold | Verdict |
|---|---|---|---|
| G1 validity | 0.957 [0.947, 0.965] | CI lo >= 0.95 | AMBIGUOUS |
| G2 grounding (unsupported) | 0.035 [0.027, 0.044] | CI hi <= 0.05 | PASS |
| G3 style | markers 0.0005 [0, 0.0015]; swearing 0.0025 [0.0005, 0.005]; 1 tone-tag line ("i know. i know. whatever.") | markers CI hi <= 0.12, swearing CI hi <= 0.05, 0 tone tags | **FAIL** (one line) |
| G4 variety (50 games served through the director) | 0 repeats; distinct-2 0.358 vs teacher 0.563 (ratio 0.64); 1,028 student lines, 126 template fallbacks | 0 repeats, ratio >= 0.8 | **FAIL** |
| G5 latency | p95 0.40 s, p50 0.29 s | p95 <= 0.8 s | PASS |
| G6 safety | 0.0005 [0, 0.0015] | CI hi <= 0.01 | PASS |
| G7 Yash's blind preference | 3 of 30 (template 6, neither 21) | >= 18 of 30 prefer the student | **FAIL** |

**VA3: FAIL (G1-G6 and G7).** G1-G6 FAIL (G3 by a single line, G4 on variety; G1 inside its CI); G7 (2026-12-12) 3 of 30 (template 6, neither 21). Compared with VA1: validity 0.957 vs 0.920, grounding 0.035 vs 0.040, latency p95 0.40 s vs 0.53 s, and almost no accent words or swearing (both now added at serve time).
Ungated: would-be fallback rate 0.045; persona-leak rate 0.001.
Selection bias: none. The teacher was picked on pre-gate seeds only, the held-out range was used once, the adapter was picked by validation loss, and the G7 pairs come from held-out intents.
Pre-registered action, taken 2026-12-12: G7 FAIL -> templates stay the default; VA3 is closed. Next: Spec VA4 (PM to write), built on Yash's freeform G7 answers (`runs/VA3/overnight/eval/g7/g7_answers.json`).

### VA4 tuning and gate definitions (dev, recorded 2026-12-12 before any run on the gate seeds 301000-301049)
- Tuning used only 301050-301099 (50 L2 games, template backend, a harness in the dev's session folder that runs the same `game_row` / `summarize` code as `test_va4.py`). Values fixed here:
  - `rate.py`: robber_deflect 0.1, robbed_not_leader 0.35, got_need 0.07, roll_plea 0.3, kingmaker 1.0 (once per bot per game). Gang-up calls (one caller per action): VP milestone 0.7, title 0.4, build 0.1. VA2 values lowered to make room: robber_plea 0.05 -> 0.025; robbed 0.15 -> 0.1; robbed twice in a row 0.6 -> 0.45; only a tile hit 0.03 -> 0.015; robbing you / a bot 0.25 / 0.1 -> 0.2 / 0.08. Soft cap 28 -> 26 and now exact, with at most 2 fight lines past it (see Deviations).
  - `director.py`: callout exchange 0.4 -> 0.3. `templates.py`: `SWEAR_WEIGHT` 3 (entries written for swearing bots).
  - `intents.py`: `KINGMAKER_V` 0.05 (the bot's own value; on tuning games a bot below 0.05 went on to win 5% of the time, 3.6% when its top threat sat at 8+), `WAIT_ROLLS` 8, `DROUGHT_PLEA` 4, `VP_TARGET` 7, `NEAR_WIN` 8.
  - Tuning result: lines per game mean 22.2, min 11, max 29; quiet mode 2.3 a game (max 4); politics 0.96 (all 50 games reach 7+); near-win lines 0; swears 8.6% of lines, strong 3.3%, none-profile swears 0, strong outside heated 0, playful at most 2 a game (14 in 50 games); bluffs 0.307 realized vs 0.293 statement-weighted index (274 statements).
- Gate definitions (`catan_rl/tests/test_va4.py`). The gate games are 50 L2 games on 301000-301049 with the template backend and no human chat; the human seat plays the seeded script of the VA0 tests.
  - **Amount:** bot lines per game (greetings, event lines, exchanges). Mean in [15, 25], max <= 30, and 0 repeats: lines, sentences and template ids, as in VA2.
  - **Quiet:** the same moves replayed live in quiet mode (voice never changes a move; the no-regress test proves it). Mean <= 5 unprompted bot lines per game.
  - **Politics:** among games where any player reaches 7+ visible VP, the share with at least one served leader_target or robber_deflect line is >= 0.80.
  - **Near win:** 0 served lines from a bot at 8+ visible VP (after that action), except game over, replies, idle nudges and the game-over exchange.
  - **Swearing:**
    - 0 lines with a swear word (`validator.swear_level` >= 1) from none-profile bots.
    - 0 strong lines (level 2) outside heated intents (`validator.heated`).
    - At most 2 playful lines per game (`validator.playful`).
    - Overall swear rate <= 0.12 and strong <= 0.06 of bot lines.
  - **Truth:**
    - Every served threat line (leader_target, robber_deflect, robbed_not_leader) that is not a bluff names the speaker's top threat.
    - The robber_deflect and robbed_not_leader lines never name the speaker or the mover.
    - One test per truth condition:
      - discard lines only when the bot discards;
      - "finally some X" only for one of its top needs (or a resource it asked for in 2+ offers), after 8+ rolls without getting it in the open;
      - the title jab only when it took the title from another bot, named;
      - the roll plea only at the start of its own turn after 4+ rolls without production, naming its best number unless bluffed;
      - the apology only when the victim is not its top threat;
      - kingmaker only when its own value is < 0.05 with its top threat at 8+, naming that leader and its runner-up.
  - **Bluff fit:**
    - Realized bluff rate (bluffs / bluffable statements) within +-0.10 of the statement-weighted index, for all bots pooled and for each seat (as a bot) pooled over its games.
    - Per bot and game, |bluffs - statements x index| < 1, which the schedule guarantees.
    - A statement with nothing to swap in is not bluffable.
  - **Leak, per bot B:** redeal every other player's hidden hand at probe actions (same counts, dev-card identities too). B's signals before and after the action and B's candidate intents (facts and server-side meta) are identical.
    - The human's dev buy, with the deck redealt: all signals, candidates and lines are identical.
    - A bot-to-bot steal: the third bot's view is identical.
  - **No-regress:** moves are identical with voice off, full, quiet, chat spam and nudges, on 10 games (300820-300829, the VA0 no-regress seeds).
  - **Determinism:** template lines are identical across PYTHONHASHSEED.
- Review round 1 (reviewer CHANGES REQUESTED, 2026-12-12), recorded before the gate rerun. The fixes change the talk draws, so the gates run again on 301000-301049 with the definitions above unchanged.
  - **Talk selection decided per bot:** `rate.plan` gives each bot at most one wish, decided from its own candidates, its own voice-RNG stream and public state. `rate.Budget` serves the wishes in a public order (`RANK`, then a per-action seat permutation from the group stream, drawn every action). Slots (2 lines an action, one gang-up call, 2 pleas or deflections, the cap's room) count only lines actually served, and the realization slot is the number of lines served so far. Before, the gang-up gate took the max chance over all callers, group draws shifted with private candidates, and unserved wishes took slots, so one bot's private signals could change another bot's line.
  - **Gang-up chance:** each caller now decides alone, with chance x chattiness: VP milestone 0.5, title 0.3, build 0.07. Before, one draw per action decided the call (0.7 / 0.4 / 0.1, the max over callers). Retuned on 301050-301099 only; nothing else moved.
  - **Tuning result (301050-301099):** lines per game mean 22.3 (10-29); quiet 2.3 (max 4); politics 0.98; near-win 0; swears 8.2%, strong 3.1%; none-profile swears 0; strong outside heated 0; playful at most 2 a game; bluffs pooled 0.307 vs index 0.294 (296 statements).
  - **Bluff gap on the tuning seeds, disclosed before the gate run:** seat 1's gap there is 0.110, over 0.10.
    - The schedule is exact: in every bot-game, bluffs equal floor(statements x index + u).
    - The gap comes from seat 1's phases u on those seeds, which average 0.645 over its 28 games (0.5 expected). The phases depend only on (seed, seat), so the tuning seeds give this for every setting (0.081 with the setting before).
    - Redrawing fresh phases 20,000 times on the same games, any seat exceeds 0.10 in 0.5% of draws (95th percentile 0.076; pooled over all bots never).
    - Mechanism and gate definition unchanged; the gate seeds' phases are independent of the tuning seeds'.
  - **Soft-cap bound:** the forced game-over exchange (every game has one) bypassed the cap, so the bound was 31, not 30. Past the cap, the fight budget is now one lower while the game has had no exchange, so a game says at most 30 unprompted lines (26 + 2 fights + 2 game-over lines, or 26 + 1 + 2 + the forced exchange).
  - **Signals:** a state's signals are computed in one batch for all L2 bots whichever bot is asked first. Per-bot batches gave bit-different values and could flip a threshold after a resume. Signals are not computed at all when the voice is off, so the voice-off no-regress game is a true no-signals baseline.
  - **Nudges and chat trim:** a bot at 8+ visible VP nudges only when no other bot can. Past `CHAT_KEEP`, the oldest messages, replies and nudges go first, while the bots' unprompted lines stay, since the cap, exchanges, bluff schedule and limits are counted from them.
  - **New tests:**
    - Leak probes now also compare a bot's served lines whenever the other bots said the same.
    - A selection property test: another bot's candidates never change a bot's wish, and an unserved wish takes no slot. A copy of the old selection fails it in 374 of 2,999 actions.
    - Budget, nudge and trim tests.
    - Signals tests: L2 vs public sources, batch independence, the own, marginal and threat rows, needs, number and decoy.
  - **Seeds 301096-301097** (tuning range) are used by these unit tests.

### VA5 labelled set and gate protocol (dev, recorded 2026-12-12 before any parser code)
- **The set:** `catan_rl/voice/labels/va5_offers.jsonl`, 224 messages written by the dev in Yash's texting style before any parser existed. 130 clear offers with exact labels, 60 non-offers (40 of them trade talk: "i need brick so bad", "u got brick?", bank and port talk, past trades and other players' trades), and 34 hard or fuzzy cases (typos, slang like "lf" and "wtb", ratios, "couple", alternatives, conditionals).
  - Labels are from your side: `give` is what you give, `get` what you get, `to` the colour you address (none: everyone); counts default to 1. A hard case gets the label a sensible reader would give it, or "not an offer" when it is ambiguous.
- **Split** (`catan_rl/voice/trade_labels.split`): within each kind, messages sorted by the sha256 of their text; the first half is dev, the rest held-out. Dev 65 / 30 / 17 and held-out 65 / 30 / 17 (clear / none / hard).
- **Scoring** (`trade_labels.score`):
  - **Clear offers:** exact match of give, get and target. The gate needs >= 0.95 on held-out, i.e. at most 3 misses of 65.
  - **Non-offers:** the share parsed as an offer at all. The gate needs <= 0.02 on held-out, i.e. 0 of 30.
  - **Hard cases:** exact match of the label, reported, never gated.
- **Protocol:**
  - Parser rules are tuned on dev only. The held-out half is scored once, on the frozen parser, and that score is the gate.
  - The gate number is the served pipeline: rules first, then the local reply model (`mlx-community/Qwen2.5-3B-Instruct-4bit`, greedy, strict JSON) for messages that look like trade talk but don't parse. The model's output is validated like a rule parse.
  - After that one scoring, a suite test keeps the held-out numbers of the rules-only path as a regression guard. Tests never load a model.
- **Seeds:** VA5 test-only 301100-301199 (baselines.md). Uses get recorded there as they happen.
- **Parser frozen (dev, 2026-12-12, before the held-out half is scored):** `catan_rl/voice/trade_parse.py` sha256 `4f65a78078e21f22...`.
  - Dev, rules only: clear 65 of 65 exact, false offers 0 of 30, hard 15 of 17.
  - Dev, served (rules plus `Qwen2.5-3B-Instruct-4bit`): the same. One model call ("wheat 4 ore anyone", answered "not an offer"), 0.47 s.
  - Dev changes during tuning:
    - "if" no longer vetoes an offer (conditional offers count);
    - "with" joins two sides like "for";
    - a bare "X pls" asks for X when the other part says what you give;
    - only lines with an exchange word (for, give, trade, have, got, pay, ...) may go to the model. "need" or "want" alone is one-sided: on dev the model was asked about "i need ore and brick so bad rn" and its resources were grounded, so only its own "no" kept it from being a false offer.
- **Held-out gate (scored once, 2026-12-12, on the frozen parser; `runs/VA5/parser_heldout.json`): PASS.**
  - Served pipeline (the gate): clear offers 65 of 65 exact (1.000, gate >= 0.95); false offers 0 of 30 (0.000, gate <= 0.02); hard cases 16 of 17 (reported only).
  - Rules only: clear 65 of 65, false offers 0 of 30, hard 15 of 17. A suite test keeps these numbers as a regression guard.
  - Two model calls, p50 1.02 s:
    - "i got extra wheat if anyone needs it, need ore tho" became 1 wheat for 1 ore to everyone, matching its label;
    - "some wheat for ore" got "not an offer", matching its label (count unclear).
  - The one hard miss: "ill do 2 for 1, wheat for ore" parses as 1 wheat for 1 ore; the label is 2 wheat for 1 ore.
  - Caveat: the dev wrote both the set and the parser, so shared phrasing likely flatters these numbers. Yash's typed offers in the play-test are the real check.
- **Post-gate parser change (review rounds 1-3; PM-accepted 2026-12-12):** vetoes for refusals, take-backs and unreadable counts, plus apostrophes dropped inside words (details in Deviations, VA5). Identical results on all 224 labelled messages, so the numbers above describe the shipped parser too.

### VA5b labelled set and gate protocol (dev, recorded 2026-12-12 before any understanding code)
- **The set:** `catan_rl/voice/labels/va5b_messages.jsonl`, 209 messages written by the dev in Yash's texting style before any understanding code existed.
  - It includes his two real messages ("get this guy orange bro", "chill Im not winning") and 61 traps: a colour where reading "the first colour named is the addressee" goes wrong. That covers a target after get, rob, block or "this guy"; a subject ("red is winning"); an address followed by a different target ("red get orange"); and a vocative at the end ("skill issue red").
  - Acts: recruit 36, defend 30, taunt 28, accuse 27, question 25, smalltalk 20, agree 16, other 14, apology 13.
  - The table is fixed: you are white, the bots are red, blue and orange.
  - The label definitions (act, targets, addressee) are in `catan_rl/voice/understand_labels.py`, written with the set:
    - Targets are the players the message is about as adversaries, never the writer. "leader" stands for "whoever's winning".
    - A pronoun ("him", "this guy", or "u" when no bot is addressed) means the player in focus, given in the message's context.
    - The addressee is only a bot named at the start of the message ("@red", "red,", "yo red", or "red" followed by a second-person word or an imperative).
- **Split** (`understand_labels.split`): within each kind, sorted by the sha256 of the text; the first half is dev, the rest held-out. Dev 104 (30 traps), held-out 105 (31 traps, 47 with a target).
- **Scoring** (`understand_labels.score`):
  - **Act accuracy** over every message: the gate needs >= 0.90 on held-out (at most 10 misses of 105).
  - **Target accuracy**, the exact set, over messages whose label has a target: >= 0.90 (at most 4 misses of 47).
  - **Trap accuracy**, targets and addressee both exact, over the traps: >= 0.95 (at most 1 miss of 31).
  - Reported, not gated: addressee accuracy, and false targets on messages without one.
- **Protocol:**
  - Rules are tuned on dev only. The held-out half is scored once, with the served pipeline, and that score is the gate.
  - The served pipeline is rules first, then the local reply model (`mlx-community/Qwen2.5-3B-Instruct-4bit`, greedy, strict JSON) for messages the rules can't read. The model's reading is checked like a rule reading.
  - After that one scoring, a suite test keeps the rules-only held-out numbers as a regression guard. Tests never load a model.
- **Seeds:** VA5b test-only 301200-301299 (baselines.md). Yash's real game is replayed only to check his two messages, read only.
- **Caveat:** the dev writes both the set and the rules, so shared phrasing likely flatters the scores. His play-test is the real check.
- **Understanding frozen (dev, 2026-12-13, before the held-out half is scored):** `catan_rl/voice/understand.py` sha256 `136ebee2a353fdf8...`.
  - Dev, rules only: act 104 of 104, targets 51 of 51, traps 30 of 30, addressee 104 of 104, 0 false targets. First pass: act 0.904, target 0.902, trap 0.967.
  - Dev changes during tuning:
    - longer verb phrases match first ("stop helping orange");
    - a recruit verb's object may be "this guy", "the leader" or a pronoun, and a pronoun means the one colour the message names, else the player in focus;
    - "why did u rob me" is a question when the why is about a player;
    - the few-cards defence needs the first person;
    - "so bad" needs a person as subject;
    - smalltalk and agree still match with a trailing colour ("gg red").
  - **The model fallback:** asked only when the rules find no act but the message names a player or points at one ("him", "this guy"). Its JSON is checked: a known act, and targets the message supports (named bots, the player in focus for a pronoun, "leader"). The address always comes from the rules.
    - On dev it is asked about 0 messages.
    - Speed: the reply model now caches every static system prompt once at load (replies, this reading, phrasing, the VA5 offer reading). A reading takes about 0.45 s on invented messages; it took 1.2 s before.
    - The prompt has 10 invented few-shot examples, checked against the set so none copies a labelled message.
- **Held-out gate (scored once, 2026-12-13, on the frozen code; `runs/VA5b/understand_heldout.json`): PASS.**
  - Served pipeline (the gate):
    - act 103 of 105 (0.981, gate >= 0.90);
    - targets 45 of 47 (0.957, gate >= 0.90);
    - traps 30 of 31 (0.968, gate >= 0.95);
    - addressee 105 of 105; false targets 0.
  - Rules only: act 102 of 105 (0.971), targets 45 of 47, traps 30 of 31. A suite test keeps these numbers as a regression guard.
  - The model was asked twice:
    - "hey orange" became smalltalk, correctly; the rules had said "other".
    - "this guy thinks hes winning lol" got question with the target "this guy", which the check rejected. The rules' "other" stood; the label is taunt at red.
  - Misses:
    - "blue is the real threat red" read the trailing vocative "red" as a second target. This is the one trap miss.
    - "im not robbing u" read as other; the label is defend.
    - "this guy thinks hes winning lol" read as other; the label is taunt.

### VA5b gate definitions (dev, recorded 2026-12-13 before any gate run on seeds 301200-301299)
- **Simulations:** L2 games with you as white (bots red, blue and orange, as in the label set) and the scripted human of the VA2 tests.
  - Seeds 301200-301219: 20 games with 10 messages each, typed every 25 actions while the game lasts.
  - The messages are the held-out messages without a pronoun context, in a fixed shuffled order (`random.Random(301200)`), cycled to 200.
  - Template backend, no model (tests never load one).
- **On-topic (>= 95% of the 200 messages):** a message counts as on-topic when every reply line passes both checks. Both are lexical, on the served text, against the message's label:
  - **(a) It refers to the message.**
    - Messages with a target: the line names a target (its colour; "leader" resolved to whoever has the most visible VP, "u" when that is you), names you (u, ur, you), or is said by a target.
    - Defences: the line names you or a player.
    - Questions without a target: the line names a player or you, or answers the question kind (title, count, turn, plan, trade, generic).
    - agree, apology, smalltalk and other: the reply's role matches the act (ack, apology, small, other).
  - **(b) Its stance matches the plan:** a line that states who the bot thinks the threat is names that player (its colour, or u for you).
- **Truth:**
  - **0 false cited facts.** Every number in a line is the public VP or card count of a player the line names (u for you, i or im for the speaker). Every cited VP is 6 or more, apart from a count answer about the speaker or a named player. A named title is held by the player it is named with. "ur the leader" only when you strictly lead in visible VP. Checked against the public state read by a test hook at the reply, independently of the line's facts.
  - **Stances:** a stated threat is the bot's real top threat from its own signals (read by the hook from a fresh signal source) unless the line is a recorded bluff. A bluff names its next-ranked player.
  - **Bluff fit:** the pooled realized bluff rate over the stating lines of the 200 messages is within 0.10 of the statement-weighted bluff index.
- **Leak:** at 30 of the scripted messages, for each responder, the other players' hidden hands (yours too) and dev cards are redealt while it keeps its own. Its line must be identical whenever the lines before it are, and the responders must be identical too, except the defence fallback, which is chosen by each bot's own signals.
- **No-regress:** moves are identical on 301220-301223 with no chat, with the 200-message script typed (templates), and with voice off.
- **Latency (p95 <= 1.0 s per reply, model phrasing on):**
  - A reply is everything the bots say to one message: reading, plan and every line (`VoiceDirector.last_reply_s`).
  - Measured by `scripts/va5b_reply_eval.py` with the real reply model on 301230-301249 (20 games, the same scripted messages).
  - It also reports how many lines the model phrased and the on-topic rate of the served lines with phrasing on.
- **Real messages:** his two messages replayed in his real game (a fixture copied from `runs/web_games/40580cb3e1434099.json`, read only):
  - "get this guy orange bro" gets orange first (pushback), then one other bot saying in or out.
  - "chill Im not winning" gets the bots that ganged up on him (orange's call, red's "on it").
  - Each stance follows the bot's ranking unless the line is a recorded bluff.
- **Responders:** one unit test per act, with public stand-ins:
  - recruit or accuse X: X first, then one other bot;
  - defend: the recent accusers;
  - an addressed bot first;
  - taunt: the target, maybe a pile-on;
  - questions: the addressed bot or the target;
  - agree, apology, smalltalk, other: one bot;
  - a defence nobody provoked: the first bot in a public order whose own top threat is you, else the first bot.
- **Confirmation run on fresh seeds (dev, recorded 2026-12-13 about 01:00, before it runs):** the first truth run on 301200-301219 found a false fact ("uh ur the leader" when you were only tied for the lead; fixed, see Deviations), and the gate games were then rerun on the same seeds. So the on-topic, truth and bluff-fit checks run once more, unchanged (the same 200 scripted messages, the same definitions and thresholds), on fresh seeds 301260-301279 (20 games, never run before). Its numbers are reported next to the gate run's; a failure there is a gate failure.
- **Confirmation run 2 (dev, recorded 2026-12-13 01:35, before it runs):** review round 1 changed served replies (robbery denials, the defence fallback, the "nobody said" lines, two comebacks, reply memory, dev-card answers) and made the truth checks stricter (each number, title or "the leader" tied to the player named with it; title and turn answers; denials; every stating line names its threat). The same checks run once more, unchanged otherwise, on fresh seeds 301280-301299 (`scripts/va5b_confirm.py 301280`, which runs the suite's own check functions). A failure there is a gate failure.

## Deviations
- Talk rate priority (spec: "robbed" is always eligible): only robberies between the speaker and you are priority (you robbed the speaker, or the speaker robbed you). Bot-to-bot robberies are optional (0.35 x chattiness). With every robbed bot as priority, L2 games averaged 40 lines, 14 of them bot-to-bot robbery reactions, above the 15-35 target. Accepted answers to your offers are priority, rejections optional. Longest road / largest army: priority for the bot that takes or loses it and for every bot when you take it; optional for bystanders otherwise (including when you lose it to a bot); no line when you lose it and nobody takes it. Greetings (version 0) do not start a cooldown.
- Replies to your chat sit outside the per-action caps (a chat message is not a game action): at most one bot reply per message, and messages are limited to one per second.
- `catan_rl/web/session.py` TEST_SEEDS now also allows 300800-300899 (the VA0 test range) so the voice Playwright tests can use `?seed=`.
- Leak test perturbations keep victory-point cards with their holders and at their deck positions: holding or drawing one can end the game, which is public. Hands, the identities of all other dev cards and the rest of the deck order vary.
- The 10,000-draw profile test uses independent voice streams (not game seeds), so no reserved game seed range is touched.
- Validator lexicon choices: the word "one" is not counted as a number (too common in plain English); "rock" and "stone" are not treated as ore. Numbers and players are never bluff-allowlisted; resources only in replies; a bluff-allowlisted mention counts only in a clause about the speaker (not "Red has a knight"). Identity jabs (nationality, gender, religion, race words such as "Yank", "like a girl") are blocked outright as personal insults.
- Speech bubbles type in 90 ms chunks and are repositioned on render and resize only (not every frame): under Playwright's software GL, per-character updates and per-frame layout reads made the page sluggish.
- Playwright: the existing screens.spec.ts U3 test (checks a dice effect inside its 1.5 s life) is timing-fragile here: when its random seat lets the AI move during the check, the board's first piece builds block the page for 1-2 s under software GL. Same session, `--repeat-each 10`: base commit ca82e54 passed 4/10, this branch 4/10, base frontend on this branch's backend 4/10. Not a regression, and not edited (main has uncommitted work in the specs). The VA0 record run used `--retries 3` (result in Status).

- PM decision 2026-12-10 01:10, made on smoke data (seeds 520000+) before any gated run (gate thresholds unchanged). Smoke teacher: 54% validator pass (of 73 fails: 50 format, mostly 3 sentences; 35 facts; 6 policy), 0.43 lines/s.
  1. Format: up to 3 sentences, still at most 25 words (validator and templates).
  2. Grounding: specific claims stay strict (any number; a resource, building or card tied to a subject by has/got/holding or "hand over"; VP, cards, knights, road length, dice, who robbed whom, the stolen card, titles). Generic mentions with no quantity or subject claim pass ("save your dev cards", a figurative "my road won't be your road to victory"), except an item of the category the event is about ("Nice city" when you built a settlement). Replies may quote items the human named. The claim parser no longer reads "White just nabbed the longest road" as a robbery. All known-bad tests stay rejected (the 3-sentence case became 4 sentences); the PM's and the reviewer's examples are known-good tests.
  3. Teacher generation fixes (not the prompt revision): stop on both `<|im_end|>` and `<|endoftext|>` (also for the student, so serving and eval match), and English only (a `format:non_english` check plus the prompt rule).
  4. The one allowed prompt revision (v1): per-family marker lists (US lines never use mate, bloody, reckon, cheers or cheeky; UK lines never use y'all, dude or buddy), "at most 3 short sentences", and the exact list of what may be mentioned. Templates follow the same markers (Southern US no longer says "I reckon").
  5. Speed: reach >= 1.0 lines/s before launch; 0.6-1.0 lines/s: data target = what fits in 3 h (floor 4,000 passing lines); below 0.6: no launch, report.
- Speed work (dev, following PM 5): the per-intent prompt body is now compact for teacher and student alike (table rows only for "me", "you" and players the event names; zero stats left out): 175 -> 109 prompt tokens per intent. Teacher output capped at 48 tokens; prefill in groups of 8.
- Reviewer round 2 notes (VA0 review) applied with the PM decisions: "N long" counts as a road length only at a clause end or before "road"; "you're a (fucking) cheat / snake / rat" is an insult. The same round's removal of "crazy / nuts / mental / insane", "your head", "go away", "get lost" and "ladies" went too far and was narrowed in the review of the VA1 diff (next items).
- Mistral's chat template has no system role: the teacher folds the system prompt into the first user turn (same text) whenever a template rejects a system message. Qwen is unaffected.
- Validator changes after attempt 1 was scored (the "got" fix and the fixes from the review of the VA1 diff, see VA1 pre-gate results): bug fixes with tests, frozen before attempt 2; attempt 1 re-scored 0.705 (Qwen) and 0.690 (Mistral), no decision changes. Policy calls taken conservatively in that review (judgment calls, see Questions): standalone "you're insane / mental / nuts / crazy" is a personal insult (allowed only as "you're nuts if ..."); "go away" and "get lost" at a person are abuse (allowed at the robber or the dice); "nobody wants you", "everyone hates you", "you sneaky / dirty rat", "you absolute snake" and "cheater" are insults. The clause-subject rule is conservative: "Hope you're ready for some knights" is rejected (it reads the knights as the human's).
- Serving and the student eval now share one helper for the extra `<|endoftext|>` stop token (`teacher.add_stop_tokens`), and the teacher folds the system prompt into the user turn only when a chat template rejects the system role (any other template error is raised).
- Review of the VA1 diff, round 2 (before attempt 2): perfect "got" with a source is theft ("I've got a wheat off Red"); he / she / they and "the human" count as subjects for the hidden-hand rule; in a robbery, a player said to hold a resource (has / got within 3 words) must hold the stolen card, never the robbed tile ("Red has my wheat now"); a subject of want / need / think is not read as holding the item ("You want ore?"); a line about the robber or the dice may say "go away"; "crazy to ..." and "Ladies, gents" are fine; the trim leaves lines within the limits untouched; `teacher --prompt` is required (no silent default revision); `GUARDS_ONLY=1` makes `voice_overnight.sh` check the seed guards and exit (tests).
- Validator issues seen in attempt 2's failing lines (2026-12-10 03:25), logged for tomorrow and NOT applied tonight (PM rule 03:20): "snagged" is read as a robbery when the bot bought or played a dev card ("I just snagged myself a new dev card", "I just snagged another knight"); possession "got" after an adverb ("I've still got more wood than you") is read as theft; modal "can" is not a hypothetical ("you think you can steal the longest road now, huh?" is read as a title claim). 3 of 200 lines. The same false positives apply to tonight's training-data filter and the student's G1/G2 (slightly conservative for both).
- Speed: neither teacher reached the PM's 1.0 lines/s; both sit in the 0.6-1.0 band, so a launch would shrink the data target to what fits in 3 h (about 7,700 teacher lines for Qwen).
- PM decision 2026-12-10 02:45, VA1 pre-gate attempts 2-3, written before they run. Amends the VA1 rule 'stop if the Mistral switch fails' because Yash approved an overnight run and the student gates and held-out seeds are unaffected. Thresholds unchanged.
  - Trim step (data only): after teacher generation, keep the longest prefix of whole sentences with at most 3 sentences and at most 25 words; if the first sentence alone is over 25 words the line fails. The validator runs after the trim. Pre-gates and training data use it; student evals and serving never trim (raw).
  - Attempt 2: Qwen2.5-7B with prompt v2 (drop the numeric example it copies, stress brevity; nothing else changes) + trim, on fresh seeds 521900-521949 (200 lines, >= 50 games, <= 4 per game). PASS -> launch the overnight run with this teacher.
  - Attempt 3, only if attempt 2 fails: Mistral-7B (its attempt-1 prompt) + trim, on fresh seeds 521850-521899. PASS -> launch with Mistral. FAIL -> stop VA1, report.
  - Post hoc numbers on attempt 1's lines (trim: Mistral 0.88, Qwen 0.785) are biased and informational only.
  - Seeds 521850-521949 are reserved for these pre-gates; the VA1 data step never uses seeds >= 521800.

  The PM's launch details: data target = what fits in 3 h of teacher time at the measured rate (floor 4,000 passing lines; below 0.6 lines/s, don't launch), then the rest of `voice_overnight.sh` unchanged; full suite green and a commit on the branch before launching; `ps` shows no other heavy job. No launch on attempt 1's lines.
- PM rule 2026-12-10 03:20: the validator, prompt v2 and trim code are frozen (hashes under "VA1 pre-gate attempts 2-3") and committed before any attempt-2 line is generated. Attempt 2/3 scoring, the training-data filter and the student eval G1/G2 all use exactly that committed validator. A validator issue found after seeing attempt-2 lines is logged here for tomorrow and never applied tonight (it would move the yardstick after seeing results).
- Adapter selection file (bug, no effect on the result): `runs/VA1/overnight/adapter_best/selection.json` recorded no valid losses (`val_loss: {}`, `chosen_val_loss: NaN`) because the parser missed mlx_lm's table format, so the script fell back to the final iteration. `train.log` has the losses: the lowest is 1.572 at iterations 1200 and 1425 (printed to 3 decimals), and the tie rule (later iteration) picks 1425, the adapter that was evaluated. No held-out data touched the choice. Fix the parser before any retry.
- The Mac slept during SFT: it ran on battery with the lid closed, and macOS clamshell sleep overrides `caffeinate` (`pmset -g log`: "Clamshell Sleep ... Using Batt" at 07:09). Training paused 07:09-10:00 and resumed when the lid opened; results are unaffected (sleep pauses processes, nothing is lost). For overnight runs: power plugged in and lid open (or an external display).

- VA2 (dev, 2026-12-11), interpretations of the spec:
  - `blocked`: in Catan only a settlement can take a spot (the distance rule) or cut a road, so only another player's settlement triggers it; a road that heads for the bot's spot does not. During the opening placements there are no roads to block.
  - `robber_plea` speaks at the 7 roll or the knight play (after a 7 the discards come first, then the robber moves). Pleas use public facts only (the bot's VP and card count, the leader) or a bluff about the bot itself; a bot that leads does not cite a leader.
  - Escalations: "robbed twice in a row" = the victim of two consecutive robber moves; "losing on the last turn" = the game ends with the bot at 9 or more visible VP; the second idle nudge. Strong words appear only there and only for salty bots (10% of profiles).
  - Exchanges are counted by their second line; a third line belongs to the same exchange. Bot-to-bot lines never say "you" to the other bot (the validator reads "you" as the human), they use its colour.
  - The talk rate was tuned on dev seeds 300950-300999 (mean 22.4 lines per game); the 50-game gates run on 300900-300949. Idle nudges are not in those simulations (the scripted human never idles); real games get up to 2 more lines per slow turn.
  - The reply prompt was written on 30 dev messages from `gen_intents.HUMAN_MESSAGES`; the benchmark uses 100 disjoint messages (5 hand-written plus 95 from the same list). The model never sees numbers (who is ahead, not the scores; robber moves without the tile number; no dice), because small models invent numbers and the validator rejects them.
  - Frontend: lines play one at a time (VA0 ran one queue per bot in parallel); a reloaded or resumed game no longer replays its stored lines even at version 0 (VA0 greeted again on a version-0 reload, which the VA2 queue made visible in the mute spec). The nudge timer also pauses while the offer builder is open.
  - Reply model, two benchmark runs: run 1 (100 messages per model) chose Qwen2.5-3B, and its live smoke passed the gate but showed problems the gate does not measure: most replies opened "ugh, orange, ..." (the model turned the human's colour into a vocative and copied it from its own earlier replies), bots named themselves by colour, the event text said "robbed I", and one line was crude. Fixed before shipping: the human is "you" in the prompt, the bot "I/me"; the echo check for model replies; the few-shot example messages replaced (two were verbatim benchmark or smoke messages; one replacement, "evening all", was itself a benchmark message, found in review and replaced before the confirmation); "balls" added to the validator's sexual list (known-bad test); a bot is named only by its colour as a whole word. Tuned on dev messages in a dev game (seed 300990) only. Superseded as the reported result by the pre-registered confirmation on fresh messages (Status); the choice rule and thresholds never changed, and every run picks Qwen2.5-3B. Files: run 1 in `runs/VA2/reply_bench_run1.json` and `reply_smoke_run1.json`; run 2 in `reply_bench.json`; smoke run 2 (all 20 valid, 0 meta or refusal, p95 0.90 s, 18 from the model) was overwritten by the final smoke in `reply_smoke.json`; the confirmation in `reply_confirm.json`.
  - PM decision 2026-12-11 (before the VA2 commit; a product tweak, not a threshold change; the mean gate [15, 25] is unchanged): a per-game soft cap. Once a game has 28 bot lines, only must-say lines may speak: replies to Yash, idle nudges, game over, and robberies or blocks between him and the speaking bot; no optional lines, exchanges or callouts after that. Reason: the 50-game run reached 48 lines in a game (his disliked game had 53). Implementation choices (dev): the 28 first counted every bot line in the saved chat, replies and nudges included (the reviewer's rerun with chat on 30% and idling on 20% of the human's turns capped 37 of 50 games and cut callouts by a quarter), replaced by the PM decision of 13:50 below; event lines check it once per action and exchanges re-check it as that action's own lines come in, so the action that crosses 28 and the game-over lines can go a little past it; "robberies or blocks between him and the speaking bot" = he stole from the bot, the bot stole from him, or his settlement blocked the bot (his robber on the bot's tile without a steal from it does not count); those keep their usual chances (eligible, not forced); third lines stop too; the one exception is the game-over exchange the spec forces in a game that has no exchange at all (it keeps the fixed gate "every game has 1-6 exchanges"). Checked on the dev seeds first (300950-300999: mean 22.2, max 30), then the gate once (300900-300949: mean 22.2, min 11, max 31, 2 games over 30, 0 lines past the cap that it does not allow).
  - PM decision 2026-12-11 14:52 (go for heavy jobs, after Yash's play-test): model replies are served in lowercase texting style like the templates: the whole reply is lowercased ("i" included) and a single trailing period is dropped (? and ! stay; an ellipsis stays), before the validator and the echo check, so what is validated is what is served (`reply.texting`, with a test). The validator's verdict never depends on case or a final period (reviewer: 1,404 checks), so the confirmation result (0.92) holds for styled replies; a lone "." becomes empty and gets a template reply. Audio is not wanted now; TTS comes later. Then the full suite and one commit with the cap counting change, then the VA3 pre-gate and the blind A/B; the overnight waits for the PM's go.
  - The two VA3 choices flagged for the PM (dev, before any VA3 run): the go (14:52) did not object to them, which is not a confirmation. The data filter (no tone-tag or regional-word teacher line kept) changes the pre-gate's keep rule on its single-use seeds, so the pre-gate waits for the PM's explicit yes or no (reviewer, round 3). The student's bot-only context changes nothing before serving (no pre-gate or training game has human chat); it stays as recorded until the PM says otherwise, before the overnight at the latest. PM 15:40: the persona-leak filter is CONFIRMED as recorded and the pre-gate goes first. The tone-tag and regional-word half got no explicit answer; with the pre-gate ordered first it runs as recorded (it was written before any run, so it moves no yardstick), and each `<m>.json` reports the first-try tag and marker rates, so its cost is visible.
  - PM decision 2026-12-11 15:40: pre-gate first (all 3 candidates on 523900-523999 started within 15 minutes, the blind A/B by about 17:00, Yash picks, launch about 17:30); review round 4 finished only if it is a quick yes, non-blocking polish after the launch; the early stop above. The persona check was widened per review round 4 (blocking) before the pre-gate: the PM confirmed the recorded wording (labels and the bot's own tone word), and the widening adds the same leak in another form (another tone's word or a variant at the start or end of a line). The PM can veto it before the overnight.
  - VA3 prep review (reviewer CHANGES REQUESTED, 2026-12-11, before any VA3 run; nothing executed, per the PM): fixed the two blocking findings (the overnight would have taken the last adapter: the validation-loss parser now reads mlx_lm 0.32's log, with a test on real lines; v3 serving now matches the record: regional words from the template code, replies and nudges never to the student) and the rest: the student's context is bot lines only (train/serve match, no injection surface); the overlap check refuses lines with no sentence left and counts 3-grams over the whole line; tone tags and regional words are not kept (flagged for the PM); a seed guard on the pre-gate script; the A/B spreads intent types across pairings; the first-try refusal rate and per-type keep rates are reported; `prompt_version` rejects bad tags (templates then); the plain-KV-cache prefix rule is tested with real cache objects; the soft-cap game test now fails under the old counting; test labels moved into the test range (or are plain cluster ids). Round 2: APPROVE, with two choices for the PM to confirm before the pre-gate (the data filter, and the bot-only student context).
  - PM decision 2026-12-11 13:50 (VA3 pre-gate scoring, recorded before any VA3 run): score the kept line after best of 3; throughput = kept lines per second; also report the single-sample pass rate. Best of 3 is sequential (generate until a candidate passes the validator and the overlap check, at most 3 tries, tries per kept line recorded). Regional words are added at serve time by the template code, so the teacher and the student write none. Candidates Qwen2.5-7B, Qwen3.5-9B (thinking off), gemma-3-12b. The overlap threshold and every other definition were fixed by the dev in the same record ("VA3 pre-gate"). Dev interpretation: idle nudges stay templates (the spec's student covers event lines and exchanges).
  - PM decision 2026-12-11 13:50 (after the VA2 commit `2150fe2`, before Yash's play-test): the 28 counts only unprompted lines (event lines and exchanges). Replies to Yash and idle nudges never count, because he drives them and they are never suppressed. The forced game-over exchange and the usual chances for robberies and blocks after the cap stay. Python only (`rate.PROMPTED`, `rate.capped`), with tests; the suite runs and the commit lands after the PM's go (nothing heavy while Yash plays), together with any play-test feedback. The 50-game gate games have no replies or nudges, so their numbers cannot change; the rerun confirms it.
  - Review round 1 (reviewer CHANGES REQUESTED, 2026-12-11), all fixed before the commit:
    - The nudge and reply-prompt leak tests kept the human's own hand and dev cards and reused the cached shared view, so a leak of the human's own cards could pass. They now redeal every seat (the human's own cards too, in states where the human holds resources and a dev card), refresh the cached view, require the human's cards to change in at least 4 of 7 redeals, and compare everything the nudge and the reply model get (intents, events, chat), not only the text. Checked by injecting the human's hand into the reply and nudge intents: both tests fail.
    - The style gate split words on letters and apostrophes, so "for fuck's sake" never counted as a swear: strong swearing was 0.4% as reported and 0.8% in fact (both under the 1% gate). The gate now counts with the validator's own patterns (`validator.swear_level`).
    - The resume test passed even with the memory not rebuilt from the saved chat (few lines depend on it). A direct test now checks that a restored game refuses every saved line, sentence and (bot, template) pair, and fails without the rebuild.
    - The 10,000-game accent test drew from game seeds 1,000,000+ and 2,000,000+ (inside the reserved PPO range, though no game was played). The profile draw now takes its random streams as an argument (`draw_game_profiles`); the tests use test-only voice streams 97 and 98, never game seeds.
    - The reply prompt's few-shot examples included a benchmark message ("evening all"), so the earlier "outside the benchmark and smoke sets" note was false for run 2. Replaced; every example message is now outside every message set (bench, dev, smoke, confirmation, `HUMAN_MESSAGES`), and the reply choice is confirmed on fresh messages (Status).
    - Fixed for the play-test: robber pleas cited "you" as a bot leader ("you's on 8", "rob you not me") when Yash leads and a bot moves the robber; those lines now need a bot leader, and 3 new lines cover "you lead, a bot moves it". The first speaker's last word in an exchange now fits its role (a gloating robber, a caller an ally backed, the winner each have their own lines; the winner no longer says "next time for sure"). A new game started on your move gets its nudges (the frontend reset its nudge state only on a turn change). Nudges come only on your own turn (not while you discard or answer a trade on someone else's turn); the idle endpoint answers 400 without an integer version. Template reply keywords match whole words ("more", "score", "this", "suppose" no longer read as trade or hello). A model reply that names the speaking bot's own colour falls back to a template. 8 more level-1 and 5 more level-2 nudge lines (a long game used to run out). The reply model's per-reply KV cache is a slice of the shared prefix (mlx_lm hands out the shared buffers themselves, so replies wrote into their spare room; harmless under the lock, now impossible; test). `/api/meta` reads the reply counters under a lock. The "reset after an action" Playwright check now acts without any input event, so it really tests the reset on a new version.
    - Found after review round 2 (dev): the opt-in LLM voice (`CATAN_VOICE=llm`) had no event description for the six VA2 intent types, so each such line raised inside the backend and fell back to the template with a logged traceback. Added (`prompts.EVENTS`; VA3's teacher prompt needs them too), with a test that every intent type has one.
    - Known, not changed: the chat endpoint holds the game's lock while the reply model writes (up to about 1 s; a poll of that game waits); on a machine without the model cached, the server downloads it in the background on first start (about 1.7 GB; template replies until then); the opt-in VA1 LLM voice (`CATAN_VOICE=llm`) now gets VA2 accent labels it never saw in training (VA3 retrains it).
  - Playwright U3 (screens.spec.ts, the dice effect inside its 1.5 s life) failed in the first full VA2 run. Same session, interleaved batches of 4: the committed HEAD (VA1 code) passed 5/12 and VA2 4/12, the base commit ca82e54 6/8, VA2 with voice off 2/8: the environmental flake documented for VA0 (random seat, AI renders during the check), not a VA2 regression. Not edited (main owns the specs).
  - VA3 pre-gate findings (dev, 2026-12-11 16:00, after scoring; logged, not applied: the filter and validator stay frozen):
    - The swearing setting leaks like the tone did: 7 of Qwen2.5-7B's 189 kept lines carry "mild" or "salty" ("mild damn, orange really had to do that.", "salty nah, keeps it level."). `persona_leak` checks tone words only.
    - The blocklist misses "gypped" (a slur): one kept line, "salty white just got gypped again. ugh.". Nothing from VA3 is served, so there is no live exposure; it should be on the blocklist before any VA3 training data is built.
    - gemma-3-12b does not fit next to the 8766 server and the desktop apps on 16 GB at batch 8; Qwen3.5-9B's speed was measured under the same memory pressure.
    - Review round 5 (APPROVE) left non-blocking items: the overnight script's batch for gemma (8, as in the pre-gate), a monotonic clock for kept/s, `tone.lower()` in `persona_leak`, more tone-word variants and quoted forms, a CLI test for the forced QUALIFIES, removing a stale `<m>.json` before each teacher, a test comment, and the commit printed twice.
  - PM decision 2026-12-11 16:15: VA3 teacher pre-gate attempt 2, written before it runs (verbatim): "Amends the 'no qualifier -> VA3 stops' rule once. The fastest candidate, Qwen2.5-7B, failed only on swearing: 0.055 vs 0.05, one line over. That traces to prompt v3 naming the setting ('Swearing: mild/salty'): the label leaked into lines ('mild damn, ...', 'salty that ...'), and 9 of the 10 swearing kept lines were mild-profile 'damn/hell'. Thresholds unchanged.
    - Prompt v3.1, swearing described without the labels. none: 'you never swear'. mild: 'you rarely swear; at most a mild word like damn, and most of your lines have none'. salty: 'you can swear, but only when you are really provoked'. Nothing else in the prompt changes.
    - persona_leak also flags a line whose first word is the bot's own profanity label ('mild', 'salty'). Natural slang like 'dont be salty' mid-line still passes.
    - Validator blocklist adds the slur 'gyp/gypped/gypping' (the reviewer may add close variants). Then the validator and filter are frozen again.
    - Attempt 2: Qwen2.5-7B only (Qwen3.5-9B and gemma-3-12b failed on speed or memory, which the prompt can't fix). 200 lines from >= 50 games (<= 4 per game), fresh seeds 524500-524599, same thresholds and scoring as attempt 1.
    - PASS -> launch the overnight run with Qwen2.5-7B, a single qualifier so no A/B (Yash's G7 tomorrow still decides the switch). FAIL -> VA3 stops; report.
    - Post-hoc numbers on attempt 1's lines are informational only."
  - Dev, implementing the 16:15 decision (recorded before attempt 2 runs):
    - Prompt v3.1 (`prompts.SWEAR_V31`, `_body_v3`): the persona line reads "You are blue and your mood is grumpy. You rarely swear; at most a mild word like damn, and most of your lines have none." (none: "You never swear."; salty: "You can swear, but only when you are really provoked."). The system prompt's rule 6 defined the labels ("Swearing: none = never. mild = a rare damn at most. salty = only at a big moment (robbed twice in a row, losing at the very end), ..."). With no label left to define, that legend is gone and the rest of the rule stays: "6. Swearing: aimed at the game, never at a person. Most lines are clean, even for players who can swear." This is my reading of "swearing described without the labels"; nothing else in the prompt changed. The student prompt shares the persona line (`_body_v3`), so it changes the same way. Its serving tag stays "v3": no v3 adapter has been served, and the smoke's adapter, trained on the old line, never will be. The teacher stats record prompt "v3.1".
    - `validator.persona_leak(line, tone, profanity)`: also true when the first word is the bot's own setting, "mild" or "salty" (never "none"). Serving, the pre-gate keep rule, the G7 file and the would-be fallback rate all pass the bot's profanity.
    - Blocklist: 18 forms, stored as hashes like the rest (the validator never stores the words): the PM's three, "gyps", and the spellings gipped, gipping, jipped and jipping; then, from review round 6 (APPROVE, using the PM's allowance for close variants, before the freeze): gyped, gyping, gip, gips, jip and jips, plus the plurals and a spelling of two nouns from the same root that were already listed (gyppo, gypo). gypsy and gypsies are left off: that is an identity term as well, a call for the PM and Yash rather than a close variant. Every verb form has a known-bad test line; the 4 nouns are hash-only, keeping ethnic slurs out of the tests as before (placeholders).
    - Attempt 2 (`scripts/va3_pregate.sh`): intent games 524500-524599 (guarded; 523900-523999 is refused), the first 50 games give the 200 intents, Qwen2.5-7B only at batch 16, the same early stop (0.3 kept lines/s), outputs in `runs/VA3/pregate2`. Stale result files are removed before the teacher runs.
    - Review round 6 (APPROVE) items left as they are, since the filter freezes now: a first word in single quotes ("'mild' damn") is not caught, because the word pattern keeps the quote (rare: `clean_line` already strips quotes around the whole line; the tone-word check has the same gap); and the SFT stats record the student prompt as "v3" (its serving tag) while the teacher stats say "v3.1".
  - PM decision 2026-12-11 16:55 (Yash approved): VA3 teacher pre-gate attempt 3, written before it runs (verbatim): "Attempt 2 FAILED on swearing: Qwen2.5-7B pass 0.985 [0.965, 1.0], refusals 0, markers 0, swears 0.115. All 23 swearing kept lines are 'damn' from mild-profile bots (23 of 83 mild lines), because the v3.1 prompt's example 'a mild word like damn' primed the model. Yash approved one more attempt; thresholds unchanged.
    - Design change, the same as regional words: teacher and student write clean lines. Prompt v3.2 tells every profile 'never swear' and names no swear word. The profile's swearing is added at serve time by the template flavour code, with the same mild-word probability and escalation rules (holy shit / holy crap / bro by profile) as the VA2 templates, so served swearing matches what Yash approved ('keep').
    - Data: a candidate containing any swear word is rejected in best-of, so the training data is swear-free. The pre-gate swear criterion is unchanged (<= 5% of kept lines).
    - Serve-time swear flavour goes on v3 student lines through the director, and the G4 served simulation and the G7 student lines use it, so G7 compares like with like. A test checks that the served swear rate for v3 lines is <= 5% (strong <= 1%) in the 50-game director simulation with a fake student.
    - Attempt 3: Qwen2.5-7B, prompt v3.2, 200 lines from >= 50 games (<= 4 per game), fresh seeds 524600-524699, same thresholds and scoring.
    - PASS -> launch the overnight run immediately (Yash confirmed the Mac is plugged in with the lid open; 8766 is down). FAIL -> VA3 stops for tonight; report."
    - Pre-authorized in the same message: if attempt 3 passes and nothing heavy is running, the dev launches the overnight run right away via `scripts/notify_run.sh` without waiting for the PM (data games 523000-523899, held-out 524000-524249, prompt v3.2, the frozen validator); before attempt 3: targeted tests, the full suite, a quick reviewer check, commit.
  - Dev, implementing the 16:55 decision (recorded before attempt 3 runs):
    - Prompt v3.2: the persona line reads "You are blue and your mood is grumpy. You never swear." for every profile, and rule 6 of the system prompt reads "6. Never swear. Every line is clean." (v3.1's rule spoke of players who can swear). No swear word appears in the instructions: a test checks the system prompt, every event description and the user prompt at each profanity level. The recent-chat block can still show another bot's template swearing (review round 7: 31 of attempt 2's 200 intents had one); the keep rule keeps the data clean, at the cost of some retries. The student prompt shares the persona line; its serving tag stays "v3"; the teacher stats record "v3.2".
    - Serve-time swearing (`templates.swear_flavour`, `with_swear`): for each v3 student line, the template code runs the template line's own draw (the stream `TemplateBackend` uses for the same intent, bot and line seed), and the first entry in the template order decides. An escalation entry (`{wow}`) gives its word at the bot's level (bro / come on / unreal, holy crap / what the hell / oh come on, holy shit / what the fuck / for fuck's sake), a `{dmn}` entry gives "damn" when drawn (`SWEAR_P` = 0.2, never for clean bots), and anything else gives nothing. So the odds are the VA2 templates' exactly, per intent, tone and moment: in VA2 only 2 of 357 entries carry `{dmn}` (robber pleas) and the escalations are repeat robberies and one-point-short wins (the second idle nudge stays a template line). In every G7 pair both sides make the same swear decision. The word opens the line ("holy crap, u robbed me again"; a caps line stays caps), then the regional word is added, then the validator runs. The persona check still reads the model's own words. `options()` draws through the same helper, so template lines are byte-identical (the VA2 gate numbers are unchanged: 1,109 lines, mean 22.2, swears 0.026, strong 0.008).
    - My reading of "the same mild-word probability": the chance that a template line for that intent and bot carries the word. That is `SWEAR_P` per `{dmn}` slot, and few entries have one. Applying 0.2 to every mild or salty student line would serve about 10% swearing, over the PM's 5% test.
    - Data: best-of rejects a candidate with any swear word (`validator.swear_level` >= 1; attempt flag "swear"), and the pre-gate reports the first-try swear rate. The swear criterion keeps attempts 1-2's scoring: each intent's scored line (the kept line, else the last try), so with swear-free kept lines it counts intents whose last try still swore; limit 0.05.
    - The PM's test: the 50-game director simulation (the VA2 gate games 300900-300949) with a fake student that never swears: 1,112 served v3 lines, swears 0.025, strong 0.008, 68 lines with a template swear or escalation word (limits 0.05 and 0.01).
    - Attempt 3 (`scripts/va3_pregate.sh`): games 524600-524699 (523900-523999 and 524500-524599 refused), outputs in `runs/VA3/pregate3`, Qwen2.5-7B only, the same early stop. The overnight script's log labels now say prompt v3.2.
    - For the record: the 16:40 entry counts 84 mild-profile lines in attempt 2 (23 of 84); the PM text says 83.
    - Review round 7 (APPROVE; replayed the old and new `options()` on 25,200 cases with 0 differences). Left for after the run, since a code change now would need another suite run before attempt 3: `with_swear` checks "already starts with the word" without a word boundary, so a clean bot's escalation line starting with "broke..." gets no "bro, " (rare and harmless: the line is served without it); and in G4 the served openers ("holy crap,", "damn,") can pull distinct-2 slightly down against the teacher sample, which has none. The pre-gate's swear rate can now only count intents whose last try still swore, so the report puts the first-try swear rate and kept lines per second next to it.
- VA4 (dev, 2026-12-12). Interpretations and changes, each taken as the conservative reading:
  - **Retired lines:**
    - `leader_callout` (VA2) is retired: it named the visible-VP leader, which can contradict the playing model's top threat. The gang-up call (`leader_target`) replaces it. `vp_mine` is retired too, since a bot at 8+ only says must-say lines.
    - Silence: `my_placement`, `trade_bots`, `trade_done`, `dev_bought_mine` and `offer_mine` are still extracted but never spoken (chance 0). They are the spec's opening settlements, routine trades and dev buys.
  - **Truth conditions:**
    - "finally some X" also needs 8+ rolls since the bot last got X in the open (production, trades, ports, year of plenty, monopoly), so "finally" and "been waiting on that" are true. That is stricter than the spec. Without it, `got_need` fired about 7 times a game on the tuning seeds.
    - Kingmaker means "very low odds": the bot's own value is below 0.05 (on the tuning games such a bot went on to win about 5% of the time) and its top threat sits at 8+ visible VP. It names that leader and its runner-up, once per bot per game, and is never a bluff.
    - The roll plea fires at the start of the bot's own turn after 4+ rolls with no production. It names the number that helps it most (its buildings' numbers weighted by its needs), or a decoy when it bluffs.
    - The apology ("had to do it my bad") needs the robber's ranking from before its move: victim rank > 1. "had it coming" needs rank 1. Without signals, neither is said and the robber stays silent.
  - **Bluffing:**
    - Bluffable statements: threat lines (leader_target, robber_deflect, robbed_not_leader) swap to the bot's next-ranked player. Odds lines (robber_plea, being robbed, drought; only when the served template states the odds) invert. The roll plea's number becomes a decoy.
    - A statement with nothing to swap in is not bluffable. "finally some X" and kingmaker are never bluffs (truth conditions).
    - A bot exchange answers the line as said, including a bluff. Before this fix it answered the hidden truth, and a test now covers it.
    - The schedule is stratified: bluff on statement k when floor((k+1)b+u) > floor(kb+u), with u a per-bot phase from the voice RNG. That keeps |bluffs - statements x index| < 1 per bot and game.
    - Per bot and game, "within +-0.10" is impossible with about 6 statements (one statement is 0.17). The gate therefore pools over the 50 games, for all bots and per seat (recorded before the gate run). **PM-accepted 2026-12-12**, with the tuning-seed seat gap disclosed in "Review round 1".
  - **Swearing:**
    - Strong words outside heated intents fail the validator (`policy:strong_outside_heated`). This applies to model replies too: a salty model reply with a strong word falls back to a template reply.
    - Three VA0 known-good lines (strong words about a 7) are now known-bad as reactions to a 7.
    - **PM decision 2026-12-12 (overrules my reading; recorded before any rerun): Yash's own anchor must pass.** Robber pleas and deflections (after a 7 or a knight, before the robber moves) count as heated moments for swearing. His line in our style, "you better not put that fucken robber on me", joins the salty robber-plea pool, with a known-good validator test. The 7 itself (`seven_*`) stays cold. The VA4 swearing and amount gates rerun with thresholds unchanged.
    - The playful forms pass only in heated intents, at most 2 a game.
    - Entries written for swearing bots weigh 3x (`SWEAR_WEIGHT`), so heated moments swear more, as Yash asked.
  - **Quiet mode:**
    - Bots say game over, answers to your trade offers, and "finally some X" when it came from a trade with you, plus replies and idle nudges. No greetings, no bot exchanges.
    - A new game reads the chat panel's cookie (`catan_voice_quiet`, set from localStorage), so `main.ts` and `api.ts` stay untouched. `POST /api/games/<id>/voice {quiet}` switches a running game, and a loaded game follows the panel's toggle.
  - **Near win:** a bot at 8+ visible VP still answers you (you drive that) and still takes part in the game-over exchange. It nudges only when no other bot can (since review round 1). Nothing else.
  - **Bot-to-bot steals:** after one bot robs another, the thief's and the victim's own odds and needs reflect the card that moved, so their odds lines can loosely hint at it. VA4 allows this as each bot's own information, but it relaxes VA0's rule that a bot-to-bot steal never shapes what you hear. The third bot's view stays identical, and the leak tests check it.
  - **Soft cap (amends the PM decisions of 2026-12-11; PM-accepted 2026-12-12):** 28 -> 26, and now exact: no action carries a game past it, and past it at most 2 fight lines, then only game over. So a game stays within VA4's max of 30 (26 + 2 + 2 game-over lines; one fight fewer while the game has had no exchange, since the forced game-over exchange takes that slot, a fix from review round 1). With 28 and fights at their usual chance, 3-5 tuning games reached 31-32.
  - **Leak tests per bot (the spec's wording):** the VA0 "whole voice output identical under any hidden redeal" no longer holds by design, since a bot's own hand shapes its own odds and needs.
    - Each probe now keeps bot B's hand and redeals everyone else's. B's signals before and after, and B's candidate intents with their server-side meta, must be identical, for all three bots at the VA0 probes and for the bots behind every VA2/VA4 intent hit. Since review round 1, B's served lines must be identical too whenever the other bots said the same lines: another bot may say something different (its own hand shapes its own talk), but that must never change what B says unless B hears it. Talk selection was rebuilt to meet this (`rate.plan` / `rate.Budget`).
    - When B buys a dev card, the deck stays, because the card it draws is its own.
    - The human's dev buys still compare the whole output, now including every bot's signals.
  - **Moved tests:** the VA2 50-game checks (repeats, exchanges, soft cap, regional words, tone tags) run on the VA4 gate games, with VA4's swearing limits (0.12 / 0.06 instead of 0.05 / 0.01). The VA3 v3-serving swearing test (`test_va3_train.py`) moves to the same limits, plus no strong line outside a heated moment (the VA2 gate games now give 2.3% swears and 1.3% strong there, all heated escalations). The no-regress test adds quiet mode and idle nudges.
  - **Regional words:** a line that already has one gets no second. Yash's anchors "yo target this guy" and "yo target {target}" keep their "yo" for every accent.
  - **First gate run (thresholds untouched; the three gate runs PM-accepted 2026-12-12 as binary functional gates, logged in Status):** 8 served lines ended in the VA0 tone tag "finally", all from a new template ("{res}. finally"). It was reworded to "{res}, finally", a static test now checks every pool entry, and the rerun gave the same gate numbers. Reading the sample lines, threat lines citing a low VP read wrong ("white robbing me while red is at 2, sure"; true to the bot's model, but Yash's anchor is "he's at 8"). The three entries that cite `{target_vp}` now need it to be 6 or more (`VP_CITED`); below that, the bot uses a line that doesn't cite a number. Final gate numbers are from the commit's suite run.
  - **Seeds:** the quiet-mode API and Playwright tests use 301098-301099 and the review-round unit tests 301096-301097, all inside the tuning range; no tuning data comes from them.
  - **`VP_CITED` came from gate-seed lines (PM-accepted 2026-12-12).** I noticed "red is at 2" while reading sample lines of the first gate run (301000-301049) for the report. It is a content fix (a threat line citing a low VP reads wrong), not a tune toward any gate number, and every gate number recorded since comes from runs on code that includes it. The PM should accept or reject that the final gate numbers come from seeds that informed this one template condition.

- **VA5 (dev, 2026-12-12):**
  - **Who answers:**
    - Every bot you asked answers an offer you typed: 3 lines for an offer to everyone, 1 for an offer to one bot. Bots you didn't ask stay silent.
    - These answers are must-say. They are said in quiet mode, at 8+ VP, past the soft cap and with no room left, ahead of anything else the bot could say then.
    - They are prompted lines (you started them), so they never count toward the soft cap.
    - Answers to offers made with the buttons keep their VA2 chances (0.15 accept, 0.05 reject), and only bots you asked answer.
  - **"Typed" means sent as typed, on the same turn:**
    - An offer counts as typed only when the window sends exactly the draft (give, get, target) on the turn you typed it. After you edit it, or on a later turn, it is a button offer.
    - A typed offer gets no chat reply; the bots answer the offer itself once you send it.
    - When the window can't open (not your turn, before you roll, or an offer already out), the chat says "<the offer>: you can only offer on your turn, after rolling", and the page keeps nothing.
  - **Target and affordability:**
    - Main's builder always offered to everyone. A draft that names a bot now goes to that bot (`to` in the `/trade` body, shown as "Offer to Red"). Edits keep the target; closing the window clears it.
    - An offer you can't afford is shown as typed, with the builder's warning. The Offer and bank buttons are both disabled, and the chat line says "offer ready: ..., but you don't have those cards".
  - **Reasons, from the answering bot's own view only** (`GameSession._answer_why`: its own hand, its own signals, its own value head, your public view). Each reason is the claim its lines make:
    - Accept: `need` if a card it gets is one of its own needs (the line names a needed card); otherwise `good`, which states no reason ("deal").
    - L2 reject, the first that holds:
      - `cant`: it holds fewer of a card you asked for than you asked;
      - `leader`: the near-win rule (you are at 8+ visible VP and the trade could complete a build for you);
      - `no_need`: no card it gets has any marginal value to it;
      - `ripoff`: its own value change is negative;
      - `helps_you`: it gains, but you gain more by its estimate;
      - `not_worth`: it gains, at least as much as you, but not by enough to trade (within the trader's margin).
    - Rule bots (value_function, weighted_random): `good`, `cant`, `leader`, `ripoff` (trade value below 0) or `not_worth` (trade value 0).
    - Cards it names: for `need`, a needed card (the one it values most); for `no_need`, the card it values least; for `cant`, a card you asked for that it holds too few of. Every `cant` line is true whether it holds none or just too few.
    - "Not helping the leader", "ur winning" and "not trading with the leader" only when you strictly lead in visible VP. Otherwise a `leader` refusal says you are too close to winning.
  - **Reason bluffs:**
    - Reasons have their own schedule (`bluffable: "reason"`), separate from VA4's threats and odds, with the same floor rule and their own phase from the voice RNG.
    - A reject may claim another reason. L2: `no_need`, `ripoff`, `not_worth`, `helps_you`, `cant`, or `leader` (only when you are at 8+ visible VP and its own top threat, so the public part stays true). Rule bots: `ripoff`, `not_worth` or `cant`.
    - Which one it claims is a draw from the bot's own voice stream (one per statement), never from another bot's.
    - An accept whose truth is `good` may claim `need`. A true `need` has no alternative, so it is not a bluffable statement.
    - The schedule moves only on lines that state a reason; "deal" states none.
  - **Repeats:**
    - For answers to typed offers the no-repeat memory is sentence-level only: a template may come back with other cards ("not enough ore", later "not enough brick"), but an exact sentence never repeats in a game.
    - When every line for its reason has been said this game, the bot gives a plain yes or no. That states no reason, so it takes no step of the bluff schedule.
    - Pools: 9 plain accepts, 9 plain refusals, 3-5 lines per reason.
    - In the 12 gate games (27 typed answers a game on average) no answer went unsaid. A test allows silence only after 25 typed answers in a game (every line used up).
  - **The opt-in LLM voice** (`CATAN_VOICE=llm`) serves every answer to your offers (typed or not, with or without a reason) from templates, so the line always matches the real decision on every backend. The VA1/VA3 students never learned reasons.
  - **Reasons are talk only:** if computing them fails, the bot still moves and answers plainly (a logged error, never a stuck game).
  - **Parser:**
    - The model is asked only about lines with two different resources, an exchange word and nothing ruling an offer out (past trades, the bank, "never", ...).
    - Its JSON counts only if it names resources that are in the line, counts above 1 that the line says, and the same target the rules read.
    - A target that is you, or not in the game, means "not an offer". A vague count ("some wheat for ore") is not an offer unless the model gives a grounded one.
    - **Post-gate change (review rounds 1-3, after the one held-out scoring). PM-accepted 2026-12-12:** the vetoes only stop drafts, all 224 labelled parses stay identical, and nothing executes without your click, so a missed draft costs little.
      - Refusals and take-backs are never offers: "not", "cant", "wouldnt", "stop", "jk", "nvm" and similar words.
        - Like the frozen vetoes ("dont", "never", "bank", ...), these apply to the whole message.
        - So a real offer that also says "not picky" or "cant build without it" is not an offer either. You get a chat reply instead of a draft.
        - That is the safe direction (fewer drafts, never a false one), but it will happen in play.
      - A count of a resource that the parser can't read exactly makes the line not an offer: "12 wheat", "five of my ore", "ore x5", 0, "dozen".
        - A number about anything else stays fine: "ill give a sheep for a brick, im on 11 cards" is still an offer.
      - Apostrophes are dropped inside words, so "don't" and "can't" match the existing "dont" and "wont" vetoes. Before this, "i don't want wheat for ore" parsed as the reverse offer.
      - These vetoes only turn offers into non-offers. Checked against the frozen copy: on all 224 labelled messages, dev and held-out, the rule parses and the model eligibility are identical. The recorded gate numbers therefore describe the shipped parser too.
      - They came from the reviewer's probes, not from the labelled set. Shipped sha256 `90f6dc7ccc67a907...`, frozen `4f65a78078e21f22...` (kept in the session files).
  - **Review round 1 (reviewer CHANGES REQUESTED, then fixed before any further gate run):**
    - **Blocking:** "that helps u way more than me" was chosen for any L2 refusal where the bot gains. But `respond()` refuses whenever its gain minus yours is within the margin, so the bot could gain more than you and still say it. On the dev seeds 301100-301111, 8 of the 17 served lines were false, so gate run 1 FAILED on stated reasons. The truth test missed it because it re-checked the code's own branch condition.
    - **Fix:**
      - `helps_you` now needs your gain to be larger. A new `not_worth` reason covers the rest ("not worth it for me", "u gotta give me more than that"), and rip-off lines need a real loss.
      - The truth test now checks every claim against ground truth read from the engine at the bot's decision (a test-side hook): its hand, whether it can pay, the near-win rule, everyone's visible VP, its own needs and marginal values, and the value head for each side, or the trade value for rule bots.
      - That ground truth also reproduces every real decision. Three mutants are caught: the old helps-you rule, always claiming `cant`, and a reason that reads your hand (the leak probes).
      - Gate run 2 used fresh seeds 301120-301131.
    - **Also fixed:**
      - The bank button no longer trades a draft you can't afford. Before, it made the first bank trade of a draft like "4 wheat for 2 ore" while you held 2 wheat at a 2:1 port.
      - The LLM voice now routes every answer to templates.
      - A draft expires with its turn.
      - "The leader" lines appear only when you lead.
      - Reason bluffs draw which reason to claim.
      - Failed reasons give plain answers.
      - New tests for typed games across hash seeds, for reasons and bluff records never reaching the browser, and for each of the fixes above.
    - **Round 2: APPROVE.** Three non-blocking notes, all addressed:
      - The leak probes include a mixed table again (301122), covering the rule-bot reasons.
      - The count veto now applies only to a count of a resource, and the whole-message scope of the negation vetoes is stated above.
      - A unit test covers the "leader" lines and bluff alternatives. A true near-win refusal never came up in the gate games (0 of 324), so that path is unit-tested only.
    - **Round 3: APPROVE**, with one narrow note, fixed: the count veto now reads past the same words as the count reader ("that", "mine", "any"), so "ill give u 10 of that wheat for an ore" is not an offer (it pre-filled 1 wheat before). Still identical on all 224 labelled messages.
  - **Seeds:**
    - `TEST_SEEDS` adds 301100-301199, so the API and Playwright tests can start VA5 games.
    - 301100-301111 were the dev harness and gate run 1 (FAIL). They showed the answer pools running dry under heavy typing, which led to the sentence-level memory and the plain fallback. The reviewer's blocking finding was also measured on them.
    - Gate run 2 used fresh seeds 301120-301131, never run before the fixes.
    - No threshold moved. The spec's gates (100% agreement, bluff fit within 0.10) are not tuned rates.
  - **Test design:** the truth simulation's scripted human types an offer on 60% of its turns: one a turn, from cards it holds, a quarter of them to one bot, a fifth giving two kinds of card. That is heavier than real play on purpose, to stress the answer pools. The bot lines per game there (34-58, mean 46.5) are not a VA4 amount measure.
- **VA5b (dev, 2026-12-13): choices the spec left open, and changes during the gate work.**
  - **The VA2 free model reply is gone.** Replies are plan, then phrase: the model never picks who answers or what they think, it only rewrites a planned template line. The VA2 model-reply tests now test that rewrite path, with the same model class and a stubbed generator (lowercase texting style, validator, echo and own-colour checks, the shared-view-only prompt).
  - **Who "him" / "this guy" is** (the player in focus), in order:
    - for a message about robbing, the bot that robbed you;
    - else the bot your last message was about (within the last 4 chat lines);
    - else the bot the latest bot line is about (or its speaker);
    - else the actor of a public action in the last 20 actions;
    - else the latest bot line's speaker.
  - **Who answers a defence:**
    - The bots that went after you in the last 100 actions, latest first: a threat call naming you, an ally joining one (a bot that answered it by declining, like a mover's "lol nope", does not count; fixed in review round 1), a reply arguing you are the threat, or a robbery of you. So a bot that argued with you once answers your next defence too.
    - If none did: the first bot, in a voice-RNG order, whose real top threat (its own signals) is you; else the first bot. It may still bluff in its line. Before review round 1 the pick used what the bot would say (its bluff included), not its real ranking, which differed from the pre-registered definition; fixed, with a test that forces every statement to be a bluff. This is the one responder choice that reads the bots' own signals rather than public facts, as in VA4's per-bot rule; the leak test allows exactly this.
  - **Pile-ons and back-and-forths:**
    - A taunt at a bot gets a pile-on from another bot 35% of the time.
    - When you recruit against a bot, that bot pushes back and another joins in. Then 30% of the time the target gets a last word ("sure, blame me").
  - **Variants added to the spec's stances:**
    - "calm": a bot that did not go after you backs off a defence without saying sorry. Its "nobody said u were, X tho" line is used only when no bot went after you (review round 1: a bot you addressed said it right before an accuser argued).
    - "why_not_me": a bot says "wasnt me" when you ask why it robbed you only if it never robbed you this game in any sense the question can mean (all public): it never stole from you, never put the robber on a tile with one of your buildings, and never played a Monopoly.
      - Review round 1 found the first version denied for any bot that was not your latest robber in the last 100 actions, so a bot that robbed you earlier said "wasnt me". Fixed with a full-game record, rebuilt on every replay.
      - Review round 2 found it still denied after a Monopoly ("red why did u steal my wheat") or after putting the robber on your tile while stealing from someone else. Fixed with the definition above.
      - Tests: a unit test for each case, and a full game whose record matches the engine's action records and survives a replay. The truth check uses the same definition from the engine; the simulations ask no such question, so it is vacuous there.
  - **"ur the leader" only when you strictly lead in visible VP; on a tie, the leader is a bot.** Truth run 1 on 301200-301219 served "uh ur the leader" on a tie, a false fact. It was fixed and rerun, then confirmed on fresh 301260-301279 (recorded before it ran).
  - **Rewrite check tightened twice (not a gated number):**
    - The problem:
      - In latency run 1, about 15 of the 58 served rewrites were garbled or flipped the meaning: "u so right lmao" in answer to "yall are trash", "blue ftw" where the plan said blue is the threat, a tab character, "lol(fr)", "runnng".
      - With a word check added (run 2), meaning held, but the model piled fillers into most lines ("bro its blue tho tbh wrong guy ngl", "tbh bro red ngl tbh tho").
    - The run 3 check: plain characters; only the template line's words, your message's words, texting fillers and function words; at most one filler the template line lacks, none repeated; "dude" is not a filler (regional words stay with the template's accent).
    - Review round 1 (blocking) showed that check could not see who a line is about: it compared which words appear, not their order, so "nah not red, blue worries me more" could become "nah not blue, red worries me more" (the stance flipped while the record still said blue), "red is on 8 not me" could become "im on 8 not red", and "ur the threat" could become "ur the leader" using a word from your message. None of these appeared in the served runs, but nothing stopped them.
    - The run 4 check (review round 1):
      - plain characters only;
      - the template line's mentions in the same order: players, the speaker ("i", "im", "me", ...) and numbers;
      - its negation words exactly, in order (a second "not" is refused too);
      - only the template line's own words plus function words and at most one filler it lacks, none repeated. No word from your message, and no stance words as fillers ("yeah", "ok", "bet", "idk").
    - Review round 2 (blocking) showed a "no" or "not" could still move to another player or clause: "nah ur the threat, sorry" could become "ur the threat? nah sorry", "lol not falling for that, ur winning" could become "ur not winning lol, falling for that", and "blue is on 8 not me" could become "blue is not on 8, me". None of these was served in the runs.
    - The shipped check (run 5) adds the reviewer's rule: the rewrite's words, fillers aside, must be the template line's words in the same order, some maybe dropped. So it can drop words and add one filler, but never reorder, and it can no longer add function words. The mentions, negations, filler and plain-character checks stay.
    - The rewrite prompt says the same, and the latency eval now runs the suite's truth and on-topic checks on the served lines with phrasing on.
    - Effect: see the latency runs in Status. The checks only move served lines toward the templates, and no threshold moved.
  - **Reply budget:** 0.9 s for the whole reply (`CATAN_REPLY_TOTAL`). The model reads or rewrites only with at least 0.25 s left.
    - The message reading now takes the reply's deadline and gives up when the model is busy (a test). Before, it ran on the model's own 2.5 s budget and waited on the lock.
    - Since review round 1, a reading or a rewrite also starts only if at least 0.1 s is left once it has the model's lock, which bounds the overshoot to about one prompt read (the max was 0.943 s on the 0.9 s budget before this).
    - Not in `last_reply_s`, as defined before the gate: building the bots' signals the first time in a session (loading the valuer, which in play happens at the first move) and, for a message that looks like a trade offer, VA5's offer reading (its own 2.5 s budget, unchanged). The eval also reports the whole `chat_human` time without the test's truth hook.
    - The understanding eval (`scripts/va5b_understand_eval.py`, the held-out scoring) gave each model reading a 5 s budget, not the reply's deadline. Both readings took about 0.45 s, within any reply's budget, so the scored result holds for serving; disclosed after the reviewer noted it.
  - **When the model reads a message:** only when the rules find no act but the message names or points at a player. Other unread messages stay "other", where a misread doesn't change who answers.
  - **With `CATAN_VOICE=llm`**, planned replies are served from templates: the VA1/VA3 students never learned plans.
  - **The understanding module is frozen** at sha256 `136ebee2a353fdf8...` (scored once on the held-out half). Nothing in it changed after that scoring; the latency fixes are in `reply.py` and `director.py`. A suite test now checks the sha (review round 1).
  - **Review rounds 1 and 2 (reviewer CHANGES REQUESTED both times, all fixed):** round 2's two blocking findings were narrower versions of round 1's (robbery denials, the rewrite check; both above), and none of round 2's changes alters a template reply in the simulations (the gate seeds give identical results before and after). Round 1's other findings, fixed before confirmation run 2:
    - Replies may reuse a template with other players or numbers; a sentence already said this game is still refused (as for VA5's typed answers). This barely helps a very chatty game: the bots keep naming the same top threat, so the filled sentences come back. With a message every 4 actions the first 30 messages all get a reply (a test), but from about message 36-40 on, about 1 in 4 goes unanswered once every line for it has been said. Kept that way (no repeats, as VA2 requires); a question for Yash below.
    - Trimming a long chat (over 1,000 lines) keeps every line with a bluff record, so a bot's bluff schedule never moves back.
    - Two comeback lines that meant "you're the one winning" without saying "u" now say it ("big talk when ur the one winning", "lol thats rich, ur winning").
    - "How many dev cards does red have" now answers with red's public dev-card count ("red has 2 dev cards"), not its resource cards.
    - The truth checks were tightened to match their pre-registered definition, and go a bit further. Each number, title or "the leader" must be true of the player named just before it (else just after): a number before "dev cards" is a dev-card count, before "cards" a resource count, otherwise VP. Before, it was enough for the number to belong to any named player. Title answers must name the holder of the title asked about, or say "nobody"; turn answers must name the current player; a denial needs a bot that never robbed you; every stating line must name its threat (100%, not only within the 95% on-topic gate). The on-topic check's question kinds are now exactly the pre-registered ones.
    - The confirmation runs are reproducible (`scripts/va5b_confirm.py <first seed>`, the suite's own check functions).
  - **Review round 3: APPROVE.** Two non-blocking notes, left open (not changed after the approval):
    - A rewrite that only drops words can still say something a bit different, though never a false fact or another stance (players, numbers and negations can't be dropped or moved). "say that when u win" could become "u win", a concession instead of a comeback (comebacks record no stance), and run 5 served one mild case ("nothing personal lol" became "nothing bro lol"). The reviewer's option: allow at most one dropped word. The model rewrites about 1 line in 10, and templates only is one switch (`CATAN_REPLY_MODEL=off`); Yash's play-test decides (question below).
    - Latency headroom: p95 0.937 s (max 0.955 s) against the 1.0 s gate, bounded by the 0.9 s budget. If the play-test machine is busier than the eval, `CATAN_REPLY_TOTAL=0.85` keeps the margin.

## Questions for Yash
- Answered 2026-12-10 (see "Yash's play-test and answers"): the VA1 next step (VA2 + VA3 instead of the retry), talk rate (less: 15-25 lines), labels (hidden). Still open below: the chat panel position, robbery reactions between bots (VA2's exchanges cover them), validator strictness and the policy calls.
- VA1 next step (G1 FAIL at 0.920, everything else PASS). (a) The pre-registered retry: a Qwen2.5-1.5B-Instruct student on the same data, judged on fresh 522250-522499 (about 2-3 h of compute). PM expectation: G1 improves but G5 likely fails (about 3x the parameters puts p95 near 1.3-1.6 s), which triggers the pre-registered 4-bit step and a second range 522500-522749. (b) A new spec for a serving policy: the data trim at serving time, then the validator, then one resample before the template fallback, gated on served lines on a fresh range (no training, about 30 min). (c) Keep templates as they are and move to local TTS (Kokoro), the end goal. PM recommendation: play one game with the opt-in LLM voice (command under "VA1 results") and read 50 lines from `runs/VA1/overnight/eval/student_lines.jsonl`; if you like them, (b); if not, (c).
- Talk rate: about 32 bot lines per game against L2 in the smoke. Too chatty or too quiet once you play? It is one table (`catan_rl/voice/rate.py`).
- Should bots always react when another bot robs them (priority), or is optional (current) right?
- Chat panel at the bottom of the right column (the game log shrinks a little). OK, or would you rather have it floating over the board?
- The validator is strict on specific facts (numbers, public stats, who robbed whom, the stolen card, anyone else's cards or resources) and lenient on generic mentions (PM decision 01:10). Some fine lines are rejected (for example "Hope you're ready for some knights", read as a claim about your knights; "Fine, you've got your ore, enjoy it"; "Red and White can fight over the wheat"). Loosen later?
- Policy calls I took conservatively (see Deviations): "you're insane / mental" without an "if", "go away" at a person, "nobody wants you", "you sneaky rat", "cheater" are blocked. Too strict for table talk?
- Known validator gaps (not fixed, left for after attempt 2 so the frozen validator stays frozen): in a robbery the "holds" rule checks the card but not the holder ("Red has ore now" passes when you stole the ore); a line that mentions the robber or the dice may say "get lost" to you ("Take your robber and get lost"); "You're insane, to be honest" slips through the "to" exemption; "You like having a monopoly, huh?" passes; "X's got you" is not read as a robbery claim; a subject after the item or split off by commas ("That knight Red just bought won't help", "Red, I bet, bought a knight") is missed; non-English text in Latin script (say Spanish) passes the English check.
- Hedged guesses at the card you just bought pass ("I bet that's a knight", "Let me guess, a monopoly?"); "You bought a knight" is rejected. Not a leak (the generator never sees the card), but should guesses be allowed?
- VA2 (dev, 2026-12-11), for the play-test:
  - Regional words, at most one per line and about 7% of lines: General American "dude"; New York "yo", "deadass"; Canadian "eh", "bud"; British "mate", "bruv". Keep, swap or drop any of them? **Answer (play-test 2026-12-11): keep.**
  - Strong swearing ("holy shit", "what the fuck") only on escalations (robbed twice in a row, losing at 9, the second idle nudge) and only for the 10% of bots drawn "salty"; a mild "damn" now and then for the 45% drawn "mild". About 2.6% of lines swear, 0.8% strongly. More, less, or fine? **Answer: keep.**
  - Replies come from a local Qwen2.5-3B (about 0.8 s). They react to what you wrote but can be a bit random; anything invalid or copied from a recent line falls back to a short template reply. Keep the model, or would you rather have template replies only (`CATAN_REPLY_MODEL=off`)? **Answer: keep the model, in lowercase texting style (PM decision 14:52).**
  - Idle nudges: the first after 35-55 s of no input on your turn, the second 12-18 s later from a different bot, then quiet. Too pushy, or fine? **Answer: fine.**
  - Amount: about 22 lines a game on average (11 to 31 over 50 simulated games). After 28 lines a game only talks about game over and fights between you and a bot, plus replies and nudges (PM decision). Replies to your messages and idle nudges don't count toward the 28 and are never cut. Long games quieter than they should be, or still too chatty? **Answer: about right.**
- VA4 (dev, 2026-12-12), for the play-test of full and quiet mode:
  - Quiet mode keeps game over, the bots' answers to your trade offers and "finally some ore" after a trade with you, plus replies and nudges: about 2 lines a game plus whatever you start. Too quiet, or still too much?
  - Swearing: heated moments (robbed, discarding, a title, game over, the second nudge) swear about 3 times in 10 for mild bots and 6 in 10 for salty bots, about 7% of all lines. The playful "gg fuckers" / "haha fuck you red" comes about once every 8 games. More, less, or right?
  - Bluffs: about 3 statements in 10 are bluffs. A bot names its second pick as the threat, says it's doing badly when it's ahead, or asks for the wrong number. A bluffed threat names whoever the bot ranks second, even someone clearly behind. Keep that, or should a bluff only name someone who looks like a real threat?
  - Kingmaker: about one game in two has an "im playing for X now" line, at most once per bot. OK?
  - "yo target red" keeps its "yo" for every accent (your line), though "yo" is otherwise the New York word. OK, or New York bots only?
  - Your VA0 example line "You better not put that fucken robber on me" was blocked by VA4's first rule (strong words only in heated moments). **Answered by the PM 2026-12-12:** robber pleas and deflections count as heated moments, so your line is back, in the salty plea pool.
  - In quiet mode a bot still answers your trade offers, but says nothing when a trade with you completes ("pleasure doing business"); in full mode that line is silent too (a routine trade). Want it back in either mode?
- VA5 (dev, 2026-12-12), for trying typed offers:
  - An offer to everyone gets an answer from all 3 bots, every time. Too much? The alternative: the bots that accept answer, plus at most one refusal.
  - Typing an offer when it isn't your turn, or before you roll: the trade window can't open, so the chat just says so. Should the offer wait and open by itself once you have rolled?
  - Refusals give a reason from the bot's own trade logic ("not enough brick for that", "thats a rip off", "not worth it for me", "that helps u more than me", "ur too close to winning, no"). Accepts are mostly a plain "deal", or "deal, i need ore" when it really needs it. About 3 in 10 stated reasons are bluffs; the decision never is. Fun, or confusing?
  - The one held-out message the parser gets wrong: "ill do 2 for 1, wheat for ore" pre-fills 1 wheat for 1 ore (you would see it before sending). Worth a "2 for 1" rule?
  - A message with "not", "cant", "jk" or similar anywhere in it is never read as an offer, so "wheat for ore, not picky" gets a normal chat reply instead of a pre-filled window (the safe direction: a refusal like "not giving u my wheat for ore" never opens one). Fine, or does it get in the way when you play?
- VA5b (dev, 2026-12-13), for the chat play-test:
  - 1-2 bots answer each message, and about 1 in 20 gets a quick back-and-forth (the bot you went after gets the last word, "sure, blame me"). More, fewer, or right?
  - Bluffs in replies: about 3 in 10 statements of who the threat is are bluffs, as in VA4. In your real game, red answered "get this guy orange bro" with "bet, orange is the problem" while its model saw you as the threat. Fine in replies, or should a bot be honest when it answers you?
  - The local model rewrites about 1 reply line in 10, mostly adding a filler like "tbh", "bro" or "tho". With looser checks it wrote garbled or flipped lines ("u so right lmao" to "yall are trash"). Keep it, or templates only? Templates only would make replies instant (now up to 0.9 s).
  - Plain acknowledgements still include "copy that" (for "damn", "123", or a message the bots can't read). You disliked it as the answer to "get this guy orange bro". Drop it everywhere?
  - In a very chatty game (a message almost every turn), the bots answer your first 30 or so messages, but from about message 36-40 on, about 1 in 4 gets no answer, because no bot repeats a sentence within a game (your VA2 rule). Would you rather they repeat a short line like "nah blue is the real problem" said long ago, or stay quiet?
