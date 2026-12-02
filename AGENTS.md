# AGENTS.md

DQN agent for Wordle. Plain Python, no package/manifest, no tests, no CI. Only dependency: `torch` (CPU or CUDA auto-detected at runtime).

## Layout

- `wordlenet.py` — `WordleEnv` (gym-like `reset`/`step`, `legal_actions()`), `WordleQNet`, `ReplayBuffer`, plus `SPLIT_WORDS`. All shared state lives here.
- `train.py` — Double DQN training loop, all knobs are argparse flags with defaults.
- `eval.py` — plays games against a checkpoint and prints win stats.
- `play.py` — interactive: agent picks guesses, user reports real-game feedback.
- `wordle_answers.txt` (2,399 words), `wordle_guesses.txt` (12,972 words) — loaded **at import time** of `wordlenet.py` using relative paths. **Run all scripts from the repo root**, or imports fail.

## Commands

```bash
python train.py                      # full run: 100k episodes, saves every 10k
python train.py --episodes 500       # quick smoke run
python train.py --no-splits          # A/B: old candidates-only mask
python train.py --load wordle_dqn.pt --eps-start 0.02 --eps-end 0.02
                                     # continue training from a checkpoint at
                                     # low exploration (refuses on splits mismatch)
python eval.py                       # 500 games vs wordle_dqn.pt
python eval.py --games 100 --seed 7  # --seed makes runs reproducible
python eval.py --no-splits           # force the old mask (warns on mismatch)
python play.py                       # play a real game, type feedback as g/y/b
python update.py                     # fetch latest word lists from
                                     # eithan/wordlelist, retrain fresh (200k
                                     # eps) + 500-game eval only if the lists
                                     # changed; back up wordle_dqn.pt first
python update.py --dry-run           # fetch + show the diff, write nothing
```

**Gotcha:** `train.py` always saves to `wordle_dqn.pt` on exit, so even a 500-episode smoke run overwrites the trained checkpoint. Use `--save-path` to avoid clobbering it.

No codegen, lint, or test steps.

## Non-obvious facts

- Action space is **not** the full guess list: ~500 words picked by letter-frequency score + every answer appended (in `sorted()` order — `ANSWERS` is a set whose iteration order is hash-randomized per process, and the shipped checkpoint's indices assume this exact order), so `N_ACTIONS = 2,788`. `idx_to_word` / `word_to_idx` map action index ↔ word; deterministic across processes, so train/eval stay consistent. Changing word selection invalidates `wordle_dqn.pt` (action indices shift).
- **Action masking (key to it working):** `train.py` / `eval.py` / `play.py` restrict legal actions via `env.legal_actions()`: mid-game, the legal set is the answers still consistent with the feedback (`env._candidates`) **plus the splitter words** — the ~500 high-frequency `SPLIT_WORDS` (389 of them non-answers) still consistent with the feedback. These are legal Wordle guesses played purely for information (e.g. guessing `freak` to disambiguate `creak`/`break`). On the **final guess only candidates are legal** — a non-answer can never be the hidden word. The env maintains `_candidates` and `_splits` incrementally (each guess filters both by its own feedback). `--no-splits` restores the old candidates-only mask for A/B runs. A random policy over candidates already wins ~98%; splitters + retrained Q-values are what push past the endgame ties.
- **The Double-DQN target argmax is masked too (critical, don't remove):** the target's `argmax` over next actions is restricted to the actions legal at `s2`. The buffer stores each `s2` mask bit-packed (`pack_legal`/`unpack_legal`, 349 B/transition) and `train_step` applies it before the argmax. With an *unmasked* argmax the targets inflate (they evaluate high-Q actions that are illegal at `s2`) and the Q-values diverge exponentially — measured loss 55k @ 30k eps with the mask on, ~0.2 with it fixed; it also *lowered* win rate.
- **Seeded evals are only comparable within a process unless the word order is fixed:** `WordleEnv.reset()` draws the hidden word with `random.choice(sorted(ANSWERS))`. The sort matters — `ANSWERS` is a set and set iteration order is randomized per process (hash randomization), so without it two processes with the same `--seed` play *different* games.
- The word lists are **snapshots, not live**: `wordle_answers.txt` = the original 2,315-word answer pool ∪ every answer NYT has actually used through 2026-11-29 (84 words NYT added over the years, e.g. `stent`, `sheaf`, `peony`). NYT keeps adding new answers, and a hidden word that's missing from the list is a guaranteed loss (it can never be a legal final action) — if the agent suddenly loses a real game, check whether that day's answer is in the list first. `wordle_guesses.txt` = the 12,972 words the game actually accepts (10,657 non-answer guesses + the 2,315 original answers); the previous 14,855-word file contained ~1,900 Scrabble-dict words the real game rejects. Sources: `eithan/wordlelist` (daily-updated from the NYT API; cross-checked against the public answer archive) and the `wordle-words` npm list. To refresh: `python update.py` — it fetches the used answers (`words.txt` + `prior.txt` + `current.txt`) and the valid-guess list (`solver-words-freq.txt`, verified byte-identical in set to `wordle_guesses.txt`) from eithan/wordlelist, rewrites both files, and retrains fresh (never `--load`) + evals only if anything changed. The answer rewrite is `wordle_base_answers.txt` ∪ used ∪ current answers — the union only ever grows, so a broken remote fetch can't delete an answer. `wordle_base_answers.txt` is the original 2,315-word pool frozen from git history (commit `9d09201`); it must stay in the repo, since the pool can't be derived from the current files (used pool-words are indistinguishable from added ones).
- Current performance (Nov 29, 2026): shipped `wordle_dqn.pt` = 200k-episode fresh run with splitters + masked target + endgame features, retrained after adding `peony` to the answer list above (`N_ACTIONS` 2,787→2,788): **98.55% wins, 4.04 avg guesses** over two fixed 5,000-game evals (seed 1: 98.4% / 4.02, seed 2: 98.7% / 4.05). Run-to-run variance is ~1 pt (the Nov 27 model's five fresh 200k runs scored 98.35% / 3.92, 98.35% / 4.01, 98.15% / 4.12, 98.1% / 3.95, 98.25% / 4.26), so don't discard a fresh run that looks <98%. The Nov 27 model (98.35% / 3.92), the Nov 21 model (98.2% / 3.92) and the older 98.8% / 3.92 model (fresh run on the old lists) are all invalidated by action-index shifts and survive only in git history. Legacy candidates-only model was 98.2% / 4.17. Remaining loss mode: the model enters the **final guess with 2–4 candidates that differ in one position** (e.g. `poker/joker/foyer/boxer`, `stole/stove/stone`) — often only resolvable by guessing family members, and too late in the game to do so with slack. Under the uniform answer prior, a final state with K candidates is worth exactly 1/K, so the only lever left is arriving earlier with fewer candidates (mid-game information gathering); losses per risky endgame are already at the 1/K floor.
- **Do not continue-train past ~200k episodes from a converged checkpoint:** a 200k-episode continuation (ε≤0.02) measurably *regressed* the model (98.55% → 97.8%) even though the loss kept falling — the buffer overfills with the policy's own endgame states and the net overfits them. Train fresh from init instead.
- State vector is 314 floats (`STATE_DIM`): 5×26 position-locked letters (green) + 26 in-word letters (green/yellow) + 26 absent letters + 1 log-scaled surviving-candidate count + 1 guesses remaining + **5×26 per-position letter distribution over the surviving candidates** (endgame feature — the green/yellow/absent flags alone can't distinguish e.g. `{poker, joker, foyer, boxer}` from other states; this block is zero when >128 candidates remain, both for speed and to mark "not in endgame"). It encodes *what the agent knows*, not the raw guess history. `WordleEnv(cand_dist=False)` restores the old 184-d state for evaluating legacy checkpoints; `eval.py`/`play.py` infer the width from the checkpoint and match the env to it.
- Checkpoint is `wordle_dqn.pt` in the repo root (argparse `--save-path` / eval `--ckpt` to override). Format: `{"state_dict": …, "splits": bool}` — the `splits` flag records which mask the policy was trained with; `eval.py`/`play.py` pick it up automatically and warn if you force a different one. Bare `state_dict` files are legacy checkpoints (always candidates-only) and still load.
- Training defaults are tuned for stability (lr 3e-4, Adam, target sync every 2000 steps, reward clipped to ±30, 2 grad steps/episode, batch 128). Don't "simplify" lr / target-sync back to the old values noted in comments. **Do not** raise batch to 256 / grad steps to 4 / AdamW wd 1e-4: those settings were tested and the Q-values diverged (loss → 1e12) even without the splitter mask.
- Reward: per step = `log(candidate_count_before / candidate_count_after) − 0.1` (information gain — rewards narrowing the candidate set), plus a dominant terminal **+15 win / −15 loss**. Win = last feedback all 2s within 6 guesses. A 2× info-gain weight was tried and rejected (Q-value divergence, and a worse policy — see the note in `wordlenet.py`).
