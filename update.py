"""
update.py — Fetch the latest NYT Wordle word lists and retrain the model.

Sources (github.com/eithan/wordlelist, updated daily from the NYT API):
  words.txt + prior.txt + current.txt   every answer NYT has actually used
  solver-words-freq.txt                 every valid guess the game accepts

New lists:
  wordle_answers.txt = wordle_base_answers.txt (the original 2,315-word pool,
                       frozen in the repo) ∪ used answers ∪ the current
                       wordle_answers.txt.  The union only grows, so a broken
                       remote fetch can never silently delete an answer.
  wordle_guesses.txt = the fetched valid-guess list (full replacement).

If (and only if) the lists changed: back up wordle_dqn.pt, retrain fresh
(never --load — continuing a converged checkpoint measurably regresses),
then run a sanity eval.  Stdlib only; does not import wordlenet, so the
fetch/diff step works without torch.

Usage (from the repo root):
  python update.py                # fetch, diff, retrain if changed
  python update.py --dry-run      # fetch + diff only, write nothing
  python update.py --no-eval      # skip the post-train eval
"""

import argparse
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

REPO      = Path(__file__).resolve().parent
SRC_BASE  = "https://raw.githubusercontent.com/eithan/wordlelist/main/"
ANSWERS_P = REPO / "wordle_answers.txt"
GUESSES_P = REPO / "wordle_guesses.txt"
BASE_P    = REPO / "wordle_base_answers.txt"
CKPT_P    = REPO / "wordle_dqn.pt"
BACKUP_P  = REPO / "wordle_dqn_backup.pt"

EXPECTED_BASE_SIZE = 2315  # original NYT answer pool, frozen in wordle_base_answers.txt


# ── fetch / parse ────────────────────────────────────────────────────
def fetch(url, retries=3, timeout=30):
    last = None
    for i in range(1, retries + 1):
        try:
            with urllib.request.urlopen(url, timeout=timeout) as r:
                return r.read().decode()
        except Exception as e:  # URLError, HTTPError, timeout, ...
            last = e
            if i < retries:
                time.sleep(2 * i)
    raise RuntimeError(f"fetch failed after {retries} tries: {url} ({last})")


def parse_words(text, name):
    """5-letter lowercase-alpha words; warns about lines that don't parse."""
    words = set()
    bad = 0
    for line in text.splitlines():
        w = line.strip().lower()
        if not w:
            continue
        if len(w) == 5 and w.isalpha():
            words.add(w)
        else:
            bad += 1
    if bad:
        print(f"  warning: {name}: skipped {bad} non-5-letter/non-alpha line(s)")
    return words


def load_local(path):
    return parse_words(path.read_text(), path.name)


# ── main ─────────────────────────────────────────────────────────────
def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dry-run",  action="store_true",
                   help="fetch and show the diff, write nothing, no retrain")
    p.add_argument("--episodes", type=int, default=200_000,
                   help="fresh training episodes (default 200000, matching the shipped model)")
    p.add_argument("--games",    type=int, default=500,
                   help="post-train sanity eval games (default 500)")
    p.add_argument("--no-eval",  action="store_true", help="skip the post-train eval")
    p.add_argument("--no-backup", action="store_true",
                   help="don't copy wordle_dqn.pt → wordle_dqn_backup.pt before overwriting")
    args = p.parse_args()

    print("Fetching word lists from eithan/wordlelist …")
    used = (parse_words(fetch(SRC_BASE + "words.txt"),   "words.txt")
            | parse_words(fetch(SRC_BASE + "prior.txt"), "prior.txt")
            | parse_words(fetch(SRC_BASE + "current.txt"), "current.txt"))
    fetched_guesses = parse_words(fetch(SRC_BASE + "solver-words-freq.txt"),
                                  "solver-words-freq.txt")

    # Sanity gates: refuse to touch anything if the sources look broken.
    if not 1_500 <= len(used) <= 3_000:
        raise SystemExit(f"aborting: {len(used)} used answers looks wrong (expected ~1500–3000)")
    if not 10_000 <= len(fetched_guesses) <= 20_000:
        raise SystemExit(f"aborting: {len(fetched_guesses)} guesses looks wrong (expected ~10000–20000)")

    base = load_local(BASE_P)
    if len(base) != EXPECTED_BASE_SIZE:
        print(f"  warning: {BASE_P.name} has {len(base)} words "
              f"(expected {EXPECTED_BASE_SIZE})")

    cur_answers = load_local(ANSWERS_P)
    cur_guesses = load_local(GUESSES_P)

    # Answers: union only grows.  cur_answers is kept in the union as a
    # safety net (a transient remote regression can't delete a known answer).
    new_answers = base | used | cur_answers
    added       = new_answers - cur_answers
    kept_manual = cur_answers - base - used   # words we added by hand that the
                                              # remote "used" list never listed
    # Guesses: full replacement with the game's current valid list.
    new_guesses = fetched_guesses
    guess_added    = new_guesses - cur_guesses
    guess_removed  = cur_guesses - new_guesses

    # Every answer must be guessable (the game accepts all answers as
    # guesses); if the fetched list somehow lacks one, add it back.
    unguessable = new_answers - new_guesses
    if unguessable:
        print(f"  warning: {len(unguessable)} new answer(s) missing from the "
              f"fetched guess list, adding them back: {sorted(unguessable)}")
        new_guesses |= unguessable

    print(f"\nused answers:    {len(used):>6}   (words.txt + prior + current)")
    print(f"base pool:       {len(base):>6}")
    print(f"current answers: {len(cur_answers):>6}   new answers: {len(new_answers):>6}")
    print(f"current guesses: {len(cur_guesses):>6}   new guesses: {len(new_guesses):>6}")
    if added:
        print(f"answers to add ({len(added)}): {sorted(added)}")
    if kept_manual:
        print(f"note: keeping {len(kept_manual)} manually-added answer(s) not in "
              f"the remote used list: {sorted(kept_manual)}")
    if guess_added:
        print(f"guesses to add ({len(guess_added)}): {sorted(guess_added)}")
    if guess_removed:
        print(f"guesses to drop ({len(guess_removed)}): {sorted(guess_removed)}")

    if not (added or guess_added or guess_removed or unguessable):
        print("\nWord lists unchanged — nothing to do. Skipping retrain.")
        return

    if args.dry_run:
        print("\n--dry-run: not writing files, not retraining.")
        return

    with open(ANSWERS_P, "w") as f:
        f.write("\n".join(sorted(new_answers)) + "\n")
    with open(GUESSES_P, "w") as f:
        f.write("\n".join(sorted(new_guesses)) + "\n")
    print(f"\nWrote {ANSWERS_P.name} ({len(new_answers)}) "
          f"and {GUESSES_P.name} ({len(new_guesses)}).")

    if CKPT_P.exists() and not args.no_backup:
        shutil.copy2(CKPT_P, BACKUP_P)
        print(f"Backed up {CKPT_P.name} → {BACKUP_P.name}")

    # Fresh train (never --load: continuing past a converged checkpoint
    # measurably regresses the model). cwd=REPO so train.py's import-time
    # relative word-list loading works.
    print(f"\nTraining fresh for {args.episodes:,} episodes …")
    r = subprocess.run([sys.executable, "train.py",
                        "--episodes", str(args.episodes)], cwd=REPO)
    if r.returncode != 0:
        raise SystemExit(f"train.py exited with code {r.returncode}")

    if args.no_eval:
        print("Done (skipped eval).")
        return

    print(f"\nSanity eval: {args.games} games …")
    r = subprocess.run([sys.executable, "eval.py",
                        "--games", str(args.games)], cwd=REPO)
    print("\nDone.")


if __name__ == "__main__":
    main()
