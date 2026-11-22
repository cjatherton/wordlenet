"""
wordlenet.py — Wordle environment, Q-network, and replay buffer.
"""

import math
import random
import string
from collections import Counter, deque

import torch
import torch.nn as nn


# ─────────────────────────────────────────────────────────────────────
# Word lists
# ─────────────────────────────────────────────────────────────────────
def load_word_lists(answers_path="wordle_answers.txt", guesses_path="wordle_guesses.txt"):
    with open(answers_path) as f:
        answers = set(line.strip() for line in f if len(line.strip()) == 5)
    with open(guesses_path) as f:
        guesses = [line.strip() for line in f if len(line.strip()) == 5]
    return answers, guesses


def select_good_words(all_words, answers, n=500):
    """
    Pick the n best guess words by letter-frequency score.
    Words with common answer-letters and high letter uniqueness score highest.
    """
    letter_freq = Counter()
    for word in answers:
        for c in set(word):
            letter_freq[c] += 1

    def score(w):
        letters = set(w)
        return sum(letter_freq.get(c, 0) for c in letters) + len(letters) * 2

    ranked = sorted(all_words, key=score, reverse=True)
    return ranked[:n]


ANSWERS, ALL_GUESSES = load_word_lists()

# ~500 high-frequency words (letter-frequency score) usable as "splitter"
# guesses mid-game: legal Wordle words that are not necessarily themselves
# the answer, played purely for the information their feedback gives.
SPLIT_WORDS = select_good_words(ALL_GUESSES, ANSWERS, n=500)

# Action space = splitters + every answer. Order defines the action indices.
GUESSES = list(SPLIT_WORDS)
# Ensure every answer is also a valid action (so the agent can "say" the answer)
# sorted(): ANSWERS is a set, whose iteration order is randomized per process
# (hash randomization). Without it the action indices for these words would
# differ between processes, so a checkpoint saved by one process would map
# Q-values to the wrong words in another (train vs eval/play).
for w in sorted(ANSWERS):
    if w not in GUESSES:
        GUESSES.append(w)

letter_to_idx = {c: i for i, c in enumerate(string.ascii_lowercase)}
idx_to_letter = {i: c for i, c in enumerate(string.ascii_lowercase)}
idx_to_word   = {i: w for i, w in enumerate(GUESSES)}
word_to_idx   = {w: i for i, w in enumerate(GUESSES)}
N_ACTIONS     = len(GUESSES)

# Legal-action mask packing, for the replay buffer.
# The Double-DQN target must argmax only over the actions that were legal at
# s2; the buffer stores that mask bit-packed as ceil(N_ACTIONS / 8) uint8s
# (~349 bytes per transition).
_MASK_WORDS  = (N_ACTIONS + 7) // 8
_MASK_WEIGHTS = torch.tensor([1, 2, 4, 8, 16, 32, 64, 128], dtype=torch.uint8)


def pack_legal(legal_indices):
    """Bit-pack a list of legal action indices -> uint8 tensor [_MASK_WORDS]."""
    bits = torch.zeros(N_ACTIONS, dtype=torch.bool)
    bits[torch.as_tensor(legal_indices, dtype=torch.long)] = True
    padded = torch.zeros(_MASK_WORDS * 8, dtype=torch.bool)
    padded[:N_ACTIONS] = bits
    # sum() upcasts to int64; the value is a byte (<= 255), so cast back
    return ((padded.view(-1, 8).to(torch.uint8) * _MASK_WEIGHTS).sum(dim=1)
            .to(torch.uint8))


def unpack_legal(words):
    """Bit-unpack [B, _MASK_WORDS] uint8 -> [B, N_ACTIONS] bool mask."""
    shifts = torch.arange(8, dtype=torch.uint8, device=words.device)
    # mask each bit before bool(): bool() of any nonzero int would be True
    bits = ((words.unsqueeze(-1) >> shifts) & 1).bool()
    return bits.reshape(words.size(0), -1)[:, :N_ACTIONS]


# Compact "what do I know" state:
#   5*26  confirmed[pos][letter]  (letter locked to a position / green)
#   26    present[letter]         (letter is in the word / green or yellow)
#   26    absent[letter]          (letter is not in the word)
#   1     guesses remaining
#   1     log-scaled count of still-possible answer words (1.0 -> 0.0)
#   5*26  candidate distribution: for each position and letter, the fraction
#         of surviving candidates with that letter at that position
#         (0.0 when > _CAND_DIST_LIMIT candidates remain -- the distribution
#         is then uninformative and computing it is skipped for speed)
_CAND_DIST_LIMIT = 128
STATE_DIM     = 5 * 26 + 26 + 26 + 1 + 1 + 5 * 26  # = 314

# scale for the candidate-count feature: log10(count)/log10(#answers)
_CAND_SCALE   = 1.0 / math.log10(max(2, len(ANSWERS)))


# ─────────────────────────────────────────────────────────────────────
# Environment
# ─────────────────────────────────────────────────────────────────────
class WordleEnv:
    MAX_GUESSES = 6
    # state dims without the endgame candidate-distribution block
    BASE_STATE_DIM = 184

    def __init__(self, splits=True, cand_dist=True):
        # `splits` allows the curated high-frequency words (SPLIT_WORDS, most
        # of them not answers) to be played as mid-game "splitter" guesses.
        # On the final guess only still-possible answers are ever legal, so
        # this can never change what can win a game.
        self.splits = splits
        # `cand_dist` appends the endgame candidate-distribution block to the
        # state vector. Must match the state width the checkpoint's net was
        # trained with (184 for pre-endgame-feature nets, 314 for current).
        self.cand_dist = cand_dist

    @staticmethod
    def _feedback(guess, answer):
        result = [0] * 5
        counts = {}
        for i in range(5):
            if guess[i] == answer[i]:
                result[i] = 2
            else:
                counts[answer[i]] = counts.get(answer[i], 0) + 1
        for i in range(5):
            if result[i] == 2:
                continue
            if guess[i] in counts and counts[guess[i]] > 0:
                result[i] = 1
                counts[guess[i]] -= 1
        return result

    def reset(self):
        # sorted(): ANSWERS is a set, whose iteration order is randomized per
        # process (hash randomization). A stable order makes a seeded eval's
        # game sequence reproducible across processes; the draw is uniform
        # either way.
        self.hidden     = random.choice(sorted(ANSWERS))
        self.guesses    = []
        self._candidates = list(ANSWERS)
        self._splits     = list(SPLIT_WORDS) if self.splits else []
        self.done       = False
        return self._encode_state()

    def legal_actions(self):
        """Action indices that may be played in the current state.

        Mid-game: every still-possible answer plus the splitter words that
        are still consistent with all feedback seen so far (legal Wordle
        guesses that narrow the field). On the final guess: only the
        still-possible answers — a non-answer can never be the hidden word.
        """
        if len(self.guesses) >= self.MAX_GUESSES - 1:
            return [word_to_idx[w] for w in self._candidates]
        legal = set(self._candidates)
        legal.update(self._splits)
        return [word_to_idx[w] for w in legal]

    def step(self, action):
        guess = idx_to_word[action]
        fb    = self._feedback(guess, self.hidden)
        self.guesses.append((guess, fb))

        # Update the set of answers still consistent with all feedback so far.
        # Incremental: each guess only filters by its own feedback, so this is
        # cheap (~one pass over the shrinking candidate list per guess).
        old_count = len(self._candidates)
        self._candidates = [w for w in self._candidates
                            if self._feedback(guess, w) == fb]
        new_count = len(self._candidates)
        if self._splits:
            self._splits = [w for w in self._splits
                            if self._feedback(guess, w) == fb]

        if fb == [2, 2, 2, 2, 2] or len(self.guesses) == self.MAX_GUESSES:
            self.done = True

        # Reward reducing the candidate set (log information gain, >= 0): this
        # directly teaches the "narrow it down" strategy. The terminal win/loss
        # is the dominant signal so it commits to the answer once determined.
        #
        # NOTE: a 2× info-gain weight was tried and rejected — it pushed the
        # max per-step reward to ~30.4 and the Q-values diverged (loss ~1e12)
        # over a 200k-episode run, and the resulting policy was *worse*
        # (97.8% vs 98.6% wins). Keep the 1× scale.
        info = math.log(old_count / new_count) if new_count > 0 else math.log(old_count)
        step_reward = info - 0.1
        if self.done:
            step_reward += 15.0 if fb == [2, 2, 2, 2, 2] else -15.0

        return self._encode_state(), step_reward, self.done

    def _encode_state(self):
        # Encode the accumulated knowledge, not the raw guess history:
        # which letters are position-locked, in-word, or absent. This is far
        # more information-dense than the old per-guess one-hots and lets the
        # Q-network map "what I know" directly to the answer word.
        confirmed = [[0] * 26 for _ in range(5)]
        present = [0] * 26
        seen    = [0] * 26
        for guess, fb in self.guesses:
            for i in range(5):
                c = letter_to_idx[guess[i]]
                seen[c] = 1
                if fb[i] == 2:
                    confirmed[i][c] = 1
                    present[c] = 1
                elif fb[i] == 1:
                    present[c] = 1

        vec = [0.0] * (STATE_DIM if self.cand_dist else self.BASE_STATE_DIM)
        for pos in range(5):
            for c in range(26):
                if confirmed[pos][c]:
                    vec[pos * 26 + c] = 1.0
        for c in range(26):
            if present[c]:
                vec[130 + c] = 1.0
            elif seen[c]:
                vec[156 + c] = 1.0
        # log-scaled count of still-possible answers (1.0 when many, 0.0 when
        # the answer is uniquely determined) -- tells the agent when to commit
        vec[182] = math.log10(max(1, len(self._candidates))) * _CAND_SCALE
        vec[183] = float(self.MAX_GUESSES - len(self.guesses))

        # Endgame feature: the per-position letter distribution over the
        # surviving candidates. The green/yellow/absent flags above can't
        # distinguish, e.g., {poker, joker, foyer, boxer} from a state where
        # any of those is possible -- this feature can, and it's what makes
        # bit-extraction endgame play (splitters that pin one letter at a
        # time) learnable. Only computed when the set is small enough to be
        # informative; otherwise the block stays zero.
        n_cand = len(self._candidates)
        if self.cand_dist and 0 < n_cand <= _CAND_DIST_LIMIT:
            dist = [[0] * 26 for _ in range(5)]
            for w in self._candidates:
                for pos in range(5):
                    dist[pos][letter_to_idx[w[pos]]] += 1
            inv = 1.0 / n_cand
            for pos in range(5):
                base = 184 + pos * 26
                for c in range(26):
                    if dist[pos][c]:
                        vec[base + c] = dist[pos][c] * inv
        return torch.tensor(vec, dtype=torch.float32)


# ─────────────────────────────────────────────────────────────────────
# Q-Network  (STATE_DIM → 1024 → 512 → N_ACTIONS)
# ─────────────────────────────────────────────────────────────────────
class WordleQNet(nn.Module):
    def __init__(self, state_dim=STATE_DIM, n_actions=N_ACTIONS):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, 1024),
            nn.ReLU(),
            nn.Linear(1024, 512),
            nn.ReLU(),
            nn.Linear(512, n_actions),
        )

    def forward(self, x):
        return self.net(x)


# ─────────────────────────────────────────────────────────────────────
# Replay Buffer
# ─────────────────────────────────────────────────────────────────────
class ReplayBuffer:
    def __init__(self, capacity=500_000):
        self.buffer = deque(maxlen=capacity)

    def push(self, s, a, r, s2, done, legal2):
        # legal2: bit-packed mask of actions legal at s2 (see pack_legal)
        self.buffer.append((s, a, r, s2, done, legal2))

    def __len__(self):
        return len(self.buffer)

    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)
        s  = torch.stack([b[0] for b in batch])
        a  = torch.tensor([b[1] for b in batch], dtype=torch.long)
        r  = torch.tensor([b[2] for b in batch], dtype=torch.float32)
        s2 = torch.stack([b[3] for b in batch])
        d  = torch.tensor([b[4] for b in batch], dtype=torch.float32)
        m  = torch.stack([b[5] for b in batch])
        return s, a, r, s2, d, m
