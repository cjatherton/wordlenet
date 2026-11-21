"""
play.py — Play Wordle interactively with the trained agent.

The agent picks each guess; you type it into the real Wordle app and
report the tile colors back here.
"""

import argparse

import torch

from wordlenet import ANSWERS, SPLIT_WORDS, WordleEnv, WordleQNet, STATE_DIM, idx_to_word

_TILES = {2: "🟩", 1: "🟨", 0: "⬛"}
_FB_MAP = {
    "g": 2, "green": 2, "2": 2,
    "y": 1, "yellow": 1, "1": 1,
    "b": 0, "black": 0, "gray": 0, "grey": 0, "0": 0,
}


def parse_feedback(raw):
    """Parse user feedback into a list of 5 codes (2=green, 1=yellow, 0=absent).

    Accepts compact (ggybb), space-separated (g g y b b), digit (22100),
    or full-word (green yellow ...) forms. Returns None if invalid.
    """
    raw = raw.strip().lower()
    if not raw:
        return None
    parts = raw.split() if " " in raw else list(raw)
    codes = []
    for p in parts:
        if p not in _FB_MAP:
            return None
        codes.append(_FB_MAP[p])
    return codes if len(codes) == 5 else None


@torch.no_grad()
def play_game(net, device, splits, cand_dist=True):
    # Seed a WordleEnv without a hidden answer: reuse its state encoding and
    # candidate filtering, but drive feedback from the user.
    env = WordleEnv(splits=splits, cand_dist=cand_dist)
    env.guesses = []
    env._candidates = list(ANSWERS)
    env._splits = list(SPLIT_WORDS) if splits else []
    state = env._encode_state().to(device)

    print("Type each guess into the Wordle app, then report the tiles here.")
    print("Feedback: g=green, y=yellow, b=black   (e.g. ggybb)\n")

    while True:
        q = net(state.unsqueeze(0))
        allowed = torch.tensor(env.legal_actions(),
                               dtype=torch.long, device=device)
        if len(allowed) < q.shape[1]:
            mask = torch.zeros(q.shape[1], dtype=torch.bool, device=q.device)
            mask[allowed] = True
            q[0, ~mask] = float("-inf")
        action = q.argmax(dim=1).item()
        guess = idx_to_word[action]

        print(f"Guess {len(env.guesses) + 1}:  {' '.join(guess)}")

        fb = None
        while fb is None:
            raw = input("Feedback (g=green y=yellow b=black): ")
            fb = parse_feedback(raw)
            if fb is None:
                print("  Invalid. Type exactly 5 of: g y b   (e.g. ggybb)")

        env.guesses.append((guess, fb))
        env._candidates = [w for w in env._candidates
                           if WordleEnv._feedback(guess, w) == fb]
        if env._splits:
            env._splits = [w for w in env._splits
                           if WordleEnv._feedback(guess, w) == fb]

        # Recompute the state from the updated knowledge -- the initial state
        # is all zeros, so without this every guess after the first would be
        # scored by the net on the pre-game state.
        state = env._encode_state().to(device)

        tiles = " ".join(_TILES[c] for c in fb)
        print(f"          {tiles}   ({len(env._candidates)} candidates left)\n")
        if not env._candidates:
            print("  No answers left that match your feedback — the real answer may\n"
                  "  be off the word list. Continuing best-effort.\n")

        if fb == [2, 2, 2, 2, 2]:
            print(f"\nSolved in {len(env.guesses)} guess(es)!")
            return True
        if len(env.guesses) == WordleEnv.MAX_GUESSES:
            print("\nOut of guesses.")
            return False


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", type=str, default="wordle_dqn.pt")
    # Tri-state: --splits/--no-splits force the mask; default is whatever
    # the checkpoint was trained with.
    p.add_argument("--splits",    dest="splits", action="store_true",  default=None)
    p.add_argument("--no-splits", dest="splits", action="store_false")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Loading: {args.ckpt}  ({device})")
    data = torch.load(args.ckpt, map_location=device, weights_only=True)
    if isinstance(data, dict) and "state_dict" in data:
        ckpt_splits = bool(data.get("splits", False))
        state_dict = data["state_dict"]
    else:  # legacy checkpoint: bare state_dict, trained candidates-only
        ckpt_splits = False
        state_dict = data
    # Infer the net shape from the weights so old checkpoints (184-d state)
    # still load alongside new ones (314-d).
    w = list(state_dict.values())
    state_dim = w[0].shape[1]
    net = WordleQNet(state_dim=state_dim, n_actions=w[-1].shape[0]).to(device)
    net.load_state_dict(state_dict)
    net.eval()

    splits = args.splits if args.splits is not None else ckpt_splits
    if args.splits is not None and splits != ckpt_splits:
        print("  WARNING: mask mode differs from what the checkpoint was "
              "trained with; Q-values may not match.")
    print(f"  mask: {'splits+candidates' if splits else 'candidates only'}  "
          f"state: {state_dim}d")

    play_game(net, device, splits, cand_dist=(state_dim == STATE_DIM))


if __name__ == "__main__":
    main()
