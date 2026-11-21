"""
eval.py — Evaluate a trained Wordle DQN agent.
"""

import argparse
import random
from collections import Counter

import torch

from wordlenet import WordleEnv, WordleQNet, STATE_DIM, idx_to_word


def load_checkpoint(ckpt, device):
    """Load a checkpoint. New format: {"state_dict":…, "splits": bool};
    legacy format: bare state_dict (always candidates-only)."""
    data = torch.load(ckpt, map_location=device, weights_only=True)
    if isinstance(data, dict) and "state_dict" in data:
        splits = bool(data.get("splits", False))
        state_dict = data["state_dict"]
    else:
        splits = False
        state_dict = data
    # Infer the net shape from the weights so old checkpoints (184-d state)
    # still load alongside new ones (314-d).
    w = list(state_dict.values())
    state_dim = w[0].shape[1]
    net = WordleQNet(state_dim=state_dim, n_actions=w[-1].shape[0]).to(device)
    net.load_state_dict(state_dict)
    net.eval()
    return net, splits, state_dim


@torch.no_grad()
def play_game(env, net, device, verbose=False):
    state = env.reset().to(device)
    if verbose:
        print(f"\n  hidden: {env.hidden}")

    guesses, feedbacks = [], []
    done = False
    pre_final_cands = None

    while not done:
        q = net(state.unsqueeze(0))
        allowed = torch.tensor(env.legal_actions(), dtype=torch.long, device=device)
        if len(allowed) < q.shape[1]:
            mask = torch.zeros(q.shape[1], dtype=torch.bool, device=q.device)
            mask[allowed] = True
            q[0, ~mask] = float("-inf")
        action = q.argmax(dim=1).item()
        if len(env.guesses) == env.MAX_GUESSES - 1:
            pre_final_cands = len(env._candidates)
        guess  = idx_to_word[action]
        state, reward, done = env.step(action)
        state = state.to(device)

        guesses.append(guess)
        feedbacks.append(env.guesses[-1][1])

        if verbose:
            colors = ["⬛", "🟨", "🟩"]
            tiles  = " ".join(colors[c] for c in feedbacks[-1])
            print(f"  guess {len(guesses)}: {guess}  {tiles}  r={reward:+.1f}")

    won = feedbacks[-1] == [2, 2, 2, 2, 2]
    return guesses, feedbacks, won, pre_final_cands


@torch.no_grad()
def evaluate(env, net, device, n_games, verbose=False):
    total_guesses = 0
    wins = 0
    win_by_guess = {g: 0 for g in range(1, WordleEnv.MAX_GUESSES + 1)}
    final_cands = Counter()  # (won, #candidates before final guess)

    for i in range(n_games):
        guesses, feedbacks, won, k = play_game(env, net, device, verbose=verbose and i < 3)
        total_guesses += len(guesses)
        if won:
            wins += 1
            win_by_guess[len(guesses)] = win_by_guess.get(len(guesses), 0) + 1
        if k is not None:
            final_cands[(won, k)] += 1
        if verbose and i < 3:
            print(f"  [{i+1}/{n_games}] {'✓' if won else '✗'} {len(guesses)} guesses")

    print(f"\n{'='*44}")
    print(f"  Games:  {n_games}")
    print(f"  Wins:   {wins}  ({wins/n_games*100:.1f}%)")
    print(f"  Avg:    {total_guesses/n_games:.2f} guesses")
    for g in range(1, WordleEnv.MAX_GUESSES + 1):
        print(f"    {g}-guess wins: {win_by_guess.get(g, 0)}")
    print(f"    losses:       {n_games - wins}")
    risky = sum(v for (w, k), v in final_cands.items() if k >= 2)
    risky_loss = sum(v for (w, k), v in final_cands.items() if not w and k >= 2)
    print(f"    final guess with ≥2 candidates: {risky} "
          f"({risky_loss} lost)")
    print(f"{'='*44}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt",    type=str,  default="wordle_dqn.pt")
    p.add_argument("--games",   type=int,  default=500)
    p.add_argument("--seed",    type=int,  default=None)
    p.add_argument("--verbose", action="store_true")
    # Tri-state: --splits/--no-splits force the mask; default is whatever
    # the checkpoint was trained with.
    p.add_argument("--splits",    dest="splits", action="store_true",  default=None)
    p.add_argument("--no-splits", dest="splits", action="store_false")
    args = p.parse_args()

    if args.seed is not None:
        random.seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}  Loading: {args.ckpt}")

    net, ckpt_splits, state_dim = load_checkpoint(args.ckpt, device)
    splits = args.splits if args.splits is not None else ckpt_splits
    if args.splits is not None and splits != ckpt_splits:
        print("  WARNING: mask mode differs from what the checkpoint was "
              "trained with; Q-values may not match.")
    env = WordleEnv(splits=splits, cand_dist=(state_dim == STATE_DIM))
    print(f"  mask: {'splits+candidates' if splits else 'candidates only'}  "
          f"state: {state_dim}d")

    evaluate(env, net, device, args.games, verbose=args.verbose)


if __name__ == "__main__":
    main()
