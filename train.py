"""
train.py — DQN training loop for the Wordle agent.
           Uses Double DQN + reward clipping for stability.
"""

import argparse

import torch
import torch.nn as nn
import torch.optim as optim

from wordlenet import WordleEnv, WordleQNet, ReplayBuffer, N_ACTIONS, STATE_DIM, pack_legal, unpack_legal


# ── defaults ─────────────────────────────────────────────────────────
DEFAULTS = dict(
    episodes=100_000,
    lr=3e-4,            # was 1e-3  → 3× lower
    batch_size=128,     # NOTE: 256 + 4 grad steps diverged (loss → 1e12);
                       # 128 + 2 steps is the empirically stable recipe
    gamma=0.99,
    eps_start=1.0,
    eps_end=0.05,
    eps_decay=0.9995,
    target_sync=2000,   # was 500   → 4× slower
    buffer_min=1000,
    log_every=1000,
    save_every=10_000,
    save_path="wordle_dqn.pt",
    reward_clip=30.0,   # clip per-step rewards (max win step ~17)
    grad_steps=2,       # gradient steps per episode (4 diverged, see above)
)


# ── helpers ──────────────────────────────────────────────────────────
def act(state, eps, q_net, allowed):
    """Pick an action. `allowed` is a tensor of legal action indices
    (per env.legal_actions(): the answers still consistent with the
    feedback, plus the splitter words mid-game; answers only on the final
    guess). We never guess a word already ruled out -- a legitimate Wordle
    rule that shrinks the effective action space as the game progresses."""
    if torch.rand(1).item() < eps:
        return int(allowed[torch.randint(len(allowed), (1,))].item())
    with torch.no_grad():
        q = q_net(state.unsqueeze(0))
        if len(allowed) < q.shape[1]:
            mask = torch.zeros(q.shape[1], dtype=torch.bool, device=q.device)
            mask[allowed] = True
            q[0, ~mask] = float("-inf")
        return q.argmax(dim=1).item()


def train_step(s, a, r, s2, done_mask, mask_words, q_net, target_net,
               optimizer, gamma, criterion, reward_clip):

    # clip rewards to prevent Q-value explosion
    r = r.clamp(-reward_clip, reward_clip)

    q_taken = q_net(s).gather(1, a.unsqueeze(1)).squeeze(1)

    with torch.no_grad():
        # Double DQN:
        #   online net  → picks the best next action
        #   target net  → evaluates that action's Q-value
        #
        # The argmax is restricted to the actions that were LEGAL at s2
        # (the mask the policy itself operates under). An unmasked argmax
        # picks high-Q actions that are illegal at s2 — with the splitter
        # words live, their Q-values are real and often maximal — and
        # inflates every target that uses them → Q-value divergence
        # (observed: loss → 1e12 while win rate dropped).
        legal = unpack_legal(mask_words)                      # [B, N_ACTIONS]
        q_sel = q_net(s2).masked_fill(~legal, float("-inf"))
        best_a  = q_sel.argmax(dim=1)
        q_next  = target_net(s2)[torch.arange(s2.size(0), device=s2.device), best_a]
        targets = r + gamma * q_next * (1.0 - done_mask)

    loss = criterion(q_taken, targets)
    optimizer.zero_grad()
    loss.backward()
    nn.utils.clip_grad_norm_(q_net.parameters(), max_norm=5.0)
    optimizer.step()
    return loss.item()


def save_model(q_net, path, splits):
    # Save the mask mode alongside the weights so eval/play use the same
    # legal-action set the policy was trained with.
    torch.save({"state_dict": q_net.state_dict(), "splits": splits}, path)
    print(f"  saved → {path}")


# ── main ─────────────────────────────────────────────────────────────
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--episodes",    type=int,   default=DEFAULTS["episodes"])
    p.add_argument("--lr",          type=float, default=DEFAULTS["lr"])
    p.add_argument("--batch",       type=int,   default=DEFAULTS["batch_size"], dest="batch_size")
    p.add_argument("--gamma",       type=float, default=DEFAULTS["gamma"])
    p.add_argument("--eps-start",   type=float, default=DEFAULTS["eps_start"], dest="eps_start")
    p.add_argument("--eps-end",     type=float, default=DEFAULTS["eps_end"],   dest="eps_end")
    p.add_argument("--eps-decay",   type=float, default=DEFAULTS["eps_decay"], dest="eps_decay")
    p.add_argument("--target-sync", type=int,   default=DEFAULTS["target_sync"], dest="target_sync")
    p.add_argument("--buffer-min",  type=int,   default=DEFAULTS["buffer_min"],  dest="buffer_min")
    p.add_argument("--log-every",   type=int,   default=DEFAULTS["log_every"],   dest="log_every")
    p.add_argument("--save-every",  type=int,   default=DEFAULTS["save_every"],  dest="save_every")
    p.add_argument("--save-path",   type=str,   default=DEFAULTS["save_path"],   dest="save_path")
    p.add_argument("--reward-clip", type=float, default=DEFAULTS["reward_clip"], dest="reward_clip")
    p.add_argument("--grad-steps",  type=int,   default=DEFAULTS["grad_steps"], dest="grad_steps")
    p.add_argument("--load",        type=str,   default=None,
                   help="resume training from a checkpoint (both nets)")
    p.add_argument("--wd",          type=float, default=0.0, dest="wd",
                   help="AdamW weight decay (0.0 = plain Adam; the stable recipe)")
    p.add_argument("--no-splits",   action="store_true",
                   help="disable splitter words in the legal-action mask "
                        "(old candidates-only behavior, for A/B runs)")
    args = p.parse_args()
    args.splits = not args.no_splits

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device:  {device}")
    print(f"Actions: {N_ACTIONS}  Splits: {'on' if args.splits else 'off'}")
    print(f"Episodes: {args.episodes}  Batch: {args.batch_size}  LR: {args.lr}")
    print(f"Target sync: every {args.target_sync} steps  Reward clip: ±{args.reward_clip}")

    # Build the nets with the current dims; when resuming, infer them from
    # the checkpoint's weights the same way eval.py/play.py do, so a legacy
    # 184-d checkpoint can be resumed (with --no-splits) instead of dying
    # with an opaque shape mismatch in load_state_dict.
    state_dim, n_actions = STATE_DIM, N_ACTIONS
    if args.load:
        data = torch.load(args.load, map_location=device, weights_only=True)
        state_dict = data.get("state_dict", data) if isinstance(data, dict) else data
        ckpt_splits = bool(data.get("splits", False)) if isinstance(data, dict) else False
        w = list(state_dict.values())
        state_dim, n_actions = w[0].shape[1], w[-1].shape[0]
        if n_actions != N_ACTIONS:
            raise SystemExit(f"refusing to resume: checkpoint has {n_actions} "
                              f"actions but the current word list defines {N_ACTIONS} "
                              f"-- the word list changed, so action indices no longer match")
        q_net = WordleQNet(state_dim=state_dim, n_actions=n_actions).to(device)
        q_net.load_state_dict(state_dict)
        if ckpt_splits != args.splits:
            raise SystemExit(f"refusing to resume: checkpoint splits={ckpt_splits} "
                             f"but this run uses splits={args.splits}")
        print(f"Resumed from {args.load} (splits={ckpt_splits}, state {state_dim}d)")
    else:
        q_net = WordleQNet(state_dim=state_dim, n_actions=n_actions).to(device)
    target_net = WordleQNet(state_dim=state_dim, n_actions=n_actions).to(device)
    target_net.load_state_dict(q_net.state_dict())
    target_net.eval()

    n_params = sum(x.numel() for x in q_net.parameters())
    print(f"Params:  {n_params:,}")

    optimizer = optim.AdamW(q_net.parameters(), lr=args.lr, weight_decay=args.wd)
    criterion = nn.SmoothL1Loss()
    buffer    = ReplayBuffer()
    env       = WordleEnv(splits=args.splits)

    eps = args.eps_start
    step_ct = 0
    recent_rewards = []
    loss = float("nan")

    for ep in range(1, args.episodes + 1):
        state = env.reset().to(device)
        done  = False
        ep_reward = 0.0

        while not done:
            allowed = torch.tensor(env.legal_actions(),
                                   dtype=torch.long, device=device)
            action = act(state, eps, q_net, allowed)
            s2, r, done = env.step(action)
            s2 = s2.to(device)
            # mask of actions legal at s2, for the masked target argmax
            buffer.push(state, action, r, s2, float(done),
                        pack_legal(env.legal_actions()))
            state = s2
            ep_reward += r

        # rolling reward window for logging
        recent_rewards.append(ep_reward)
        if len(recent_rewards) > 2000:
            recent_rewards.pop(0)

        # learn (several gradient steps per episode for faster convergence)
        if len(buffer) >= args.buffer_min:
            for _ in range(args.grad_steps):
                s, a, r, s2, d, m = buffer.sample(args.batch_size)
                s  = s.to(device); s2 = s2.to(device)
                a  = a.to(device); r  = r.to(device); d = d.to(device)
                m  = m.to(device)
                loss = train_step(s, a, r, s2, d, m, q_net, target_net,
                                  optimizer, args.gamma, criterion, args.reward_clip)
                step_ct += 1
            if step_ct % args.target_sync == 0:
                target_net.load_state_dict(q_net.state_dict())

        # decay exploration
        eps = max(args.eps_end, eps * args.eps_decay)

        # logging
        if ep % args.log_every == 0:
            avg_r = sum(recent_rewards) / len(recent_rewards)
            print(f"ep {ep:>7d}  eps {eps:.4f}  avg_r(2k) {avg_r:+.2f}  "
                  f"last {ep_reward:+.2f}  loss {loss:.4f}  buf {len(buffer)}")

        # checkpoint
        if ep % args.save_every == 0:
            save_model(q_net, args.save_path, args.splits)

    save_model(q_net, args.save_path, args.splits)
    print("Done.")


if __name__ == "__main__":
    main()
