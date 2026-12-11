import argparse

import numpy as np
import torch
from sklearn.preprocessing import StandardScaler

from eeggaze.data import load_dataset, split_subjects
from eeggaze.rl.dyna import DynaTD3
from eeggaze.rl.env import GazeFollowEnv, Split, free_run, score
from eeggaze.rl.ppo import PPO

N_ENVS, STEPS, EVAL_EVERY = 64, 64, 10      # 64 * 64 = 4096 environment steps per iteration


def build_splits(train, val, test):
    scaler = StandardScaler().fit(np.vstack([r.summary for r in train]))
    def make(recs):
        z = np.vstack([np.clip(scaler.transform(r.summary), -5, 5) for r in recs])
        return Split(z, np.vstack([r.pos for r in recs]), np.concatenate([[i] * len(r.time) for i, r in enumerate(recs)]),
                     np.concatenate([r.time for r in recs]))
    return make(train), make(val), make(test)


def evaluate(split, act):
    return score(split, *free_run(split, act))


def train_agent(kind, tr, va, iters, seed):
    torch.manual_seed(seed)
    env = GazeFollowEnv(tr, N_ENVS, seed=seed)
    agent = PPO(tr.dim_z) if kind == 'ppo' else DynaTD3(tr.dim_z)
    best = (np.inf, None)
    for it in range(iters + 1):
        if it % EVAL_EVERY == 0:                       # checkpoint selection on validation change error only
            v = evaluate(va, agent.act)
            print(f'{kind} iter {it:4d}  val change MED {v["change_err"]:.1f} px', flush=True)
            if v['change_err'] < best[0]:
                best = (v['change_err'], {k: x.clone() for k, x in agent.state_dict().items()})
        if it == iters:
            break
        if kind == 'ppo':
            agent.update(agent.rollout(env, STEPS))
        else:
            agent.collect(env, STEPS)
            agent.update()
    agent.load_state_dict(best[1])
    return agent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data-root', required=True)
    ap.add_argument('--agent', choices=['ppo', 'dyna'], required=True)
    ap.add_argument('--iters', type=int, help='default: 1000 for PPO, 200 for Dyna')
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()
    recs = load_dataset(args.data_root)
    tr, va, te = build_splits(*split_subjects(recs, seed=args.seed))
    agent = train_agent(args.agent, tr, va, args.iters or (1000 if args.agent == 'ppo' else 200), args.seed)
    r = evaluate(te, agent.act)
    print(f'{args.agent}: test change MED = {r["change_err"]:.1f} px, free-running position error = {r["pos_err"]:.1f} px')


if __name__ == '__main__':
    main()
