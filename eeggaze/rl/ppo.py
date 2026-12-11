import torch
from torch import nn
from torch.distributions import Normal

from .env import LAG


def mlp(n_in, n_out, hidden=128):
    return nn.Sequential(nn.Linear(n_in, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh(), nn.Linear(hidden, n_out))


def clipped_loss(logp, old_logp, adv, eps=.2):
    ratio = (logp - old_logp).exp()
    return -torch.minimum(ratio * adv, ratio.clamp(1 - eps, 1 + eps) * adv).mean()


class PPO(nn.Module):
    """Actor on EEG features; critic on the privileged state. Clipped surrogate + 0.5 * value loss, no entropy bonus."""

    def __init__(self, dim_z, gamma=.95, lam=.95, lr=3e-4, clip=.2):
        super().__init__()
        self.actor, self.critic = mlp(dim_z, 2), mlp(dim_z + 4 * LAG, 1)
        self.logstd = nn.Parameter(torch.full((2,), -1.))
        nn.init.orthogonal_(self.actor[-1].weight, gain=.01)
        nn.init.zeros_(self.actor[-1].bias)
        self.gamma, self.lam, self.clip = gamma, lam, clip
        self.opt = torch.optim.Adam(self.parameters(), lr=lr)

    def dist(self, obs):
        return Normal(self.actor(obs), self.logstd.clamp(-3, .5).exp())

    def act(self, obs):
        return self.actor(obs).clamp(-1, 1)

    def rollout(self, env, steps):
        """The unclipped action sample is stored; the env clips it."""
        B = {k: [] for k in ('obs', 'cobs', 'act', 'logp', 'rew', 'cnxt', 'done')}
        with torch.no_grad():
            for _ in range(steps):
                o, co = env.obs(), env.critic_obs()
                d = self.dist(o)
                u = d.sample()
                _, r, done = env.step(u.clamp(-1, 1))
                for k, v in zip(B, (o, co, u, d.log_prob(u).sum(-1), r, env.next_critic_obs, done)):
                    B[k].append(v)
        return {k: torch.stack(v) for k, v in B.items()}   # [T, n, ...]

    def update(self, B, epochs=4, minibatch=256):
        T, n = B['rew'].shape
        with torch.no_grad():
            v = self.critic(B['cobs']).squeeze(-1)
            vn = self.critic(B['cnxt']).squeeze(-1)
            delta = B['rew'] + self.gamma * vn - v        # truncation bootstraps through V(next)
            adv = torch.zeros_like(delta)
            last = torch.zeros(n)
            for t in reversed(range(T)):
                last = delta[t] + self.gamma * self.lam * (1 - B['done'][t].float()) * last
                adv[t] = last
            ret = adv + v
            adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        flat = {k: x.reshape(T * n, *x.shape[2:]) for k, x in dict(B, adv=adv, ret=ret).items()}
        for _ in range(epochs):
            for ix in torch.randperm(T * n).split(minibatch):
                logp = self.dist(flat['obs'][ix]).log_prob(flat['act'][ix]).sum(-1)
                loss = clipped_loss(logp, flat['logp'][ix], flat['adv'][ix], self.clip)
                loss = loss + .5 * (self.critic(flat['cobs'][ix]).squeeze(-1) - flat['ret'][ix]).square().mean()
                self.opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.parameters(), .5)
                self.opt.step()
