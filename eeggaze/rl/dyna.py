import copy

import torch
from torch import nn

from .env import ACT, LAG, REWARD_PX, denorm_pos, kinematics, norm_pos
from .ppo import mlp


class EnsembleLinear(nn.Module):
    def __init__(self, e, n_in, n_out):
        super().__init__()
        self.w = nn.Parameter(torch.randn(e, n_in, n_out) / n_in ** .5)
        self.b = nn.Parameter(torch.zeros(e, 1, n_out))

    def forward(self, x):  # [e, B, in]
        return torch.baddbmm(self.b, x, self.w)


class WorldModel(nn.Module):
    def __init__(self, dim_z, members=5, hidden=200, lr=1e-3):
        super().__init__()
        self.dim_z, self.e = dim_z, members
        self.net = nn.Sequential(EnsembleLinear(members, dim_z, hidden), nn.SiLU(), EnsembleLinear(members, hidden, hidden), nn.SiLU(),
                                 EnsembleLinear(members, hidden, dim_z + 2))
        self.opt = torch.optim.Adam(self.parameters(), lr=lr, weight_decay=1e-5)

    def err_offset(self):
        return self.dim_z + 2 * LAG

    def implied_change(self, ps, a, nxt):
        """Hidden change of a real transition: (e_{j-LAG} + a * ACT - e_j) / ACT."""
        e3 = ps[:, self.err_offset() + 2 * (LAG - 1):] * REWARD_PX
        e_new = nxt[:, self.err_offset():self.err_offset() + 2] * REWARD_PX
        return (e3 + a * ACT - e_new) / ACT

    def fit(self, ps, a, nxt, steps=20, batch=256):
        """Each member trains on its own bootstrap minibatches."""
        z = ps[:, :self.dim_z]
        target = torch.cat([nxt[:, :self.dim_z] - z, self.implied_change(ps, a, nxt)], 1)
        for _ in range(steps):
            ix = torch.randint(len(ps), (self.e, batch))
            e = (self.net(z[ix]) - target[ix]).square()
            loss = e[..., :-2].mean() + 5 * e[..., -2:].mean()
            self.opt.zero_grad()
            loss.backward()
            self.opt.step()

    @torch.no_grad()
    def step(self, ps, a):
        """Imagined step with a random member per sample -> next privileged state, reward."""
        z = ps[:, :self.dim_z]
        out = self.net(z.expand(self.e, *z.shape))[torch.randint(self.e, (len(ps),)), torch.arange(len(ps))]
        n = self.err_offset()
        anch = denorm_pos(ps[:, self.dim_z:n].reshape(-1, LAG, 2))
        err = ps[:, n:].reshape(-1, LAG, 2) * REWARD_PX
        _, anch = kinematics(anch, a)
        e_new = err[:, LAG - 1] + (a - out[:, -2:]) * ACT
        err = torch.cat([e_new[:, None], err[:, :LAG - 1]], 1)
        nxt = torch.cat([z + out[:, :-2], norm_pos(anch).flatten(1), (err / REWARD_PX).flatten(1)], 1)
        return nxt, -torch.linalg.vector_norm(e_new, dim=-1) / REWARD_PX


class Buffer:
    def __init__(self, cap, n_obs):
        self.o, self.n = torch.zeros(cap, n_obs), torch.zeros(cap, n_obs)
        self.a, self.r = torch.zeros(cap, 2), torch.zeros(cap)
        self.cap, self.size, self.ptr = cap, 0, 0

    def add(self, o, a, r, n):
        for i in range(0, len(o), self.cap):
            k = min(self.cap, len(o) - i)
            ix = (self.ptr + torch.arange(k)) % self.cap
            self.o[ix], self.a[ix], self.r[ix], self.n[ix] = o[i:i + k], a[i:i + k], r[i:i + k], n[i:i + k]
            self.ptr, self.size = (self.ptr + k) % self.cap, min(self.size + k, self.cap)

    def sample(self, k):
        ix = torch.randint(self.size, (k,))
        return self.o[ix], self.a[ix], self.r[ix], self.n[ix]


def _frozen_copy(m):
    c = copy.deepcopy(m)
    for p in c.parameters():
        p.requires_grad_(False)
    return c


class DynaTD3(nn.Module):
    def __init__(self, dim_z, gamma=.95, lr=3e-4, tau=.005, explore=.2, target_noise=.2, warmup=600, real_frac=.25,
                 model_horizon=3, members=5, updates=128, rollouts=1024, batch=256, model_steps=20):
        super().__init__()
        self.dim_z, n_ps = dim_z, dim_z + 4 * LAG
        self.actor = mlp(dim_z, 2)
        nn.init.orthogonal_(self.actor[-1].weight, gain=.01)
        nn.init.zeros_(self.actor[-1].bias)
        self.q1, self.q2 = mlp(n_ps + 2, 1), mlp(n_ps + 2, 1)
        self.actor_t, self.q1_t, self.q2_t = (_frozen_copy(m) for m in (self.actor, self.q1, self.q2))
        self.ao = torch.optim.Adam(self.actor.parameters(), lr=lr)
        self.qo = torch.optim.Adam(list(self.q1.parameters()) + list(self.q2.parameters()), lr=lr)
        self.gamma, self.tau, self.explore, self.target_noise, self.warmup = gamma, tau, explore, target_noise, warmup
        self.real_frac, self.mh, self.updates, self.rollouts, self.batch, self.model_steps = real_frac, model_horizon, updates, rollouts, batch, model_steps
        self.real, self.fake = Buffer(200_000, n_ps), Buffer(60_000, n_ps)
        self.model = WorldModel(dim_z, members)
        self.t = 0

    def act(self, obs):
        return torch.tanh(self.actor(obs))

    def explore_act(self, obs):
        with torch.no_grad():
            return (self.act(obs) + self.explore * torch.randn(len(obs), 2)).clamp(-1, 1)

    def collect(self, env, steps):
        for _ in range(steps):
            ps = env.critic_obs()
            a = self.explore_act(ps[:, :self.dim_z])
            r = env.step(a)[1]
            self.real.add(ps, a, r, env.next_critic_obs)

    def imagine(self):
        o = self.real.sample(self.rollouts)[0]
        for _ in range(self.mh):
            a = self.explore_act(o[:, :self.dim_z])
            n, r = self.model.step(o, a)
            self.fake.add(o, a, r, n)
            o = n

    def _batch(self):
        if self.fake.size < self.batch:
            return self.real.sample(self.batch)
        k = int(self.batch * self.real_frac)
        return tuple(torch.cat(p) for p in zip(self.real.sample(k), self.fake.sample(self.batch - k)))

    def update(self):
        k = self.real.size
        self.model.fit(self.real.o[:k], self.real.a[:k], self.real.n[:k], self.model_steps)
        self.imagine()
        for _ in range(self.updates):
            o, a, r, n = self._batch()
            with torch.no_grad():
                noise = (self.target_noise * torch.randn_like(a)).clamp(-.5, .5)
                a2 = (torch.tanh(self.actor_t(n[:, :self.dim_z])) + noise).clamp(-1, 1)
                q_next = torch.min(self.q1_t(torch.cat([n, a2], 1)), self.q2_t(torch.cat([n, a2], 1))).squeeze(-1)
                y = r + self.gamma * q_next
            sa = torch.cat([o, a], 1)
            qloss = (self.q1(sa).squeeze(-1) - y).square().mean() + (self.q2(sa).squeeze(-1) - y).square().mean()
            self.qo.zero_grad()
            qloss.backward()
            self.qo.step()
            self.t += 1
            if self.t % 2:
                continue
            if self.t > self.warmup:                       # critic warmup
                aloss = -self.q1(torch.cat([o, self.act(o[:, :self.dim_z])], 1)).mean()
                self.ao.zero_grad()
                aloss.backward()
                self.ao.step()
            with torch.no_grad():
                for m, t in ((self.actor, self.actor_t), (self.q1, self.q1_t), (self.q2, self.q2_t)):
                    for p, pt in zip(m.parameters(), t.parameters()):
                        pt.mul_(1 - self.tau).add_(self.tau * p)
