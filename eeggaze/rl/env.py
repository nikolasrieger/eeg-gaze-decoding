import numpy as np
import torch

from ..data import LAG, MAX_GAP, SCREEN as _SCREEN

HORIZON, REWARD_PX = 8, 100.
SCREEN = torch.tensor(_SCREEN)
ACT = torch.tensor([400., 300.])


def norm_pos(p):
    return p / SCREEN * 2 - 1


def denorm_pos(p):
    return (p + 1) / 2 * SCREEN


def kinematics(anch, a):
    """anch [n, LAG, 2] (newest first), a [n, 2] -> new position, new anchors. Not clipped: screen walls would leak absolute position."""
    new = anch[:, LAG - 1] + a * ACT
    return new, torch.cat([new[:, None], anch[:, :LAG - 1]], 1)


def reward_fn(new, g):
    return -torch.linalg.vector_norm(new - g, dim=-1) / REWARD_PX


def make_obs(z, anch):
    return torch.cat([z, norm_pos(anch).flatten(1)], 1)


class Split:
    def __init__(self, z, g, rec, t, max_gap=MAX_GAP):
        self.z = torch.as_tensor(z, dtype=torch.float32)
        self.g = torch.as_tensor(g, dtype=torch.float32)
        self.rec = np.asarray(rec)
        n = len(self.g)
        new = np.r_[True, (np.diff(self.rec) != 0) | (np.diff(np.asarray(t, float)) > max_gap)]
        seg = np.cumsum(new) - 1
        starts = np.flatnonzero(new)
        self.seg_start = starts
        self.seg_len = np.diff(np.r_[starts, n])
        self.pos = np.arange(n) - starts[seg]            # index within its segment
        self.seglen = self.seg_len[seg]
        self.change = torch.full((n, 2), float('nan'))
        ok = torch.as_tensor(self.pos >= LAG)
        idx = torch.arange(n)
        self.change[ok] = self.g[idx[ok]] - self.g[idx[ok] - LAG]
        self.dim_z = self.z.shape[1]


class GazeFollowEnv:
    def __init__(self, split, n_envs, horizon=HORIZON, seed=0):
        self.s, self.n, self.h = split, n_envs, horizon
        self.starts = np.flatnonzero((split.pos >= LAG) & (split.pos + horizon < split.seglen))
        assert len(self.starts), 'no segment long enough for the episode horizon'
        self.gen = np.random.default_rng(seed)
        self.idx = torch.zeros(n_envs, dtype=torch.long)
        self.steps = torch.zeros(n_envs, dtype=torch.long)
        self.anch = torch.zeros(n_envs, LAG, 2)
        self.reset(torch.ones(n_envs, dtype=torch.bool))

    def reset(self, mask):
        k = int(mask.sum())
        if not k:
            return
        i = torch.as_tensor(self.gen.choice(self.starts, k))
        self.idx[mask] = i
        self.steps[mask] = 0
        self.anch[mask] = torch.stack([self.s.g[i - 1 - l] for l in range(LAG)], 1)   # newest (i-1) first

    def obs(self):
        return self.s.z[self.idx]

    def critic_obs(self):
        """z, anchors and the normalised error of each anchor."""
        truth = torch.stack([self.s.g[self.idx - 1 - l] for l in range(LAG)], 1)
        return torch.cat([make_obs(self.obs(), self.anch), ((self.anch - truth) / REWARD_PX).flatten(1)], 1)

    def step(self, a):
        """a [n, 2] -> (next obs, reward, done). Done envs are reset; the pre-reset critic obs is in self.next_critic_obs."""
        new, self.anch = kinematics(self.anch, a)
        r = reward_fn(new, self.s.g[self.idx])
        self.idx = self.idx + 1
        self.steps = self.steps + 1
        done = self.steps >= self.h
        nxt = self.obs()
        self.next_critic_obs = self.critic_obs()
        self.reset(done)
        return nxt, r, done


def free_run(split, act_fn=None, deltas=None):
    """Roll out `act_fn` (or given pixel `deltas`) over every segment from the true start. Returns positions and pixel changes."""
    n = len(split.g)
    pos = torch.full((n, 2), float('nan'))
    delta = torch.full((n, 2), float('nan'))
    starts, lens = torch.as_tensor(split.seg_start), torch.as_tensor(split.seg_len)
    ok = lens > LAG
    starts, lens = starts[ok], lens[ok]
    anch = torch.stack([split.g[starts + LAG - 1 - l] for l in range(LAG)], 1)
    for t in range(LAG, int(lens.max())):
        act = lens > t
        idx = starts[act] + t
        if deltas is None:
            with torch.no_grad():
                a = act_fn(split.z[idx]).clamp(-1, 1)
        else:
            a = torch.as_tensor(deltas[idx.numpy()], dtype=torch.float32) / ACT
        new, na = kinematics(anch[act], a)
        pos[idx], delta[idx] = new, a * ACT
        anch[act] = na
    return pos, delta


def score(split, pos, delta):
    """change_err: MED of the change (as for the decoders); pos_err: error of the integrated position."""
    m = ~torch.isnan(delta[:, 0]) & ~torch.isnan(split.change[:, 0])
    return dict(change_err=torch.linalg.vector_norm(delta[m] - split.change[m], dim=1).mean().item(),
                pos_err=torch.linalg.vector_norm(pos[m] - split.g[m], dim=1).mean().item())
