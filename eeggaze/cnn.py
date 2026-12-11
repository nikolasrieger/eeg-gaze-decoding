import numpy as np
import torch
from torch import nn

from .data import N_CHANNELS
from .metrics import med


def _bn_elu(c):
    return nn.Sequential(nn.BatchNorm2d(c), nn.ELU())


class CNN(nn.Module):
    def __init__(self, n_channels=N_CHANNELS, drop=.3):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, (1, 15), padding=(0, 7)), _bn_elu(16),
            nn.Conv2d(16, 32, (n_channels, 1)), _bn_elu(32), nn.AvgPool2d((1, 4)), nn.Dropout(drop),
            nn.Conv2d(32, 64, (1, 9), padding=(0, 4)), _bn_elu(64), nn.AvgPool2d((1, 4)),
            nn.Conv2d(64, 64, (1, 5), padding=(0, 2)), _bn_elu(64))
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d((1, 2)), nn.Flatten(), nn.Dropout(drop), nn.Linear(128, 2))

    def forward(self, x):
        return self.head(self.features(x.unsqueeze(1)))


class CNNDecoder:
    """AdamW (lr 1e-3, wd 1e-2), up to 60 epochs; keeps the epoch with the lowest validation MED."""

    def __init__(self, epochs=60, patience=8, batch_size=64, seed=0, device=None):
        self.epochs, self.patience, self.bs, self.seed = epochs, patience, batch_size, seed
        # not MPS: it cannot run AdaptiveAvgPool2d when the input size is not divisible by the output size
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')

    def _norm(self, x):
        return torch.as_tensor((x - self.cm) / self.cs, dtype=torch.float32)

    def fit(self, x, y, x_val, y_val):
        torch.manual_seed(self.seed)
        self.cm, self.cs = x.mean((0, 2), keepdims=True), x.std((0, 2), keepdims=True) + 1e-6
        self.ym, self.ys = y.mean(0), y.std(0)
        X, Y = self._norm(x), torch.as_tensor((y - self.ym) / self.ys, dtype=torch.float32)
        self.net = CNN(x.shape[1]).to(self.device)
        opt = torch.optim.AdamW(self.net.parameters(), 1e-3, weight_decay=1e-2)
        best_err, best_ep, best_state = np.inf, 0, None
        for ep in range(self.epochs):
            self.net.train()
            for ix in torch.randperm(len(X)).split(self.bs):
                if len(ix) > 1:
                    opt.zero_grad()
                    nn.functional.mse_loss(self.net(X[ix].to(self.device)), Y[ix].to(self.device)).backward()
                    opt.step()
            err = med(y_val, self.predict(x_val))
            if err < best_err:
                best_err, best_ep = err, ep
                best_state = {k: v.detach().clone() for k, v in self.net.state_dict().items()}
            elif ep - best_ep >= self.patience:
                break
        self.net.load_state_dict(best_state)
        return self

    @torch.no_grad()
    def predict(self, x, batch=512):
        self.net.eval()
        X = self._norm(x)
        out = [self.net(X[i:i + batch].to(self.device)).cpu().numpy() for i in range(0, len(X), batch)]
        return np.concatenate(out) * self.ys + self.ym
