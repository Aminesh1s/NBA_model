"""Team-set neural network.

A team is a *set* of players (list of lists). The same player encoder is applied
to every player, then players attend to their own teammates only (masked
self-attention), so the network learns team-level structure: fit, redundancy,
who is the #1 option. Players are then pooled into one team vector, and a head
predicts win% and margin of victory.

attn=False gives a Deep Sets model (each player's contribution is independent of
teammates), used as an ablation.
"""
import numpy as np
import torch
import torch.nn as nn
import os, warnings
warnings.filterwarnings('ignore')
torch.set_num_threads(int(os.environ.get('THREADS', 2)))


class TeamSetNet(nn.Module):
    def __init__(self, n_feat, d=64, heads=4, layers=2, attn=True, drop=0.15):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(n_feat, d), nn.GELU(), nn.Dropout(drop),
                                 nn.Linear(d, d))
        self.blocks = nn.ModuleList([
            nn.TransformerEncoderLayer(d, heads, 2 * d, drop, batch_first=True,
                                       norm_first=True, activation='gelu')
            for _ in range(layers if attn else 0)])
        self.score = nn.Linear(d, 1)
        self.head = nn.Sequential(nn.LayerNorm(2 * d), nn.Linear(2 * d, d), nn.GELU(),
                                  nn.Dropout(drop), nn.Linear(d, 2))

    def forward(self, X, M, W, return_attn=False):
        h = self.enc(X)
        for b in self.blocks:
            h = b(h, src_key_padding_mask=~M)
        h = h * M[..., None]
        wsum = (h * W[..., None]).sum(1)                     # minutes-weighted team vector
        s = self.score(h).squeeze(-1) + torch.log(W + 1e-3)  # learned "who matters" pooling
        s = s.masked_fill(~M, -1e9)
        a = torch.softmax(s, dim=1)
        apool = (a[..., None] * h).sum(1)
        out = self.head(torch.cat([wsum, apool], -1))
        return (out, a) if return_attn else out


Y_MU = np.array([0.5, 0.0], np.float32)
Y_SD = np.array([0.15, 5.0], np.float32)


def fit(X, M, W, Y, Xv=None, Mv=None, Wv=None, Yv=None, attn=True, seed=0,
        epochs=250, patience=25, lr=2e-3, wd=1e-3, bs=128, verbose=False):
    torch.manual_seed(seed); np.random.seed(seed)
    net = TeamSetNet(X.shape[-1], attn=attn)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=wd)
    T = lambda a, dt=torch.float32: torch.as_tensor(a, dtype=dt)
    Xt, Mt, Wt = T(X), T(M, torch.bool), T(W)
    Yt = T((Y - Y_MU) / Y_SD)
    if Xv is not None:
        Xvt, Mvt, Wvt = T(Xv), T(Mv, torch.bool), T(Wv)
        Yvt = T((Yv - Y_MU) / Y_SD)
    best, best_state, bad = np.inf, None, 0
    n = len(X)
    for ep in range(epochs):
        net.train()
        perm = torch.randperm(n)
        for i in range(0, n, bs):
            b = perm[i:i + bs]
            # augmentation: randomly drop deep-bench players (<3% of minutes)
            Mb = Mt[b] & ~((torch.rand(Mt[b].shape) < 0.2) & (Wt[b] < 0.03))
            Wb = Wt[b] * Mb
            Wb = Wb / Wb.sum(1, keepdim=True)
            loss = ((net(Xt[b], Mb, Wb) - Yt[b]) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
        if Xv is None:
            continue
        net.eval()
        with torch.no_grad():
            vl = ((net(Xvt, Mvt, Wvt) - Yvt) ** 2).mean().item()
        if vl < best - 1e-4:
            best, bad = vl, 0
            best_state = {k: v.clone() for k, v in net.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    if best_state is not None:
        net.load_state_dict(best_state)
    net.eval()
    return net


def predict(nets, X, M, W):
    with torch.no_grad():
        T = lambda a, dt=torch.float32: torch.as_tensor(a, dtype=dt)
        outs = [n(T(X), T(M, torch.bool), T(W)).numpy() for n in nets]
    return np.mean(outs, 0) * Y_SD + Y_MU
