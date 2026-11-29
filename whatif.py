"""Predict a hypothetical 2026-27 roster with the trained forecast network.

    python whatif.py "Nikola Jokic:36" "Stephen Curry:34" "Draymond Green:28" ...

Each entry is Player:minutes-per-game. Players must have appeared in the
2026-27 data (their 2025-26 and 2024-25 stats are what the network reads).
Minutes are rescaled so the roster plays 240 minutes a game.
"""
import pickle, sys
import numpy as np
from train import VIEWS, meta, R
from model import predict

nets = pickle.load(open(f'{R}/final_prior.pkl', 'rb'))
X, M, W, K, cols = VIEWS['prior']
groups = meta.groupby(['season', 'Team']).indices
share = meta['mp_share'].values

# row lookup: player name -> (team index, slot) in the 2026-27 tensors
lookup = {}
for i in np.where(K.season == 2027)[0]:
    idx = groups[(2027, K.Team[i])]
    idx = idx[np.argsort(-share[idx])][:X.shape[1]]
    for slot, j in enumerate(idx):
        lookup.setdefault(meta['Player'].values[j].lower(), (i, slot))

def roster(entries):
    rows, mins = [], []
    for e in entries:
        name, mpg = e.rsplit(':', 1)
        if name.lower() not in lookup:
            sys.exit(f'not found in 2026-27 data: {name}')
        i, slot = lookup[name.lower()]
        rows.append(X[i, slot].copy()); mins.append(float(mpg))
    w = np.array(mins) / sum(mins)
    x = np.zeros((1, X.shape[1], X.shape[2]), np.float32)
    m = np.zeros((1, X.shape[1]), bool); ww = np.zeros((1, X.shape[1]), np.float32)
    ci = cols.index('mp_share5')
    for k, (r, wk) in enumerate(zip(rows, w)):
        r[ci] = wk * 5              # minutes share is also an input feature
        x[0, k], m[0, k], ww[0, k] = r, True, wk
    return x, m, ww

if __name__ == '__main__':
    p = predict(nets, *roster(sys.argv[1:]))[0]
    print(f'Projected: {p[0]*82:.1f} wins over 82 games (win% {p[0]:.3f}), margin {p[1]:+.1f}/game')
