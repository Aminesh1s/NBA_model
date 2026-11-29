"""2026-27 playoff and title odds from the preseason playoff model.

Regular season: each team's margin is drawn around Network 4's projection
(spread = Network 4's typical miss), giving wins, seeds and the play-in.
Playoffs: every game uses the playoff strengths f from the preseason playoff
model, trained on all 711 series 1978-2026:  P(win) = sigmoid(f_A - f_B +/- h).

  python playoff_2027.py        ensemble of the linear playoff model and the playoff network
"""
import sys
import numpy as np
import pandas as pd
import torch
import playoff_net as P

rng = np.random.default_rng(0)

f4 = pd.read_csv(f'{P.R2}/forecast_2027_net4.csv')
f4['team_name'] = [P.abbr2name.get((2027, t)) for t in f4.Team]
conf = P.tm[P.tm.yr == 2026].set_index('team_name').conference
f4['conf'] = f4.team_name.map(conf)
assert f4.team_name.notna().all() and f4.conf.notna().all()

# ---- train on every past series
data = P.build('preseason')
nets = {}
for kind in ('linear', 'deep'):
    nets[kind] = []
    for sd in range(8):
        val = [y for y in P.YEARS if (y + sd) % 7 == 0]
        nets[kind].append(P.fit_net(data, [y for y in P.YEARS if y not in val], val, kind, 900 + sd))
h = P.H

# ---- 2027 inputs
Xs, Ws, Fs = [], [], []
for _, r in f4.iterrows():
    x, w = P.roster(2027, r.team_name, 'preseason')
    Xs.append(x); Ws.append(w); Fs.append(P.team_feats(2027, r.team_name, 'preseason', fc=r.margin_best))
nf = data[2].shape[2]
X = np.zeros((len(f4), P.MAXP, nf), np.float32); M = np.zeros((len(f4), P.MAXP), np.float32); W = np.zeros_like(M)
for i, (x, w) in enumerate(zip(Xs, Ws)):
    n = len(x); X[i, :n] = x; M[i, :n] = 1; W[i, :n] = w
with torch.no_grad():
    Xt, Mt, Wt, Ft = map(torch.as_tensor, (X, M, W, np.stack(Fs)))
    f = np.mean([torch.stack([n(Xt, Mt, Wt, Ft) for n in nets[k]]).mean(0).numpy() for k in nets], 0)
f4['playoff_strength'] = f

# series win prob table for the higher seed (rows = home team), best of 7
D = f[:, None] - f[None, :]
PS = P.p_hi_series(torch.tensor(D.ravel(), dtype=torch.float32), h, 4).numpy().reshape(D.shape)
PG = 1 / (1 + np.exp(-(D + h)))                       # single home game

c4 = pd.read_csv(f'{P.R2}/cv_prior_net4.csv')
resid = (c4.mov - c4.pred_mov).std()
N = 20000
T = len(f4); mu = f4.margin_best.values; confs = f4.conf.values
counts = {c: np.zeros(T) for c in ('playoffs', 'conf_semis', 'conf_finals', 'finals', 'title')}


def hi_lo(i, j, wins):
    return (i, j) if wins[i] >= wins[j] else (j, i)


def series(i, j, wins):
    a, b = hi_lo(i, j, wins)
    return a if rng.random() < PS[a, b] else b


def game(i, j, wins):
    a, b = hi_lo(i, j, wins)
    return a if rng.random() < PG[a, b] else b


for _ in range(N):
    m = mu + rng.normal(0, resid, T)
    wins = rng.binomial(82, np.clip(0.5 + m * 0.0325, 0.03, 0.97)) + rng.random(T) * 0.01
    champs = []
    for cname in ('East', 'West'):
        idx = np.where(confs == cname)[0]
        o = idx[np.argsort(-wins[idx])]
        s7 = game(o[6], o[7], wins); l78 = o[7] if s7 == o[6] else o[6]
        s8 = game(l78, game(o[8], o[9], wins), wins)
        seeds = list(o[:6]) + [s7, s8]
        for t in seeds: counts['playoffs'][t] += 1
        r1 = [series(seeds[a], seeds[b], wins) for a, b in ((0, 7), (3, 4), (2, 5), (1, 6))]
        for t in r1: counts['conf_semis'][t] += 1
        r2 = [series(r1[0], r1[1], wins), series(r1[2], r1[3], wins)]
        for t in r2: counts['conf_finals'][t] += 1
        cf = series(r2[0], r2[1], wins); counts['finals'][cf] += 1; champs.append(cf)
    counts['title'][series(champs[0], champs[1], wins)] += 1

odds = pd.DataFrame({'team': f4.Team, 'team_name': f4.team_name, 'conference': confs,
                     'projected_wins': f4.wins_best.round(1), 'projected_margin': f4.margin_best.round(1),
                     'playoff_strength': (f4.playoff_strength - f4.playoff_strength.mean()).round(3)})
for c, v in counts.items():
    odds[c] = (v / N * 100).round(1)
odds = odds.sort_values('title', ascending=False)
odds.to_csv(f'{P.R2}/pnet_odds_2027.csv', index=False)
print(odds.to_string()); print('h', round(h, 3), 'resid', round(resid, 2))

# ---- what the linear playoff model leans on (per-player effect on playoff strength, per 1 SD of each input)
names = (P.ZC + ['logMP', 'age', 'age2', 'exp', 'no_prior_season'] + P.AW_NOW + ['career_awards', 'career_allstar', 'fmvp_before']
         + ['po_career_min', 'po_career_games', 'po_career_bpm', 'po_career_vorp', 'po_career_ws', 'po_last_min', 'po_last_bpm']
         + ['traded_in', 'avail', 'exp_min'])
Xa = data[2][data[3] > 0]
sd = Xa.std(0)
ws = []
for n in nets['linear']:
    A = n.enc.weight.detach().numpy(); Hw = n.head.weight.detach().numpy()[0]
    d = A.shape[0]
    ws.append((Hw[:d] + Hw[d:]) @ A)
eff = pd.DataFrame({'feature': names, 'effect_per_sd': np.mean(ws, 0) * sd}).sort_values('effect_per_sd', key=abs, ascending=False)
eff.to_csv(f'{P.R2}/pnet_feature_effects.csv', index=False)
tw = np.mean([n.team.weight.detach().numpy()[0, 0] for n in nets['linear']])
print('team forecast-margin weight per 5 pts', round(tw, 3)); print(eff.head(20).to_string())
