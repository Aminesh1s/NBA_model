"""Finals network applied to 2026-27 so far: title odds if the playoffs started today.

Trains the Finals ensemble (Finals network + late-season-form-and-players model +
season-ratings-and-players model) on every season 1978-2026, reads each team's 2026-27 season to date (games, players,
ratings), seeds each conference from the current standings with the 7-10 play-in,
and plays the bracket 20,000 times with the model's game odds.

  python finals_2027.py train <kind>   (finals | form+players | ratings+players), in parallel
  python finals_2027.py sim            -> results2/fnet_odds_2027_today.csv
"""
import sys
import numpy as np
import pandas as pd
import torch
import finals_net as F
P = F.P
rng = np.random.default_rng(0)
YR = 2027

# ---- this season's record and margin from the game results so far
g = F.load_games(YR)
teams = sorted(set(g.home_t) | set(g.vis_t))
for t in teams:
    h, v = g[g.home_t == t], g[g.vis_t == t]
    w = int((h.h_pts > h.v_pts).sum() + (v.v_pts > v.h_pts).sum()); n = len(h) + len(v)
    P.rec[(YR, t)] = w / n
    P.mov[(YR, t)] = float(((h.h_pts - h.v_pts).sum() + (v.v_pts - v.h_pts).sum()) / n)
    P.tgames[(YR, t)] = n
same27 = pd.read_csv(f'{F.B}/results/forecast_2027_same.csv')          # same-season network on this season's stats
for a, m in zip(same27.Team, same27.pred_mov):
    F.CS[(YR, P.abbr2name[(YR, a)])] = float(m)
standings = pd.DataFrame({'team_name': teams, 'games': [P.tgames[(YR, t)] for t in teams],
                          'win_pct': [P.rec[(YR, t)] for t in teams], 'margin': [P.mov[(YR, t)] for t in teams]})
conf = P.tm[P.tm.yr == 2026].set_index('team_name').conference
standings['conference'] = standings.team_name.map(conf)
assert standings.conference.notna().all(), standings[standings.conference.isna()]

# ---- train on every past season (one kind per process), or load the trained nets
KINDS = ('finals', 'form+players', 'ratings+players')
T = tuple(map(torch.as_tensor, F.build(F.KEYS)))
if sys.argv[1] == 'train':
    kind = sys.argv[2]
    states = []
    for sd in range(5):
        val = [y for y in P.YEARS if (y + sd) % 7 == 0]
        states.append(F.fit(T, [y for y in P.YEARS if y not in val], val, kind, 700 + sd, 0.2).state_dict())
    torch.save(states, f"{P.R2}/fnet_final_{kind.replace('+', '_')}.pt")
    print('trained', kind); sys.exit()
CFG = {'finals': dict(players=True, season=True, deep=True), 'form+players': dict(players=True, season=False, deep=False, extra='form'),
       'ratings+players': dict(players=True, season=False, deep=False)}
nets = {}
for kind in KINDS:
    nets[kind] = []
    for st in torch.load(f"{P.R2}/fnet_final_{kind.replace('+', '_')}.pt"):
        n = F.FinalsNet(T[0].shape[2], T[3].shape[1], **CFG[kind]); n.load_state_dict(st); n.eval(); nets[kind].append(n)

keys = [(YR, t) for t in teams]
T27 = tuple(map(torch.as_tensor, F.build(keys)))
X0 = T[0].shape[2]
if T27[0].shape[2] != X0:                       # pad player features to the training width
    X = torch.zeros(T27[0].shape[0], T27[0].shape[1], X0); X[..., :T27[0].shape[2]] = T27[0]
    T27 = (X,) + T27[1:]
f = np.mean([F.predict(nets[k], T27).numpy() for k in nets], 0)
standings['strength'] = f - f.mean()

# ---- bracket from today's standings
D = f[:, None] - f[None, :]
sc = P.score_probs(torch.sigmoid(torch.tensor(D.ravel(), dtype=torch.float32) + P.H),
                   torch.sigmoid(torch.tensor(D.ravel(), dtype=torch.float32) - P.H), 4)
PS = sc[:, 0].sum(1).numpy().reshape(D.shape)            # row team at home, best of 7
PG = 1 / (1 + np.exp(-(D + P.H)))
wins = standings.win_pct.values + standings.margin.values * 1e-4
N = 20000
counts = {c: np.zeros(len(teams)) for c in ('playoffs', 'conf_semis', 'conf_finals', 'finals', 'title')}


def hl(i, j): return (i, j) if wins[i] >= wins[j] else (j, i)
def series(i, j):
    a, b = hl(i, j); return a if rng.random() < PS[a, b] else b
def game(i, j):
    a, b = hl(i, j); return a if rng.random() < PG[a, b] else b


confs = standings.conference.values
for _ in range(N):
    champs = []
    for cname in ('East', 'West'):
        idx = np.where(confs == cname)[0]
        o = idx[np.argsort(-wins[idx])]
        s7 = game(o[6], o[7]); l78 = o[7] if s7 == o[6] else o[6]
        s8 = game(l78, game(o[8], o[9]))
        seeds = list(o[:6]) + [s7, s8]
        for t in seeds: counts['playoffs'][t] += 1
        r1 = [series(seeds[a], seeds[b]) for a, b in ((0, 7), (3, 4), (2, 5), (1, 6))]
        for t in r1: counts['conf_semis'][t] += 1
        r2 = [series(r1[0], r1[1]), series(r1[2], r1[3])]
        for t in r2: counts['conf_finals'][t] += 1
        cf = series(r2[0], r2[1]); counts['finals'][cf] += 1; champs.append(cf)
    counts['title'][series(champs[0], champs[1])] += 1
for c, v in counts.items():
    standings[c] = (v / N * 100).round(1)
abbr = {n: a for (y, a), n in P.abbr2name.items() if y == YR}
standings['team'] = standings.team_name.map(abbr)
standings['wins'] = (standings.win_pct * standings.games).round().astype(int)
standings['losses'] = standings.games - standings.wins
standings['through'] = g.dt.max().strftime('%Y-%m-%d')
standings = standings.sort_values('title', ascending=False)
standings.round({'win_pct': 3, 'margin': 1, 'strength': 3}).to_csv(f'{P.R2}/fnet_odds_2027_today.csv', index=False)
print(standings.round(3).to_string())
