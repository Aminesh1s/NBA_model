"""Playoff network: trained on playoff results, not regular-season wins.

Each playoff team is the set of players on its roster at the end of the season
(traded players count only for the team they finished with), weighted by
expected playoff minutes. Per player: season stats, awards (this season's, no
Finals MVP) and career pedigree, plus playoff experience: career playoff
minutes, games and minutes-weighted playoff BPM / VORP before this season.

A set network turns that roster plus team features (regular-season margin and
record) into one playoff strength f. Game model: P(team A wins a game) =
sigmoid(f_A - f_B +/- h), with h fixed at the real home edge (60% for equal teams). It is fitted by maximising the probability of each
real series' exact score (4-1, 4-3 ...), walking the real home-court pattern.

Two views:
  now       known when the playoffs start: this season's stats and record
  preseason known before the season: players' previous-season stats and the
            Network 4 forecast margin (used for 2026-27 odds)

Evaluation: 10 season folds, each season predicted by models that never saw it.

  python playoff_net.py           -> results2/pnet_*.csv
"""
import os, sys
import numpy as np
import pandas as pd
import torch, torch.nn as nn
from scipy.stats import spearmanr

B = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, B)
from players2 import load_players, AWARD_COLS

OLD = os.path.join(os.path.dirname(B), 'nba_ranking_predictor', 'data')
R2 = f'{B}/results2'
torch.set_num_threads(int(os.environ.get('THREADS', 4)))
MAXP = 13
H = float(np.log(0.6 / 0.4))   # home court: 60% of games between equal teams, fixed so record cannot leak in
FIRST, LAST = 1978, 2026

# ------------------------------------------------------------------ series + brackets
ser = pd.read_csv(f'{OLD}/playoff_series.csv')
ser['yr'] = ser.season.str[:4].astype(int) + 1
ser = ser[(ser.yr >= FIRST) & (ser.yr <= LAST)].sort_values(['yr', 'series_order']).reset_index(drop=True)
tm = pd.read_csv(f'{B}/data/team_stats.csv'); tm['yr'] = tm.season.str[:4].astype(int) + 1
tm['mov'] = tm.points_per_game - tm.points_allowed_per_game
rec = tm.set_index(['yr', 'team_name'])['win_percentage'].to_dict()
mov = tm.set_index(['yr', 'team_name'])['mov'].to_dict()
tgames = tm.set_index(['yr', 'team_name'])['games_played'].to_dict()


def brackets():
    out = {}
    for yr, g in ser.groupby('yr'):
        nodes, won_by = [], {}
        for _, r in g.iterrows():
            slots = [('node', won_by[t]) if t in won_by else ('team', t) for t in (r.winner, r.loser)]
            nodes.append({'slots': slots, 'winner': r.winner, 'loser': r.loser, 'need': int(r.wins_winner),
                          'lost': int(r.wins_loser), 'round': r.round_name})
            won_by[r.winner] = len(nodes) - 1
        out[yr] = nodes
    return out


BR = brackets()
YEARS = sorted(BR)

# ------------------------------------------------------------------ players
tot = load_players()
allp = pd.read_pickle(f'{B}/data/players_all.pkl')
tmap = pd.read_csv(f'{B}/data/team_map.csv')
tmap = pd.concat([tmap, tmap[tmap.yr == 2026].assign(yr=2027)])
abbr2name = tmap.set_index(['yr', 'team']).team_name.to_dict()

st = allp[~allp.is_total].copy()
st['ord'] = np.arange(len(st))
st = st.sort_values('ord')
g_all = st.groupby(['player_id', 'season'])['G'].transform('sum')
last = st.groupby(['player_id', 'season']).tail(1).copy()
last['G_other'] = g_all.loc[last.index] - last.G
last['traded_in'] = (last.G_other > 0).astype(float)
last['team_name'] = [abbr2name.get((y, t)) for y, t in zip(last.season, last.Team)]
team_g = last.groupby(['season', 'team_name']).G.transform('max')
tg = np.array([tgames.get((y, t), np.nan) for y, t in zip(last.season, last.team_name)])
tg = np.where(np.isnan(tg), team_g, tg)
last['avail'] = np.clip(last.G / np.maximum(1, tg - last.G_other), 0, 1)
last['exp_min'] = last.MP * last.avail                         # expected minutes a game, end of season

# playoff experience before each season
pp = pd.read_csv(f'{OLD}/playoff_player_stats.csv')
pp['yr'] = pp.season.str[:4].astype(int) + 1
pp['mins'] = pp.total_minutes.fillna(pp.minutes_per_game * pp.games_played).fillna(0)
pp['bpm_m'] = pp.bpm.fillna(0) * pp.mins; pp['ws'] = pp.win_shares
pp = pp.groupby(['player_name', 'yr'])[['mins', 'games_played', 'bpm_m', 'vorp', 'ws']].sum().reset_index().sort_values(['player_name', 'yr'])
for c in ['mins', 'games_played', 'bpm_m', 'vorp', 'ws']:
    pp[f'cum_{c}'] = pp.groupby('player_name')[c].cumsum()
pexp = {}
for name, g in pp.groupby('player_name'):
    pexp[name] = g[['yr', 'cum_mins', 'cum_games_played', 'cum_bpm_m', 'cum_vorp', 'cum_ws', 'mins', 'bpm_m']].values


def playoff_before(name, yr):
    """Career playoff totals from seasons before yr, plus last postseason's."""
    a = pexp.get(name)
    z = np.zeros(7)
    if a is None: return z
    a = a[a[:, 0] < yr]
    if not len(a): return z
    c = a[-1]
    prev = a[-1] if a[-1, 0] == yr - 1 else None
    return np.array([np.log1p(c[1]) / 7, np.log1p(c[2]) / 4, c[3] / max(c[1], 200) / 4, c[4] / 10, c[5] / 10,
                     np.log1p(prev[6]) / 7 if prev is not None else 0, prev[7] / max(prev[6], 100) / 4 if prev is not None else 0])


ZC = [c for c in tot.columns if c.startswith('z_')]
AW_NOW = [c for c in AWARD_COLS if c != 'aw_fmvp']
tot['fmvp_before'] = tot.groupby('player_id')['aw_fmvp'].cumsum() - tot['aw_fmvp']
T = tot.set_index(['player_id', 'season'])


def player_vec(pid, name, yr, view):
    """Feature vector for one player before yr's playoffs (now) or before yr's season (preseason)."""
    s = yr if view == 'now' else yr - 1
    have = (pid, s) in T.index
    r = T.loc[(pid, s)] if have else None
    if isinstance(r, pd.DataFrame): r = r.iloc[0]
    z = r[ZC].fillna(0).values.astype(float) if have else np.zeros(len(ZC))
    lm = (r.logMP - 6.5) / 1.2 if have else -2.0
    age = ((r.Age if have else 22) + (0 if view == 'now' else 1) - 27) / 4
    expn = (r.exp if have else 0) / 5
    aw = r[AW_NOW].values.astype(float) if have else np.zeros(len(AW_NOW))
    car = [np.log1p(r.career_awards_before + (r.award_score - r.aw_fmvp if view == 'now' else r.award_score)) if have else 0,
           (r.career_allstar_before / 3) if have else 0, (r.fmvp_before + (0 if view == 'now' else r.aw_fmvp)) / 3 if have else 0]
    po = playoff_before(name, yr)
    return np.concatenate([z, [lm, age, age ** 2, expn, 0.0 if have else 1.0], aw, car, po])


def roster(yr, team, view):
    g = last[(last.season == yr) & (last.team_name == team)].sort_values('exp_min', ascending=False).head(MAXP)
    X = np.stack([player_vec(p, n, yr, view) for p, n in zip(g.player_id, g.Player)]) if len(g) else np.zeros((0, 1))
    w = (g.exp_min / 48).values
    extra = np.stack([g.traded_in.values, g.avail.values, w], 1) if len(g) else np.zeros((0, 3))
    return np.concatenate([X, extra], 1).astype(np.float32), w.astype(np.float32)


c4 = pd.read_csv(f'{R2}/cv_prior_net4.csv').set_index(['season', 'team_name']).pred_mov.to_dict()
cs = pd.read_csv(f'{B}/results/cv_same.csv').set_index(['season', 'team_name']).pred_mov.to_dict()


def team_feats(yr, team, view, fc=None):
    if view == 'now':
        m, wp = mov.get((yr, team), 0.0), rec.get((yr, team), 0.5)
        return np.array([m / 5, (wp - 0.5) / 0.15, cs.get((yr, team), m) / 5], np.float32)
    f = c4.get((yr, team), 0.0) if fc is None else fc
    return np.array([f / 5, f / 5 * 0.0, f / 5 * 0.0], np.float32)   # preseason: forecast margin only


def build(view):
    keys = sorted({(yr, t) for yr in YEARS for nd in BR[yr] for t in (nd['winner'], nd['loser'])})
    idx = {k: i for i, k in enumerate(keys)}
    Xs, Ws, Fs = [], [], []
    for yr, t in keys:
        x, w = roster(yr, t, view)
        Xs.append(x); Ws.append(w); Fs.append(team_feats(yr, t, view))
    nf = max(x.shape[1] for x in Xs)
    X = np.zeros((len(keys), MAXP, nf), np.float32); M = np.zeros((len(keys), MAXP), np.float32); W = np.zeros_like(M)
    for i, (x, w) in enumerate(zip(Xs, Ws)):
        n = len(x); X[i, :n] = x; M[i, :n] = 1; W[i, :n] = w
    # series rows: (hi index, lo index, need, hi_won, games won by loser, season)
    S = []
    for yr in YEARS:
        for nd in BR[yr]:
            a, b = nd['winner'], nd['loser']
            a_hi = rec.get((yr, a), .5) > rec.get((yr, b), .5) or (rec.get((yr, a), .5) == rec.get((yr, b), .5) and mov.get((yr, a), 0) >= mov.get((yr, b), 0))
            hi, lo = (a, b) if a_hi else (b, a)
            S.append((idx[(yr, hi)], idx[(yr, lo)], nd['need'], 1 if a_hi else 0, nd['lost'], yr))
    return keys, idx, X, M, W, np.stack(Fs), np.array(S)


# ------------------------------------------------------------------ series likelihood
PATTERN = {1: [1], 2: [1, 1, 0], 3: [1, 1, 0, 0, 1], 4: [1, 1, 0, 0, 1, 0, 1]}


def score_probs(ph, pa, need):
    """Distribution over final scores: returns (B, 2, need) = P(hi wins with lo on j), P(lo wins with hi on j)."""
    Bn = ph.shape[0]
    st = {(0, 0): torch.ones(Bn)}
    out = torch.zeros(Bn, 2, need)
    for g in PATTERN[need]:
        p = ph if g else pa
        nxt = {}
        for (a, b), q in st.items():
            for na, nb, pp in ((a + 1, b, p), (a, b + 1, 1 - p)):
                v = q * pp
                if na == need: out[:, 0, nb] = out[:, 0, nb] + v
                elif nb == need: out[:, 1, na] = out[:, 1, na] + v
                else: nxt[(na, nb)] = nxt.get((na, nb), 0) + v
        st = nxt
    return out


def series_nll(f, S, h):
    loss, n = 0.0, 0
    for need in (2, 3, 4):
        s = S[S[:, 2] == need]
        if not len(s): continue
        st = torch.as_tensor(s)
        d = f[st[:, 0]] - f[st[:, 1]]
        out = score_probs(torch.sigmoid(d + h), torch.sigmoid(d - h), need)
        p = out[torch.arange(len(s)), 1 - st[:, 3], st[:, 4]]
        loss = loss - torch.log(p.clamp_min(1e-7)).sum(); n += len(s)
    return loss / n


def p_hi_series(d, h, need):
    out = score_probs(torch.sigmoid(d + h), torch.sigmoid(d - h), need)
    return out[:, 0].sum(1)


# ------------------------------------------------------------------ models
class PlayoffNet(nn.Module):
    """Roster set -> playoff strength. Linear on team features + set network on players."""
    def __init__(self, nf, nt, d=32, use_players=True, deep=True):
        super().__init__()
        self.use_players, self.deep = use_players, deep
        self.team = nn.Linear(nt, 1)
        if use_players:
            self.enc = nn.Sequential(nn.Linear(nf, d), nn.GELU(), nn.Dropout(0.2), nn.Linear(d, d), nn.GELU()) if deep else nn.Linear(nf, d)
            self.att = nn.Linear(d, 1)
            self.wt = nn.Parameter(torch.tensor(2.0))                 # how strongly minutes set who matters
            self.head = nn.Sequential(nn.Linear(2 * d, d), nn.GELU(), nn.Linear(d, 1)) if deep else nn.Linear(2 * d, 1)
        self.register_buffer('h', torch.tensor(H))

    def forward(self, X, M, W, F):
        f = self.team(F).squeeze(-1)
        if self.use_players:
            e = self.enc(X)
            lw = torch.log(W.clamp_min(1e-3)) * self.wt + self.att(e).squeeze(-1)
            lw = lw.masked_fill(M == 0, -1e9)
            a = torch.softmax(lw, 1).unsqueeze(-1)
            mw = (W * M / (W * M).sum(1, keepdim=True).clamp_min(1e-6)).unsqueeze(-1)
            pooled = torch.cat([(a * e).sum(1), (mw * e).sum(1)], -1)
            f = f + self.head(pooled).squeeze(-1)
        return f


def fit_net(data, train_years, val_years, kind, seed):
    keys, idx, X, M, W, F, S = data
    torch.manual_seed(seed); np.random.seed(seed)
    net = PlayoffNet(X.shape[2], F.shape[1], use_players=kind != 'team', deep=kind == 'deep')
    opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=3e-2 if kind == 'deep' else 1e-2)
    Xt, Mt, Wt, Ft = map(torch.as_tensor, (X, M, W, F))
    tr, va = S[np.isin(S[:, 5], train_years)], S[np.isin(S[:, 5], val_years)]
    best, bstate, bad = 1e9, None, 0
    for ep in range(400):
        net.train()
        Xa = Xt + 0.05 * torch.randn_like(Xt) if kind != 'team' else Xt
        loss = series_nll(net(Xa, Mt, Wt, Ft), tr, net.h)
        opt.zero_grad(); loss.backward(); opt.step()
        if ep % 5 == 4:
            net.eval()
            with torch.no_grad():
                v = series_nll(net(Xt, Mt, Wt, Ft), va, net.h).item()
            if v < best - 1e-4: best, bstate, bad = v, {k: t.clone() for k, t in net.state_dict().items()}, 0
            else:
                bad += 1
                if bad >= 12: break
    net.load_state_dict(bstate)
    net.eval()
    return net


def strengths(nets, data):
    keys, idx, X, M, W, F, S = data
    Xt, Mt, Wt, Ft = map(torch.as_tensor, (X, M, W, F))
    with torch.no_grad():
        fs = torch.stack([n(Xt, Mt, Wt, Ft) for n in nets]).mean(0)
        h = torch.stack([n.h for n in nets]).mean()
    return fs.numpy(), float(h)


# ------------------------------------------------------------------ evaluation
def bracket_eval(yr, fdict, h):
    """Winner distribution at each node; P(actual winner) per series."""
    dists, ps = [], []
    def pwin(a, b, need):
        a_hi = rec.get((yr, a), .5) > rec.get((yr, b), .5) or (rec.get((yr, a), .5) == rec.get((yr, b), .5) and mov.get((yr, a), 0) >= mov.get((yr, b), 0))
        hi, lo = (a, b) if a_hi else (b, a)
        p = float(p_hi_series(torch.tensor([fdict[(yr, hi)] - fdict[(yr, lo)]]), h, need)[0])
        return p if a_hi else 1 - p
    for nd in BR[yr]:
        sd = [({sl[1]: 1.0} if sl[0] == 'team' else dists[sl[1]]) for sl in nd['slots']]
        d = {}
        for a, pa in sd[0].items():
            for b, pb in sd[1].items():
                q = pwin(a, b, nd['need'])
                d[a] = d.get(a, 0) + pa * pb * q; d[b] = d.get(b, 0) + pa * pb * (1 - q)
        dists.append(d)
        ps.append(pwin(nd['winner'], nd['loser'], nd['need']))
    return dists, ps


def evaluate(name, fdict, h_by_year):
    ps, champ_p, hits, rhos, rows = [], [], 0, [], []
    for yr in YEARS:
        dists, p = bracket_eval(yr, fdict, h_by_year[yr])
        ps += p
        title = dists[-1]; champ = BR[yr][-1]['winner']
        pick = max(title, key=title.get); hits += pick == champ; champ_p.append(title.get(champ, 0))
        # playoff ranking: expected series won vs actual series won
        teams = {t for nd in BR[yr] for t in (nd['winner'], nd['loser'])}
        exp_w = {t: 0.0 for t in teams}
        for d in dists:
            for t, q in d.items(): exp_w[t] += q
        act = {t: 0 for t in teams}
        for nd in BR[yr]: act[nd['winner']] += 1
        tl = sorted(teams)
        rhos.append(spearmanr([exp_w[t] for t in tl], [act[t] for t in tl]).statistic)
        rows.append({'season_end': yr, 'season': f'{yr-1}-{str(yr)[2:]}', 'champion': champ, 'runner_up': BR[yr][-1]['loser'],
                     'pick': pick, 'pick_prob': round(title[pick] * 100, 1), 'champion_prob': round(title.get(champ, 0) * 100, 1),
                     'champion_pick_rank': sorted(title, key=lambda t: -title[t]).index(champ) + 1,
                     'correct': 'Yes' if pick == champ else 'No'})
    ps = np.array(ps)
    acc = np.mean(np.where(np.isclose(ps, 0.5), 0.5, ps > 0.5))
    return {'model': name, 'series': len(ps), 'series_correct': round(acc * 100, 1),
            'series_logloss': round(float(-np.log(np.clip(ps, 1e-6, 1)).mean()), 3),
            'brier': round(float(((1 - ps) ** 2).mean()), 4),
            'champion_hits': int(hits), 'seasons': len(YEARS),
            'avg_prob_on_champion': round(float(np.mean(champ_p)) * 100, 1),
            'playoff_rank_corr': round(float(np.nanmean(rhos)), 3)}, pd.DataFrame(rows)


def cv(view, kind, seeds=5):
    data = build(view)
    keys = data[0]
    fd, hy = {}, {}
    for k in range(10):
        test = [y for y in YEARS if (y - FIRST) % 10 == k]
        rest = [y for y in YEARS if y not in test]
        nets = []
        for sd in range(seeds):
            val = [y for y in rest if (y + sd) % 7 == 0]
            nets.append(fit_net(data, [y for y in rest if y not in val], val, kind, 100 * k + sd))
        f, h = strengths(nets, data)
        for i, key in enumerate(keys):
            if key[0] in test: fd[key] = f[i]
        for y in test: hy[y] = h
    return fd, hy


if __name__ == '__main__':
    res, seas = [], {}
    # baseline: better record always wins (ties count half)
    ok = []
    for yr in YEARS:
        for nd in BR[yr]:
            a, b = rec.get((yr, nd['winner']), .5), rec.get((yr, nd['loser']), .5)
            ok.append(0.5 if a == b else float(a > b))
    res.append({'model': 'Better record always wins', 'series': len(ok), 'series_correct': round(np.mean(ok) * 100, 1)})
    for view in ('now', 'preseason'):
        for kind in ('team', 'linear', 'deep'):
            fd, hy = cv(view, kind)
            label = {'team': 'Margin + record only', 'linear': 'Linear playoff model', 'deep': 'Playoff network'}[kind]
            label += ' (playoff time)' if view == 'now' else ' (preseason)'
            r, s = evaluate(label, fd, hy)
            print(r, flush=True)
            res.append(r); seas[label] = s
            pd.to_pickle((fd, hy), f'{R2}/pnet_strength_{view}_{kind}.pkl')
    out = pd.DataFrame(res)
    out.to_csv(f'{R2}/pnet_backtest.csv', index=False)
    for k, s in seas.items():
        s.to_csv(f"{R2}/pnet_seasons_{k.replace(' ', '_').replace('(', '').replace(')', '').replace('+', 'plus')}.csv", index=False)
    print(out.to_string())
