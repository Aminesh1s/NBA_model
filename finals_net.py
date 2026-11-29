"""Finals network: who wins the title, predicted once the regular season is over.

Per playoff team, three kinds of input:
  1. players  the end-of-season roster (after trades) as a set, each player with
              his season stats, awards and earlier playoff record (playoff_net.roster)
  2. team     season box-score stats (z-scored within the season), record, margin, and
              opponent-adjusted ratings (overall, offense, defense) for the whole season
              and weighted toward the last weeks (30-day half-life), plus the trend between them
  3. season   the team's regular season game by game, in order: margin, opponent's
              strength, home/away, rest days, back-to-back, point in the season.
              A GRU reads it, so form, slumps and late-season surges count.

Output: one playoff strength f per team. Game model sigmoid(f_A - f_B +/- h), home edge
fixed at the real 60%. Trained on every series' exact score AND on the champion itself:
the title probability comes from walking each season's real bracket (differentiable), so
the loss also rewards putting weight on the eventual champion.

  python finals_net.py cv <variant>   (ratings | ratings_players | finals | finals_series)
  python finals_net.py report         -> results2/fnet_*.csv
"""
import os, sys
import numpy as np
import pandas as pd
import torch, torch.nn as nn
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge

B = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, B)
import playoff_net as P

R2 = P.R2
G_DIR = f'{B}/data/games'
SEQ = 84
HALF_LIFE = 30.0
torch.set_num_threads(int(os.environ.get('THREADS', 4)))

# ------------------------------------------------------------------ games -> across-season features
TEAM_STATS = ['field_goal_percentage', 'three_point_percentage', 'free_throw_percentage', 'offensive_rebounds_per_game',
              'defensive_rebounds_per_game', 'assists_per_game', 'steals_per_game', 'blocks_per_game',
              'turnovers_per_game', 'personal_fouls_per_game', 'points_per_game', 'points_allowed_per_game']
tmz = P.tm.copy()
for c in TEAM_STATS:
    g = tmz.groupby('yr')[c]
    tmz[c] = ((tmz[c] - g.transform('mean')) / g.transform('std').replace(0, 1)).fillna(0).clip(-4, 4)
TZ = tmz.set_index(['yr', 'team_name'])[TEAM_STATS]


def load_games(yr):
    g = pd.read_csv(f'{G_DIR}/{yr}.csv').dropna(subset=['h_pts', 'v_pts'])
    g['dt'] = pd.to_datetime(g.date, format='%a, %b %d, %Y', errors='coerce')
    g = g.dropna(subset=['dt']).sort_values('dt', kind='stable').reset_index(drop=True)
    if 'notes' in g:
        cup = g.index[g.notes.astype(str).str.contains('In-Season Tournament|NBA Cup')]
        if len(cup) >= 67:                     # the Cup final does not count in the regular season
            g = g.drop(index=cup[-1]).reset_index(drop=True)
    g['home_t'] = [P.abbr2name.get((yr, a), n) for a, n in zip(g.h_abbr, g.home)]
    g['vis_t'] = [P.abbr2name.get((yr, a), n) for a, n in zip(g.v_abbr, g.visitor)]
    # regular season = each team's first G games (G from the season table; this season: all so far)
    cnt = {}
    reg = []
    for h, v in zip(g.home_t, g.vis_t):
        ch, cv = cnt.get(h, 0), cnt.get(v, 0)
        gh, gv = P.tgames.get((yr, h), 999), P.tgames.get((yr, v), 999)
        ok = ch < gh and cv < gv
        reg.append(ok)
        if ok: cnt[h] = ch + 1; cnt[v] = cv + 1
    g['reg'] = reg
    return g[g.reg].reset_index(drop=True)


def ratings(g, w):
    """Opponent-adjusted ratings from weighted ridge: margin, and points split into offense/defense."""
    teams = sorted(set(g.home_t) | set(g.vis_t)); ix = {t: i for i, t in enumerate(teams)}; n = len(teams)
    X = np.zeros((len(g), n))
    X[np.arange(len(g)), g.home_t.map(ix)] = 1; X[np.arange(len(g)), g.vis_t.map(ix)] = -1
    r = Ridge(alpha=2.0).fit(X, (g.h_pts - g.v_pts).values, sample_weight=w)
    net = dict(zip(teams, r.coef_ - r.coef_.mean()))
    # points scored by each side: pts = mu + off(team) - def(opponent) (+ home)
    rows = len(g)
    Xo = np.zeros((2 * rows, 2 * n + 1)); y = np.concatenate([g.h_pts.values, g.v_pts.values])
    hi, vi = g.home_t.map(ix).values, g.vis_t.map(ix).values
    Xo[np.arange(rows), hi] = 1; Xo[np.arange(rows), n + vi] = -1; Xo[np.arange(rows), 2 * n] = 1
    Xo[rows + np.arange(rows), vi] = 1; Xo[rows + np.arange(rows), n + hi] = -1
    ro = Ridge(alpha=2.0).fit(Xo, y, sample_weight=np.concatenate([w, w]))
    off = dict(zip(teams, ro.coef_[:n] - ro.coef_[:n].mean())); de = dict(zip(teams, ro.coef_[n:2 * n] - ro.coef_[n:2 * n].mean()))
    return net, off, de


FEAT_CACHE = {}


def season_feats(yr):
    """team -> (vector of across-season ratings, game-by-game sequence)."""
    if yr in FEAT_CACHE: return FEAT_CACHE[yr]
    g = load_games(yr)
    last = g.dt.max()
    w_full = np.ones(len(g))
    w_late = 0.5 ** ((last - g.dt).dt.days.values / HALF_LIFE)
    nf, of, df = ratings(g, w_full)
    nl, ol, dl = ratings(g, w_late)
    out = {}
    for t in nf:
        gg = g[(g.home_t == t) | (g.vis_t == t)]
        home = (gg.home_t == t).values
        marg = np.where(home, gg.h_pts - gg.v_pts, gg.v_pts - gg.h_pts)
        opp = np.where(home, gg.vis_t, gg.home_t)
        rest = np.r_[3, np.diff(gg.dt.values).astype('timedelta64[D]').astype(int)]
        seq = np.stack([np.clip(marg / 12, -3, 3), [nf[o] / 5 for o in opp], np.where(home, 1.0, -1.0),
                        np.minimum(rest, 4) / 4, (rest <= 1).astype(float), np.arange(len(gg)) / 82], 1)
        last20 = marg[-20:].mean() if len(marg) else 0.0
        vec = np.array([nf[t] / 5, of[t] / 5, df[t] / 5, nl[t] / 5, ol[t] / 5, dl[t] / 5, (nl[t] - nf[t]) / 3,
                        last20 / 8, marg.mean() / 5 if len(marg) else 0.0])
        out[t] = (vec.astype(np.float32), seq.astype(np.float32)[-SEQ:])
    FEAT_CACHE[yr] = out
    return out


CS = pd.read_csv(f'{B}/results/cv_same.csv').set_index(['season', 'team_name']).pred_mov.to_dict()


def team_vector(yr, t):
    sf = season_feats(yr).get(t)
    vec = sf[0] if sf else np.zeros(9, np.float32)
    wp = P.rec.get((yr, t), 0.5)
    tz = TZ.loc[(yr, t)].values if (yr, t) in TZ.index else np.zeros(len(TEAM_STATS))
    m = P.mov.get((yr, t), 0)
    core = [m / 5, (wp - 0.5) / 0.15, CS.get((yr, t), m) / 5]          # margin, record, same-season network
    return np.concatenate([core, vec, tz]).astype(np.float32)


NCORE = 3


def build(keys):
    """Tensors for a list of (yr, team)."""
    Xs, Ws, Fs, Ss = [], [], [], []
    for yr, t in keys:
        x, w = P.roster(yr, t, 'now')
        Xs.append(x); Ws.append(w); Fs.append(team_vector(yr, t))
        sf = season_feats(yr).get(t)
        Ss.append(sf[1] if sf else np.zeros((0, 6), np.float32))
    nf = max(x.shape[1] for x in Xs)
    n = len(keys)
    X = np.zeros((n, P.MAXP, nf), np.float32); M = np.zeros((n, P.MAXP), np.float32); W = np.zeros_like(M)
    S = np.zeros((n, SEQ, 6), np.float32); L = np.zeros(n, np.int64)
    for i, (x, w, s) in enumerate(zip(Xs, Ws, Ss)):
        k = len(x); X[i, :k] = x; M[i, :k] = 1; W[i, :k] = w
        L[i] = max(1, len(s)); S[i, :len(s)] = s
    return X, M, W, np.stack(Fs), S, L


# ------------------------------------------------------------------ brackets as tensors
KEYS = sorted({(yr, t) for yr in P.YEARS for nd in P.BR[yr] for t in (nd['winner'], nd['loser'])})
KIX = {k: i for i, k in enumerate(KEYS)}


def a_is_hi(yr, a, b):
    ra, rb = P.rec.get((yr, a), .5), P.rec.get((yr, b), .5)
    return ra > rb or (ra == rb and P.mov.get((yr, a), 0) >= P.mov.get((yr, b), 0))


SEASON = {}
for yr in P.YEARS:
    teams = sorted({t for nd in P.BR[yr] for t in (nd['winner'], nd['loser'])})
    loc = {t: i for i, t in enumerate(teams)}
    n = len(teams)
    gi = torch.tensor([KIX[(yr, t)] for t in teams])
    hi = torch.tensor([[1.0 if a_is_hi(yr, a, b) else 0.0 for b in teams] for a in teams])
    nodes = [([(s[0], loc[s[1]] if s[0] == 'team' else s[1]) for s in nd['slots']], nd['need'],
              loc[nd['winner']], loc[nd['loser']], nd['lost']) for nd in P.BR[yr]]
    SEASON[yr] = {'teams': teams, 'gi': gi, 'hi': hi, 'nodes': nodes, 'needs': sorted({nd[1] for nd in nodes}),
                  'champ': loc[P.BR[yr][-1]['winner']]}


# all ordered pairs of every season, grouped by series length, so one call computes them all
PAIRS = {}
for need in (2, 3, 4):
    I, J, HI, off = [], [], [], {}
    for yr in P.YEARS:
        s = SEASON[yr]
        if need not in s['needs']: continue
        n = len(s['teams']); start = len(I)
        for a in range(n):
            for b in range(n):
                I.append(int(s['gi'][a])); J.append(int(s['gi'][b])); HI.append(float(s['hi'][a, b]))
        off[yr] = (start, n)
    PAIRS[need] = (torch.tensor(I), torch.tensor(J), torch.tensor(HI), off)

# every real series: global index of higher / lower seed, need, did the higher seed win, games of the loser
SER = []
for yr in P.YEARS:
    for nd in P.BR[yr]:
        a, b = nd['winner'], nd['loser']
        hw = a_is_hi(yr, a, b)
        hi_, lo_ = (a, b) if hw else (b, a)
        SER.append((KIX[(yr, hi_)], KIX[(yr, lo_)], nd['need'], int(hw), nd['lost'], yr))
SER = np.array(SER)


def pair_mats(f):
    out = {}
    for need, (I, J, HI, off) in PAIRS.items():
        d = f[I] - f[J]
        dh = torch.where(HI > 0, d, -d)
        sc = P.score_probs(torch.sigmoid(dh + P.H), torch.sigmoid(dh - P.H), need)
        p_hi = sc[:, 0].sum(1)
        p = torch.where(HI > 0, p_hi, 1 - p_hi)
        for yr, (st, n) in off.items():
            out[(yr, need)] = p[st:st + n * n].reshape(n, n)
    return out


def series_ll(f):
    ll = torch.zeros(len(SER))
    for need in (2, 3, 4):
        m = SER[:, 2] == need
        if not m.any(): continue
        s = torch.as_tensor(SER[m])
        d = f[s[:, 0]] - f[s[:, 1]]
        sc = P.score_probs(torch.sigmoid(d + P.H), torch.sigmoid(d - P.H), need)
        ll[torch.as_tensor(np.where(m)[0])] = torch.log(sc[torch.arange(len(s)), 1 - s[:, 3], s[:, 4]].clamp_min(1e-7))
    return ll


EYE = {yr: torch.eye(len(SEASON[yr]['teams'])) for yr in P.YEARS}


def bracket(PM, yr):
    s = SEASON[yr]
    dists = []
    for slots, need, w, l, lost in s['nodes']:
        u, v = [(EYE[yr][i] if k == 'team' else dists[i]) for k, i in slots]
        Pn = PM[(yr, need)]
        dists.append(u * (Pn @ v) + v * (Pn @ u))
    return dists


# ------------------------------------------------------------------ the network
class FinalsNet(nn.Module):
    def __init__(self, nf, nt, d=32, players=True, season=True, deep=True, extra='all'):
        super().__init__()
        em = torch.ones(nt - NCORE)
        if extra == 'none': em[:] = 0
        if extra == 'form':                       # late-season ratings (overall, offense, defense), trend, last 20 games
            em[:] = 0; em[[3, 4, 5, 6, 7]] = 1
        self.register_buffer('emask', em)
        self.players, self.season, self.deep = players, season, deep
        self.team = nn.Linear(NCORE, 1)                    # margin, record, same-season network
        self.extra = nn.Linear(nt - NCORE, 1, bias=False)  # across-season ratings + box stats, heavily shrunk
        nn.init.zeros_(self.extra.weight)
        if players:
            self.enc = nn.Sequential(nn.Linear(nf, d), nn.GELU(), nn.Dropout(0.2), nn.Linear(d, d), nn.GELU()) if deep else nn.Linear(nf, d)
            self.att = nn.Linear(d, 1)
            self.wt = nn.Parameter(torch.tensor(2.0))
            self.phead = nn.Sequential(nn.Linear(2 * d, d), nn.GELU(), nn.Linear(d, 1)) if deep else nn.Linear(2 * d, 1)
        if season:
            self.gru = nn.GRU(6, d, batch_first=True)
            self.tatt = nn.Linear(d + 1, 1)
            self.shead = nn.Sequential(nn.Linear(2 * d + nt, d), nn.GELU(), nn.Dropout(0.2), nn.Linear(d, 1))

    def forward(self, X, M, W, F, S, L):
        f = self.team(F[:, :NCORE]).squeeze(-1) + self.extra(F[:, NCORE:] * self.emask).squeeze(-1)
        if self.players:
            e = self.enc(X)
            lw = (torch.log(W.clamp_min(1e-3)) * self.wt + self.att(e).squeeze(-1)).masked_fill(M == 0, -1e9)
            a = torch.softmax(lw, 1).unsqueeze(-1)
            mw = (W * M / (W * M).sum(1, keepdim=True).clamp_min(1e-6)).unsqueeze(-1)
            f = f + self.phead(torch.cat([(a * e).sum(1), (mw * e).sum(1)], -1)).squeeze(-1)
        if self.season:
            h, _ = self.gru(S)                                         # (n, SEQ, d), sequences left-aligned
            idx = torch.arange(S.shape[1])[None, :]
            valid = idx < L[:, None]
            tpos = S[:, :, 5:6]
            al = self.tatt(torch.cat([h, tpos], -1)).squeeze(-1).masked_fill(~valid, -1e9)
            pooled = (torch.softmax(al, 1).unsqueeze(-1) * h).sum(1)
            lasth = h[torch.arange(len(L)), L - 1]
            f = f + self.shead(torch.cat([pooled, lasth, F], -1)).squeeze(-1)
        return f


YR_OF_SER = torch.as_tensor(SER[:, 5])


def total_loss(f, years, title_w):
    ll = series_ll(f)
    m = torch.as_tensor(np.isin(SER[:, 5], years))
    series = -ll[m].mean()
    if title_w == 0:
        return series, series, torch.tensor(0.0)
    PM = pair_mats(f)
    tl = torch.stack([torch.log(bracket(PM, yr)[-1][SEASON[yr]['champ']].clamp_min(1e-7)) for yr in years])
    title = -tl.mean()
    return series + title_w * title, series, title


def fit(T, train, val, kind, seed, title_w):
    torch.manual_seed(seed); np.random.seed(seed)
    X, M, W, F, S, L = T
    cfg = {'core': dict(players=False, season=False, deep=False, extra='none'),
           'ratings': dict(players=False, season=False, deep=False),
           'ratings+players': dict(players=True, season=False, deep=False),
           'form+players': dict(players=True, season=False, deep=False, extra='form'),
           'finals': dict(players=True, season=True, deep=True)}[kind]
    net = FinalsNet(X.shape[2], F.shape[1], **cfg)
    ex = [p for n_, p in net.named_parameters() if n_.startswith('extra.')]
    rest = [p for n_, p in net.named_parameters() if not n_.startswith('extra.')]
    opt = torch.optim.AdamW([{'params': rest, 'weight_decay': 3e-2 if cfg['deep'] else 1e-2},
                             {'params': ex, 'weight_decay': 0.3}], lr=3e-3)
    best, bstate, bad = 1e9, None, 0
    for ep in range(300):
        net.train()
        Xa = X + 0.05 * torch.randn_like(X) if cfg['players'] else X
        Sa = S + 0.03 * torch.randn_like(S) if cfg['season'] else S
        loss, _, _ = total_loss(net(Xa, M, W, F, Sa, L), train, title_w)
        opt.zero_grad(); loss.backward(); opt.step()
        if ep % 5 == 4:
            net.eval()
            with torch.no_grad():
                v = total_loss(net(X, M, W, F, S, L), val, title_w)[0].item()
            if v < best - 1e-4: best, bstate, bad = v, {k: t.clone() for k, t in net.state_dict().items()}, 0
            else:
                bad += 1
                if bad >= 10: break
    net.load_state_dict(bstate); net.eval()
    return net


def predict(nets, T):
    with torch.no_grad():
        return torch.stack([n(*T) for n in nets]).mean(0)


def evaluate(name, f):
    """f: tensor of strengths for KEYS (out of sample)."""
    ps, champ_p, hits, fin_ok, rhos, rows = [], [], 0, [], [], []
    with torch.no_grad():
        PM = pair_mats(f)
        for yr in P.YEARS:
            s = SEASON[yr]
            dists = bracket(PM, yr)
            for (slots, need, w, l, lost) in s['nodes']:
                ps.append(float(PM[(yr, need)][w, l]))
            fin_ok.append(ps[-1])
            title = dists[-1].numpy()
            ch = s['champ']; pick = int(title.argmax())
            hits += pick == ch; champ_p.append(title[ch])
            exp_w = sum(d.numpy() for d in dists)
            act = np.zeros(len(title))
            for (slots, need, w, l, lost) in s['nodes']: act[w] += 1
            rhos.append(spearmanr(exp_w, act).statistic)
            order = np.argsort(-title)
            rows.append({'season_end': yr, 'season': f'{yr-1}-{str(yr)[2:]}', 'champion': s['teams'][ch],
                         'runner_up': P.BR[yr][-1]['loser'], 'pick': s['teams'][pick], 'pick_prob': round(title[pick] * 100, 1),
                         'champion_prob': round(title[ch] * 100, 1), 'champion_pick_rank': int(np.where(order == ch)[0][0]) + 1,
                         'correct': 'Yes' if pick == ch else 'No',
                         'second': s['teams'][order[1]], 'second_prob': round(title[order[1]] * 100, 1)})
    ps = np.array(ps); fin = np.array(fin_ok); cp = np.array(champ_p)
    acc = np.mean(np.where(np.isclose(ps, 0.5), 0.5, ps > 0.5))
    return {'model': name, 'series_correct': round(acc * 100, 1), 'series_logloss': round(float(-np.log(np.clip(ps, 1e-6, 1)).mean()), 3),
            'finals_correct': round(float(np.mean(np.where(np.isclose(fin, .5), .5, fin > .5))) * 100, 1),
            'champion_hits': int(hits), 'seasons': len(P.YEARS), 'avg_prob_on_champion': round(float(cp.mean()) * 100, 1),
            'title_logloss': round(float(-np.log(np.clip(cp, 1e-6, 1)).mean()), 3),
            'playoff_rank_corr': round(float(np.nanmean(rhos)), 3)}, pd.DataFrame(rows), -np.log(np.clip(cp, 1e-6, 1))


def cv(kind, title_w, seeds=5):
    T = tuple(map(torch.as_tensor, build(KEYS)))
    f = torch.zeros(len(KEYS))
    for k in range(10):
        test = [y for y in P.YEARS if (y - P.FIRST) % 10 == k]
        rest = [y for y in P.YEARS if y not in test]
        nets = []
        for sd in range(seeds):
            val = [y for y in rest if (y + sd) % 7 == 0]
            nets.append(fit(T, [y for y in rest if y not in val], val, kind, 100 * k + sd, title_w))
        fk = predict(nets, T)
        m = torch.tensor([key[0] in test for key in KEYS])
        f[m] = fk[m]
        print(kind, 'fold', k, flush=True)
    return f


VARIANTS = {'core': ('Margin + record + same-season network (linear)', 'core', 0.2),
            'ratings': ('Season ratings (linear)', 'ratings', 0.2),
            'ratings_series': ('Season ratings, series loss only', 'ratings', 0.0),
            'ratings_players': ('Season ratings + players (linear)', 'ratings+players', 0.2),
            'ratings_players_series': ('Season ratings + players, series loss only', 'ratings+players', 0.0),
            'form_players': ('Late-season form + players (linear)', 'form+players', 0.2),
            'finals': ('Finals network', 'finals', 0.2),
            'finals_series': ('Finals network, series loss only', 'finals', 0.0)}


def report():
    import playoff_compare as PC
    cm = PC.cached_models()
    res, seas, tl, store = [], {}, {}, {}
    for name in ('Playoff ensemble (playoff time)', 'Margin + record only (playoff time)'):
        f = torch.tensor([float(cm[name][0][k]) for k in KEYS])
        label = 'Playoff model (playoff time)' if name.startswith('Playoff') else name
        r, s, t = evaluate(label, f); res.append(r); seas[label] = s; tl[label] = t
    for v, (name, kind, tw) in VARIANTS.items():
        f = torch.as_tensor(pd.read_pickle(f'{R2}/fnet_cv_{v}.pkl'))
        store[name] = f
        r, s, t = evaluate(name, f); res.append(r); seas[name] = s; tl[name] = t
    ref = torch.tensor([float(cm['Playoff ensemble (playoff time)'][0][k]) for k in KEYS])
    for ename, parts in (('Finals ensemble', [store['Finals network'], store['Late-season form + players (linear)'], store['Season ratings + players (linear)']]),
                         ('Finals ensemble + playoff model', [store['Finals network'], store['Late-season form + players (linear)'], store['Season ratings + players (linear)'], ref])):
        ens = torch.stack(parts).mean(0)
        store[ename] = ens
        r, s, t = evaluate(ename, ens); res.append(r); seas[ename] = s; tl[ename] = t
    out = pd.DataFrame(res)
    base = tl['Playoff model (playoff time)']
    out['title_ll_vs_playoff_model'] = [round(float((tl[m] - base).mean()), 3) for m in out.model]
    out['se'] = [round(float((tl[m] - base).std(ddof=1) / np.sqrt(len(base))), 3) for m in out.model]
    out.to_csv(f'{R2}/fnet_backtest.csv', index=False)
    for k, s in seas.items():
        s.to_csv(f"{R2}/fnet_seasons_{k.replace(' ', '_').replace(',', '').replace('(', '').replace(')', '').replace('+', 'plus')}.csv", index=False)
    pd.to_pickle({k: v.numpy() for k, v in store.items()} | {'keys': KEYS}, f'{R2}/fnet_strengths.pkl')
    print(out.to_string())


if __name__ == '__main__':
    import time
    t0 = time.time()
    if sys.argv[1] == 'cv':
        name, kind, tw = VARIANTS[sys.argv[2]]
        f = cv(kind, tw, seeds=int(os.environ.get('SEEDS', 4)))
        pd.to_pickle(f.numpy(), f'{R2}/fnet_cv_{sys.argv[2]}.pkl')
        r, _, _ = evaluate(name, f); print(r)
    else:
        report()
    print('minutes', round((time.time() - t0) / 60, 1))
