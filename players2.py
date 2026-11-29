"""Player-level models that feed the team network.

1. Awards encoding    MVP=4, Finals MVP=3, All-NBA 1st=3 ... (see AWARD_POINTS)
2. Star network       player season t: all stats + encoded awards -> projected
                      season t+1 value (VORP, BPM, WS/48, minutes)
3. Roster-change      "single player change" experiment: how a team's record,
   (transition) model offense and defense move when one key player arrives or
                      leaves; plus a ridge regression of every team's season-to-
                      season change on its players' minutes changes, which gives
                      each player a transition-impact rating.
"""
import os, re
import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch, torch.nn as nn
from sklearn.linear_model import Ridge

D = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data')
torch.set_num_threads(int(os.environ.get('THREADS', 2)))

# ---------------------------------------------------------------- awards
AWARD_COLS = ['aw_mvp', 'aw_fmvp', 'aw_allnba', 'aw_dpoy', 'aw_alldef', 'aw_allstar',
              'aw_roy', 'aw_6moy', 'aw_mip', 'aw_cpoy']


def mvp_points(rank):
    if rank == 1: return 4.0                       # MVP
    return {2: 2.5, 3: 2.0, 4: 1.75, 5: 1.5}.get(rank, 1.0 if rank <= 10 else 0.5)


def encode_awards(text, fmvp):
    a = dict.fromkeys(AWARD_COLS, 0.0)
    a['aw_fmvp'] = 3.0 if fmvp else 0.0           # Finals MVP
    for tok in str(text or '').split(','):
        tok = tok.strip()
        m = re.match(r'([A-Z0-9]+)-(\d+)$', tok)
        name, rk = (m.group(1), int(m.group(2))) if m else (tok, None)
        if name == 'MVP': a['aw_mvp'] = mvp_points(rk)
        elif tok == 'NBA1': a['aw_allnba'] = 3.0
        elif tok == 'NBA2': a['aw_allnba'] = 2.0
        elif tok == 'NBA3': a['aw_allnba'] = 1.5
        elif name == 'DPOY': a['aw_dpoy'] = 2.5 if rk == 1 else (1.0 if rk <= 3 else 0.5)
        elif tok == 'DEF1': a['aw_alldef'] = 1.5
        elif tok == 'DEF2': a['aw_alldef'] = 1.0
        elif tok == 'AS': a['aw_allstar'] = 1.0
        elif name == 'ROY': a['aw_roy'] = 1.0 if rk == 1 else 0.3
        elif name == '6MOY': a['aw_6moy'] = 1.0 if rk == 1 else 0.3
        elif name == 'MIP': a['aw_mip'] = 0.5 if rk == 1 else 0.2
        elif name == 'CPOY': a['aw_cpoy'] = 0.5 if rk == 1 else 0.2
    return a


def load_players():
    """Season-total player rows with z-stats + encoded awards + career pedigree."""
    df = pd.read_pickle(f'{D}/players_all.pkl')
    aw = []
    for yr in sorted(df.season.unique()):
        ad = pd.read_csv(f'{D}/raw/{yr}_advanced.csv', usecols=lambda c: c in ('player_id', 'Awards'))
        if 'Awards' not in ad: ad['Awards'] = ''
        ad = ad.groupby('player_id')['Awards'].apply(lambda s: ','.join(x for x in s.dropna().astype(str) if x)).reset_index()
        ad['season'] = yr
        aw.append(ad)
    aw = pd.concat(aw)
    fm = pd.read_csv(f'{D}/finals_mvp.csv')
    fset = set(zip(fm.player_id, fm.season))
    enc = pd.DataFrame([encode_awards(t, (p, s) in fset) for p, s, t in zip(aw.player_id, aw.season, aw.Awards)])
    aw = pd.concat([aw.reset_index(drop=True), enc], axis=1)
    tot = df[df.season_total].copy()
    tot = tot.merge(aw.drop(columns='Awards'), on=['player_id', 'season'], how='left')
    tot[AWARD_COLS] = tot[AWARD_COLS].fillna(0.0)
    tot['award_score'] = tot[AWARD_COLS].sum(1)
    tot = tot.sort_values(['player_id', 'season'])
    tot['career_awards_before'] = tot.groupby('player_id')['award_score'].cumsum() - tot['award_score']
    tot['career_allstar_before'] = tot.groupby('player_id')['aw_allstar'].cumsum() - tot['aw_allstar']
    return tot


# ---------------------------------------------------------------- star network
ZC = None
TARGETS = ['VORP', 'BPM', 'WS/48', 'MP_tot']


def star_inputs(tot):
    zc = [c for c in tot.columns if c.startswith('z_')]
    X = tot[zc].fillna(0.0).copy()
    X['logMP'] = (tot['logMP'] - 6.5) / 1.2
    X['age'] = (tot['Age'] - 27) / 4
    X['age2'] = X['age'] ** 2
    X['exp'] = tot['exp'] / 5
    for c in AWARD_COLS + ['award_score']:
        X[c] = tot[c]
    X['career_awards_before'] = np.log1p(tot['career_awards_before'])
    X['career_allstar_before'] = tot['career_allstar_before'] / 3
    return X.astype(np.float32)


AW_IN = AWARD_COLS + ['award_score', 'career_awards_before', 'career_allstar_before']


class StarNet(nn.Module):
    """Stats -> MLP + linear path. Encoded awards -> a path whose weights are kept
    non-negative, so an MVP (4) or Finals MVP (3) can only raise a player's value."""
    def __init__(self, n_in, aw_idx, d=96, drop=0.2):
        super().__init__()
        self.aw = torch.tensor(aw_idx)
        self.st = torch.tensor([i for i in range(n_in) if i not in set(aw_idx)])
        k = len(self.st)
        self.net = nn.Sequential(nn.Dropout(0.05), nn.Linear(k, d), nn.GELU(), nn.Dropout(drop),
                                 nn.Linear(d, d), nn.GELU(), nn.Dropout(drop), nn.Linear(d, len(TARGETS)))
        self.lin = nn.Linear(k, len(TARGETS))
        self.aw_w = nn.Parameter(torch.full((len(aw_idx), len(TARGETS)), -1.0))

    def award_boost(self, x):
        return x[:, self.aw] @ nn.functional.softplus(self.aw_w)

    def forward(self, x):
        xs = x[:, self.st]
        return self.lin(xs) + self.net(xs) + self.award_boost(x)


def star_pairs(tot):
    """(season t inputs) -> (season t+1 value) training pairs."""
    nxt = tot[['player_id', 'season'] + TARGETS].copy()
    nxt['season'] -= 1
    pairs = tot[['player_id', 'season']].reset_index().merge(nxt, on=['player_id', 'season'], how='inner')
    pairs = pairs[tot.loc[pairs['index'], 'MP_tot'].values >= 200]
    return pairs.set_index('index')


class StarModel:
    """Trains on pairs whose TARGET season is in `allowed`; predicts for any row."""
    def __init__(self, tot, allowed=None, seeds=4, epochs=80):
        self.tot = tot
        X = star_inputs(tot)
        pairs = star_pairs(tot)
        if allowed is not None:
            pairs = pairs[np.isin(pairs['season'].values + 1, list(allowed))]
        Y = pairs[TARGETS].values.astype(np.float32)
        Y[:, 3] = np.log1p(Y[:, 3])
        self.mu, self.sd = Y.mean(0), Y.std(0)
        Xt = torch.tensor(X.loc[pairs.index].values)
        Yt = torch.tensor((Y - self.mu) / self.sd)
        w = torch.tensor(np.sqrt(np.clip(tot.loc[pairs.index, 'MP_tot'].values, 200, 3000) / 3000), dtype=torch.float32)
        aw_idx = [list(X.columns).index(c) for c in AW_IN]
        # early stopping on 10% of players held out
        pl = tot.loc[pairs.index, 'player_id'].values
        rng = np.random.default_rng(0)
        u = np.unique(pl); vmask = torch.tensor(np.isin(pl, rng.choice(u, len(u) // 10, replace=False)))
        self.nets = []
        for s in range(seeds):
            torch.manual_seed(s)
            net = StarNet(X.shape[1], aw_idx); opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-2)
            tr = torch.where(~vmask)[0]; va = torch.where(vmask)[0]
            best, state, bad = np.inf, None, 0
            for ep in range(epochs):
                net.train()
                for b in tr[torch.randperm(len(tr))].split(256):
                    loss = (((net(Xt[b]) - Yt[b]) ** 2).mean(1) * w[b]).mean()
                    opt.zero_grad(); loss.backward(); opt.step()
                net.eval()
                with torch.no_grad():
                    vl = (((net(Xt[va]) - Yt[va]) ** 2).mean(1) * w[va]).mean().item()
                if vl < best - 1e-4: best, bad, state = vl, 0, {k: v.clone() for k, v in net.state_dict().items()}
                else:
                    bad += 1
                    if bad >= 6: break
            net.load_state_dict(state); net.eval(); self.nets.append(net)
        self.X = X

    def predict(self, idx=None):
        X = self.X if idx is None else self.X.loc[idx]
        with torch.no_grad():
            p = np.mean([n(torch.tensor(X.values)).numpy() for n in self.nets], 0)
        p = p * self.sd + self.mu
        out = pd.DataFrame(p, index=X.index, columns=['star_vorp', 'star_bpm', 'star_ws48', 'star_logmp'])
        return out


# ---------------------------------------------------------------- roster changes
FRANCHISE = {'NYN': 'BRK', 'NJN': 'BRK', 'CHH': 'NOP', 'NOH': 'NOP', 'NOK': 'NOP', 'CHA': 'CHO',
             'KCK': 'SAC', 'BUF': 'LAC', 'SDC': 'LAC', 'VAN': 'MEM', 'NOJ': 'UTA', 'SEA': 'OKC',
             'WSB': 'WAS'}


def team_shares(meta):
    m = meta.copy()
    m['fr'] = m['Team'].map(lambda t: FRANCHISE.get(t, t))
    return m.groupby(['season', 'fr', 'player_id'])['mp_share'].sum()


def team_results(ts):
    t = ts.copy()
    t['fr'] = t['Team'].map(lambda x: FRANCHISE.get(x, x))
    raw = pd.read_csv(f'{D}/team_stats.csv')
    raw['season'] = raw['season'].str[:4].astype(int) + 1
    t = t.merge(raw[['team_name', 'season', 'points_per_game', 'points_allowed_per_game']], on=['team_name', 'season'])
    lg = t.groupby('season')['points_per_game'].transform('mean')
    t['off_rel'] = t['points_per_game'] - lg            # offense vs league (pts/g)
    t['def_rel'] = lg - t['points_allowed_per_game']    # defense vs league (+ = better)
    return t.set_index(['season', 'fr'])[['win_percentage', 'mov', 'off_rel', 'def_rel', 'team_name']]


def transitions(meta, ts):
    """One row per franchise-season s with s-1: players' minutes-share change and team change."""
    sh = team_shares(meta)
    res = team_results(ts)
    rows, deltas = [], []
    for (s, fr), g in sh.groupby(level=[0, 1]):
        if (s - 1, fr) not in sh.index.droplevel(2) or (s, fr) not in res.index or (s - 1, fr) not in res.index:
            continue
        cur = g.droplevel([0, 1]); prev = sh.loc[(s - 1, fr)]
        d = cur.sub(prev, fill_value=0.0)
        rows.append({'season': s, 'fr': fr, 'delta': d, 'prev': prev, 'cur': cur})
        r1, r0 = res.loc[(s, fr)], res.loc[(s - 1, fr)]
        deltas.append({k: r1[k] - r0[k] for k in ('win_percentage', 'mov', 'off_rel', 'def_rel')})
    return rows, pd.DataFrame(deltas)


def transition_ratings(rows, deltas, before=None, alpha=None):
    """Ridge: team change = sum(player minutes-share change * player value).
    Uses only transitions ending before season `before` (no look-ahead)."""
    keep = [i for i, r in enumerate(rows) if before is None or r['season'] < before]
    if not keep:
        return pd.DataFrame(columns=['tr_win', 'tr_mov', 'tr_exposure'])
    pids = sorted({p for i in keep for p in rows[i]['delta'].index})
    col = {p: j for j, p in enumerate(pids)}
    data, ri, ci = [], [], []
    for k, i in enumerate(keep):
        d = rows[i]['delta']
        data += list(d.values * 5); ri += [k] * len(d); ci += [col[p] for p in d.index]
    X = sp.csr_matrix((data, (ri, ci)), shape=(len(keep), len(pids)))
    out = pd.DataFrame(index=pids)
    for tgt, a in (('win_percentage', alpha or 1.0), ('mov', alpha or 1.0)):
        y = deltas.iloc[keep][tgt].values
        m = Ridge(alpha=a, fit_intercept=True).fit(X, y)
        out['tr_' + ('win' if tgt == 'win_percentage' else 'mov')] = m.coef_
    out['tr_exposure'] = np.asarray(abs(X).sum(0)).ravel()
    return out


def single_change_events(rows, deltas, tot, big=0.12, small=0.02, others=0.08):
    """A team whose only big roster change is one key player arriving or leaving."""
    asr = set(zip(tot[tot.aw_allstar > 0].player_id, tot[tot.aw_allstar > 0].season))
    names = tot.drop_duplicates('player_id').set_index('player_id')['Player']
    ev = []
    for r, (_, dl) in zip(rows, deltas.iterrows()):
        d, prev, cur = r['delta'], r['prev'], r['cur']
        for p in d.index:
            p0, p1 = prev.get(p, 0.0), cur.get(p, 0.0)
            kind = 'left' if (p0 >= big and p1 < small) else 'arrived' if (p0 < small and p1 >= big) else None
            if kind is None:
                continue
            rest = d.drop(p).abs()
            if (rest >= others).any():
                continue
            star = (p, r['season'] - 1) in asr          # All-Star the season before the change
            ev.append({'season': r['season'], 'franchise': r['fr'], 'player_id': p, 'player': names.get(p, p),
                       'kind': kind, 'share': max(p0, p1), 'all_star': star,
                       'd_wins82': dl['win_percentage'] * 82, 'd_mov': dl['mov'],
                       'd_off': dl['off_rel'], 'd_def': dl['def_rel']})
    return pd.DataFrame(ev)


def transition_ratings_with_prior(rows, deltas, prior, alpha=1.0):
    """Ridge on roster changes, shrunk toward a prior value per player (from the
    star network) instead of toward zero. prior: Series player_id -> prior value
    on the star scale. Returns DataFrame with prior-informed and raw ratings."""
    raw = transition_ratings(rows, deltas, alpha=alpha)
    pids = list(raw.index)
    col = {p: j for j, p in enumerate(pids)}
    data, ri, ci = [], [], []
    for k, r in enumerate(rows):
        d = r['delta']
        data += list(d.values * 5); ri += [k] * len(d); ci += [col[p] for p in d.index]
    X = sp.csr_matrix((data, (ri, ci)), shape=(len(rows), len(pids)))
    p = prior.reindex(pids).fillna(prior.quantile(0.2)).values
    out = raw.copy()
    for tgt, name in (('win_percentage', 'tr_win'), ('mov', 'tr_mov')):
        y = deltas[tgt].values
        # scale the star prior onto this target: regress raw coefs on prior, weighted by evidence
        w = raw['tr_exposure'].values
        A = np.c_[np.ones_like(p), p]
        beta = np.linalg.lstsq(A * np.sqrt(w)[:, None], raw[name].values * np.sqrt(w), rcond=None)[0]
        pv = A @ beta
        m = Ridge(alpha=alpha, fit_intercept=True).fit(X, y - X @ pv)
        out[name + '_prior'] = pv + m.coef_
    return out
