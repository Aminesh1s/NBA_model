"""Networks 1-4.

  Network 1  team-set network on player stats (the original)
  Network 2  + star network ratings (stats + encoded awards -> projected value)
  Network 3  + roster-change (single-player transition) ratings
  Network 4  + both

Every network is the same blend (2 Deep Sets + 2 Set Transformer) trained the
same way; only the per-player inputs differ. Player-level models only ever see
seasons the team network is allowed to train on (star net) or seasons before
the one being predicted (transition ratings).

usage: python train2.py prep            # star + transition features for every split
       python train2.py time <net>      # 2019-26 test, both views
       python train2.py cv <net>        # 10-fold all-seasons CV, forecast view
       python train2.py final           # rankings + 2026-27 forecast with best net
"""
import json, os, pickle, sys, time
import numpy as np
import pandas as pd
from build_dataset import to_tensors
from model import fit, predict
import players2 as P2

B = os.path.dirname(os.path.abspath(__file__))
D, R = f'{B}/data', f'{B}/results2'
os.makedirs(R, exist_ok=True)
SEEDS = int(os.environ.get('SEEDS', 2))
meta, same, prior, ts = pickle.load(open(f'{D}/dataset.pkl', 'rb'))
FIRST = {'same': 1977, 'prior': 1978}
NETS = {1: (False, False), 2: (True, False), 3: (False, True), 4: (True, True)}
STAR_COLS = ['star_vorp', 'star_bpm', 'star_ws48', 'star_logmp']


def standardize(f):
    mu, sd = f.mean(), f.std().replace(0, 1)
    keep = ['mp_share5', 'g_share'] + [c for c in f.columns if c.startswith('has_')]
    mu[keep], sd[keep] = 0, 1
    return ((f - mu) / sd).clip(-6, 6)


def fold_of(view, seasons):
    return (np.asarray(seasons) - FIRST[view]) % 10


# ------------------------------------------------------------------ player features
def star_table(tot, allowed):
    sm = P2.StarModel(tot, allowed=allowed)
    p = sm.predict()
    t = tot[['player_id', 'season', 'award_score', 'career_awards_before']].join(p)
    t['career_awards'] = t['career_awards_before'] + t['award_score']
    return t.set_index(['player_id', 'season'])


def star_features(view, table):
    keys_base = meta[['player_id', 'season']]
    out = pd.DataFrame(index=meta.index)
    lags = (0,) if view == 'same' else (1, 2)
    for lag in lags:
        k = list(zip(keys_base.player_id, keys_base.season - lag))
        t = table.reindex(k)
        t.index = meta.index
        sfx = f'_lag{lag}'
        for c in STAR_COLS + ['award_score']:
            out[c + sfx] = t[c].values
        out['has_star' + sfx] = t['star_vorp'].notna().astype(float).values
    if view == 'prior':   # career pedigree through last season
        k = list(zip(keys_base.player_id, keys_base.season - 1))
        out['career_awards'] = table.reindex(k)['career_awards'].values
    return out.fillna(0.0)


def transition_features():
    path = f'{R}/transition_feats.pkl'
    if os.path.exists(path):
        return pd.read_pickle(path)
    rows, deltas = P2.transitions(meta, ts)
    out = pd.DataFrame(0.0, index=meta.index, columns=['tr_win', 'tr_mov', 'tr_exposure', 'has_tr'])
    for s in sorted(meta.season.unique()):
        r = P2.transition_ratings(rows, deltas, before=s)      # only seasons before s
        idx = meta.index[meta.season == s]
        t = r.reindex(meta.loc[idx, 'player_id']).astype(float)
        out.loc[idx, 'tr_win'] = t['tr_win'].fillna(0).values
        out.loc[idx, 'tr_mov'] = t['tr_mov'].fillna(0).values
        out.loc[idx, 'tr_exposure'] = np.log1p(t['tr_exposure'].fillna(0).values)
        out.loc[idx, 'has_tr'] = t['tr_win'].notna().astype(float).values
    out.to_pickle(path)
    return out


def prep():
    tot = P2.load_players()
    transition_features()
    jobs = {('time', 'all'): set(range(1977, 2019)), ('final', 'all'): None}
    for view in ('prior',):
        for k in range(10):
            seasons = np.arange(1977, 2027)
            jobs[('cv', view, k)] = set(seasons[fold_of(view, seasons) != k]) - ({1977} if view == 'prior' else set())
    for key, allowed in jobs.items():
        path = f"{R}/star_{'_'.join(map(str, key))}.pkl"
        if os.path.exists(path):
            continue
        t0 = time.time()
        star_table(tot, allowed).to_pickle(path)
        print('star model', key, round(time.time() - t0), 's', flush=True)


def view_tensors(view, net, star_key):
    use_star, use_tr = NETS[net]
    f = (same if view == 'same' else prior).copy()
    if use_star:
        while not os.path.exists(f"{R}/star_{star_key}.pkl"):   # prep may still be writing it
            time.sleep(5)
        time.sleep(1)
        f = pd.concat([f, star_features(view, pd.read_pickle(f"{R}/star_{star_key}.pkl"))], axis=1)
    if use_tr:
        f = pd.concat([f, transition_features()], axis=1)
    X, M, W, K = to_tensors(meta, standardize(f), ts, max_p=20)
    return X, M, W, K


def Y(K):
    return K[['win_percentage', 'mov']].values.astype(np.float32)


def blend(X, M, W, y, tr, va, seeds=SEEDS):
    nets = []
    for attn in (False, True):
        nets += [fit(X[tr], M[tr], W[tr], y[tr], X[va], M[va], W[va], y[va], attn=attn, seed=s) for s in range(seeds)]
    return nets


def errors_frame(K, P):
    out = K[['season', 'Team', 'team_name', 'wins', 'losses', 'win_percentage', 'mov']].copy()
    out['pred_winpct'], out['pred_mov'] = P[:, 0], P[:, 1]
    return out


def run_time(net):
    res = {}
    for view in ('prior', 'same'):
        X, M, W, K = view_tensors(view, net, 'time_all')
        lab = K['win_percentage'].notna().values & (K.season >= FIRST[view]).values
        s = K.season.values
        tr = lab & (s <= 2014); va = lab & (s >= 2015) & (s <= 2018); te = lab & (s >= 2019)
        nets = blend(X, M, W, Y(K), tr, va)
        e = errors_frame(K[te].reset_index(drop=True), predict(nets, X[te], M[te], W[te]))
        e.to_csv(f'{R}/time_{view}_net{net}.csv', index=False)
        print('net', net, view, 'MAE wins', round((e.win_percentage - e.pred_winpct).abs().mean() * 82, 2), flush=True)


def run_cv(net, view='prior'):
    Xs = {}
    parts = []
    for k in range(10):
        X, M, W, K = view_tensors(view, net, f'cv_{view}_{k}')
        lab = K['win_percentage'].notna().values & (K.season >= FIRST[view]).values
        f = fold_of(view, K.season.values)
        te = lab & (f == k); rest = lab & (f != k)
        rng = np.random.default_rng(100 + k)
        u = np.unique(K.season.values[rest]); vs = rng.choice(u, 5, replace=False)
        va = rest & np.isin(K.season.values, vs); tr = rest & ~va
        nets = blend(X, M, W, Y(K), tr, va)
        parts.append(errors_frame(K[te], predict(nets, X[te], M[te], W[te])))
        print('net', net, view, 'fold', k, flush=True)
    e = pd.concat(parts).sort_values(['season', 'Team'])
    e.to_csv(f'{R}/cv_{view}_net{net}.csv', index=False)
    print('net', net, view, 'CV MAE wins', round((e.win_percentage - e.pred_winpct).abs().mean() * 82, 2), flush=True)


if __name__ == '__main__':
    cmd = sys.argv[1]
    if cmd == 'prep':
        prep()
    elif cmd == 'time':
        run_time(int(sys.argv[2]))
    elif cmd == 'cv':
        run_cv(int(sys.argv[2]), sys.argv[3] if len(sys.argv) > 3 else 'prior')
