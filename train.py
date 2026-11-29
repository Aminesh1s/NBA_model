"""Experiments: time-split test, all-seasons cross-validation, roster-shuffle
check, and a 2026-27 forecast from current rosters."""
import json, os, pickle, sys, time
import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV
from build_dataset import to_tensors
from model import fit, predict

D = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data')
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results')
os.makedirs(R, exist_ok=True)
SEEDS = int(os.environ.get('SEEDS', 3))

meta, same, prior, ts = pickle.load(open(f'{D}/dataset.pkl', 'rb'))


def standardize(f):
    mu, sd = f.mean(), f.std().replace(0, 1)
    keep = ['mp_share5', 'g_share'] + [c for c in f.columns if c.startswith('has_lag')]
    mu[keep], sd[keep] = 0, 1
    return ((f - mu) / sd).clip(-6, 6)


VIEWS = {}
for name, f in [('same', same), ('prior', prior)]:
    X, M, W, K = to_tensors(meta, standardize(f), ts, max_p=20)
    VIEWS[name] = (X, M, W, K, list(f.columns))
    print(name, X.shape, flush=True)

FIRST = {'same': 1977, 'prior': 1978}


def Y(K):
    return K[['win_percentage', 'mov']].values.astype(np.float32)


def metrics(K, P):
    y, p = K['win_percentage'].values, P[:, 0]
    g = (K['wins'] + K['losses']).values
    mae_w = np.mean(np.abs(y - p) * 82)
    rmse_w = np.sqrt(np.mean(((y - p) * 82) ** 2))
    r2 = 1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2)
    out = {'MAE_wins82': round(float(mae_w), 2), 'RMSE_wins82': round(float(rmse_w), 2),
           'R2_winpct': round(float(r2), 3), 'n': int(len(K))}
    if P.shape[1] > 1:
        out['MAE_mov'] = round(float(np.mean(np.abs(K['mov'].values - P[:, 1]))), 2)
    # did it rank the teams correctly within each season?
    rho = []
    for s, idx in K.groupby('season').indices.items():
        rho.append(pd.Series(y[idx]).corr(pd.Series(p[idx]), method='spearman'))
    out['spearman_within_season'] = round(float(np.nanmean(rho)), 3)
    return out


def nn_ensemble(view, tr, va, attn=True, seeds=SEEDS):
    X, M, W, K, _ = VIEWS[view]
    y = Y(K)
    return [fit(X[tr], M[tr], W[tr], y[tr], X[va], M[va], W[va], y[va], attn=attn, seed=s)
            for s in range(seeds)]


def ridge(view, tr, te):
    X, M, W, K, _ = VIEWS[view]
    flat = (X * W[..., None]).sum(1)                # minutes-weighted average player
    top = X[:, :3].reshape(len(X), -1)              # top-3 minute players' rows
    Z = np.concatenate([flat, top], 1)
    m = RidgeCV(alphas=np.logspace(-2, 4, 25)).fit(Z[tr], Y(K)[tr])
    return m.predict(Z[te])


def last_season_baseline(K, tr, te):
    prev = K.set_index(['season', 'Team'])['win_percentage']
    lag = np.array([prev.get((s - 1, t), np.nan) for s, t in zip(K.season, K.Team)])
    lag = np.where(np.isnan(lag), 0.5, lag)
    b = np.polyfit(lag[tr], K['win_percentage'].values[tr], 1)  # regress toward .500
    p = np.polyval(b, lag[te])
    return np.c_[p, (p - 0.5) * 32]


def split_val(seasons, rng, frac=0.12):
    u = np.unique(seasons)
    v = rng.choice(u, max(2, int(len(u) * frac)), replace=False)
    return np.isin(seasons, v)


def time_split():
    res = {}
    for view in ('same', 'prior'):
        X, M, W, K, _ = VIEWS[view]
        lab = K['win_percentage'].notna().values & (K.season >= FIRST[view]).values
        s = K.season.values
        tr = lab & (s <= 2014); va = lab & (s >= 2015) & (s <= 2018); te = lab & (s >= 2019)
        trva = tr | va
        Kte = K[te].reset_index(drop=True)
        r = {}
        if view == 'prior':
            r['Last season record (regressed)'] = metrics(Kte, last_season_baseline(K, trva, te))
        r['Ridge on minutes-weighted stats'] = metrics(Kte, ridge(view, trva, te))
        t0 = time.time()
        ds = nn_ensemble(view, tr, va, attn=False)
        r['Deep Sets NN (no teammate interaction)'] = metrics(Kte, predict(ds, X[te], M[te], W[te]))
        st = nn_ensemble(view, tr, va, attn=True)
        P = predict(st, X[te], M[te], W[te])
        r['Team-Set Transformer NN'] = metrics(Kte, P)
        # roster-shuffle check: deal the same players to random teams
        rng = np.random.default_rng(0)
        Xs, Ms, Ws = X[te].copy(), M[te].copy(), W[te].copy()
        for sea, idx in Kte.groupby('season').indices.items():
            for slot in range(X.shape[1]):
                p_ = rng.permutation(idx)
                Xs[idx, slot], Ms[idx, slot], Ws[idx, slot] = X[te][p_, slot], M[te][p_, slot], W[te][p_, slot]
        Ws = Ws / Ws.sum(1, keepdims=True)
        Ps = predict(st, Xs, Ms, Ws)
        r['_shuffle'] = {'pred_sd_real': round(float(P[:, 0].std() * 82), 2),
                         'pred_sd_shuffled': round(float(Ps[:, 0].std() * 82), 2),
                         'actual_sd': round(float(Kte.win_percentage.std() * 82), 2)}
        print(view, 'time-split done in', round(time.time() - t0), 's', flush=True)
        out = Kte[['season', 'Team', 'team_name', 'wins', 'losses', 'win_percentage', 'mov']].copy()
        out['pred_winpct'], out['pred_mov'] = P[:, 0], P[:, 1]
        out.to_csv(f'{R}/timesplit_{view}.csv', index=False)
        res[view] = r
        print(json.dumps(r, indent=1), flush=True)
    json.dump(res, open(f'{R}/timesplit.json', 'w'), indent=1)


def cross_val(view, folds=10):
    X, M, W, K, _ = VIEWS[view]
    lab = K['win_percentage'].notna().values & (K.season >= FIRST[view]).values
    seasons = np.arange(FIRST[view], 2027)
    fold_of = {s: i % folds for i, s in enumerate(seasons)}   # interleaved season folds
    f = K.season.map(fold_of).values
    P = np.full((len(K), 2), np.nan)
    rng = np.random.default_rng(1)
    for k in range(folds):
        te = lab & (f == k)
        rest = lab & (f != k)
        va = rest & split_val(K.season.values, rng)
        tr = rest & ~va
        nets = nn_ensemble(view, tr, va)
        P[te] = predict(nets, X[te], M[te], W[te])
        print(view, 'fold', k, flush=True)
    out = K[lab][['season', 'Team', 'team_name', 'wins', 'losses', 'win_percentage', 'mov']].copy()
    out['pred_winpct'], out['pred_mov'] = P[lab, 0], P[lab, 1]
    out['pred_wins'] = out.pred_winpct * (out.wins + out.losses)
    out.to_csv(f'{R}/cv_{view}.csv', index=False)
    m = metrics(K[lab].reset_index(drop=True), P[lab])
    print(view, 'CV', m, flush=True)
    return m


def forecast():
    out = {}
    for view in ('prior', 'same'):
        X, M, W, K, _ = VIEWS[view]
        lab = K['win_percentage'].notna().values & (K.season >= FIRST[view]).values
        rng = np.random.default_rng(2)
        va = lab & split_val(K.season.values, rng, 0.1)
        nets = nn_ensemble(view, lab & ~va, va, seeds=max(SEEDS, 5))
        pickle.dump(nets, open(f'{R}/final_{view}.pkl', 'wb'))
        cur = (K.season == 2027).values
        P = predict(nets, X[cur], M[cur], W[cur])
        f = K[cur][['season', 'Team']].copy()
        f['pred_winpct'], f['pred_mov'] = P[:, 0], P[:, 1]
        f['pred_wins82'] = f.pred_winpct * 82
        # player impact: remove each top-8 player, renormalize minutes
        imp = []
        names = meta.set_index(['season', 'Team', 'player_id'])
        groups = meta.groupby(['season', 'Team']).indices
        for i in np.where(cur)[0]:
            key = (K.season[i], K.Team[i])
            idx = groups[key]
            idx = idx[np.argsort(-meta['mp_share'].values[idx])][:8]
            base = predict(nets, X[i:i + 1], M[i:i + 1], W[i:i + 1])[0, 0]
            for slot, j in enumerate(idx):
                m2, w2 = M[i:i + 1].copy(), W[i:i + 1].copy()
                m2[0, slot] = False; w2[0, slot] = 0; w2 /= w2.sum()
                p2 = predict(nets, X[i:i + 1], m2, w2)[0, 0]
                imp.append({'Team': key[1], 'Player': meta['Player'].values[j],
                            'mp_share': float(meta['mp_share'].values[j]),
                            'wins_added82': float((base - p2) * 82)})
        f.sort_values('pred_winpct', ascending=False).to_csv(f'{R}/forecast_2027_{view}.csv', index=False)
        pd.DataFrame(imp).to_csv(f'{R}/impact_2027_{view}.csv', index=False)
        print(view, f.sort_values('pred_winpct', ascending=False).head(10).to_string(), flush=True)


if __name__ == '__main__':
    what = sys.argv[1:] or ['time', 'cv_same', 'cv_prior', 'forecast']
    if 'time' in what:
        time_split()
    for v in ('same', 'prior'):
        if f'cv_{v}' in what:
            json.dump(cross_val(v), open(f'{R}/cv_{v}.json', 'w'), indent=1)
    if 'forecast' in what:
        forecast()
