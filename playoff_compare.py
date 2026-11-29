"""Paired comparison of playoff models + linear/network ensemble.

Uses the out-of-fold playoff strengths saved by playoff_net.py. Home court is fixed at
the real NBA edge for every model.

  python playoff_compare.py  -> results2/pnet_compare.csv, pnet_backtest_final.csv
"""
import numpy as np
import pandas as pd
import torch
from scipy.optimize import minimize_scalar
import playoff_net as P

R2 = P.R2


def load(view, kind):
    o = pd.read_pickle(f'{R2}/pnet_strength_{view}_{kind}.pkl')
    return o[0] if isinstance(o, tuple) else o


def series_arrays(fd):
    d, need, hiwon, yrs = [], [], [], []
    for yr in P.YEARS:
        for nd in P.BR[yr]:
            a, b = nd['winner'], nd['loser']
            ra, rb = P.rec.get((yr, a), .5), P.rec.get((yr, b), .5)
            a_hi = ra > rb or (ra == rb and P.mov.get((yr, a), 0) >= P.mov.get((yr, b), 0))
            hi, lo = (a, b) if a_hi else (b, a)
            d.append(fd[(yr, hi)] - fd[(yr, lo)]); need.append(nd['need']); hiwon.append(a_hi); yrs.append(yr)
    return np.array(d, np.float32), np.array(need), np.array(hiwon), np.array(yrs)


def p_actual(arr, h):
    d, need, hiwon, yrs = arr
    p = np.zeros(len(d))
    for n in (2, 3, 4):
        m = need == n
        if m.any(): p[m] = P.p_hi_series(torch.tensor(d[m]), h, n).numpy()
    return np.where(hiwon, p, 1 - p)


def fit_h(fd):
    """Home edge is fixed (playoff_net.H), the same for every model."""
    return {y: P.H for y in P.YEARS}


def per_series(fd, hy):
    arr = series_arrays(fd)
    out = np.zeros(len(arr[0]))
    for y in P.YEARS:
        m = arr[3] == y
        out[m] = p_actual(arr, hy[y])[m]
    return out


def cached_models():
    return pd.read_pickle(f'{R2}/pnet_models_oof.pkl')


if __name__ == '__main__':
    rows, ll, final, seas = [], {}, [], {}
    models = {}
    for view in ('now', 'preseason'):
        tag = 'playoff time' if view == 'now' else 'preseason'
        t, l, d = load(view, 'team'), load(view, 'linear'), load(view, 'deep')
        ens = {k: (l[k] + d[k]) / 2 for k in l}
        for name, fd in ((f'Margin + record only ({tag})', t), (f'Linear playoff model ({tag})', l),
                         (f'Playoff network ({tag})', d), (f'Playoff ensemble ({tag})', ens)):
            hy = fit_h(fd)
            p = per_series(fd, hy)
            ll[name] = -np.log(np.clip(p, 1e-6, 1))
            r, s = P.evaluate(name, fd, hy)
            final.append(r); seas[name] = s
            models[name] = (fd, hy)
            print(r, flush=True)

    # old models (playoffs.py), recomputed per series with the same honest scoring
    old = pd.read_csv(f'{R2}/playoff_series_preds.csv')          # Network 4 forecast, old game model
    ll['Old model: Network 4 forecast'] = -np.log(np.clip(old.p_winner.values, 1e-6, 1))

    ref = {'playoff time': 'Margin + record only (playoff time)', 'preseason': 'Margin + record only (preseason)'}
    for name, v in ll.items():
        tag = 'playoff time' if 'playoff time' in name else 'preseason'
        base = ll[ref[tag]]
        if len(v) != len(base): continue
        dlt = v - base
        rows.append({'model': name, 'logloss': round(v.mean(), 4), 'vs_margin_record': round(dlt.mean(), 4),
                     'se': round(dlt.std(ddof=1) / np.sqrt(len(dlt)), 4)})
    cmp = pd.DataFrame(rows)
    print(cmp.to_string())
    cmp.to_csv(f'{R2}/pnet_compare.csv', index=False)
    pd.DataFrame(final).to_csv(f'{R2}/pnet_backtest_final.csv', index=False)
    for k, s in seas.items():
        s.to_csv(f"{R2}/pnet_seasons_{k.replace(' ', '_').replace('(', '').replace(')', '').replace('+', 'plus')}.csv", index=False)
    pd.to_pickle(models, f'{R2}/pnet_models_oof.pkl')
