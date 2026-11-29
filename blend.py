"""Forecast view: does averaging Deep Sets + Set Transformer beat either alone?
Then train the final Deep Sets ensemble and write the blended 2026-27 forecast."""
import json, pickle
import numpy as np
import pandas as pd
from train import VIEWS, Y, metrics, nn_ensemble, split_val, R, meta
from model import predict

X, M, W, K, _ = VIEWS['prior']
lab = K['win_percentage'].notna().values & (K.season >= 1978).values
s = K.season.values
tr = lab & (s <= 2014); va = lab & (s >= 2015) & (s <= 2018); te = lab & (s >= 2019)
Kte = K[te].reset_index(drop=True)
ds = nn_ensemble('prior', tr, va, attn=False)
st = nn_ensemble('prior', tr, va, attn=True)
Pd, Ps = predict(ds, X[te], M[te], W[te]), predict(st, X[te], M[te], W[te])
res = {'deepsets': metrics(Kte, Pd), 'settransformer': metrics(Kte, Ps),
       'blend': metrics(Kte, (Pd + Ps) / 2)}
print(json.dumps(res, indent=1), flush=True)
json.dump(res, open(f'{R}/blend_timesplit.json', 'w'), indent=1)
out = Kte[['season', 'Team', 'team_name', 'wins', 'losses', 'win_percentage']].copy()
out['pred_winpct'] = (Pd[:, 0] + Ps[:, 0]) / 2
out.to_csv(f'{R}/timesplit_prior_blend.csv', index=False)

# final Deep Sets on all seasons, blended with the saved Set Transformer
rng = np.random.default_rng(2)
va = lab & split_val(K.season.values, rng, 0.1)
ds_all = nn_ensemble('prior', lab & ~va, va, attn=False, seeds=5)
pickle.dump(ds_all, open(f'{R}/final_prior_deepsets.pkl', 'wb'))
st_all = pickle.load(open(f'{R}/final_prior.pkl', 'rb'))
cur = (K.season == 2027).values
P = (predict(ds_all, X[cur], M[cur], W[cur]) + predict(st_all, X[cur], M[cur], W[cur])) / 2
f = K[cur][['season', 'Team']].copy()
f['pred_winpct'], f['pred_mov'] = P[:, 0], P[:, 1]
f['pred_wins82'] = f.pred_winpct * 82
f.sort_values('pred_winpct', ascending=False).to_csv(f'{R}/forecast_2027_prior_blend.csv', index=False)
print(f.sort_values('pred_winpct', ascending=False).round(2).to_string())
