"""Rankings, single-player-change study, network comparison table, and the
2026-27 forecast from the best of Networks 1-4.  Run after train2.py."""
import json, os, sys
import numpy as np
import pandas as pd
import train2 as T
import players2 as P2
from model import predict

R = T.R
tot = P2.load_players()
names = tot.drop_duplicates('player_id', keep='last').set_index('player_id')['Player']

# ---------------------------------------------------------------- 1. compare networks
LABEL = {1: 'Network 1 (player stats)', 2: 'Network 2 (+ star network)',
         3: 'Network 3 (+ roster-change ratings)', 4: 'Network 4 (+ both)'}
cmp_rows, err = [], {}
for net in (1, 2, 3, 4):
    for kind, view in (('cv', 'prior'), ('time', 'prior'), ('time', 'same')):
        p = f'{R}/{kind}_{view}_net{net}.csv'
        if not os.path.exists(p):
            continue
        e = pd.read_csv(p)
        ae = (e.win_percentage - e.pred_winpct).abs() * 82
        err[(kind, view, net)] = ae.values
        rho = e.groupby('season').apply(lambda g: g.win_percentage.corr(g.pred_winpct, method='spearman')).mean()
        cmp_rows.append({'network': LABEL[net], 'net': net,
                         'test': {'cv': 'All seasons 1978-2026 (10-fold CV)', 'time': 'Held-out 2019-2026'}[kind],
                         'inputs': 'Forecast (last season stats)' if view == 'prior' else 'Same-season stats',
                         'mae_wins': round(ae.mean(), 3), 'rmse_wins': round(np.sqrt((ae ** 2).mean()), 3),
                         'rank_corr': round(rho, 3), 'teams': len(e)})
cmp = pd.DataFrame(cmp_rows)
# paired difference vs Network 1 (negative = better than Network 1)
cmp['vs_net1'] = np.nan; cmp['vs_net1_se'] = np.nan
for i, r in cmp.iterrows():
    kind = 'cv' if r.test.startswith('All') else 'time'
    view = 'prior' if r.inputs.startswith('Forecast') else 'same'
    a, b = err.get((kind, view, r.net)), err.get((kind, view, 1))
    if a is not None and b is not None and len(a) == len(b):
        d = a - b
        cmp.loc[i, 'vs_net1'] = round(d.mean(), 3)
        cmp.loc[i, 'vs_net1_se'] = round(d.std(ddof=1) / np.sqrt(len(d)), 3)
cmp.to_csv(f'{R}/network_comparison.csv', index=False)
print(cmp.to_string())
cvp = cmp[cmp.test.str.startswith('All')]
best = int(cvp.sort_values('mae_wins').iloc[0].net) if len(cvp) else 1
print('best network on all-seasons CV:', best)

# ---------------------------------------------------------------- 2. player ratings
star = pd.read_pickle(f'{R}/star_final_all.pkl').reset_index()
star['Player'] = star.player_id.map(names)
rows, deltas = P2.transitions(T.meta, T.ts)
# player prior = minutes-weighted career star rating
sw = star.merge(tot[['player_id', 'season', 'MP_tot']], on=['player_id', 'season'])
prior = sw.groupby('player_id').apply(lambda g: np.average(g.star_vorp, weights=g.MP_tot.clip(lower=1)))
trn = P2.transition_ratings_with_prior(rows, deltas, prior)      # all seasons
trn['tr_wins_raw'] = trn['tr_win'] * 0.75 * 82                  # pure roster-change evidence
trn['tr_wins'] = trn['tr_win_prior'] * 0.75 * 82                # wins added in a 36-mpg role
trn['tr_pts'] = trn['tr_mov_prior'] * 0.75                      # team margin (pts/g) in that role
trn.assign(player=trn.index.map(names)).to_csv(f'{R}/transition_ratings.csv', encoding='utf-8')

ev = P2.single_change_events(rows, deltas, tot, big=0.12, others=0.12)
ev.to_csv(f'{R}/single_change_events.csv', index=False)
summary = ev.groupby(['kind', 'all_star']).agg(events=('d_wins82', 'size'), d_wins=('d_wins82', 'mean'),
                                              d_mov=('d_mov', 'mean'), d_off=('d_off', 'mean'),
                                              d_def=('d_def', 'mean')).round(2).reset_index()
summary.to_csv(f'{R}/single_change_summary.csv', index=False)
print(summary.to_string())

# ---------------------------------------------------------------- 3. All-Star ranking
t = tot.merge(star[['player_id', 'season', 'star_vorp', 'star_bpm']], on=['player_id', 'season'], how='left')
t = t[t.season <= 2026]
g = t.groupby('player_id')
asr = g.agg(player=('Player', 'last'), first=('season', 'min'), last=('season', 'max'),
            all_star=('aw_allstar', 'sum'), mvp=('aw_mvp', lambda s: int((s == 4).sum())),
            fmvp=('aw_fmvp', lambda s: int((s > 0).sum())), all_nba_1st=('aw_allnba', lambda s: int((s == 3).sum())),
            award_points=('award_score', 'sum'))
asr = asr[asr.all_star > 0]
peak = t.groupby('player_id')['star_vorp'].apply(lambda s: s.nlargest(5).mean())
career = t.groupby('player_id')['star_vorp'].apply(lambda s: s.clip(lower=0).sum())
asr['star_peak5'] = peak.reindex(asr.index).round(2)
asr['star_career'] = career.reindex(asr.index).round(1)
asr['transition_wins'] = trn['tr_wins'].reindex(asr.index).round(2)
asr['transition_pts'] = trn['tr_pts'].reindex(asr.index).round(2)
asr['transition_wins_raw'] = trn['tr_wins_raw'].reindex(asr.index).round(2)
asr['transition_evidence'] = trn['tr_exposure'].reindex(asr.index).round(2)
for c in ('star_peak5', 'star_career', 'transition_wins'):
    asr['rank_' + c] = asr[c].rank(ascending=False, method='min')
asr['composite'] = asr[['rank_star_peak5', 'rank_star_career', 'rank_transition_wins']].mean(1)
asr['rank'] = asr['composite'].rank(method='min').astype(int)
asr = asr.sort_values('rank').reset_index()
asr['seasons'] = asr['first'].map(lambda y: f'{y-1}-{str(y)[2:]}') + ' to ' + asr['last'].map(lambda y: f'{y-1}-{str(y)[2:]}')
asr.to_csv(f'{R}/allstar_ranking.csv', index=False, encoding='utf-8')
print(asr[['rank', 'player', 'all_star', 'mvp', 'fmvp', 'star_peak5', 'star_career', 'transition_wins']].head(30).to_string())

# ---------------------------------------------------------------- 4. 2026-27 forecast with best network
X, M, W, K = T.view_tensors('prior', best, 'final_all')
lab = K['win_percentage'].notna().values & (K.season >= 1978).values
rng = np.random.default_rng(7)
u = np.unique(K.season.values[lab]); vs = rng.choice(u, 5, replace=False)
va = lab & np.isin(K.season.values, vs); tr = lab & ~va
nets = T.blend(X, M, W, T.Y(K), tr, va, seeds=3)
cur = (K.season == 2027).values
P = predict(nets, X[cur], M[cur], W[cur])
f = K[cur][['Team']].copy()
f['wins_best'] = (P[:, 0] * 82).round(1); f['margin_best'] = P[:, 1].round(1)
f.to_csv(f'{R}/forecast_2027_net{best}.csv', index=False)
json.dump({'best': best}, open(f'{R}/best.json', 'w'))
print(f.sort_values('wins_best', ascending=False).to_string())
