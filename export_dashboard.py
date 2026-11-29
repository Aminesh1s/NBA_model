"""Package results into files for the results dashboard (dashboard/ folder)."""
import json, os
import numpy as np
import pandas as pd

B = os.path.dirname(os.path.abspath(__file__))
R, O = f'{B}/results', f'{B}/dashboard'
os.makedirs(O, exist_ok=True)
code = lambda f: open(f'{B}/{f}', encoding='utf-8').read()
CODE_META = [{'label': f, 'value': code(f), 'type': 'code', 'lang': 'python'}
             for f in ('model.py', 'build_dataset.py', 'train.py')]

# 1. model comparison on held-out 2019-26
ts = json.load(open(f'{R}/timesplit.json'))
bl = json.load(open(f'{R}/blend_timesplit.json'))
rows = []
for view, label in (('prior', 'Forecast (last season stats)'), ('same', 'Same-season stats')):
    for model, m in ts[view].items():
        if model.startswith('_'):
            continue
        rows.append({'view': label, 'model': model, 'mae_wins': m['MAE_wins82'],
                     'rmse_wins': m['RMSE_wins82'], 'r2': m['R2_winpct'],
                     'rank_corr': m['spearman_within_season'], 'teams': m['n']})
    if view == 'prior':
        m = bl['blend']
        rows.append({'view': label, 'model': 'Blend of both NNs (used for 2026-27)', 'mae_wins': m['MAE_wins82'],
                     'rmse_wins': m['RMSE_wins82'], 'r2': m['R2_winpct'],
                     'rank_corr': m['spearman_within_season'], 'teams': m['n']})
pd.DataFrame(rows).to_csv(f'{O}/model_comparison.csv', index=False)

# 2. out-of-sample predictions for every team-season (10-fold, folds = seasons)
cs = pd.read_csv(f'{R}/cv_same.csv')
cp = pd.read_csv(f'{B}/results2/cv_prior_net1.csv'); c4 = pd.read_csv(f'{B}/results2/cv_prior_net4.csv')
a = cs[['season', 'Team', 'team_name', 'wins', 'losses', 'win_percentage', 'pred_winpct']].rename(
    columns={'pred_winpct': 'p_same'}).merge(cp[['season', 'Team', 'pred_winpct']].rename(
        columns={'pred_winpct': 'p_prior'}), on=['season', 'Team'], how='left').merge(
    c4[['season', 'Team', 'pred_winpct']].rename(columns={'pred_winpct': 'p_net4'}), on=['season', 'Team'], how='left')
g = a.wins + a.losses
out = pd.DataFrame({
    'season': a.season.map(lambda y: f'{y-1}-{str(y)[2:]}'), 'season_end': a.season,
    'team': a.Team, 'team_name': a.team_name, 'games': g, 'wins': a.wins, 'losses': a.losses,
    'pred_wins_same': (a.p_same * g).round(1), 'pred_wins_forecast': (a.p_prior * g).round(1),
    'pred_wins_net4': (a.p_net4 * g).round(1)})
recs = json.loads(out.to_json(orient='records'))
json.dump({'rows': recs, 'meta': [{'label': 'Input', 'value':
           'basketball-reference.com player per-game + advanced tables, 1976-77 to 2025-26'},
           {'label': 'Method', 'value': '10-fold cross-validation with whole seasons held out. Same-season: 3 Set Transformer '
            'networks per fold. Forecast (Network 1) and Network 4: 2 Deep Sets + 2 Set Transformer per fold.'}] + CODE_META
           + [{'label': f, 'value': code(f), 'type': 'code', 'lang': 'python'} for f in ('players2.py', 'train2.py')]},
          open(f'{O}/all_seasons.json', 'w'), indent=0)

# 3. 2026-27 projections
names = cs[cs.season == 2026].set_index('Team').team_name
fp = pd.read_csv(f'{R}/forecast_2027_prior_blend.csv'); fs = pd.read_csv(f'{R}/forecast_2027_same.csv')
f = fp[['Team', 'pred_wins82', 'pred_mov']].merge(fs[['Team', 'pred_wins82']], on='Team', suffixes=('_pre', '_now'))
f = pd.DataFrame({'team': f.Team, 'team_name': f.Team.map(names),
                  'projected_wins': f.pred_wins82_pre.round(1),
                  'current_form_wins': f.pred_wins82_now.round(1),
                  'projected_margin': f.pred_mov.round(1)}).sort_values('projected_wins', ascending=False)
f.to_csv(f'{O}/forecast_2027.csv', index=False)

# 4. player impact
imp = pd.read_csv(f'{R}/impact_2027_prior.csv')
imp = imp.sort_values('wins_added82', ascending=False).head(25)
pd.DataFrame({'player': imp.Player, 'team': imp.Team, 'minutes_share': (imp.mp_share * 100).round(1),
              'wins_added': imp.wins_added82.round(1)}).to_csv(f'{O}/player_impact_2027.csv', index=False, encoding='utf-8')
print(os.listdir(O))

# ---------------------------------------------------------------- Networks 1-4 (results2/)
R2 = f'{B}/results2'
nc = pd.read_csv(f'{R2}/network_comparison.csv')
nc['vs_net1_se'] = nc['vs_net1_se'].where(nc.net != 1)
nc['vs_net1'] = nc['vs_net1'].where(nc.net != 1)
nc[['network', 'net', 'test', 'inputs', 'mae_wins', 'rmse_wins', 'rank_corr', 'teams', 'vs_net1', 'vs_net1_se']] \
    .to_csv(f'{O}/network_comparison.csv', index=False)

a = pd.read_csv(f'{R2}/allstar_ranking.csv')
a = a[['rank', 'player', 'seasons', 'all_star', 'mvp', 'fmvp', 'all_nba_1st', 'award_points', 'star_peak5',
       'star_career', 'transition_wins', 'transition_wins_raw', 'transition_evidence']].copy()
a['all_star'] = a['all_star'].astype(int)
a['award_points'] = a['award_points'].round(1)
a.to_csv(f'{O}/allstar_ranking.csv', index=False, encoding='utf-8')

sc = pd.read_csv(f'{R2}/single_change_summary.csv')
sc['group'] = sc.apply(lambda r: ('All-Star ' if r.all_star else 'Other key player ') + ('leaves' if r.kind == 'left' else 'arrives'), axis=1)
sc[['group', 'kind', 'all_star', 'events', 'd_wins', 'd_mov', 'd_off', 'd_def']].to_csv(f'{O}/single_change_summary.csv', index=False)

# 2026-27: Network 4 projection replaces the Network 1 blend
b = json.load(open(f'{R2}/best.json'))['best']
f4 = pd.read_csv(f'{R2}/forecast_2027_net{b}.csv').rename(columns={'Team': 'team'})
f = pd.read_csv(f'{O}/forecast_2027.csv').rename(columns={'projected_wins': 'net1_wins'})
f = f.merge(f4, on='team')
f = f.rename(columns={'wins_best': 'projected_wins', 'margin_best': 'projected_margin_net4'})
f['projected_margin'] = f['projected_margin_net4']
f[['team', 'team_name', 'projected_wins', 'net1_wins', 'current_form_wins', 'projected_margin']] \
    .sort_values('projected_wins', ascending=False).to_csv(f'{O}/forecast_2027.csv', index=False)
print('networks 1-4 exported; best', b)

# ---------------------------------------------------------------- playoffs (playoff_net.py, playoff_compare.py, playoff_2027.py)
old = pd.read_csv(f'{R2}/playoff_backtest.csv')
new = pd.read_csv(f'{R2}/pnet_backtest_final.csv')
cmpd = pd.read_csv(f'{R2}/pnet_compare.csv').set_index('model')
rows = []
for _, r in new.iterrows():
    when = 'Playoff time' if 'playoff time' in r.model else 'Preseason'
    rows.append({'model': r.model.split(' (')[0], 'when': when, 'trained_on': 'Playoff series',
                 'series_correct': r.series_correct, 'series_logloss': r.series_logloss, 'champion_hits': int(r.champion_hits),
                 'seasons': int(r.seasons), 'avg_prob_on_champion': r.avg_prob_on_champion, 'playoff_rank_corr': r.playoff_rank_corr})
for src, when, label in (('Same-season network', 'Playoff time', 'Old: same-season network'),
                         ('Actual regular-season margin', 'Playoff time', 'Old: regular-season margin'),
                         ('Network 4 (forecast)', 'Preseason', 'Old: Network 4 forecast')):
    r = old[old.source == src].iloc[0]
    rows.append({'model': label, 'when': when, 'trained_on': 'Regular season', 'series_correct': round(r.series_correct * 100, 1),
                 'series_logloss': r.series_logloss, 'champion_hits': int(r.champion_hits), 'seasons': int(r.seasons),
                 'avg_prob_on_champion': round(r.avg_prob_on_champion * 100, 1), 'playoff_rank_corr': None})
base = pd.read_csv(f'{R2}/pnet_backtest.csv')
b = base[base.model == 'Better record always wins'].iloc[0]
rows.append({'model': 'Better record always wins', 'when': 'Playoff time', 'trained_on': '—', 'series_correct': b.series_correct,
             'series_logloss': None, 'champion_hits': None, 'seasons': 49, 'avg_prob_on_champion': None, 'playoff_rank_corr': None})
pb = pd.DataFrame(rows)
pb['key'] = pb.model + ' | ' + pb.when
pb.to_csv(f'{O}/playoff_backtest.csv', index=False)

ps_now = pd.read_csv(f'{R2}/pnet_seasons_Playoff_ensemble_playoff_time.csv')
ps_pre = pd.read_csv(f'{R2}/pnet_seasons_Playoff_ensemble_preseason.csv').set_index('season_end')
ps_now['preseason_pick'] = ps_now.season_end.map(ps_pre.pick)
ps_now['preseason_champion_prob'] = ps_now.season_end.map(ps_pre.champion_prob)
ps_now.sort_values('season_end', ascending=False)[['season_end', 'season', 'champion', 'runner_up', 'pick', 'pick_prob',
    'champion_prob', 'champion_pick_rank', 'correct', 'preseason_pick', 'preseason_champion_prob']].to_csv(f'{O}/playoff_seasons.csv', index=False)

po = pd.read_csv(f'{R2}/pnet_odds_2027.csv')
po['old_title'] = po.team.map(pd.read_csv(f'{R2}/playoff_odds_2027.csv').set_index('team').title)
po.to_csv(f'{O}/playoff_odds_2027.csv', index=False)
print('playoffs exported')

# ---------------------------------------------------------------- Finals network (finals_net.py, finals_2027.py)
fb = pd.read_csv(f'{R2}/fnet_backtest.csv')
fb['model'] = fb.model.str.replace(', series loss only', ' (series loss only)', regex=False)
fb['key'] = fb.model
fb[['key', 'model', 'series_correct', 'series_logloss', 'finals_correct', 'champion_hits', 'seasons', 'avg_prob_on_champion',
    'title_logloss', 'title_ll_vs_playoff_model', 'se']].to_csv(f'{O}/finals_backtest.csv', index=False)
fs = pd.read_csv(f'{R2}/fnet_seasons_Finals_ensemble.csv')
fs.sort_values('season_end', ascending=False)[['season_end', 'season', 'champion', 'runner_up', 'pick', 'pick_prob', 'champion_prob',
    'champion_pick_rank', 'correct', 'second', 'second_prob']].to_csv(f'{O}/finals_seasons.csv', index=False)
ft = pd.read_csv(f'{R2}/fnet_odds_2027_today.csv')
ft['through'] = pd.to_datetime(ft.through).map(lambda d: f'{d.day} {d:%B} {d.year}')
ft[['team', 'team_name', 'conference', 'wins', 'losses', 'margin', 'playoffs', 'conf_semis', 'conf_finals', 'finals', 'title', 'through']] \
    .to_csv(f'{O}/finals_today_2027.csv', index=False)
print('finals network exported')
