"""Playoff and Finals predictions from the team networks.

Team strength = predicted point margin (Network 4 forecast, Network 1, or the
same-season network), all out of sample. A game model turns a strength gap
into a game win probability:  P(home team wins) = Phi(k * gap + h).
Series odds come from playing out each game with the real home pattern, and
title odds from walking each season's real bracket.

  python playoffs.py      -> results2/playoff_*.csv + 2026-27 title odds
"""
import os
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.stats import norm

B = os.path.dirname(os.path.abspath(__file__))
OLD = os.path.join(os.path.dirname(B), 'nba_ranking_predictor', 'data')
R2 = f'{B}/results2'
rng = np.random.default_rng(0)

# ------------------------------------------------------------------ data
ser = pd.read_csv(f'{OLD}/playoff_series.csv')
ser['yr'] = ser.season.str[:4].astype(int) + 1
ser = ser[ser.yr >= 1978].copy()
ser['games_to_win'] = ser.wins_winner
ser['round'] = ser.round_name.map(lambda r: 'Finals' if r == 'Finals' else r.split('Conference ')[1])

st = pd.read_csv(f'{OLD}/standings.csv'); st['yr'] = st.season.str[:4].astype(int) + 1
tm = pd.read_csv(f'{B}/data/team_stats.csv'); tm['yr'] = tm.season.str[:4].astype(int) + 1
tm['mov'] = tm.points_per_game - tm.points_allowed_per_game
tm = tm.drop(columns=[c for c in ('conference',) if c in tm]).merge(st[['team_name', 'yr', 'conference', 'playoff_seed']], on=['team_name', 'yr'], how='left')

c4 = pd.read_csv(f'{R2}/cv_prior_net4.csv'); c1 = pd.read_csv(f'{R2}/cv_prior_net1.csv')
cs = pd.read_csv(f'{B}/results/cv_same.csv')
SOURCES = {
    'Network 4 (forecast)': c4, 'Network 1 (forecast)': c1, 'Same-season network': cs,
}
strength = {name: df.set_index(['season', 'team_name'])['pred_mov'] for name, df in SOURCES.items()}
strength['Actual regular-season margin'] = tm.set_index(['yr', 'team_name'])['mov']
record = tm.set_index(['yr', 'team_name'])['win_percentage']

PATTERN = {1: [1], 2: [1, 1, 0], 3: [1, 1, 0, 0, 1], 4: [1, 1, 0, 0, 1, 0, 1]}  # 1 = higher seed at home


def series_prob(p_home, p_away, need):
    """P(higher-seeded team wins a best-of-(2*need-1)) given its home/away game win probs."""
    pat = PATTERN[need]
    dp = {(0, 0): 1.0}
    win = 0.0
    for g in pat:
        p = p_home if g else p_away
        nxt = {}
        for (a, b), q in dp.items():
            for (da, db, pp) in ((1, 0, p), (0, 1, 1 - p)):
                na, nb = a + da, b + db
                if na == need: win += q * pp
                elif nb == need: pass
                else: nxt[(na, nb)] = nxt.get((na, nb), 0) + q * pp
        dp = nxt
    return win


def game_probs(gap, k, h):
    return norm.cdf(k * gap + h), norm.cdf(k * gap - h)


# ------------------------------------------------------------------ bracket trees
def brackets():
    """For each season, a list of series nodes; each slot is a team (bye) or a child node."""
    out = {}
    for yr, g in ser.groupby('yr'):
        g = g.sort_values('series_order')
        nodes, won_by = [], {}
        order = ['First Round', 'Semifinals', 'Finals', 'Finals']
        for _, r in g.iterrows():
            slots = []
            for t in (r.winner, r.loser):
                slots.append(('node', won_by[t]) if t in won_by else ('team', t))
            nodes.append({'slots': slots, 'winner': r.winner, 'loser': r.loser, 'need': int(r.games_to_win),
                          'round': r['round'], 'conf_round': r.round_name})
            won_by[r.winner] = len(nodes) - 1
        out[yr] = nodes
    return out


BR = brackets()


def node_dists(yr, s, k, h):
    """Exact winner distribution of every series node in season yr."""
    nodes = BR[yr]
    dists = []
    for nd in nodes:
        sd = [({sl[1]: 1.0} if sl[0] == 'team' else dists[sl[1]]) for sl in nd['slots']]
        d = {}
        for a, pa in sd[0].items():
            for b, pb in sd[1].items():
                pab = win_prob(yr, a, b, s, k, h, nd['need'])
                d[a] = d.get(a, 0) + pa * pb * pab
                d[b] = d.get(b, 0) + pa * pb * (1 - pab)
        dists.append(d)
    return dists


def win_prob(yr, a, b, s, k, h, need):
    sa, sb = s.get((yr, a), 0.0), s.get((yr, b), 0.0)
    a_home = record.get((yr, a), 0.5) >= record.get((yr, b), 0.5)
    hi, lo = (a, b) if a_home else (b, a)
    gap = s.get((yr, hi), 0.0) - s.get((yr, lo), 0.0)
    ph, pa = game_probs(gap, k, h)
    p_hi = series_prob(ph, pa, need)
    return p_hi if a_home else 1 - p_hi


def actual_series_probs(s, k, h, years):
    """P(actual winner) for every real series, given the real matchup."""
    out = []
    for yr in years:
        for nd in BR[yr]:
            out.append(win_prob(yr, nd['winner'], nd['loser'], s, k, h, nd['need']))
    return np.array(out)


HOME = norm.ppf(0.60)   # NBA home teams win about 60% of games between equal teams


def fit(s, years):
    """Fit only how much a point of strength gap matters; home court is fixed at the real NBA edge."""
    f = lambda k: -np.log(np.clip(actual_series_probs(s, k, HOME, years), 1e-6, 1)).sum()
    return minimize_scalar(f, bounds=(0.0, 0.3), method='bounded', options={'xatol': 1e-4}).x, HOME


# ------------------------------------------------------------------ backtest
years = sorted(BR)
summary, seasons_rows, series_rows = [], [], []
fitted = {}
for name, s in strength.items():
    s = s.to_dict()
    k_all, h_all = fit(s, years)
    fitted[name] = (k_all, h_all)
    hits, champ_p, final_hits, p_series, ok_series = 0, [], 0, [], []
    for yr in years:
        k, h = fit(s, [y for y in years if y != yr])          # leave this season out of the fit
        dists = node_dists(yr, s, k, h)
        title = dists[-1]
        champ = BR[yr][-1]['winner']; runner = BR[yr][-1]['loser']
        pick = max(title, key=title.get)
        hits += pick == champ; champ_p.append(title.get(champ, 0))
        # finals reached = the two conference-final winners
        cf = [i for i, nd in enumerate(BR[yr]) if 'Conference Finals' in nd['conf_round']]
        conf_picks = [max(dists[i], key=dists[i].get) for i in cf]
        final_hits += sum(p in (champ, runner) for p in conf_picks)
        for nd in BR[yr]:
            p = win_prob(yr, nd['winner'], nd['loser'], s, k, h, nd['need'])
            p_series.append(p); ok_series.append(p > 0.5)
            if name == 'Network 4 (forecast)':
                series_rows.append({'season_end': yr, 'season': f'{yr-1}-{str(yr)[2:]}', 'round': nd['conf_round'],
                                    'winner': nd['winner'], 'loser': nd['loser'],
                                    'result': f"{nd['need']}-{int(ser[(ser.yr == yr) & (ser.winner == nd['winner']) & (ser.loser == nd['loser'])].wins_loser.iloc[0])}",
                                    'p_winner': round(p, 3)})
        if name == 'Network 4 (forecast)':
            top = sorted(title.items(), key=lambda x: -x[1])[:3]
            seasons_rows.append({'season_end': yr, 'season': f'{yr-1}-{str(yr)[2:]}', 'champion': champ, 'runner_up': runner,
                                 'pick': pick, 'pick_prob': round(top[0][1], 3), 'champion_prob': round(title.get(champ, 0), 3),
                                 'champion_pick_rank': sorted(title, key=lambda t: -title[t]).index(champ) + 1,
                                 'second': top[1][0], 'third': top[2][0]})
    p_series = np.array(p_series)
    summary.append({'source': name, 'series': len(p_series), 'series_correct': round(float(np.mean(ok_series)), 3),
                    'series_logloss': round(float(-np.log(p_series).mean()), 3),
                    'champion_hits': int(hits), 'seasons': len(years),
                    'avg_prob_on_champion': round(float(np.mean(champ_p)), 3),
                    'finalists_correct': int(final_hits), 'k': round(k_all, 4), 'home': round(h_all, 3)})
# baseline: better regular-season record always wins
ok = [record.get((yr, nd['winner']), 0) >= record.get((yr, nd['loser']), 0) for yr in years for nd in BR[yr]]
champ_rec = sum(BR[yr][-1]['winner'] == max({nd['winner'] for nd in BR[yr]} | {nd['loser'] for nd in BR[yr]},
                key=lambda t: record.get((yr, t), 0)) for yr in years)
summary.append({'source': 'Better record always wins', 'series': len(ok), 'series_correct': round(float(np.mean(ok)), 3),
                'series_logloss': None, 'champion_hits': int(champ_rec), 'seasons': len(years),
                'avg_prob_on_champion': None, 'finalists_correct': None, 'k': None, 'home': None})
summ = pd.DataFrame(summary)
summ.to_csv(f'{R2}/playoff_backtest.csv', index=False)
pd.DataFrame(seasons_rows).to_csv(f'{R2}/playoff_seasons.csv', index=False)
pd.DataFrame(series_rows).to_csv(f'{R2}/playoff_series_preds.csv', index=False)
print(summ.to_string())

# ------------------------------------------------------------------ 2026-27 simulation
f4 = pd.read_csv(f'{R2}/forecast_2027_net4.csv')
names26 = c4[c4.season == 2026].set_index('Team').team_name
f4['team_name'] = f4.Team.map(names26)
conf = tm[tm.yr == 2026].set_index('team_name').conference
f4['conf'] = f4.team_name.map(conf)
resid = (c4.mov - c4.pred_mov).std()                # how far a forecast margin is from the real one
k_true, h_true = fitted['Actual regular-season margin']
N = 20000
T = len(f4); mu = f4.margin_best.values
names = f4.team_name.values; confs = f4.conf.values
counts = {c: np.zeros(T) for c in ('playoffs', 'conf_semis', 'conf_finals', 'finals', 'title')}


def g_prob(i, j, m, home_i):
    ph, pa = game_probs(m[i] - m[j], k_true, h_true)
    return ph if home_i else 1 - pa if False else (ph if home_i else 1 - game_probs(m[j] - m[i], k_true, h_true)[0])


def play_series(i, j, m, wins):
    hi, lo = (i, j) if wins[i] >= wins[j] else (j, i)
    ph, pa = game_probs(m[hi] - m[lo], k_true, h_true)
    return hi if rng.random() < series_prob(ph, pa, 4) else lo


def play_game(i, j, m, wins):
    hi, lo = (i, j) if wins[i] >= wins[j] else (j, i)
    return hi if rng.random() < game_probs(m[hi] - m[lo], k_true, h_true)[0] else lo


for _ in range(N):
    m = mu + rng.normal(0, resid, T)                          # true strength this season
    p = np.clip(0.5 + m * 0.0325, 0.03, 0.97)                 # ~2.7 wins per point of margin
    wins = rng.binomial(82, p) + rng.random(T) * 0.01         # tiny jitter breaks ties
    champs = []
    for cname in ('East', 'West'):
        idx = np.where(confs == cname)[0]
        order = idx[np.argsort(-wins[idx])]
        s7 = play_game(order[6], order[7], m, wins)
        l78 = order[7] if s7 == order[6] else order[6]
        w910 = play_game(order[8], order[9], m, wins)
        s8 = play_game(l78, w910, m, wins)
        seeds = list(order[:6]) + [s7, s8]
        for t in seeds: counts['playoffs'][t] += 1
        r1 = [play_series(seeds[a], seeds[b], m, wins) for a, b in ((0, 7), (3, 4), (2, 5), (1, 6))]
        for t in r1: counts['conf_semis'][t] += 1
        r2 = [play_series(r1[0], r1[1], m, wins), play_series(r1[2], r1[3], m, wins)]
        for t in r2: counts['conf_finals'][t] += 1
        cf = play_series(r2[0], r2[1], m, wins)
        counts['finals'][cf] += 1
        champs.append(cf)
    counts['title'][play_series(champs[0], champs[1], m, wins)] += 1

odds = pd.DataFrame({'team': f4.Team, 'team_name': names, 'conference': confs,
                     'projected_wins': f4.wins_best.round(1), 'projected_margin': f4.margin_best.round(1)})
for c, v in counts.items():
    odds[c] = (v / N * 100).round(1)
odds = odds.sort_values('title', ascending=False)
odds.to_csv(f'{R2}/playoff_odds_2027.csv', index=False)
print(odds.to_string())
print('forecast margin error SD', round(resid, 2), 'game model k,h', round(k_true, 4), round(h_true, 3))
