"""Turn raw bbref player tables into team-roster tensors ("list of lists").

Each team-season becomes a set of player rows. Two feature views are built:

  same   : the player's stats WITH THAT TEAM in that season (descriptive model)
  prior  : the player's full-season stats from the previous two seasons, plus age
           and experience (forecast model: "how good will this new roster be?")

Both views carry the player's share of the team's minutes in the target season,
which tells the network who actually plays.
Every stat is z-scored within its own season so 1977 and 2026 are comparable.
"""
import glob, os
import numpy as np
import pandas as pd

D = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data')

PG_STATS = ['MP', 'PTS', 'TRB', 'ORB', 'DRB', 'AST', 'STL', 'BLK', 'TOV', 'PF',
            'FGA', '3PA', 'FTA', 'FG%', '3P%', 'FT%', 'eFG%']
ADV_STATS = ['PER', 'TS%', '3PAr', 'FTr', 'ORB%', 'DRB%', 'TRB%', 'AST%', 'STL%',
             'BLK%', 'TOV%', 'USG%', 'OWS', 'DWS', 'WS', 'WS/48', 'OBPM', 'DBPM',
             'BPM', 'VORP']
PER36 = ['PTS', 'TRB', 'ORB', 'DRB', 'AST', 'STL', 'BLK', 'TOV', 'PF', 'FGA', '3PA', 'FTA']
STATS = ['MP', 'G', 'GS_frac'] + [f'{s}_36' for s in PER36] + \
        ['FG%', '3P%', 'FT%', 'eFG%'] + ADV_STATS
TOTAL_TAGS = {'TOT', '2TM', '3TM', '4TM', '5TM'}


def load_raw():
    rows = []
    for yr in sorted({int(os.path.basename(f)[:4]) for f in glob.glob(f'{D}/raw/*_advanced.csv')}):
        pg = pd.read_csv(f'{D}/raw/{yr}_per_game.csv')
        ad = pd.read_csv(f'{D}/raw/{yr}_advanced.csv')
        pg['_k'] = pg.groupby(['player_id', 'Team']).cumcount()
        ad['_k'] = ad.groupby(['player_id', 'Team']).cumcount()
        keep_pg = ['player_id', 'Team', '_k', 'Player', 'Age', 'Pos', 'G', 'GS'] + \
                  [c for c in PG_STATS if c in pg.columns]
        keep_ad = ['player_id', 'Team', '_k', 'MP'] + [c for c in ADV_STATS if c in ad.columns]
        m = pg[keep_pg].merge(ad[keep_ad].rename(columns={'MP': 'MP_tot'}),
                              on=['player_id', 'Team', '_k'], how='left')
        m['season'] = yr
        rows.append(m)
    df = pd.concat(rows, ignore_index=True)
    for c in PG_STATS + ADV_STATS + ['Age', 'G', 'GS', 'MP_tot']:
        if c not in df:
            df[c] = np.nan
        df[c] = pd.to_numeric(df[c], errors='coerce')
    df['MP_tot'] = df['MP_tot'].fillna(df['MP'] * df['G'])
    for s in PER36:
        df[f'{s}_36'] = np.where(df['MP'] > 0, df[s] / df['MP'].clip(lower=1e-6) * 36, np.nan)
    df['GS_frac'] = df['GS'] / df['G']
    df['is_total'] = df['Team'].isin(TOTAL_TAGS)
    n_rows = df.groupby(['season', 'player_id'])['Team'].transform('size')
    df['season_total'] = df['is_total'] | (n_rows == 1)   # one row = whole season
    return df


def zscore_by_season(df, cols, weight_col='MP_tot'):
    """Standardize each stat within season (minute-weighted mean/std, players with MP>=100)."""
    out = pd.DataFrame(index=df.index)
    miss = pd.DataFrame(index=df.index)
    for c in cols:
        z = pd.Series(np.nan, index=df.index)
        for yr, g in df.groupby('season'):
            ref = g[(g[weight_col] >= 100) & g['season_total'] & g[c].notna()]
            if len(ref) < 30:
                continue
            w = ref[weight_col].values
            mu = np.average(ref[c], weights=w)
            sd = np.sqrt(np.average((ref[c] - mu) ** 2, weights=w)) + 1e-6
            z.loc[g.index] = (g[c] - mu) / sd
        out[c] = z.clip(-8, 8)
        miss[c] = z.isna()
    return out, miss


def build():
    df = load_raw()
    z, miss = zscore_by_season(df, STATS)
    z = z.add_prefix('z_')
    df = pd.concat([df, z], axis=1)
    df['logMP'] = np.log1p(df['MP_tot'])
    df['n_missing'] = miss.sum(axis=1)

    # experience: number of prior NBA seasons seen in the data (since 1977)
    first = df.groupby('player_id')['season'].transform('min')
    df['exp'] = (df['season'] - first).clip(upper=20)
    df.to_pickle(f'{D}/players_all.pkl')     # every row incl. season totals (used by players2.py)

    stints = df[~df['is_total']].copy()
    tot = df[df['season_total']].set_index(['player_id', 'season'])
    zc = [f'z_{s}' for s in STATS]

    # target-season minutes share
    team_mp = stints.groupby(['season', 'Team'])['MP_tot'].transform('sum')
    stints['mp_share'] = stints['MP_tot'] / team_mp
    stints['g_share'] = stints['G'] / stints.groupby(['season', 'Team'])['G'].transform('max')

    # SAME-season view: stats with this team
    same_cols = zc + ['logMP', 'Age', 'exp']
    stints_same = stints[same_cols].fillna(0.0)

    # PRIOR view: previous-season and two-seasons-ago full-season stats
    prior = []
    for lag in (1, 2):
        key = list(zip(stints['player_id'], stints['season'] - lag))
        p = tot.reindex(key)[zc + ['logMP']]
        p.index = stints.index
        has = p['logMP'].notna().astype(float)
        p = p.fillna(0.0).add_suffix(f'_lag{lag}')
        p[f'has_lag{lag}'] = has
        prior.append(p)
    stints_prior = pd.concat(prior, axis=1)
    stints_prior['Age'] = stints['Age']
    stints_prior['exp'] = stints['exp']

    for v in (stints_same, stints_prior):
        v['Age'] = (v['Age'] - 27) / 4
        v['exp'] = v['exp'] / 5
        v['mp_share5'] = stints['mp_share'] * 5
        v['g_share'] = stints['g_share']

    # targets
    ts = pd.read_csv(f'{D}/team_stats.csv')
    ts['season_yr'] = ts['season'].str[:4].astype(int) + 1
    ts['mov'] = ts['points_per_game'] - ts['points_allowed_per_game']
    tmap = pd.read_csv(f'{D}/team_map.csv')
    ts = ts.merge(tmap, left_on=['season_yr', 'team_name'], right_on=['yr', 'team_name'])
    ts = ts[['season_yr', 'team', 'team_name', 'wins', 'losses', 'win_percentage', 'mov']]
    ts = ts.rename(columns={'season_yr': 'season', 'team': 'Team'})

    meta = stints[['season', 'Team', 'player_id', 'Player', 'MP_tot', 'mp_share']]
    return meta, stints_same, stints_prior, ts


def to_tensors(meta, feats, teams, max_p=None):
    """Pack into [n_team, max_players, n_feat] with mask; teams sorted by minutes."""
    keys = list(meta.groupby(['season', 'Team']).groups.keys())
    groups = meta.groupby(['season', 'Team']).indices
    max_p = max_p or max(len(v) for v in groups.values())
    F = feats.shape[1]
    X = np.zeros((len(keys), max_p, F), np.float32)
    M = np.zeros((len(keys), max_p), bool)
    W = np.zeros((len(keys), max_p), np.float32)
    fv = feats.values.astype(np.float32)
    share = meta['mp_share'].values
    for i, k in enumerate(keys):
        idx = groups[k]
        idx = idx[np.argsort(-share[idx])][:max_p]
        X[i, :len(idx)] = fv[idx]
        M[i, :len(idx)] = True
        W[i, :len(idx)] = share[idx]
    kdf = pd.DataFrame(keys, columns=['season', 'Team']).merge(teams, on=['season', 'Team'], how='left')
    return X, M, W, kdf


if __name__ == '__main__':
    meta, same, prior, ts = build()
    print(meta.groupby(['season', 'Team']).size().describe())
    print('features same/prior:', same.shape[1], prior.shape[1])
    import pickle
    pickle.dump((meta, same, prior, ts), open(f'{D}/dataset.pkl', 'wb'))
