"""Download player per-game + advanced stats (per-team stints) for every NBA
season 1976-77 .. 2026-27 from basketball-reference.com.

Keeps traded players' per-team rows (not just the season-total row), because the
network needs to know exactly which players were on which team.
Rate limited to one request every 4 s (bbref allows 20/min).
"""
import io, os, sys, time
import pandas as pd
import requests

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data', 'raw')
H = {'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 '
                   '(KHTML, like Gecko) Chrome/120.0 Safari/537.36'}
GAP = 4.0
_last = 0.0


def get(url):
    global _last
    for attempt in range(5):
        w = GAP - (time.time() - _last)
        if w > 0:
            time.sleep(w)
        try:
            r = requests.get(url, headers=H, timeout=60)
        except requests.RequestException as e:      # dropped connection: wait and retry
            _last = time.time()
            print('network error, retrying in 30s:', type(e).__name__, flush=True)
            time.sleep(30)
            continue
        _last = time.time()
        if r.status_code == 429:
            print('429 rate-limited; sleeping 120s', flush=True)
            time.sleep(120)
            continue
        r.raise_for_status()
        r.encoding = 'utf-8'
        return r.text.replace('<!--', '').replace('-->', '')
    raise RuntimeError(f'failed {url}')


def parse(html, table_id):
    df = pd.read_html(io.StringIO(html), attrs={'id': table_id}, extract_links='body')[0]
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [c[-1] for c in df.columns]
    pid = df['Player'].map(lambda x: x[1] if isinstance(x, tuple) else None)
    out = df.map(lambda x: x[0] if isinstance(x, tuple) else x)
    out['player_id'] = pid.str.extract(r'/players/\w/(\w+)\.html')[0]
    out = out[out['Player'] != 'Player']          # repeated header rows
    out = out[out['player_id'].notna()]
    out = out.rename(columns={'Tm': 'Team'})
    return out


def main(first=1977, last=2027):
    os.makedirs(OUT, exist_ok=True)
    for yr in range(first, last + 1):
        for kind, tid in [('per_game', 'per_game_stats'), ('advanced', 'advanced')]:
            path = os.path.join(OUT, f'{yr}_{kind}.csv')
            if os.path.exists(path) and yr != last:
                continue
            html = get(f'https://www.basketball-reference.com/leagues/NBA_{yr}_{kind}.html')
            ids = set(pd.Series([tid]))
            try:
                df = parse(html, tid)
            except ValueError:
                alt = 'per_game' if kind == 'per_game' else 'advanced_stats'
                df = parse(html, alt)
            df['season'] = yr
            df.to_csv(path, index=False)
            print(yr, kind, len(df), flush=True)


if __name__ == '__main__':
    a = [int(x) for x in sys.argv[1:]]
    main(*a)
