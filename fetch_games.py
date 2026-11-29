"""Download every NBA game result 1977-78 .. 2026-27 (so far) from
basketball-reference's monthly schedule pages, for across-the-season features.

  python fetch_games.py [first] [last]   -> data/games/{yr}.csv
Rate limited by fetch.get (one request every 4 s).
"""
import io, os, re, sys
import pandas as pd
from fetch import get

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data', 'games')
BASE = 'https://www.basketball-reference.com'


def parse(html, yr):
    try:
        df = pd.read_html(io.StringIO(html), attrs={'id': 'schedule'}, extract_links='body')[0]
    except ValueError:
        return pd.DataFrame()
    cols = list(df.columns)
    vis, hom = [c for c in cols if str(c).startswith('Visitor')][0], [c for c in cols if str(c).startswith('Home')][0]
    pts = [c for c in cols if str(c).startswith('PTS')]
    val = lambda x: x[0] if isinstance(x, tuple) else x
    link = lambda x: x[1] if isinstance(x, tuple) else None
    def ab(u):
        m = re.search(r'/teams/(\w+)/', u) if isinstance(u, str) else None
        return m.group(1) if m else None
    out = pd.DataFrame({
        'date': df['Date'].map(val), 'visitor': df[vis].map(val), 'v_abbr': df[vis].map(link).map(ab),
        'v_pts': pd.to_numeric(df[pts[0]].map(val), errors='coerce'),
        'home': df[hom].map(val), 'h_abbr': df[hom].map(link).map(ab),
        'h_pts': pd.to_numeric(df[pts[1]].map(val), errors='coerce'),
    })
    if 'Notes' in df: out['notes'] = df['Notes'].map(val)
    out = out[out.date != 'Date']
    return out


def season(yr):
    first = get(f'{BASE}/leagues/NBA_{yr}_games.html')
    months = re.findall(rf'href="(/leagues/NBA_{yr}_games-[\w-]+\.html)"', first)
    seen, pages = set(), []
    for m in months:
        if m not in seen: seen.add(m); pages.append(m)
    frames = [parse(first, yr)]
    first_month = re.search(rf'NBA_{yr}_games-([\w-]+)\.html', pages[0]).group(1) if pages else None
    for i, p in enumerate(pages):
        if i == 0 and len(frames[0]):
            # the season page already shows the first month
            continue
        frames.append(parse(get(BASE + p), yr))
    df = pd.concat(frames, ignore_index=True)
    df = df.drop_duplicates(subset=['date', 'visitor', 'home'])
    df['season'] = yr
    return df


def main(first=1978, last=2027):
    os.makedirs(OUT, exist_ok=True)
    for yr in range(first, last + 1):
        path = f'{OUT}/{yr}.csv'
        if os.path.exists(path) and yr != 2027:
            continue
        df = season(yr)
        df.to_csv(path, index=False)
        print(yr, len(df), int(df.h_pts.notna().sum()), flush=True)


if __name__ == '__main__':
    main(*[int(x) for x in sys.argv[1:]])
