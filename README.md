# NBA team-as-a-set-of-players neural networks

Every NBA team-season since 1976-77 is modeled as a **set of its players** (a list of lists), not a pile of
individual players: one shared network reads each player's box-score and advanced stats, players attend only to
their own teammates, and the team is predicted as a whole. On top of that:

- **Networks 1–4** for regular-season wins: Network 1 is the team-set network (Deep Sets + Set Transformer); Network 2
  adds a star network (stats plus encoded awards, MVP 4, Finals MVP 3, All-NBA 1st 3 …); Network 3 adds
  roster-change ratings (how a team's record moved when a player's minutes on it changed); Network 4 adds both.
- **An All-Star ranking** from the star network and the roster-change ratings, plus a study of teams that change one key player.
- **A playoff model** trained on 711 real playoff series (exact series scores, end-of-season rosters, playoff experience).
- **A Finals network** that picks the champion once the regular season ends, from players, team stats and the
  regular season game by game, trained on series scores and on the champion itself through each season's real bracket.

## Results (each season predicted by a model that never saw it)

Regular-season wins, players' previous-season stats, all seasons 1978–2026 (10-fold CV by season):

| Model | Avg. miss (wins) |
|---|---|
| Network 1 | 5.83 |
| Network 4 | **5.73** |

Champion picks, 1978–2026 (49 seasons):

| Model | Champions picked | Avg. title odds given to the champion | Title log loss |
|---|---|---|---|
| Margin + record only | 21 | 28.5% | 1.626 |
| Playoff model | 24 | 31.3% | 1.461 |
| Finals ensemble | **25** | **33.3%** | **1.437** |

The roster is what drives title accuracy; across-season features (late-season form, the game-by-game reader)
added nothing measurable on top of final margin and record. The Finals ensemble's edge over the playoff model is
within its standard error. Full tables are in `results/`, `results2/` and `dashboard/`.

## Code

| Step | Script | What it does |
|---|---|---|
| 1 | `fetch.py` | per-game and advanced player stats, every season (basketball-reference, 1 request / 4 s) |
| 2 | `fetch_games.py` | every game result, every season |
| 3 | `build_dataset.py` | per-season z-scored player features, team rosters |
| 4 | `model.py`, `train.py`, `blend.py` | Network 1: Deep Sets / Set Transformer, CV, time split, 2026-27 forecast |
| 5 | `players2.py`, `train2.py`, `final2.py` | star network, roster-change ratings, Networks 1–4, All-Star ranking |
| 6 | `playoffs.py` | first playoff version (rescaled regular-season strength) |
| 7 | `playoff_net.py`, `playoff_compare.py`, `playoff_2027.py` | playoff model, backtest, 2026-27 odds |
| 8 | `finals_net.py`, `finals_2027.py` | Finals network (`cv <variant>`, `report`), 2026-27 "if the playoffs started today" |
| 9 | `export_dashboard.py` | writes the dashboard data in `dashboard/` |

`whatif.py` forecasts a custom roster with Network 1.

### Data not in this repo

Scraped data and trained models are not committed; the scripts rebuild them. A few inputs come from outside these
scripts and must be placed by hand:

- `data/team_stats.csv` (team records and per-game stats by season) and `data/finals_mvp.csv` (player_id, season)
- `../nba_ranking_predictor/data/playoff_series.csv`, `standings.csv`, `playoff_player_stats.csv`
- `data/team_map.csv` (season, abbreviation, team name) is included.

### Dashboard

`dashboard/index.html` is the results page; `dashboard/test.html` renders it locally with the exported data:

```
python -m http.server 8765 --directory dashboard
```

then open http://localhost:8765/test.html.

## Setup

```
pip install -r requirements.txt
```

Python 3.12, CPU PyTorch. Set `THREADS` to control torch threads.
