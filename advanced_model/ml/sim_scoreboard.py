"""
ml/sim_scoreboard.py
====================
R5 (step 0 of Plans/SIMULATION_FIX_PLAN.md): measure the engine against reality for every
projection, not only the ~20 tagged picks a night.

Two halves:
  * The live run writes one sim file per slate, logs/<month>/scoreboard/sim_<date>.csv:
    mean, integer median, p10, p90, line and P(over) per simulated player and stat, per team
    score and per game total (sim_rows, write_sim_file). No database change.
  * ml/daily_metrics.py grades the nights up to its date against the box scores
    (scoreboard_report). Read-only.

Nights without a sim file (all nights before this code went live) are graded on team scores
and game totals only, read from the predicts file: its "PROJECTED SCORE" line is the sim mean.
Their prop numbers say "no data", never zero.
"""
import csv
import math
import os
import re
import sqlite3
from datetime import datetime, timedelta

MODEL_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NBA_DB = os.path.join(MODEL_DIR, 'database', 'nba_data.db')
TRACKER_DB = os.path.join(MODEL_DIR, 'database', 'bet_tracker.db')

SIM_FIELDS = ['game_date', 'matchup', 'kind', 'team', 'opponent', 'player', 'stat',
              'mean', 'median', 'p10', 'p90', 'line', 'p_over', 'min_mean', 'n_sims']
# (sim key, Odds API prop name, box-score category)
PROP_STATS = [('PTS', 'points', 'POINTS'), ('REB', 'rebounds', 'REBOUNDS'),
              ('AST', 'assists', 'ASSISTS')]
WINDOWS = [7, 30]


# ── Sim side: what the live run writes ──────────────────────────────────────────

def dist_summary(values, line=None) -> dict:
    """Mean, integer median (sorted[n // 2], as the old path stores it), p10, p90 and, when
    there is a line, P(over) = share of runs above it (the count compute_prop_edge uses)."""
    vals = sorted(values)
    n = len(vals)
    if n == 0:
        raise ValueError('empty distribution')
    out = {'mean': round(sum(vals) / n, 4), 'median': vals[n // 2],
           'p10': vals[(n * 10) // 100], 'p90': vals[(n * 90) // 100],
           'line': '', 'p_over': '', 'n_sims': n}
    if line is not None and line != '':
        line = float(line)
        out['line'] = line
        out['p_over'] = round(sum(1 for v in vals if v > line) / n, 4)
    return out


def sim_rows(matchup, home, away, home_scores, away_scores, prop_tracker, team_of,
             minutes=None, props=None, total_line=None) -> list:
    """Rows of the sim file for one simulated game. Reads the lists, never changes them,
    prints nothing and draws no random numbers.

    home / away     tricodes
    prop_tracker    {player: {'PTS': [...], 'REB': [...], 'AST': [...]}} (the worker's lists)
    team_of         {player: tricode}
    minutes         {player: expected minutes} (optional)
    props           {player: {'points': {'line': x}, ...}} (Odds API or replay lines)
    total_line      market game total, or None
    """
    minutes = minutes or {}
    props = props or {}
    rows = []
    base = {'matchup': matchup, 'player': '', 'min_mean': ''}
    for team, opp, scores in ((home, away, home_scores), (away, home, away_scores)):
        rows.append({**base, 'kind': 'TEAM', 'team': team, 'opponent': opp, 'stat': 'PTS',
                     **dist_summary(scores)})
    totals = [h + a for h, a in zip(home_scores, away_scores)]
    rows.append({**base, 'kind': 'GAME', 'team': home, 'opponent': away, 'stat': 'TOTAL',
                 **dist_summary(totals, total_line)})
    for player, dists in prop_tracker.items():
        team = team_of.get(player, '')
        opp = away if team == home else (home if team == away else '')
        p_props = props.get(player) or {}
        mins = minutes.get(player)
        for key, prop_name, _ in PROP_STATS:
            values = dists.get(key) or []
            if not values:
                continue
            line = (p_props.get(prop_name) or {}).get('line')
            rows.append({'matchup': matchup, 'kind': 'PLAYER', 'team': team, 'opponent': opp,
                         'player': player, 'stat': key,
                         'min_mean': '' if mins is None else round(float(mins), 2),
                         **dist_summary(values, line)})
    return rows


def sim_file_path(game_date: str, base_dir: str = None, folder: str = 'scoreboard') -> str:
    """folder: 'scoreboard' (the live run) or 'shadow_r28' (R28 shadow track, ml/shadow_r28.py)."""
    month = datetime.strptime(game_date[:10], '%Y-%m-%d').strftime('%B').lower()
    return os.path.join(base_dir or MODEL_DIR, 'logs', month, folder, f'sim_{game_date[:10]}.csv')


def read_sim_file(game_date: str, base_dir: str = None, folder: str = 'scoreboard'):
    """The sim file's rows as dicts (strings), or None when there is no file."""
    path = sim_file_path(game_date, base_dir, folder)
    if not os.path.exists(path):
        return None
    with open(path, newline='', encoding='utf-8') as f:
        return list(csv.DictReader(f))


def write_sim_file(rows, game_date: str, base_dir: str = None):
    """Write logs/<month>/scoreboard/sim_<date>.csv. The latest run of a slate is the record,
    game by game (as W1): a re-run replaces the rows of the games it simulated and keeps the
    others. Prints one [SCOREBOARD] line. Never raises: a failure is a WARN."""
    if not rows:
        return None
    try:
        path = sim_file_path(game_date, base_dir)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        new_games = {r['matchup'] for r in rows}
        kept = [r for r in (read_sim_file(game_date, base_dir) or [])
                if r.get('matchup') not in new_games]
        tmp = path + '.tmp'
        with open(tmp, 'w', newline='', encoding='utf-8') as f:
            w = csv.DictWriter(f, fieldnames=SIM_FIELDS, extrasaction='ignore')
            w.writeheader()
            w.writerows(kept)
            w.writerows({**r, 'game_date': game_date[:10]} for r in rows)
        os.replace(tmp, path)
        n_players = len({(r['matchup'], r['player']) for r in rows if r['kind'] == 'PLAYER'})
        extra = ''
        if kept:
            extra = f", kept {len({r['matchup'] for r in kept})} game(s) from an earlier run"
        print(f"[SCOREBOARD] sim file: {n_players} players, {len(new_games)} games{extra} -> {path}")
        return path
    except Exception as e:
        from utils.run_alerts import alert
        alert('WARN', 'scoreboard', f"sim file not written ({e}) -> predictions unaffected")
        return None


# ── Grading side: what ml/daily_metrics.py reads ────────────────────────────────

_MATCHUP_RE = re.compile(r'^\s*MATCHUP:\s*(.+?)\s*$')
_TOTAL_RE = re.compile(r'^\s*Total:\s+O/U\s+([0-9.]+)')
_SCORE_RE = re.compile(r'^\s*PROJECTED SCORE:\s*([A-Z]{2,4})\s+([0-9.]+)\s+-\s+([A-Z]{2,4})\s+([0-9.]+)')


def parse_predicts_file(path: str) -> list:
    """Team means and the market total per game from a live predicts file:
    [{'matchup', 'home', 'away', 'home_mean', 'away_mean', 'total_line'}]."""
    games, matchup, total = [], None, None
    with open(path, encoding='utf-8', errors='replace') as f:
        for line in f:
            m = _MATCHUP_RE.match(line)
            if m:
                matchup, total = m.group(1), None
                continue
            m = _TOTAL_RE.match(line)
            if m and matchup:
                total = float(m.group(1))
                continue
            m = _SCORE_RE.match(line)
            if m and matchup:
                games.append({'matchup': matchup, 'home': m.group(1), 'home_mean': float(m.group(2)),
                              'away': m.group(3), 'away_mean': float(m.group(4)),
                              'total_line': total})
                matchup, total = None, None
    return games


def predicts_path(game_date: str, base_dir: str = None) -> str:
    from utils.prediction_paths import get_prediction_filepath
    return get_prediction_filepath(game_date, mode='live', ext='txt', base_dir=base_dir or MODEL_DIR)


def _ro(path: str):
    return sqlite3.connect(f"file:{path}?mode=ro", uri=True)


def _team_codes() -> dict:
    from nba_api.stats.static import teams
    return {int(t['id']): t['abbreviation'] for t in teams.get_teams()}


def load_box_window(start: str, end: str, nba_db: str = None, team_codes: dict = None) -> dict:
    """One read-only query for the whole window. Returns
    {date: {'teams': {tricode: points}, 'players': {name: {'POINTS', 'REBOUNDS', 'ASSISTS',
    'minutes'}}}}. Duplicate (game_id, player_id) rows are collapsed (utils/box_actuals)."""
    from utils.box_actuals import _minutes_to_float
    codes = team_codes if team_codes is not None else _team_codes()
    end_excl = (datetime.strptime(end, '%Y-%m-%d') + timedelta(days=1)).strftime('%Y-%m-%d')
    conn = _ro(nba_db or NBA_DB)
    try:
        rows = conn.execute(
            "SELECT game_date, game_id, player_id, player_name, team_id, minutes, pts, reb, ast "
            "FROM box_scores WHERE game_date >= ? AND game_date < ?", (start, end_excl)).fetchall()
    finally:
        conn.close()
    out, seen = {}, set()
    for gdate, game_id, player_id, name, team_id, minutes, pts, reb, ast in rows:
        if (game_id, player_id) in seen:
            continue
        seen.add((game_id, player_id))
        day = out.setdefault(str(gdate)[:10], {'teams': {}, 'players': {}})
        code = codes.get(int(team_id)) if team_id is not None else None
        if code:
            day['teams'][code] = day['teams'].get(code, 0) + (pts or 0)
        if name:
            day['players'][name] = {'POINTS': pts, 'REBOUNDS': reb, 'ASSISTS': ast,
                                    'minutes': _minutes_to_float(minutes)}
    return out


def load_pick_counts(start: str, end: str, tracker_db: str = None) -> dict:
    """Post-gate picks per night: ml_shadow_picks, cohort 'selected', current rows (W1).
    None when the table cannot be read."""
    from utils.rerun import current_only
    try:
        conn = _ro(tracker_db or TRACKER_DB)
        try:
            rows = conn.execute(
                "SELECT game_date, COUNT(*) FROM ml_shadow_picks WHERE cohort = 'selected' "
                "AND game_date >= ? AND game_date <= ?" + current_only(conn, 'ml_shadow_picks') +
                " GROUP BY game_date", (start, end)).fetchall()
        finally:
            conn.close()
        return {str(d)[:10]: n for d, n in rows}
    except sqlite3.Error:
        return None


def _f(x):
    return None if x is None or x == '' else float(x)


def grade_night(game_date: str, box_day: dict, base_dir: str = None, folder: str = 'scoreboard'):
    """Errors of one night, or None when the night has no projections. Lists, not means,
    so windows can pool them: team (sim - real per team-game), total (sim - real per game),
    vs_market (sim total - market line), market (line - real), props {stat: [sim mean - actual]},
    inside [0/1 per prop with a line]."""
    from utils.box_actuals import ActualsIndex, actual_for
    sim = read_sim_file(game_date, base_dir, folder)
    if sim is None and folder != 'scoreboard':
        return None   # R28 shadow track: no predicts-file fallback
    if sim is not None:
        source = 'sim_file'
        games = {}
        for r in sim:
            g = games.setdefault(r['matchup'], {})
            if r['kind'] == 'TEAM':
                g.setdefault('teams', []).append((r['team'], _f(r['mean'])))
            elif r['kind'] == 'GAME':
                g['total'] = (_f(r['mean']), _f(r['line']))
        game_list = [{'teams': g.get('teams', []), 'total_mean': g.get('total', (None, None))[0],
                      'total_line': g.get('total', (None, None))[1]} for g in games.values()]
    else:
        path = predicts_path(game_date, base_dir)
        if not os.path.exists(path):
            return None
        source = 'predicts_file'
        game_list = [{'teams': [(g['home'], g['home_mean']), (g['away'], g['away_mean'])],
                      'total_mean': g['home_mean'] + g['away_mean'], 'total_line': g['total_line']}
                     for g in parse_predicts_file(path)]
        if not game_list:
            return None

    night = {'date': game_date, 'source': source, 'graded': False, 'team': [], 'total': [],
             'vs_market': [], 'market': [], 'props': {k: [] for k, _, _ in PROP_STATS},
             'inside': [], 'n_games': len(game_list)}
    real = (box_day or {}).get('teams', {})
    for g in game_list:
        reals = [real.get(t) for t, _ in g['teams']]
        if g['total_line'] is not None and g['total_mean'] is not None:
            night['vs_market'].append(g['total_mean'] - g['total_line'])
        if len(reals) != 2 or None in reals:
            continue   # game not in the box scores (yet)
        for (_, mean), r in zip(g['teams'], reals):
            night['team'].append(mean - r)
        night['total'].append(g['total_mean'] - sum(reals))
        if g['total_line'] is not None:
            night['market'].append(g['total_line'] - sum(reals))
    night['graded'] = bool(night['team'])

    if sim is not None and box_day:
        index = ActualsIndex(box_day.get('players', {}))
        cats = {k: c for k, _, c in PROP_STATS}
        for r in sim:
            if r['kind'] != 'PLAYER' or r['line'] in ('', None) or r['stat'] not in cats:
                continue
            actual = actual_for(index, r['player'], cats[r['stat']])
            if actual is None:
                continue   # did not play, or no box-score row
            night['props'][r['stat']].append(_f(r['mean']) - actual)
            night['inside'].append(1 if _f(r['p10']) <= actual <= _f(r['p90']) else 0)
    return night


def _mean(xs):
    return sum(xs) / len(xs) if xs else None


def _se(xs):
    if len(xs) < 2:
        return None
    m = _mean(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1) / len(xs))


def summarize(nights: list, picks: dict = None) -> dict:
    """Pool the errors of graded nights (team-games, games and props, not nightly means)."""
    graded = [n for n in nights if n and n['graded']]
    pool = lambda key: [x for n in graded for x in n[key]]
    team, inside = pool('team'), pool('inside')
    props = {k: [x for n in graded for x in n['props'][k]] for k, _, _ in PROP_STATS}
    rnd = lambda x, d: None if x is None else round(x, d)
    out = {
        'nights': len(graded),
        'dates': [n['date'] for n in graded],
        'nights_with_sim_file': sum(1 for n in graded if n['source'] == 'sim_file'),
        'team_games': len(team), 'team_err': rnd(_mean(team), 3), 'team_se': rnd(_se(team), 3),
        'games': len(pool('total')), 'total_err': rnd(_mean(pool('total')), 3),
        'sim_vs_market': rnd(_mean(pool('vs_market')), 3), 'games_with_line': len(pool('vs_market')),
        'market_err': rnd(_mean(pool('market')), 3),
        'prop_mean_err': {k: rnd(_mean(v), 3) for k, v in props.items()},
        'prop_n': {k: len(v) for k, v in props.items()},
        'inside_10_90': rnd(_mean(inside), 4), 'inside_n': len(inside),
        'picks': None,
    }
    if picks is not None:
        out['picks'] = sum(picks.get(d, 0) for d in out['dates'])
    return out


def _signed(x, d=1):
    return 'no data' if x is None else f'{x:+.{d}f}'


def format_line(label: str, s: dict, window: bool = False) -> str:
    if not s['nights']:
        return f'[SCOREBOARD] {label}: no graded night'
    team = f"team {_signed(s['team_err'])}"
    if window and s['team_se'] is not None:
        team += f" (SE {s['team_se']:.1f}, {s['team_games']} team-games)"
    else:
        team += f" ({s['team_games']} team-games)"
    parts = [team, f"sim total vs market {_signed(s['sim_vs_market'])}"]
    if any(s['prop_n'].values()):
        errs = ' '.join(f"{k} {_signed(s['prop_mean_err'][k], 2)}" for k, _, _ in PROP_STATS)
        parts.append(f'mean error {errs}')
        cov = f"inside 10-90% {s['inside_10_90'] * 100:.0f}% ({s['inside_n']} props"
        cov += f", {s['nights_with_sim_file']} night(s) with a sim file)" if window else ')'
        parts.append(cov)
    else:
        parts += ['mean error no data', 'inside 10-90% no data']
    parts.append('picks n/a' if s['picks'] is None else f"picks {s['picks']}")
    return f'[SCOREBOARD] {label}: ' + ' | '.join(parts)


def scoreboard_report(as_of: str, base_dir: str = None, nba_db: str = None,
                      tracker_db: str = None, team_codes: dict = None):
    """(text lines, JSON dict) for ml/daily_metrics.py: the latest graded night up to as_of,
    and the 7- and 30-day windows (dates after as_of - days, up to as_of, as the rest of the
    daily metrics). Nights with projections but no box scores yet are listed as pending."""
    end = as_of[:10]
    start = (datetime.strptime(end, '%Y-%m-%d') - timedelta(days=max(WINDOWS) - 1)).strftime('%Y-%m-%d')
    box = load_box_window(start, end, nba_db, team_codes)
    picks = load_pick_counts(start, end, tracker_db)
    nights = {}
    d = datetime.strptime(start, '%Y-%m-%d')
    while d.strftime('%Y-%m-%d') <= end:
        ds = d.strftime('%Y-%m-%d')
        night = grade_night(ds, box.get(ds), base_dir)
        if night:
            nights[ds] = night
        d += timedelta(days=1)

    graded = [n for n in nights.values() if n['graded']]
    pending = sorted(ds for ds, n in nights.items() if not n['graded'])
    lines = ['', '  SCOREBOARD (R5): sim vs real, every projection']
    result = {'as_of': end, 'latest': None, 'windows': {}, 'pending': pending,
              'nights': [summarize([n], picks) for n in sorted(graded, key=lambda n: n['date'])]}
    if graded:
        latest = max(graded, key=lambda n: n['date'])
        result['latest'] = summarize([latest], picks)
        lines.append('  ' + format_line(latest['date'], result['latest']))
    else:
        lines.append('  [SCOREBOARD] no graded night in the last 30 days')
    for days in WINDOWS:
        since = (datetime.strptime(end, '%Y-%m-%d') - timedelta(days=days)).strftime('%Y-%m-%d')
        s = summarize([n for n in graded if n['date'] > since], picks)
        result['windows'][days] = s
        lines.append('  ' + format_line(f'last {days} days ({s["nights"]} nights)', s, window=True))
    if pending:
        lines.append(f"  Not graded yet (no box scores): {', '.join(pending)}")
    lines.append('  team = sim mean minus real points per team; sim total vs market = sim game total '
                 'mean minus the market line;')
    lines.append('  mean error = sim mean minus actual, props with a line, players who played; '
                 'inside 10-90% includes both ends.')
    return lines, result
