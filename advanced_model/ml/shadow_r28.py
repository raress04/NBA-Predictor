"""R28 shadow track (Plans/R28_DEFENCE_FIT_AUDIT.md, section 4).

The live run simulates every game a second time with the other defence variant (same seed,
simulator/defence_model.py). This module runs the real gates on those sims without saving
anything, writes two files and grades them later:

  logs/<month>/shadow_r28/sim_<date>.csv         same columns as the R5 sim file
  logs/<month>/shadow_r28/candidates_<date>.csv  every prop candidate the gates looked at,
                                                 live run (role 'live') and track ('shadow')

Files only: shadow_picks / ml_shadow_picks feed the calibration fits and the daily metrics,
and the W1 re-run rule would supersede live rows. The latest run of a slate is the record,
so both files are rewritten by a re-run. Nothing here raises into the live run: a failure
is an [ALERT WARN] and tonight's picks stand.
"""
import csv
import os
import unittest.mock as _mock
from datetime import datetime, timedelta

MODEL_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FOLDER = 'shadow_r28'
CAND_FIELDS = ['game_date', 'role', 'variant', 'matchup', 'player', 'stat_category', 'direction',
               'line', 'odds', 'projection', 'raw_sim_freq', 'cal_prob', 'edge_pct', 'gate',
               'picked', 'in_parlay']
GRADED_CATS = ('POINTS', 'REBOUNDS', 'ASSISTS')
WINDOWS = [7, 30]


def _month_dir(game_date: str, base_dir: str = None) -> str:
    month = datetime.strptime(game_date[:10], '%Y-%m-%d').strftime('%B').lower()
    return os.path.join(base_dir or MODEL_DIR, 'logs', month, FOLDER)


def candidates_path(game_date: str, base_dir: str = None) -> str:
    return os.path.join(_month_dir(game_date, base_dir), f'candidates_{game_date[:10]}.csv')


def sim_path(game_date: str, base_dir: str = None) -> str:
    return os.path.join(_month_dir(game_date, base_dir), f'sim_{game_date[:10]}.csv')


def _is_prop(cat) -> bool:
    cat = str(cat or '').upper()
    return any(w in cat for w in ('POINT', 'REBOUND', 'ASSIST', 'PRA'))


def candidate_rows(parlays, game_date: str, role: str, variant: str) -> list:
    """Prop candidates of one build_parlays() result: the picks (after the daily cap) and
    every rejected candidate with the gate that stopped it."""
    if not parlays:
        return []
    in_parlay = {(l.get('player'), str(l.get('stat_category')).upper(), str(l.get('direction')).upper())
                 for label in ('parlay_2_3', 'parlay_4') for l in (parlays.get(label) or [])}
    rows = []
    base = {'game_date': game_date[:10], 'role': role, 'variant': variant}
    for p in parlays.get('all_picks') or []:
        if p.get('type', 'prop') != 'prop' or not p.get('player'):
            continue
        key = (p['player'], str(p.get('stat_category')).upper(), str(p.get('direction')).upper())
        rows.append({**base, 'matchup': p.get('game'), 'player': key[0], 'stat_category': key[1],
                     'direction': key[2], 'line': p.get('line'), 'odds': p.get('odds'),
                     'projection': p.get('projection'), 'raw_sim_freq': p.get('raw_sim_freq_pct'),
                     'cal_prob': p.get('cal_prob'), 'edge_pct': p.get('edge_pct'), 'gate': 'PICKED',
                     'picked': 1, 'in_parlay': int(key in in_parlay)})
    for r in parlays.get('shadow_picks') or []:
        if not r.get('player') or not _is_prop(r.get('stat_category')):
            continue
        rows.append({**base, 'matchup': r.get('matchup'), 'player': r['player'],
                     'stat_category': str(r.get('stat_category')).upper(),
                     'direction': str(r.get('direction')).upper(), 'line': r.get('line'),
                     'odds': r.get('odds'), 'projection': r.get('projection'),
                     'raw_sim_freq': r.get('raw_sim_freq'), 'cal_prob': r.get('cal_prob'),
                     'edge_pct': r.get('edge_pct'), 'gate': r.get('ban_reason'), 'picked': 0,
                     'in_parlay': 0})
    return rows


def _write(path: str, fields: list, rows: list) -> str:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + '.tmp'
    with open(tmp, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, path)
    return path


def write_sim(rows: list, game_date: str, base_dir: str = None) -> str:
    from ml.sim_scoreboard import SIM_FIELDS
    return _write(sim_path(game_date, base_dir), SIM_FIELDS,
                  [{**r, 'game_date': game_date[:10]} for r in rows])


def write_candidates(rows: list, game_date: str, base_dir: str = None) -> str:
    return _write(candidates_path(game_date, base_dir), CAND_FIELDS, rows)


def run_gates(game_date: str, shadow: dict, all_game_odds: dict, all_player_props: dict,
              all_historical_rates: dict, all_player_minutes: dict) -> dict:
    """build_parlays() on the shadow sims, as live (same lines, hit rates, minutes and daily
    cap), with persist_parlay patched out, its prints muted and the bias log off: nothing is
    written anywhere. Same method as scripts/replay_step2.py, without its cap change."""
    from simulator import parlay_builder as pb
    was_disabled = pb.bias_logger.disabled
    pb.bias_logger.disabled = True
    try:
        with _mock.patch.object(pb, 'persist_parlay', return_value=None), \
             _mock.patch('builtins.print'):
            return pb.build_parlays(
                all_sim_results=shadow['sim_results'], all_game_odds=all_game_odds,
                all_player_props=all_player_props, all_prop_distributions=shadow['prop_dists'],
                all_score_distributions=shadow['score_dists'],
                all_historical_rates=all_historical_rates, all_player_minutes=all_player_minutes,
                game_date=game_date)
    finally:
        pb.bias_logger.disabled = was_disabled


def run_track(game_date: str, live_def: dict, shadow_def: dict, shadow: dict, live_parlays,
              all_game_odds=None, all_player_props=None, all_historical_rates=None,
              all_player_minutes=None, n_games: int = 0, base_dir: str = None):
    """The nightly track after the live parlays. Prints one [SHADOW R28] line; returns a
    summary dict, or None when it failed (WARN)."""
    from utils.run_alerts import alert
    try:
        for err in shadow.get('errors') or []:
            alert('WARN', 'shadow_r28', f"no shadow sim for {str(err)[:200]} -> tonight's picks unaffected")
        if not shadow.get('games'):
            alert('WARN', 'shadow_r28', f"{shadow_def['model']} track: 0 of {n_games} games simulated "
                                        f"-> no shadow files tonight, picks unaffected")
            return None
        spath = write_sim(shadow['rows'], game_date, base_dir)
        rows = candidate_rows(live_parlays, game_date, 'live', live_def['model'])
        note = ''
        sh_parlays = None
        if all_historical_rates is not None and shadow.get('score_dists'):
            sh_parlays = run_gates(game_date, shadow, all_game_odds or {}, all_player_props or {},
                                   all_historical_rates, all_player_minutes or {})
        else:
            note = ' (no gates: no props or no live parlay run tonight)'
        rows += candidate_rows(sh_parlays, game_date, 'shadow', shadow_def['model'])
        cpath = write_candidates(rows, game_date, base_dir)
        key = lambda r: (r['player'], r['stat_category'], r['direction'])
        live_picks = {key(r) for r in rows if r['role'] == 'live' and r['picked']}
        sh_picks = {key(r) for r in rows if r['role'] == 'shadow' and r['picked']}
        n_cand = sum(1 for r in rows if r['role'] == 'shadow')
        print(f"[SHADOW R28] {shadow_def['model']} track: {shadow['games']} of {n_games} games, "
              f"{n_cand} candidates, {len(sh_picks)} picks (live {len(live_picks)}, in both "
              f"{len(live_picks & sh_picks)}){note} -> {cpath}")
        return {'games': shadow['games'], 'candidates': n_cand, 'picks': len(sh_picks),
                'live_picks': len(live_picks), 'both': len(live_picks & sh_picks),
                'sim_path': spath, 'candidates_path': cpath}
    except Exception as e:
        alert('WARN', 'shadow_r28', f"shadow track failed ({e}) -> tonight's picks unaffected")
        return None


# ── Grading: the [SHADOW R28] section of ml/daily_metrics.py (read-only) ───────────────

def read_candidates(game_date: str, base_dir: str = None):
    path = candidates_path(game_date, base_dir)
    if not os.path.exists(path):
        return None
    with open(path, newline='', encoding='utf-8') as f:
        return list(csv.DictReader(f))


def _grade_picks(rows: list, index) -> dict:
    from utils.box_actuals import actual_for
    out = {'picks': 0, 'won': 0, 'lost': 0, 'push': 0, 'open': 0}
    for r in rows:
        out['picks'] += 1
        actual = (actual_for(index, r['player'], r['stat_category'])
                  if r['stat_category'] in GRADED_CATS else None)
        if actual is None:
            out['open'] += 1
            continue
        line = float(r['line'])
        if actual == line:
            out['push'] += 1
        elif (actual > line) == (r['direction'] == 'OVER'):
            out['won'] += 1
        else:
            out['lost'] += 1
    return out


def grade_track_night(game_date: str, box_day: dict, base_dir: str = None):
    """One night of the track, or None when the night has no candidates file or no box scores."""
    from ml.sim_scoreboard import grade_night
    from utils.box_actuals import ActualsIndex
    rows = read_candidates(game_date, base_dir)
    if rows is None or not box_day:
        return None
    index = ActualsIndex(box_day.get('players', {}))
    key = lambda r: (r['player'], r['stat_category'], r['direction'])
    live = [r for r in rows if r['role'] == 'live' and r['picked'] == '1']
    sh = [r for r in rows if r['role'] == 'shadow' and r['picked'] == '1']
    live_night = grade_night(game_date, box_day, base_dir)
    sh_night = grade_night(game_date, box_day, base_dir, folder=FOLDER)
    if not (live_night and live_night['graded']):
        return None
    return {'date': game_date[:10],
            'live_variant': live[0]['variant'] if live else (rows[0]['variant'] if rows else ''),
            'shadow_variant': next((r['variant'] for r in rows if r['role'] == 'shadow'), ''),
            'live': _grade_picks(live, index), 'shadow': _grade_picks(sh, index),
            'both': len({key(r) for r in live} & {key(r) for r in sh}),
            'live_night': live_night, 'shadow_night': sh_night}


def _pool(nights: list) -> dict:
    from ml.sim_scoreboard import summarize
    add = lambda side: {k: sum(n[side][k] for n in nights) for k in ('picks', 'won', 'lost', 'push', 'open')}
    live_s = summarize([n['live_night'] for n in nights])
    sh_s = summarize([n['shadow_night'] for n in nights if n['shadow_night']])
    return {'nights': len(nights), 'dates': [n['date'] for n in nights],
            'live': add('live'), 'shadow': add('shadow'), 'both': sum(n['both'] for n in nights),
            'team_err_live': live_s['team_err'], 'team_err_shadow': sh_s['team_err'],
            'inside_live': live_s['inside_10_90'], 'inside_shadow': sh_s['inside_10_90']}


def _fmt(label: str, s: dict, live_v: str, sh_v: str) -> str:
    if not s['nights']:
        return f'[SHADOW R28] {label}: no graded night with a shadow file'
    sg = lambda x: 'n/a' if x is None else f'{x:+.1f}'
    pc = lambda x: 'n/a' if x is None else f'{x * 100:.0f}%'
    side = lambda d: f"{d['picks']} (won {d['won']}, lost {d['lost']}" + \
        (f", push {d['push']}" if d['push'] else '') + (f", not graded {d['open']}" if d['open'] else '') + ')'
    return (f"[SHADOW R28] {label}: live ({live_v}) picks {side(s['live'])} | shadow ({sh_v}) picks "
            f"{side(s['shadow'])} | in both {s['both']} | team error live {sg(s['team_err_live'])}, "
            f"shadow {sg(s['team_err_shadow'])} | inside 10-90% {pc(s['inside_live'])} vs "
            f"{pc(s['inside_shadow'])}")


def shadow_report(as_of: str, base_dir: str = None, nba_db: str = None, team_codes: dict = None):
    """(text lines, JSON dict): the newest graded night with a shadow file up to as_of and the
    7- and 30-day windows, as the R5 scoreboard."""
    from ml.sim_scoreboard import load_box_window
    end = as_of[:10]
    start = (datetime.strptime(end, '%Y-%m-%d') - timedelta(days=max(WINDOWS) - 1)).strftime('%Y-%m-%d')
    dates, d = [], datetime.strptime(start, '%Y-%m-%d')
    while d.strftime('%Y-%m-%d') <= end:
        if os.path.exists(candidates_path(d.strftime('%Y-%m-%d'), base_dir)):
            dates.append(d.strftime('%Y-%m-%d'))
        d += timedelta(days=1)
    if not dates:
        return [], {}   # no track has run: the daily metrics stay as they were
    lines = ['', '  SHADOW TRACK (R28): live defence against the other variant, same seeds']
    result = {'as_of': end, 'files': dates, 'latest': None, 'windows': {}}
    box = load_box_window(dates[0], end, nba_db, team_codes)
    nights = [n for n in (grade_track_night(ds, box.get(ds), base_dir) for ds in dates) if n]
    pending = [ds for ds in dates if ds not in {n['date'] for n in nights}]
    live_v = nights[-1]['live_variant'] if nights else ''
    sh_v = nights[-1]['shadow_variant'] if nights else ''
    if nights:
        result['latest'] = _pool([nights[-1]])
        lines.append('  ' + _fmt(nights[-1]['date'], result['latest'], live_v, sh_v))
    else:
        lines.append('  [SHADOW R28] no graded night yet')
    for days in WINDOWS:
        since = (datetime.strptime(end, '%Y-%m-%d') - timedelta(days=days)).strftime('%Y-%m-%d')
        s = _pool([n for n in nights if n['date'] > since])
        result['windows'][days] = s
        lines.append('  ' + _fmt(f"last {days} days ({s['nights']} nights)", s, live_v, sh_v))
    if pending:
        lines.append(f"  Not graded yet (no box scores): {', '.join(pending)}")
    lines.append('  picks = props after the daily cap (spreads and totals left out); combos are '
                 'counted, not graded; team error and inside 10-90% as in the scoreboard.')
    return lines, result
