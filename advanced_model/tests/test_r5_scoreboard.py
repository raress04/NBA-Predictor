"""
tests/test_r5_scoreboard.py
===========================
R5 (step 0 of Plans/SIMULATION_FIX_PLAN.md): the nightly sim file and the scoreboard
section of ml/daily_metrics.py.

No network, real database or real folder: box scores, picks, sim files and predicts files
are made up under tmp_path; alerts go to tmp_path; pop-ups are off.
"""
import io
import json
import os
import random
import sqlite3
import sys
import unittest.mock

import pytest

MODEL_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if MODEL_DIR not in sys.path:
    sys.path.insert(0, MODEL_DIR)

from ml import sim_scoreboard as sb
from utils import run_alerts

NIGHT = '2026-12-12'
CODES = {1: 'HOM', 2: 'AWY', 3: 'CCC', 4: 'DDD'}
MATCHUP = 'Away Town Awayers @ Home City Homers'


@pytest.fixture(autouse=True)
def alerts_dir(tmp_path, monkeypatch):
    d = tmp_path / 'scheduled'
    monkeypatch.setenv('PIPELINE_ALERTS_DIR', str(d))
    monkeypatch.setenv('PIPELINE_NOTIFY', '0')
    monkeypatch.setattr(run_alerts, '_slate', lambda: NIGHT)
    return d


def _alerts(alerts_dir):
    p = alerts_dir / f'alerts_{NIGHT}.log'
    return p.read_text(encoding='utf-8') if p.exists() else ''


def _box_db(path, rows):
    c = sqlite3.connect(path)
    c.execute("""CREATE TABLE box_scores (game_date TEXT, game_id TEXT, player_id INTEGER,
                 player_name TEXT, team_id INTEGER, minutes TEXT, pts INTEGER, reb INTEGER,
                 ast INTEGER)""")
    c.executemany("INSERT INTO box_scores VALUES (?,?,?,?,?,?,?,?,?)", rows)
    c.commit()
    c.close()
    return path


def _picks_db(path, rows):
    c = sqlite3.connect(path)
    c.execute("""CREATE TABLE ml_shadow_picks (game_date TEXT, player TEXT, cohort TEXT,
                 superseded INTEGER DEFAULT 0)""")
    c.executemany("INSERT INTO ml_shadow_picks VALUES (?,?,?,?)", rows)
    c.commit()
    c.close()
    return path


def _game(scale=1):
    """Two teams, two players, small made-up distributions."""
    home_scores = [110, 112, 114, 116, 118, 120, 122, 124, 126, 128]
    away_scores = [100, 102, 104, 106, 108, 110, 112, 114, 116, 118]
    tracker = {
        'Home Star': {'PTS': [20, 22, 24, 26, 28, 30, 32, 34, 36, 38],
                      'REB': [4] * 10, 'AST': [5] * 10, 'FG3M': [2] * 10},
        'Away Guard': {'PTS': [10] * 10, 'REB': [3] * 10, 'AST': [8] * 10, 'FG3M': [1] * 10},
    }
    team_of = {'Home Star': 'HOM', 'Away Guard': 'AWY'}
    props = {'Home Star': {'points': {'line': 27.5}, 'rebounds': {'line': 5.5}}}
    return home_scores, away_scores, tracker, team_of, props


# ── sim side ───────────────────────────────────────────────────────────────────

def test_dist_summary():
    s = sb.dist_summary(list(range(10)), line=6.5)
    assert s == {'mean': 4.5, 'median': 5, 'p10': 1, 'p90': 9, 'line': 6.5,
                 'p_over': 0.3, 'n_sims': 10}
    s = sb.dist_summary(list(range(5000)))
    assert (s['median'], s['p10'], s['p90']) == (2500, 500, 4500)
    assert s['line'] == '' and s['p_over'] == ''
    # an integer line: a push is not "over", as in compute_prop_edge
    assert sb.dist_summary([1, 2, 2, 3], line=2)['p_over'] == 0.25


def test_sim_rows(capsys):
    hs, as_, tracker, team_of, props = _game()
    before = json.dumps([hs, as_, tracker])
    random.seed(7)
    expected_draw = random.random()
    random.seed(7)
    rows = sb.sim_rows(MATCHUP, 'HOM', 'AWY', hs, as_, tracker, team_of,
                       minutes={'Home Star': 34.567}, props=props, total_line=224.5)
    # no random numbers drawn, nothing printed, inputs untouched
    assert random.random() == expected_draw
    assert capsys.readouterr().out == ''
    assert json.dumps([hs, as_, tracker]) == before

    assert len(rows) == 3 + 2 * 3   # 2 teams, 1 game, 2 players x PTS/REB/AST (no 3PM)
    team = {r['team']: r for r in rows if r['kind'] == 'TEAM'}
    assert team['HOM']['mean'] == 119.0 and team['HOM']['opponent'] == 'AWY'
    assert team['AWY']['mean'] == 109.0
    game = next(r for r in rows if r['kind'] == 'GAME')
    assert game['mean'] == 228.0 and game['line'] == 224.5 and game['p_over'] == 0.6
    star = {r['stat']: r for r in rows if r['player'] == 'Home Star'}
    assert star['PTS']['line'] == 27.5 and star['PTS']['p_over'] == 0.6
    assert star['PTS']['median'] == 30 and star['PTS']['min_mean'] == 34.57
    assert star['AST']['line'] == '' and star['AST']['p_over'] == ''
    guard = next(r for r in rows if r['player'] == 'Away Guard' and r['stat'] == 'AST')
    assert guard['opponent'] == 'HOM' and guard['line'] == '' and guard['min_mean'] == ''


def test_write_sim_file_rerun_replaces_its_games_only(tmp_path, capsys):
    hs, as_, tracker, team_of, props = _game()
    rows_a = sb.sim_rows(MATCHUP, 'HOM', 'AWY', hs, as_, tracker, team_of, props=props)
    rows_b = sb.sim_rows('C Team @ D Team', 'DDD', 'CCC', hs, as_, {}, {})
    path = sb.write_sim_file(rows_a + rows_b, NIGHT, base_dir=str(tmp_path))
    assert path == str(tmp_path / 'logs' / 'december' / 'scoreboard' / f'sim_{NIGHT}.csv')
    assert '[SCOREBOARD] sim file: 2 players, 2 games' in capsys.readouterr().out

    # re-run: game A again (new numbers), game B not simulated -> B keeps its rows
    rows_a2 = sb.sim_rows(MATCHUP, 'HOM', 'AWY', [x + 1 for x in hs], as_, tracker, team_of)
    sb.write_sim_file(rows_a2, NIGHT, base_dir=str(tmp_path))
    assert 'kept 1 game(s) from an earlier run' in capsys.readouterr().out
    rows = sb.read_sim_file(NIGHT, base_dir=str(tmp_path))
    assert len(rows) == len(rows_a2) + len(rows_b)
    assert {r['game_date'] for r in rows} == {NIGHT}
    hom = next(r for r in rows if r['kind'] == 'TEAM' and r['team'] == 'HOM')
    assert float(hom['mean']) == 120.0
    assert not os.path.exists(path + '.tmp')


def test_write_sim_file_failure_is_a_warn(tmp_path, alerts_dir):
    blocker = tmp_path / 'logs'
    blocker.write_text('a file where the folder should be')
    hs, as_, tracker, team_of, props = _game()
    rows = sb.sim_rows(MATCHUP, 'HOM', 'AWY', hs, as_, tracker, team_of)
    assert sb.write_sim_file(rows, NIGHT, base_dir=str(tmp_path)) is None
    assert '[ALERT WARN] scoreboard: sim file not written' in _alerts(alerts_dir)
    assert sb.write_sim_file([], NIGHT, base_dir=str(tmp_path)) is None


# ── grading side ───────────────────────────────────────────────────────────────

BOX = [
    # date, game, player id, name, team, minutes, pts, reb, ast
    (f'{NIGHT}T00:00:00', 'g1', 11, 'Home Star', 1, '35:00', 25, 7, 5),
    (f'{NIGHT}T00:00:00', 'g1', 11, 'Home Star', 1, '35:00', 25, 7, 5),   # duplicate row
    (f'{NIGHT}T00:00:00', 'g1', 12, 'Home Bench', 1, '20:00', 85, 3, 1),
    (f'{NIGHT}T00:00:00', 'g1', 21, 'Away Guard', 2, '0:00', 0, 0, 0),    # DNP
    (f'{NIGHT}T00:00:00', 'g1', 22, 'Away Big', 2, '30:00', 100, 9, 2),
]


def _write_sim(tmp_path, props=None):
    hs, as_, tracker, team_of, game_props = _game()
    rows = sb.sim_rows(MATCHUP, 'HOM', 'AWY', hs, as_, tracker, team_of,
                       props=game_props if props is None else props, total_line=224.5)
    sb.write_sim_file(rows, NIGHT, base_dir=str(tmp_path))


def test_grade_night_from_the_sim_file(tmp_path):
    _write_sim(tmp_path)
    box = sb.load_box_window(NIGHT, NIGHT, _box_db(str(tmp_path / 'nba.db'), BOX), CODES)
    assert box[NIGHT]['teams'] == {'HOM': 110, 'AWY': 100}   # duplicate collapsed
    n = sb.grade_night(NIGHT, box[NIGHT], base_dir=str(tmp_path))
    assert n['source'] == 'sim_file' and n['graded']
    assert sorted(n['team']) == [9.0, 9.0]           # 119 - 110, 109 - 100
    assert n['total'] == [18.0] and n['vs_market'] == [3.5] and n['market'] == [14.5]
    # Home Star: PTS mean 29 vs 25 (line), REB 4 vs 7 (line); AST has no line;
    # Away Guard did not play -> left out
    assert n['props'] == {'PTS': [4.0], 'REB': [-3.0], 'AST': []}
    assert n['inside'] == [1, 0]   # PTS 25 in [22, 38]; REB 7 outside [4, 4]


def test_night_without_sim_file_uses_the_predicts_file(tmp_path):
    from utils.prediction_paths import get_prediction_filepath
    path = get_prediction_filepath(NIGHT, mode='live', ext='txt', base_dir=str(tmp_path))
    os.makedirs(os.path.dirname(path))
    with open(path, 'w', encoding='utf-8') as f:
        f.write(f"[+] Execution mode: LIVE\n\n{'=' * 60}\n MATCHUP: {MATCHUP}\n{'=' * 60}\n"
                "  📊 SPORTSBOOK ODDS:\n     Total:  O/U 220.0 — Over 1.91 / Under 1.91  (dk)\n"
                "PROJECTED TOTAL: 225.0\nPROJECTED SCORE: HOM 115.0 - AWY 110.0\n"
                f"\n{'=' * 60}\n MATCHUP: Broken @ Game\n{'=' * 60}\n"
                "[-] Insufficient historical data in local DB for these teams yet.\n")
    box = sb.load_box_window(NIGHT, NIGHT, _box_db(str(tmp_path / 'nba.db'), BOX), CODES)
    n = sb.grade_night(NIGHT, box[NIGHT], base_dir=str(tmp_path))
    assert n['source'] == 'predicts_file' and n['n_games'] == 1
    assert sorted(n['team']) == [5.0, 10.0] and n['vs_market'] == [5.0]
    assert n['props'] == {'PTS': [], 'REB': [], 'AST': []} and n['inside'] == []
    line = sb.format_line(NIGHT, sb.summarize([n]))
    assert 'mean error no data | inside 10-90% no data' in line
    assert 'team +7.5 (2 team-games)' in line and 'picks n/a' in line


def test_no_projections_no_night(tmp_path):
    assert sb.grade_night(NIGHT, {}, base_dir=str(tmp_path)) is None


def test_scoreboard_report(tmp_path):
    _write_sim(tmp_path)
    box_rows = BOX + [('2026-12-01T00:00:00', 'g0', 11, 'Home Star', 1, '30:00', 120, 5, 5),
                      ('2026-12-01T00:00:00', 'g0', 22, 'Away Big', 2, '30:00', 100, 9, 2)]
    nba = _box_db(str(tmp_path / 'nba.db'), box_rows)
    picks = _picks_db(str(tmp_path / 'bt.db'), [
        (NIGHT, 'a', 'selected', 0), (NIGHT, 'b', 'selected', 0), (NIGHT, 'c', 'selected', 1),
        (NIGHT, 'd', 'shadow', 0), ('2026-12-01', 'e', 'selected', 0)])
    # Dec 1: predicts file only; Dec 13: projections, no box scores yet
    from utils.prediction_paths import get_prediction_filepath
    for d, text in (('2026-12-01', 'PROJECTED SCORE: HOM 121.0 - AWY 104.0\n'),
                    ('2026-12-13', 'PROJECTED SCORE: HOM 100.0 - AWY 100.0\n')):
        p = get_prediction_filepath(d, mode='live', ext='txt', base_dir=str(tmp_path))
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, 'w', encoding='utf-8') as f:
            f.write(f' MATCHUP: {MATCHUP}\n' + text)

    lines, res = sb.scoreboard_report('2026-12-13', base_dir=str(tmp_path), nba_db=nba,
                                      tracker_db=picks, team_codes=CODES)
    text = '\n'.join(lines)
    assert f'[SCOREBOARD] {NIGHT}: team +9.0 (2 team-games) | sim total vs market +3.5 | ' \
           f'mean error PTS +4.00 REB -3.00 AST no data | inside 10-90% 50% (2 props) | picks 2' in text
    # 7-day window: Dec 12 only; 30-day window: Dec 1 and Dec 12, team errors 1, 4, 9, 9
    assert res['windows'][7]['nights'] == 1 and res['windows'][30]['nights'] == 2
    assert res['windows'][30]['team_err'] == 5.75 and res['windows'][30]['picks'] == 3
    assert res['windows'][30]['nights_with_sim_file'] == 1
    assert 'last 30 days (2 nights): team +5.8 (SE 2.0, 4 team-games)' in text
    assert res['pending'] == ['2026-12-13'] and 'Not graded yet (no box scores): 2026-12-13' in text
    assert res['latest']['dates'] == [NIGHT]
    json.dumps(res)   # the JSON snapshot can hold it


def test_scoreboard_report_empty(tmp_path):
    nba = _box_db(str(tmp_path / 'nba.db'), [])
    lines, res = sb.scoreboard_report(NIGHT, base_dir=str(tmp_path), nba_db=nba,
                                      tracker_db=str(tmp_path / 'missing.db'), team_codes=CODES)
    assert '[SCOREBOARD] no graded night in the last 30 days' in '\n'.join(lines)
    assert res['latest'] is None and res['windows'][7]['nights'] == 0


# ── ml/daily_metrics.py ────────────────────────────────────────────────────────

def _run_daily_metrics(tmp_path, scoreboard):
    from ml import daily_metrics as dm
    out = tmp_path / 'daily_metrics.txt'
    argv = ['daily_metrics', '--date', NIGHT, '--out', str(out)]
    saved = {}
    with unittest.mock.patch.object(sys, 'argv', argv), \
         unittest.mock.patch.object(dm, 'LOGS_DIR', str(tmp_path)), \
         unittest.mock.patch.object(dm, 'compute_daily_metrics', return_value={'as_of': NIGHT}), \
         unittest.mock.patch.object(dm, 'format_report', return_value='OLD REPORT'), \
         unittest.mock.patch.object(sb, 'scoreboard_report', scoreboard), \
         unittest.mock.patch.object(dm, '_shadow_r28', return_value=([], {})), \
         unittest.mock.patch('builtins.print'):
        dm.main()
    with open(tmp_path / f'daily_metrics_{NIGHT}.json', encoding='utf-8') as f:
        saved = json.load(f)
    return out.read_text(encoding='utf-8'), saved


def test_daily_metrics_appends_the_section(tmp_path):
    text, saved = _run_daily_metrics(
        tmp_path, lambda as_of: (['', '  [SCOREBOARD] x'], {'as_of': as_of}))
    assert text == 'OLD REPORT\n\n  [SCOREBOARD] x'
    assert saved == {'as_of': NIGHT, 'scoreboard': {'as_of': NIGHT}}


def test_daily_metrics_section_failure_leaves_the_report(tmp_path, alerts_dir):
    def boom(as_of):
        raise RuntimeError('no box scores table')
    text, saved = _run_daily_metrics(tmp_path, boom)
    assert text == 'OLD REPORT'
    assert saved['as_of'] == NIGHT and 'error' in saved['scoreboard']
    assert '[ALERT WARN] scoreboard: section failed (no box scores table)' in _alerts(alerts_dir)


def test_daily_metrics_report_text_is_untouched():
    """The old report function still makes exactly the old text (no scoreboard inside it)."""
    from ml import daily_metrics as dm
    metrics = {'as_of': NIGHT, 'generated_at': 'x', 'platt_ready': [], 'alerts': [],
               'windows': {w: {} for w in dm.WINDOWS},
               'totals': {w: {} for w in dm.WINDOWS}}
    text = dm.format_report(metrics)
    assert 'SCOREBOARD' not in text and text.startswith('=' * 68)


# ── live_ingestion wiring ──────────────────────────────────────────────────────

def test_live_writer_collects_worker_errors(tmp_path, alerts_dir, capsys):
    from etl import live_ingestion as li
    hs, as_, tracker, team_of, props = _game()
    rows = sb.sim_rows(MATCHUP, 'HOM', 'AWY', hs, as_, tracker, team_of)
    path = li.write_scoreboard_file(rows, ['C @ D: boom'], NIGHT, base_dir=str(tmp_path))
    assert os.path.exists(path)
    assert '[ALERT WARN] scoreboard: no sim rows for C @ D: boom' in _alerts(alerts_dir)


def test_predicts_file_skips_the_scoreboard_line(tmp_path):
    from etl import live_ingestion as li
    log = tmp_path / 'predicts.txt'
    tee = li.TeeLogger(str(log))
    tee.terminal = io.StringIO()
    tee.write('PROJECTED SCORE: HOM 1.0 - AWY 2.0\n[SCOREBOARD] sim file: 1 players\n')
    tee.flush()
    tee.log.close()
    assert '[SCOREBOARD]' in tee.terminal.getvalue()   # still in the scheduled log
    assert log.read_text(encoding='utf-8') == 'PROJECTED SCORE: HOM 1.0 - AWY 2.0\n'
