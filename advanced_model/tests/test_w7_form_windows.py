"""
tests/test_w7_form_windows.py
=============================
W7 (step 1 of Plans/SIMULATION_FIX_PLAN.md): with FORM_GAME_FILTER 'on', only regular
season (002) and NBA Cup final (006) games count in the form windows; preseason (001),
All-Star (003), playoff (004) and play-in (005) games are skipped and the window reaches
further back (owner 19.12). 'on' is the default since the Dec 19 run; with 'off'
everything is as before.

Two made-up databases under tmp_path: "clean" holds only 002/006 games, "dirty" holds the
same plus 001, 003, 004 and 005 games inside the windows. With the switch on, every window on
the dirty data must equal the window on the clean data. No real database or folder is used.
"""
import io
import os
import sqlite3
import subprocess
import sys
from datetime import datetime, timedelta

import pytest

MODEL_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if MODEL_DIR not in sys.path:
    sys.path.insert(0, MODEL_DIR)

import config.settings as settings
from simulator import context_builder as cb
from etl import live_ingestion as li
from utils import run_alerts

TEAM, OPP, PO_OPP, PRE_OPP, ALL_STAR = 1, 2, 3, 50015, 99
SLATE = '2026-12-01'
COLS = ('season, game_id, game_date, team_id, player_id, player_name, minutes, fgm, fga, fg3m, '
        'fg3a, ftm, fta, oreb, dreb, reb, ast, stl, blk, tov, pf, pts, plus_minus')


@pytest.fixture(autouse=True)
def alerts_dir(tmp_path, monkeypatch):
    d = tmp_path / 'scheduled'
    monkeypatch.setenv('PIPELINE_ALERTS_DIR', str(d))
    monkeypatch.setenv('PIPELINE_NOTIFY', '0')
    monkeypatch.setattr(run_alerts, '_slate', lambda: SLATE)
    return d


def _row(game_id, day, team, pid, name, k, scale=1):
    fgm, fga, fg3m, fg3a = (5 + k % 4) * scale, (12 + k % 5) * scale, (1 + k % 3) * scale, (4 + k % 3) * scale
    ftm, fta, oreb, dreb = (2 + k % 2) * scale, (3 + k % 2) * scale, 1 * scale, (3 + k % 3) * scale
    ast, tov = (4 + k % 4) * scale, (2 + k % 2) * scale
    pts = 2 * (fgm - fg3m) + 3 * fg3m + ftm
    return ('2026-27', game_id, day, team, pid, name, '30:00', fgm, fga, fg3m, fg3a, ftm, fta,
            oreb, dreb, oreb + dreb, ast, 1, 0, tov, 2, pts, 0)


def _make_db(path, dirty):
    rows = []
    start = datetime(2026, 10, 20)
    for k in range(20):                       # 19 regular season games and the Cup final
        gid = {7: '0062600001'}.get(k, f'00226{k:05d}')
        day = (start + timedelta(days=2 * k)).strftime('%Y-%m-%dT00:00:00')
        rows.append(_row(gid, day, TEAM, 10, 'Test Guard', k))
        if k >= 12:                           # missed most games: few competitive games
            rows.append(_row(gid, day, TEAM, 11, 'Hurt Star', k + 1))
        rows.append(_row(gid, day, OPP, 20, 'Opp Guy', k + 2))
    if dirty:
        for i, day in enumerate(('2026-10-10T00:00:00', '2026-10-12T00:00:00')):   # preseason
            gid = f'00126{i:05d}'
            rows += [_row(gid, day, TEAM, 10, 'Test Guard', i, 3), _row(gid, day, TEAM, 11, 'Hurt Star', i, 3),
                     _row(gid, day, PRE_OPP, 40, 'Pre Opp', i, 3)]
        for gid, day in (('0042600001', '2026-11-09T20:00:00'),                       # playoff
                         ('0052600001', '2026-11-16T00:00:00')):                      # play-in
            rows += [_row(gid, day, TEAM, 10, 'Test Guard', 1, 3), _row(gid, day, TEAM, 11, 'Hurt Star', 2, 3),
                     _row(gid, day, PO_OPP, 30, 'Playoff Opp', 3, 3)]
        gid, day = '0032600001', '2026-11-22T00:00:00'                                # All-Star
        rows += [_row(gid, day, ALL_STAR, 10, 'Test Guard', 2, 3), _row(gid, day, ALL_STAR + 1, 50, 'Star Two', 2, 3)]
    c = sqlite3.connect(path)
    c.execute(f"CREATE TABLE box_scores (id INTEGER PRIMARY KEY AUTOINCREMENT, {COLS})")
    c.executemany(f"INSERT INTO box_scores ({COLS}) VALUES ({','.join('?' * 23)})", rows)
    c.commit()
    c.close()
    return path


@pytest.fixture
def dbs(tmp_path):
    return {'clean': _make_db(str(tmp_path / 'clean.db'), False),
            'dirty': _make_db(str(tmp_path / 'dirty.db'), True)}


WINDOWS = {
    'player matrix': lambda bd: cb.get_player_stats_matrix('Test Guard', limit=15, before_date=bd),
    'player matrix, few games': lambda bd: cb.get_player_stats_matrix('Hurt Star', limit=15, before_date=bd),
    'player matrix, trade filter': lambda bd: cb.get_player_stats_matrix('Test Guard', limit=15, before_date=bd,
                                                                         current_team_id=TEAM),
    'team pace': lambda bd: cb.get_team_pace(TEAM, before_date=bd),
    'team efficiency': lambda bd: cb.get_team_efficiency(TEAM, before_date=bd),
    'team rebounds': lambda bd: cb.get_team_rebound_efficiency(TEAM, before_date=bd),
    'hit rates': lambda bd: cb.get_player_historical_hit_rates('Test Guard', {'PTS': 20.5, 'REB': 4.5, 'AST': 5.5},
                                                               before_date=bd),
    'team roles': lambda bd: li.get_team_player_roles(TEAM, _CONN[0], before_date=bd),
    'team usage': lambda bd: li.get_team_historical_usage(TEAM, _CONN[0], before_date=bd),
}
_CONN = [None]


def _run(name, db, mode, before_date, monkeypatch):
    monkeypatch.setattr(cb, 'DB_PATH', db)
    monkeypatch.setattr(settings, 'FORM_GAME_FILTER', mode)
    monkeypatch.setattr(li, 'get_active_roster', lambda team_id: set())
    cb.league_avg_rating.cache_clear()
    _CONN[0] = sqlite3.connect(db)
    try:
        return WINDOWS[name](before_date)
    finally:
        _CONN[0].close()
        cb.league_avg_rating.cache_clear()


@pytest.mark.parametrize('before_date', [None, SLATE], ids=['live', 'replay'])
@pytest.mark.parametrize('name', list(WINDOWS))
def test_filtered_window_equals_the_clean_window(name, before_date, dbs, monkeypatch):
    clean_off = _run(name, dbs['clean'], 'off', before_date, monkeypatch)
    # the Cup final counts: the switch changes nothing on clean data
    assert _run(name, dbs['clean'], 'on', before_date, monkeypatch) == clean_off
    # the switch removes exactly the preseason, All-Star, playoff and play-in games
    assert _run(name, dbs['dirty'], 'on', before_date, monkeypatch) == clean_off
    # and those games really were inside the old windows
    assert _run(name, dbs['dirty'], 'off', before_date, monkeypatch) != clean_off


def test_window_reaches_back_instead_of_shrinking(dbs, monkeypatch):
    m = _run('player matrix', dbs['dirty'], 'on', None, monkeypatch)
    assert m['_n_games'] == 15
    # Hurt Star has only 8 counted games: his window holds those 8 (was 8 + 4 filtered)
    assert _run('player matrix, few games', dbs['dirty'], 'on', None, monkeypatch)['_n_games'] == 8
    assert _run('player matrix, few games', dbs['dirty'], 'off', None, monkeypatch)['_n_games'] == 12


def test_rookie_with_only_preseason_games_keeps_the_old_window(tmp_path, monkeypatch):
    path = str(tmp_path / 'rookie.db')
    c = sqlite3.connect(path)
    c.execute(f"CREATE TABLE box_scores (id INTEGER PRIMARY KEY AUTOINCREMENT, {COLS})")
    c.executemany(f"INSERT INTO box_scores ({COLS}) VALUES ({','.join('?' * 23)})",
                  [_row(f'00126{i:05d}', f'2026-10-{10 + i:02d}T00:00:00', TEAM, 60, 'New Rookie', i)
                   for i in range(4)])
    c.commit()
    c.close()
    monkeypatch.setattr(cb, 'DB_PATH', path)
    monkeypatch.setattr(settings, 'FORM_GAME_FILTER', 'off')
    old = cb.get_player_stats_matrix('New Rookie', limit=15, before_date='2026-10-21')
    monkeypatch.setattr(settings, 'FORM_GAME_FILTER', 'on')
    new = cb.get_player_stats_matrix('New Rookie', limit=15, before_date='2026-10-21')
    assert new.pop('_form_fallback') is True and new == old and '_form_fallback' not in old
    with pytest.raises(ValueError):                  # nobody at all: same error as before
        cb.get_player_stats_matrix('Nobody', limit=15)


def test_form_games_sql(monkeypatch):
    monkeypatch.setattr(settings, 'FORM_GAME_FILTER', 'off')
    assert cb.form_games_sql() == ''
    monkeypatch.setattr(settings, 'FORM_GAME_FILTER', 'on')
    assert cb.form_games_sql() == " AND substr(game_id, 1, 3) IN ('002', '006')"
    assert cb.form_games_sql('b.game_id') == " AND substr(b.game_id, 1, 3) IN ('002', '006')"
    for bad in [(), ('2',), ('002', "1'; DROP"), (2,)]:
        monkeypatch.setattr(settings, 'FORM_GAME_TYPES', bad)
        with pytest.raises(ValueError):
            cb.form_games_sql()


def test_default_is_on_and_bad_value_refused():
    with open(os.path.join(MODEL_DIR, 'config', 'settings.py'), encoding='utf-8') as f:
        src = f.read()
    assert "FORM_GAME_FILTER = os.environ.get('FORM_GAME_FILTER', 'on')" in src
    env = {**os.environ, 'FORM_GAME_FILTER': 'off', 'PYTHONPATH': MODEL_DIR}   # the rollback still works
    r = subprocess.run([sys.executable, '-c', 'import config.settings as s; print(s.FORM_GAME_FILTER)'],
                       cwd=MODEL_DIR, env=env, capture_output=True, text=True)
    assert r.returncode == 0 and r.stdout.strip() == 'off'
    assert "FORM_GAME_TYPES = ('002', '006')" in src
    env = {**os.environ, 'FORM_GAME_FILTER': 'maybe', 'PYTHONPATH': MODEL_DIR}
    r = subprocess.run([sys.executable, '-c', 'import config.settings'], cwd=MODEL_DIR, env=env,
                       capture_output=True, text=True)
    assert r.returncode != 0 and 'FORM_GAME_FILTER must be' in r.stderr


def test_form_report_counts_the_old_windows(dbs, monkeypatch, capsys):
    monkeypatch.setattr(settings, 'FORM_GAME_FILTER', 'off')
    res = li.form_window_report(['Test Guard', 'Hurt Star', 'Opp Guy'], [TEAM, OPP], SLATE,
                                db_path=dbs['dirty'])
    assert res == {'players': 2, 'teams': 1, 'player_games': {'001': 2, '003': 1, '004': 2, '005': 2},
                   'mode': 'off'}
    assert ('[FORM] W7 filter off: 2 of 3 simulated players and 1 of 2 teams have skipped game types '
            'in their last 15 (player-games: preseason 2, All-Star 1, playoffs 2, play-in 2) -> still '
            'counted (switch off)') in capsys.readouterr().out
    monkeypatch.setattr(settings, 'FORM_GAME_FILTER', 'on')
    li.form_window_report(['Test Guard'], [TEAM], SLATE, db_path=dbs['dirty'])
    assert capsys.readouterr().out.rstrip().endswith('-> filtered')
    assert li.form_window_report(['Opp Guy'], [OPP], SLATE, db_path=dbs['clean'])['players'] == 0


def test_form_report_failure_is_a_warn(tmp_path, alerts_dir):
    assert li.form_window_report(['X'], [TEAM], SLATE, db_path=str(tmp_path / 'missing.db')) is None
    text = (alerts_dir / f'alerts_{SLATE}.log').read_text(encoding='utf-8')
    assert '[ALERT WARN] form_windows: count of non-competitive window games failed' in text
    assert not (tmp_path / 'missing.db').exists()   # read-only: nothing created


def test_form_line_stays_out_of_the_predicts_file(tmp_path):
    log = tmp_path / 'predicts.txt'
    tee = li.TeeLogger(str(log))
    tee.terminal = io.StringIO()
    tee.write('PROJECTED SCORE: HOM 1.0 - AWY 2.0\n[FORM] W7 filter off: 1 of 2\n')
    tee.flush()
    tee.log.close()
    assert log.read_text(encoding='utf-8') == 'PROJECTED SCORE: HOM 1.0 - AWY 2.0\n'
