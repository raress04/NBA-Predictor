"""
tests/test_r35_injury_matrix.py
===============================
R35: the injury matrix counted every player with 4+ of the team's last 15 games who is not in
tonight's lineup as "missing", so traded and healthy bench players counted like injured ones.
With INJURY_MATRIX_FILTER 'on' (live runs only) a player counts only if he is on tonight's
roster and on tonight's injury list ('on' is the default since the Dec 13 run). With 'off' the
result is as before.

Roles, roster and injury list are made up and patched in; no real database or file is used.
"""
import inspect
import io
import os
import subprocess
import sys
from contextlib import redirect_stdout

import pytest

MODEL_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if MODEL_DIR not in sys.path:
    sys.path.insert(0, MODEL_DIR)

import config.settings as settings
from etl import live_ingestion as li
from etl.injury_scraper import _normalize

TEAM = 1610612756   # PHX


def _role(pts, fga, mins, games=10):
    return {'avg_pts': pts, 'avg_fga': fga, 'min_mean': mins, 'games': games}


# Two top scorers play tonight; three 28-30 minute starters are not in tonight's lineup:
# one was traded, one is healthy but left out of the 10, one is injured.
ROLES = {
    'Active One': _role(25, 18, 34), 'Active Two': _role(22, 17, 33),
    'Active Three': _role(10, 8, 24), 'Active Four': _role(8, 7, 20),
    'Traded Guy': _role(15, 12, 30), 'Bench Guy': _role(14, 11, 28), 'Hurt Guy Jr.': _role(13, 11, 29),
    'Few Games': _role(20, 15, 30, games=3),          # under 4 games: never missing
}
LINEUP = ['Active One', 'Active Two', 'Active Three', 'Active Four']
ROSTER = set(LINEUP) | {'Bench Guy', 'Hurt Guy Jr.', 'Few Games'}
INJURED = {_normalize('Hurt Guy'): 'Hurt Guy'}          # CBS spells it without the suffix


def _matrix():
    return {p: {'fg2_pct': 0.5, 'fg3_pct': 0.35} for p in LINEUP}


@pytest.fixture
def patched(monkeypatch):
    monkeypatch.setattr(li, 'get_team_player_roles', lambda team_id, conn, before_date=None: dict(ROLES))
    monkeypatch.setattr(li, 'get_active_roster', lambda team_id: set(ROSTER))
    monkeypatch.setattr(settings, 'ENGINE_CALIBRATION', 'legacy')
    return monkeypatch


def _run(mode, injured=INJURED, before_date=None, monkeypatch=None):
    monkeypatch.setattr(settings, 'INJURY_MATRIX_FILTER', mode)
    m = _matrix()
    out = io.StringIO()
    with redirect_stdout(out):
        collapse = li.apply_dynamic_injury_matrix(m, TEAM, 'PHX', None, before_date=before_date,
                                                  injured_normalized=injured)
    return collapse, m, out.getvalue()


def test_switch_default_is_on_and_bad_values_fail():
    # Live from the Dec 13 run (owner approved 13.12); 'off' still gives the old rule.
    src = open(os.path.join(MODEL_DIR, 'config', 'settings.py'), encoding='utf-8').read()
    assert "INJURY_MATRIX_FILTER = os.environ.get('INJURY_MATRIX_FILTER', 'on')" in src
    env = {k: v for k, v in os.environ.items() if k != 'INJURY_MATRIX_FILTER'}
    code = "import config.settings as s; print(s.INJURY_MATRIX_FILTER)"
    r = subprocess.run([sys.executable, '-c', code], cwd=MODEL_DIR, env=env, capture_output=True, text=True)
    assert r.returncode == 0 and r.stdout.strip() == 'on', r.stderr
    r = subprocess.run([sys.executable, '-c', code], cwd=MODEL_DIR, capture_output=True, text=True,
                       env={**env, 'INJURY_MATRIX_FILTER': 'off'})
    assert r.returncode == 0 and r.stdout.strip() == 'off', r.stderr
    r = subprocess.run([sys.executable, '-c', code], cwd=MODEL_DIR, capture_output=True, text=True,
                       env={**env, 'INJURY_MATRIX_FILTER': 'maybe'})
    assert r.returncode != 0 and 'INJURY_MATRIX_FILTER' in r.stderr


def test_off_gives_the_old_result(patched):
    old_collapse, old_m, _ = _run('off', injured=None, monkeypatch=patched)   # no list: old code path
    collapse, m, log = _run('off', monkeypatch=patched)
    assert old_collapse is True and collapse is True          # 3 "missing" starters, as before
    assert m == old_m
    assert abs(m['Active One']['fg2_pct'] - 0.5 * 0.97 ** 3 * 0.85) < 1e-12
    assert 'missing STARTER: Traded Guy' in log and 'missing STARTER: Bench Guy' in log
    assert 'R35 filter off: would not count as missing (switch off)' in log
    assert "Traded Guy (not on tonight's roster)" in log and 'Bench Guy (not on the injury list)' in log


def test_on_counts_only_injured_players_on_the_roster(patched):
    collapse, m, log = _run('on', monkeypatch=patched)
    assert collapse is False                                  # 1 starter missing, not 3
    assert abs(m['Active One']['fg2_pct'] - 0.5 * 0.97) < 1e-12
    assert 'missing STARTER: Hurt Guy Jr.' in log             # suffix matched to the CBS name
    assert 'missing STARTER: Traded Guy' not in log and 'missing STARTER: Bench Guy' not in log
    assert 'R35 filter on: not counted as missing:' in log
    assert 'Few Games' not in log


def test_on_matches_accents_between_roles_roster_and_injury_list(patched):
    patched.setattr(li, 'get_team_player_roles',
                    lambda team_id, conn, before_date=None: {'Active One': _role(25, 18, 34),
                                                             'Luka Dončić': _role(30, 20, 36)})
    patched.setattr(li, 'get_active_roster', lambda team_id: {'Active One', 'Luka Doncic'})
    collapse, m, log = _run('on', injured={_normalize('Luka Doncic'): 'Luka Doncic'}, monkeypatch=patched)
    assert 'missing STAR: Luka Dončić' in log and 'R35' not in log


def test_on_with_empty_injury_list_drops_everyone_left_out(patched):
    # CBS failed: everyone is treated as healthy, so the lineup holds all healthy roster
    # players and nobody left out of it is injured.
    collapse, m, log = _run('on', injured={}, monkeypatch=patched)
    assert collapse is False and m == _matrix()
    assert 'Hurt Guy Jr. (not on the injury list)' in log


def test_on_without_a_roster_keeps_the_old_rule(patched):
    patched.setattr(li, 'get_active_roster', lambda team_id: set())
    collapse, m, log = _run('on', monkeypatch=patched)
    assert collapse is True
    assert 'PHX R35: no roster for tonight -> old missing rule' in log


def test_replays_are_unchanged(patched):
    # process_hist_game passes before_date and no injury list; even with one the filter is skipped
    collapse, m, log = _run('on', before_date='2026-12-10', monkeypatch=patched)
    assert collapse is True and 'R35' not in log


def test_live_run_passes_tonights_injury_list():
    src = inspect.getsource(li.process_live_game)
    assert src.count('injured_normalized=injured_normalized') == 2
    hist = inspect.getsource(li.process_hist_game)
    assert 'apply_dynamic_injury_matrix' in hist and 'injured_normalized=' not in hist.split('apply_dynamic_injury_matrix', 1)[1].split('\n', 2)[0]


def test_log_line_stays_out_of_the_predicts_file(tmp_path):
    t = li.TeeLogger(str(tmp_path / 'p.txt'))
    assert any(k in '  [INJURY MATRIX] PHX R35 filter on: not counted as missing: X' for k in t.skip_keywords)
    t.log.close()
