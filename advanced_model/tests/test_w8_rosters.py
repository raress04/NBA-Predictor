"""
tests/test_w8_rosters.py
========================
W8 (Plans/W8_ROSTERS_AUDIT.md): ESPN daily rosters, saved once a day, with the hand-kept
rosters.csv as the last fallback and ROSTER_SOURCE choosing what the simulations read.

No network, real database or real cache folder: ESPN answers are fakes, the box-score
database and every folder are under tmp_path, alerts go to tmp_path, pop-ups are off.
"""
import os
import sqlite3
import sys

import pandas as pd
import pytest

MODEL_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if MODEL_DIR not in sys.path:
    sys.path.insert(0, MODEL_DIR)

from etl import espn_rosters as er
from utils import run_alerts

SLATE = '2026-12-10'
TEAMS = ['Phoenix Suns', 'New Orleans Pelicans']


@pytest.fixture(autouse=True)
def alerts_dir(tmp_path, monkeypatch):
    d = tmp_path / 'scheduled'
    monkeypatch.setenv('PIPELINE_ALERTS_DIR', str(d))
    monkeypatch.setenv('PIPELINE_NOTIFY', '0')
    monkeypatch.setattr(run_alerts, '_slate', lambda: SLATE)
    monkeypatch.setattr(er, 'MIN_PLAYERS_PER_TEAM', 2)
    return d


def _alerts(alerts_dir):
    p = alerts_dir / f'alerts_{SLATE}.log'
    return p.read_text(encoding='utf-8') if p.exists() else ''


@pytest.fixture
def db(tmp_path):
    path = str(tmp_path / 'nba_data.db')
    c = sqlite3.connect(path)
    c.execute("CREATE TABLE box_scores (player_name TEXT, game_date TEXT)")
    c.executemany("INSERT INTO box_scores VALUES (?, ?)", [
        ('Bobby Portis', '2025-04-10T00:00:00'),          # old spelling
        ('Bobby Portis Jr.', '2026-12-07T00:00:00'),      # this season's spelling
        ('Devin Booker', '2026-12-08T00:00:00'),
        ('Jalen Green', '2026-12-07T00:00:00'),
        ('Dejounte Murray', '2026-11-11T00:00:00'),
        ('Zion Williamson', '2026-12-07T00:00:00'),
        ('Nikola Jokić', '2026-12-08T00:00:00'),
        (None, '2026-12-08T00:00:00'),
    ])
    c.commit()
    c.close()
    return path


@pytest.fixture
def out(tmp_path):
    return str(tmp_path / 'rosters')


@pytest.fixture
def hand(tmp_path):
    p = tmp_path / 'rosters.csv'
    p.write_text("Team,Player,Position\n"
                 "Phoenix Suns,Devin Booker,G\nPhoenix Suns,Jalen Green,G\n"
                 "New Orleans Pelicans,Dejounte Murray,G\nNew Orleans Pelicans,Zion Williamson,F\n"
                 "New Orleans Pelicans,Old Guy,F\n", encoding='utf-8')
    return str(p)


def _espn(rosters):
    """Fake ESPN `get`: rosters = {team name: [player names]}."""
    teams = {'sports': [{'leagues': [{'teams': [
        {'team': {'id': str(i), 'displayName': t}} for i, t in enumerate(rosters)]}]}]}

    def get(url):
        if url == er.TEAMS_URL:
            return teams
        i = int(url.rstrip('/').split('/')[-2])
        team = list(rosters)[i]
        return {'athletes': [{'fullName': n, 'position': {'abbreviation': 'G'}} for n in rosters[team]]}
    return lambda: er.fetch_espn_rosters(get=get)


TODAY = {'Phoenix Suns': ['Devin Booker', 'Dejounte Murray'],
         'New Orleans Pelicans': ['Jalen Green', 'Zion Williamson', 'Rookie Newman']}


def _fail():
    raise ConnectionError('ESPN down')


def _save_day(out, day, rows):
    os.makedirs(out, exist_ok=True)
    pd.DataFrame(rows, columns=er.COLUMNS).to_csv(er.snapshot_path(day, out), index=False)


# ── names ─────────────────────────────────────────────────────────

@pytest.mark.parametrize('a, b', [('Bobby Portis Jr.', 'Bobby Portis'),
                                  ('Ernest Udeh, Jr.', 'Ernest Udeh Jr.'),
                                  ('Nikola Jokić', 'nikola jokic'),
                                  ('Trey Murphy III', 'Trey Murphy'),
                                  ("De'Aaron Fox", 'DeAaron Fox'),
                                  ('Terrence Shannon Jr', 'Terrence Shannon Jr.')])
def test_name_key_ignores_accents_punctuation_and_suffixes(a, b):
    assert er.name_key(a) == er.name_key(b)


def test_name_key_keeps_different_players_apart():
    assert er.name_key('Jalen Williams') != er.name_key('Jaylin Williams')


def test_latest_spelling_wins(db):
    sp = er.season_spellings(db)
    assert sp[er.name_key('Bobby Portis')] == 'Bobby Portis Jr.'
    assert sp[er.name_key('Nikola Jokic')] == 'Nikola Jokić'


def test_spellings_missing_db_is_empty_and_not_created(tmp_path):
    p = str(tmp_path / 'none.db')
    assert er.season_spellings(p) == {}
    assert not os.path.exists(p)


# ── ESPN answer and checks ────────────────────────────────────────

def test_fetch_parses_teams_and_players():
    df = _espn(TODAY)()
    assert list(df.columns) == ['team', 'espn_name', 'position']
    assert len(df) == 5 and set(df['team']) == set(TEAMS)


def test_http_get_retries_once(monkeypatch):
    calls = []

    class R:
        def raise_for_status(self): pass
        def json(self): return {'ok': 1}

    def fake_get(url, timeout):
        calls.append(url)
        if len(calls) == 1:
            raise ConnectionError('blip')
        return R()
    import requests
    monkeypatch.setattr(requests, 'get', fake_get)
    monkeypatch.setattr(er.time, 'sleep', lambda s: None)
    assert er._http_get('u') == {'ok': 1} and len(calls) == 2


def test_checks_catch_missing_unknown_and_small_teams():
    df = pd.DataFrame([('Phoenix Suns', 'A', 'G'), ('Phoenix Suns', 'B', 'G'), ('Mars Rovers', 'C', 'F')],
                      columns=['team', 'espn_name', 'position'])
    problems = ' | '.join(er.check_rosters(df, TEAMS))
    assert 'unknown team names' in problems and "Mars Rovers" in problems
    assert 'New Orleans Pelicans' in problems and 'missing' in problems
    assert 'fewer than 2 players: Mars Rovers (1)' in problems
    assert er.check_rosters(_espn(TODAY)(), TEAMS) == []


# ── saving ────────────────────────────────────────────────────────

def test_refresh_saves_box_score_spelling_and_lists_changes(db, out, hand):
    res = er.refresh_rosters(SLATE, TEAMS, db_path=db, out_dir=out, hand_csv=hand, fetch=_espn(TODAY))
    assert res['ok'] and res['teams'] == 2 and res['players'] == 5
    saved = pd.read_csv(res['path'])
    assert list(saved.columns) == er.COLUMNS
    assert res['no_games'] == ['Rookie Newman']
    assert res['compared_to'] == 'rosters.csv'
    ch = res['changes']
    assert ('Jalen Green', 'Phoenix Suns', 'New Orleans Pelicans') in ch['moved']
    assert ('Dejounte Murray', 'New Orleans Pelicans', 'Phoenix Suns') in ch['moved']
    assert ch['added'] == [('Rookie Newman', 'New Orleans Pelicans')]
    assert ch['removed'] == [('Old Guy', 'New Orleans Pelicans')]
    assert not any(f.endswith('.tmp') for f in os.listdir(out))


def test_refresh_maps_old_spelling_to_this_season(db, out, hand):
    res = er.refresh_rosters(SLATE, ['Miami Heat', 'Phoenix Suns'], db_path=db, out_dir=out, hand_csv=hand,
                             fetch=_espn({'Miami Heat': ['Bobby Portis', 'X Y'], 'Phoenix Suns': ['Devin Booker', 'Z Q']}))
    saved = pd.read_csv(res['path'])
    row = saved[saved['ESPNName'] == 'Bobby Portis'].iloc[0]
    assert row['Player'] == 'Bobby Portis Jr.'


def test_refresh_compares_with_previous_saved_day(db, out, hand):
    _save_day(out, '2026-12-09', [('Phoenix Suns', 'Devin Booker', 'G', 'Devin Booker'),
                                  ('Phoenix Suns', 'Dejounte Murray', 'G', 'Dejounte Murray'),
                                  ('New Orleans Pelicans', 'Jalen Green', 'G', 'Jalen Green'),
                                  ('New Orleans Pelicans', 'Zion Williamson', 'F', 'Zion Williamson')])
    res = er.refresh_rosters(SLATE, TEAMS, db_path=db, out_dir=out, hand_csv=hand, fetch=_espn(TODAY))
    assert res['compared_to'] == '2026-12-09'
    assert res['changes'] == {'moved': [], 'added': [('Rookie Newman', 'New Orleans Pelicans')], 'removed': []}


def test_failed_fetch_saves_nothing(db, out, hand):
    res = er.refresh_rosters(SLATE, TEAMS, db_path=db, out_dir=out, hand_csv=hand, fetch=_fail)
    assert not res['ok'] and 'ESPN request failed: ESPN down' in res['error']
    assert er.saved_days(out) == []


def test_bad_answer_saves_nothing(db, out, hand):
    res = er.refresh_rosters(SLATE, TEAMS, db_path=db, out_dir=out, hand_csv=hand,
                             fetch=_espn({'Phoenix Suns': ['A', 'B']}))
    assert not res['ok'] and 'missing' in res['error']
    assert er.saved_days(out) == []


def test_rerun_same_day_replaces_only_that_day(db, out, hand):
    _save_day(out, '2026-12-08', [('Phoenix Suns', 'Devin Booker', 'G', 'Devin Booker')])
    er.refresh_rosters(SLATE, TEAMS, db_path=db, out_dir=out, hand_csv=hand, fetch=_espn(TODAY))
    er.refresh_rosters(SLATE, TEAMS, db_path=db, out_dir=out, hand_csv=hand, fetch=_espn(TODAY))
    assert er.saved_days(out) == ['2026-12-08', SLATE]


# ── which file the simulations read ───────────────────────────────

def test_resolve_prefers_newest_day_up_to_the_slate(out, hand):
    for d in ('2026-12-05', '2026-12-08', '2026-12-11'):        # 12-11 is after the slate
        _save_day(out, d, [])
    assert er.resolve_roster_file(SLATE, out, hand) == (er.snapshot_path('2026-12-08', out), 'espn', '2026-12-08')


def test_resolve_falls_back_to_hand_csv_when_too_old_or_none(out, hand):
    assert er.resolve_roster_file(SLATE, out, hand) == (hand, 'csv', None)
    _save_day(out, '2026-12-02', [])                              # 8 days old
    assert er.resolve_roster_file(SLATE, out, hand, max_age_days=7) == (hand, 'csv', None)
    assert er.resolve_roster_file(SLATE, out, hand, max_age_days=8)[1] == 'espn'


# ── prepare_rosters: alerts by mode ───────────────────────────────

def test_espn_mode_success_no_alert(db, out, hand, alerts_dir, capsys):
    path, kind, day = er.prepare_rosters(SLATE, TEAMS, 'espn', db_path=db, out_dir=out,
                                         hand_csv=hand, fetch=_espn(TODAY))
    assert (kind, day) == ('espn', SLATE)
    text = capsys.readouterr().out
    assert '[ROSTER]   moved: Jalen Green: Phoenix Suns -> New Orleans Pelicans' in text
    assert '[ROSTER] simulations read rosters_2026-12-10.csv' in text
    assert _alerts(alerts_dir) == ''


def test_espn_mode_failure_uses_recent_day_with_warn(db, out, hand, alerts_dir):
    _save_day(out, '2026-12-08', [('Phoenix Suns', 'Devin Booker', 'G', 'Devin Booker')])
    path, kind, day = er.prepare_rosters(SLATE, TEAMS, 'espn', db_path=db, out_dir=out,
                                         hand_csv=hand, fetch=_fail)
    assert (kind, day) == ('espn', '2026-12-08')
    assert ('[ALERT WARN] rosters: ESPN request failed: ESPN down -> using the ESPN rosters '
            'saved on 2026-12-08 (2 days old)') in _alerts(alerts_dir)


def test_espn_mode_failure_without_saved_day_uses_hand_csv(db, out, hand, alerts_dir):
    path, kind, _ = er.prepare_rosters(SLATE, TEAMS, 'espn', db_path=db, out_dir=out,
                                       hand_csv=hand, fetch=_fail)
    assert (path, kind) == (hand, 'csv')
    assert 'using the hand-kept rosters.csv' in _alerts(alerts_dir)


def test_csv_mode_saves_espn_but_reads_hand_csv_and_never_alerts(db, out, hand, alerts_dir, capsys):
    path, kind, _ = er.prepare_rosters(SLATE, TEAMS, 'csv', db_path=db, out_dir=out,
                                       hand_csv=hand, fetch=_espn(TODAY))
    assert (path, kind) == (hand, 'csv')
    assert er.saved_days(out) == [SLATE]
    assert 'ROSTER_SOURCE=csv' in capsys.readouterr().out
    er.prepare_rosters(SLATE, TEAMS, 'csv', db_path=db, out_dir=out, hand_csv=hand, fetch=_fail)
    assert _alerts(alerts_dir) == ''


# ── live_ingestion.get_active_roster in both modes ────────────────

@pytest.fixture
def li(monkeypatch, out, hand):
    from etl import live_ingestion
    import config.settings as settings
    monkeypatch.setattr(live_ingestion, 'ROSTER_CSV', hand)
    monkeypatch.setattr(live_ingestion, 'CURRENT_GAME_DATE', SLATE)
    monkeypatch.setattr(live_ingestion, 'csv_name_to_db_name', lambda n: n)   # no real DB
    monkeypatch.setattr(er, 'ROSTER_DIR', out)
    monkeypatch.setattr(settings, 'ROSTER_MAX_AGE_DAYS', 7)
    return live_ingestion, settings


PHX = 1610612756
NOP = 1610612740


def test_csv_mode_reads_hand_csv(li, monkeypatch, out):
    live, settings = li
    monkeypatch.setattr(settings, 'ROSTER_SOURCE', 'csv')
    _save_day(out, SLATE, [('Phoenix Suns', 'Devin Booker', 'G', 'Devin Booker')])
    assert live.get_active_roster(PHX) == {'Devin Booker', 'Jalen Green'}


def test_espn_mode_reads_saved_day(li, monkeypatch, out):
    live, settings = li
    monkeypatch.setattr(settings, 'ROSTER_SOURCE', 'espn')
    _save_day(out, SLATE, [('Phoenix Suns', 'Devin Booker', 'G', 'Devin Booker'),
                           ('Phoenix Suns', 'Dejounte Murray', 'G', 'Dejounte Murray'),
                           ('New Orleans Pelicans', 'Jalen Green', 'G', 'Jalen Green')])
    assert live.roster_file() == (er.snapshot_path(SLATE, out), 'espn')
    assert live.get_active_roster(PHX) == {'Devin Booker', 'Dejounte Murray'}
    assert live.get_active_roster(NOP) == {'Jalen Green'}


def test_espn_mode_without_saved_day_reads_hand_csv(li, monkeypatch, hand):
    live, settings = li
    monkeypatch.setattr(settings, 'ROSTER_SOURCE', 'espn')
    assert live.roster_file() == (hand, 'csv')
    assert live.get_active_roster(PHX) == {'Devin Booker', 'Jalen Green'}


def test_live_run_calls_roster_step_before_the_workers():
    with open(os.path.join(MODEL_DIR, 'etl', 'live_ingestion.py'), encoding='utf-8') as f:
        src = f.read()
    body = src[src.index('def generate_todays_projections'):]
    assert body.index('prepare_rosters(') < body.index('worker_pool()')   # R33: the pool helper


def test_default_source_is_espn_live_since_owner_ok():
    with open(os.path.join(MODEL_DIR, 'config', 'settings.py'), encoding='utf-8') as f:
        src = f.read()
    assert "ROSTER_SOURCE = os.environ.get('ROSTER_SOURCE', 'espn')" in src
