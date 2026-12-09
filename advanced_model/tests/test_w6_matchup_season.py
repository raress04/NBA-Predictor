"""
tests/test_w6_matchup_season.py
===============================
W6 (Plans/W6_MATCHUP_SEASON_AUDIT.md): matchup data from the game date's season, blended
with last season under 15 games; replays read dated snapshots only; daily snapshots; league
average rating from box scores; defender filter on total possessions with weight 0; the
nightly old/new log.

No real database, Synergy cache or API: SYNERGY_CACHE_DIR points to tmp_path, the API is
mocked, and league averages run on a temp SQLite file.
"""
import csv
import os
import sqlite3
import sys
from unittest.mock import patch

import pandas as pd
import pytest

MODEL_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if MODEL_DIR not in sys.path:
    sys.path.insert(0, MODEL_DIR)

from config import settings
from simulator import context_builder as cb


@pytest.fixture(autouse=True)
def clean(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, 'SYNERGY_CACHE_DIR', str(tmp_path / 'synergy'))
    monkeypatch.setattr(cb, 'SYNERGY_POLITE_PAUSE_S', 0)
    for f in (cb.get_league_defensive_data, cb.get_league_offensive_data,
              cb.get_player_defensive_data, cb.matchup_details, cb.league_avg_rating):
        f.cache_clear()
    cb._synergy_failed_tables = 0
    yield
    for f in (cb.get_league_defensive_data, cb.get_league_offensive_data,
              cb.get_player_defensive_data, cb.matchup_details, cb.league_avg_rating):
        f.cache_clear()


# ── season helpers ───────────────────────────────────────────────

@pytest.mark.parametrize('date, season', [
    ('2026-12-09', '2026-27'), ('2026-10-20', '2026-27'), ('2027-04-10', '2026-27'),
    ('2026-09-30', '2025-26'), ('2026-01-15', '2025-26'),
])
def test_season_of(date, season):
    assert cb.season_of(date) == season


def test_previous_season():
    assert cb.previous_season('2026-27') == '2025-26'
    assert cb.previous_season('2000-01') == '1999-00'


@pytest.mark.parametrize('games, w', [(0, 0.0), (7, 7 / 15), (15, 1.0), (22, 1.0), (None, 0.0), ('x', 0.0)])
def test_blend_weight(games, w):
    assert cb._blend_weight(games) == pytest.approx(w)


# ── fake Synergy tables ──────────────────────────────────────────

def _tables(team_ppp, team_gp, luka_share, luka_gp, defenders=None):
    """Per play type DataFrames like SynergyPlayTypes returns."""
    out = {}
    for pt in cb.SYNERGY_PLAY_TYPES:
        out[('T', 'defensive', pt)] = pd.DataFrame({
            'TEAM_NAME': ['Detroit Pistons', 'Other Team'],
            'PPP': [team_ppp, 1.0], 'GP': [team_gp, team_gp]})
        out[('P', 'offensive', pt)] = pd.DataFrame({
            'PLAYER_NAME': ['Luka Doncic'], 'POSS_PCT': [luka_share if pt == 'PRBallHandler' else 0.0],
            'GP': [luka_gp]})
        d = defenders or []
        out[('P', 'defensive', pt)] = pd.DataFrame({
            'PLAYER_NAME': [x[0] for x in d], 'TEAM_NAME': [x[1] for x in d],
            'PPP': [x[2] for x in d], 'POSS': [x[3] for x in d], 'GP': [x[4] for x in d]})
    return out


def _fake_fetch(by_season):
    def fetch(label, sleep=None, as_of=None, **kw):
        season = kw['season']
        if as_of and season == cb.season_of(as_of):
            return cb._load_snapshot(os.path.basename(cb._synergy_cache_path(**kw)), season, as_of)
        t = by_season.get(season)
        if t is None:
            return None
        return t[(kw['player_or_team_abbreviation'], kw['type_grouping_nullable'], kw['play_type_nullable'])]
    return fetch


# league PPP in each fake table = mean(team, 1.0); Detroit/league is the team multiplier
def _mult(team_ppp):
    return team_ppp / ((team_ppp + 1.0) / 2)


def test_uses_this_season_from_15_games(monkeypatch):
    by = {'2026-27': _tables(0.80, 22, 0.35, 20), '2025-26': _tables(1.20, 82, 0.35, 70)}
    monkeypatch.setattr(cb, '_fetch_synergy', _fake_fetch(by))
    det = cb.matchup_details('Luka Doncic', 'Detroit Pistons', game_date='2026-12-09')
    assert det['season'] == '2026-27'
    assert det['w_team'] == 1.0
    assert det['mult'] == pytest.approx(_mult(0.80))


def test_blends_with_last_season_under_15_games(monkeypatch):
    by = {'2026-27': _tables(0.80, 6, 0.35, 20), '2025-26': _tables(1.20, 82, 0.35, 70)}
    monkeypatch.setattr(cb, '_fetch_synergy', _fake_fetch(by))
    det = cb.matchup_details('Luka Doncic', 'Detroit Pistons', game_date='2026-10-30')
    w = 6 / 15
    assert det['w_team'] == pytest.approx(w)
    assert det['raw'] == pytest.approx(w * _mult(0.80) + (1 - w) * _mult(1.20))


def test_fixed_season_is_pre_w6_behaviour(monkeypatch):
    by = {'2026-27': _tables(0.80, 22, 0.35, 20), '2025-26': _tables(1.20, 82, 0.35, 70)}
    monkeypatch.setattr(cb, '_fetch_synergy', _fake_fetch(by))
    old = cb.matchup_details('Luka Doncic', 'Detroit Pistons', season='2025-26')
    assert old['mult'] == pytest.approx(_mult(1.20))
    assert cb.compute_matchup_multiplier('Luka Doncic', 'Detroit Pistons', season='2025-26') == old['mult']


def test_unknown_opponent_or_player_is_neutral(monkeypatch):
    by = {'2026-27': _tables(0.80, 22, 0.35, 20), '2025-26': _tables(1.20, 82, 0.35, 70)}
    monkeypatch.setattr(cb, '_fetch_synergy', _fake_fetch(by))
    assert cb.compute_matchup_multiplier('Luka Doncic', 'Nobody FC', game_date='2026-12-09') == 1.0
    assert cb.compute_matchup_multiplier('Unknown Rookie', 'Detroit Pistons', game_date='2026-12-09') == 1.0


def test_clip_is_reported(monkeypatch):
    by = {'2026-27': _tables(0.40, 22, 0.35, 20), '2025-26': _tables(0.40, 82, 0.35, 70)}
    monkeypatch.setattr(cb, '_fetch_synergy', _fake_fetch(by))
    det = cb.matchup_details('Luka Doncic', 'Detroit Pistons', game_date='2026-12-09')
    assert det['raw'] < 0.80 and det['mult'] == pytest.approx(0.80)


# ── defender: filter on total possessions, weight 0, still logged ─────

def test_defender_filter_uses_total_possessions(monkeypatch):
    defs = [('Big Sample', 'Detroit Pistons', 0.60, 11.2, 72),    # 806 total: kept
            ('Tiny Sample', 'Detroit Pistons', 0.10, 11.8, 2)]    # 24 total: dropped
    by = {'2026-27': _tables(0.80, 22, 0.35, 20, defs)}
    monkeypatch.setattr(cb, '_fetch_synergy', _fake_fetch(by))
    pdef = cb.get_player_defensive_data('2026-27')
    assert 'Big Sample|Detroit Pistons' in pdef
    assert 'Tiny Sample|Detroit Pistons' not in pdef


def test_defender_weight_zero_but_logged(monkeypatch):
    assert settings.PLAYER_WEIGHT == 0.0
    defs = [('Stopper', 'Detroit Pistons', 0.60, 11.2, 72)]
    by = {'2026-27': _tables(0.80, 22, 0.35, 20, defs), '2025-26': _tables(1.20, 82, 0.35, 70)}
    monkeypatch.setattr(cb, '_fetch_synergy', _fake_fetch(by))
    det = cb.matchup_details('Luka Doncic', 'Detroit Pistons', game_date='2026-12-09')
    team = _mult(0.80)
    avg = (0.80 + 1.0) / 2
    assert det['mult'] == pytest.approx(team)                     # team only
    assert det['with_defender'] == pytest.approx(0.7 * team + 0.3 * (0.60 / avg))


# ── replays: snapshots on or before the date, else last season ─────

def _write_snapshot(day, season, df, who='T', grouping='defensive', pt='Isolation'):
    kw = dict(season=season, player_or_team_abbreviation=who,
              type_grouping_nullable=grouping, play_type_nullable=pt)
    cb._save_snapshot(cb._synergy_cache_path(**kw), df, day)
    return kw


def test_snapshot_on_or_before_date_only():
    a = pd.DataFrame({'TEAM_NAME': ['A'], 'PPP': [0.90]})
    b = pd.DataFrame({'TEAM_NAME': ['A'], 'PPP': [0.80]})
    kw = _write_snapshot('2026-12-09', '2026-27', a)
    _write_snapshot('2026-12-20', '2026-27', b)
    got = cb._fetch_synergy('t', as_of='2026-12-15', **kw)
    assert got['PPP'].iloc[0] == pytest.approx(0.90)                 # not the Dec 20 one
    assert cb._fetch_synergy('t', as_of='2026-12-01', **kw) is None  # nothing that early


def test_replay_before_any_snapshot_uses_last_season(monkeypatch):
    by = {'2026-27': _tables(0.80, 22, 0.35, 20), '2025-26': _tables(1.20, 82, 0.35, 70)}
    monkeypatch.setattr(cb, '_fetch_synergy', _fake_fetch(by))
    det = cb.matchup_details('Luka Doncic', 'Detroit Pistons', as_of='2026-11-10')
    assert det['mult'] == pytest.approx(_mult(1.20))   # no snapshot -> no 2026-27 data at all


# ── disk cache: snapshot once a day; completed seasons never re-fetched ─────

class _FakeAPI:
    calls = 0

    def __init__(self, df):
        self.df = df

    def __call__(self, **kw):
        _FakeAPI.calls += 1
        df = self.df

        class R:
            def get_data_frames(self_inner):
                return [df]
        return R()


def test_daily_snapshot_written_once(monkeypatch):
    monkeypatch.setattr(settings, 'SYNERGY_CACHE', 'daily')
    _FakeAPI.calls = 0
    df = pd.DataFrame({'TEAM_NAME': ['A'], 'PPP': [0.9]})
    monkeypatch.setattr(cb.synergyplaytypes, 'SynergyPlayTypes', _FakeAPI(df))
    from utils.slate_date import slate_date
    kw = dict(season=cb.season_of(), player_or_team_abbreviation='T',
              type_grouping_nullable='defensive', play_type_nullable='Isolation')
    cb._fetch_synergy('t', sleep=lambda s: None, **kw)
    cb._fetch_synergy('t', sleep=lambda s: None, **kw)
    snap = os.path.join(cb._snapshot_root(), slate_date(), os.path.basename(cb._synergy_cache_path(**kw)))
    assert os.path.exists(snap)
    assert _FakeAPI.calls == 1


def test_completed_season_never_refetched(monkeypatch):
    monkeypatch.setattr(settings, 'SYNERGY_CACHE', 'daily')
    _FakeAPI.calls = 0
    df = pd.DataFrame({'TEAM_NAME': ['A'], 'PPP': [0.9]})
    monkeypatch.setattr(cb.synergyplaytypes, 'SynergyPlayTypes', _FakeAPI(df))
    kw = dict(season=cb.previous_season(cb.season_of()), player_or_team_abbreviation='T',
              type_grouping_nullable='defensive', play_type_nullable='Isolation')
    cb._fetch_synergy('t', sleep=lambda s: None, **kw)
    path = cb._synergy_cache_path(**kw)
    old = os.path.getmtime(path) - 30 * 24 * 3600
    os.utime(path, (old, old))
    cb._fetch_synergy('t', sleep=lambda s: None, **kw)
    assert _FakeAPI.calls == 1
    assert not os.path.isdir(cb._snapshot_root())    # last season is not snapshotted


# ── league average rating from box scores ─────────────────────────

def _box_db(path, n_games=60, pts=110, fga=88, fta=20, tov=13, oreb=10):
    conn = sqlite3.connect(path)
    conn.execute('''CREATE TABLE box_scores (game_id TEXT, game_date TEXT, team_id INTEGER,
                    player_name TEXT, minutes TEXT, pts INT, fga INT, fta INT, tov INT, oreb INT)''')
    for g in range(n_games):
        for team in (1, 2):
            conn.execute('INSERT INTO box_scores VALUES (?,?,?,?,?,?,?,?,?,?)',
                         (f'002260{g:04d}', f'2026-11-{1 + g % 28:02d}', team, 'p', '30:00',
                          pts, fga, fta, tov, oreb))
    conn.execute("INSERT INTO box_scores VALUES ('0012600001','2026-10-05',1,'p','30:00',200,50,0,0,0)")
    conn.commit()
    conn.close()


def test_league_avg_rating_from_box_scores(tmp_path, monkeypatch):
    db = str(tmp_path / 'nba.db')
    _box_db(db)
    monkeypatch.setattr(cb, 'get_connection', lambda: sqlite3.connect(db))
    poss = 88 + 0.44 * 20 + 13 - 10
    assert cb.league_avg_rating() == pytest.approx(100 * 110 / poss)   # preseason row ignored


def test_league_avg_rating_falls_back_with_little_data(tmp_path, monkeypatch):
    db = str(tmp_path / 'nba.db')
    _box_db(db, n_games=10)
    monkeypatch.setattr(cb, 'get_connection', lambda: sqlite3.connect(db))
    assert cb.league_avg_rating() == cb.LEAGUE_RTG_FALLBACK


# ── nightly log ──────────────────────────────────────────────────

def test_matchup_log_written(tmp_path):
    from etl import live_ingestion as li
    rows = [{'game_date': '2026-12-09', 'player': 'Luka Doncic', 'opponent': 'Detroit Pistons',
             'side': 'home', 'season': '2026-27', 'mult': 0.92, 'raw': 0.92, 'old_mult': 0.95,
             'with_defender': 0.90, 'w_team': 1.0, 'tracked': 0.35, 'clipped': 0,
             'team_def_mult': 0.97, 'opp_def_rtg': 108.6, 'league_rtg': 112.1}]
    path = li.write_matchup_log(rows, '2026-12-09', base_dir=str(tmp_path))
    assert path.replace('\\', '/').endswith('logs/december/matchup/matchup_2026-12-09.csv')
    with open(path, encoding='utf-8') as f:
        got = list(csv.DictReader(f))
    assert got[0]['old_mult'] == '0.95' and got[0]['mult'] == '0.92'
    assert li.write_matchup_log([], '2026-12-09', base_dir=str(tmp_path)) is None
