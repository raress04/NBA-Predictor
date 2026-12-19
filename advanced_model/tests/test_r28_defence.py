"""
tests/test_r28_defence.py
=========================
R28 (step 3 of Plans/SIMULATION_FIX_PLAN.md, Plans/R28_DEFENCE_FIT_AUDIT.md): the defence
switch (DEFENCE_MODEL legacy / fitted) and the shadow track (DEFENCE_SHADOW).

No real database or log folder is used: made-up matrices, a made-up box_scores table under
tmp_path, and tmp_path as the log folder.
"""
import csv
import importlib.util
import inspect
import json
import os
import random
import sqlite3
import subprocess
import sys
from datetime import datetime, timedelta

import pytest

MODEL_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if MODEL_DIR not in sys.path:
    sys.path.insert(0, MODEL_DIR)

import config.settings as settings
from simulator import defence_model as dm
from simulator import context_builder as cb
from etl import live_ingestion as li
from ml import shadow_r28 as sr
from utils import run_alerts

SLATE = '2026-12-19'
LEGACY = dm.legacy_cfg()
FITTED = {'model': 'fitted', 'b': 0.4333, 'w': 0.0, 'warn': None, 'source': '2019-26 fit'}


@pytest.fixture(autouse=True)
def alerts_dir(tmp_path, monkeypatch):
    d = tmp_path / 'scheduled'
    monkeypatch.setenv('PIPELINE_ALERTS_DIR', str(d))
    monkeypatch.setenv('PIPELINE_NOTIFY', '0')
    monkeypatch.setattr(run_alerts, '_slate', lambda: SLATE)
    return d


def _alerts(d):
    return ''.join(p.read_text(encoding='utf-8') for p in d.glob('alerts_*.log')) if d.exists() else ''


def _params(tmp_path, b=0.5):
    p = tmp_path / 'team_defence_params.json'
    p.write_text(json.dumps({'b': b, 'data': {'seasons': ['2019-20', '2025-26']}}), encoding='utf-8')
    return str(p)


# ── the switch ───────────────────────────────────────────────────────────────

def _settings_in_subprocess(env_extra):
    env = {k: v for k, v in os.environ.items() if k not in ('DEFENCE_MODEL', 'DEFENCE_SHADOW')}
    env.update(env_extra)
    return subprocess.run([sys.executable, '-c', 'import config.settings as s; print(s.DEFENCE_MODEL, s.DEFENCE_SHADOW)'],
                          cwd=MODEL_DIR, env=env, capture_output=True, text=True)


def test_default_is_legacy_and_bad_values_refused():
    r = _settings_in_subprocess({})
    assert r.returncode == 0 and r.stdout.split() == ['legacy', 'on']   # owner 19.12: R28 in shadow
    r = _settings_in_subprocess({'DEFENCE_MODEL': 'fitted', 'DEFENCE_SHADOW': 'on'})
    assert r.returncode == 0 and r.stdout.split() == ['fitted', 'on']
    assert _settings_in_subprocess({'DEFENCE_MODEL': 'half'}).returncode != 0
    assert _settings_in_subprocess({'DEFENCE_SHADOW': 'yes'}).returncode != 0
    assert settings.DEFENCE_SYNERGY_WEIGHT == 0.0


def test_legacy_returns_todays_multipliers_unchanged():
    for x in (0.80, 0.93, 0.9567, 1.0, 1.0431, 1.07, 1.25):
        assert dm.team_factor(x, LEGACY) == x
        assert dm.synergy_factor(x, LEGACY) == x


def test_fitted_with_b1_w1_equals_legacy():
    one = {**FITTED, 'b': 1.0, 'w': 1.0}
    for x in (0.80, 0.93, 0.9567, 1.0, 1.0431, 1.07, 1.25):
        assert dm.team_factor(x, one) == dm.team_factor(x, LEGACY)
        assert dm.synergy_factor(x, one) == dm.synergy_factor(x, LEGACY)


def test_fitted_weight_0_leaves_synergy_out():
    assert dm.synergy_factor(0.94, FITTED) == 1.0
    assert dm.synergy_factor(1.06, FITTED) == 1.0
    assert dm.team_factor(0.95, FITTED) == pytest.approx(0.95 ** 0.4333)
    assert abs(dm.team_factor(0.95, FITTED) - 0.978) < 0.001


def test_b_is_read_from_the_json(tmp_path):
    cfg = dm.resolve('fitted', _params(tmp_path, b=0.5))
    assert cfg['model'] == 'fitted' and cfg['b'] == 0.5 and cfg['w'] == 0.0 and cfg['warn'] is None
    assert dm.header_line(cfg) == ('[DEFENCE] R28 fitted: team multiplier ^0.500 (2019-26 fit), '
                                   'Synergy weight 0 (logged only)')
    assert dm.header_line(dm.resolve('legacy')).startswith('[DEFENCE] R28 legacy')


def test_the_real_params_file_is_the_fit():
    d = dm.load_params()
    assert d['b'] == pytest.approx(0.4333) and d['checks']['verdict'].startswith('PASS')


@pytest.mark.parametrize('content', [None, '{not json', json.dumps({'b': 7})])
def test_missing_or_bad_json_means_legacy_with_a_warning(tmp_path, content):
    path = tmp_path / 'p.json'
    if content is not None:
        path.write_text(content, encoding='utf-8')
    cfg = dm.resolve('fitted', str(path))
    assert cfg['model'] == 'legacy' and cfg['b'] == 1.0 and cfg['w'] == 1.0
    assert 'legacy defence tonight' in cfg['warn']
    # the live run turns that into an [ALERT WARN] line and prints the header
    src = inspect.getsource(li.generate_todays_projections)
    assert "alert('WARN', 'defence', live_def['warn'])" in src
    assert 'print(defence_model.header_line(live_def))' in src


def test_which_shadow_track_runs(tmp_path):
    good, bad = _params(tmp_path), str(tmp_path / 'missing.json')
    assert dm.shadow_cfg(LEGACY, 'auto', good) is None            # the plan: no track with legacy
    assert dm.shadow_cfg(FITTED, 'auto', good) == LEGACY          # fitted live: Synergy-on track
    assert dm.shadow_cfg(LEGACY, 'on', good)['model'] == 'fitted'  # before go-live: fitted track
    assert dm.shadow_cfg(LEGACY, 'on', bad) is None
    assert dm.shadow_cfg(FITTED, 'off', good) is None
    assert dm.shadow_cfg(LEGACY, 'off', good) is None


def test_live_and_replay_paths_use_the_switch():
    live = inspect.getsource(li.process_live_game)
    assert live.count('defence_model.synergy_factor(modifier, live_def)') == 4   # 2 prints, 2 applied
    assert live.count('defence_model.team_factor(') == 2
    assert "home_matrix[player]['fg2_pct'] *= away_eff['def_multiplier']" not in live
    # the W6 log keeps the raw Synergy value: _live_matchup logs it before the weight
    assert live.index('syn_raw[hp] = modifier') < live.index('modifier = defence_model.synergy_factor(modifier, live_def)')
    assert "_row['team_def_mult'] = round(_eff.get('def_multiplier', 1.0), 4)" in live
    hist = inspect.getsource(li.process_hist_game)
    assert hist.count('defence_model.synergy_factor(modifier, hist_def)') == 2
    assert hist.count('defence_model.team_factor(') == 2
    assert 'hist_def = defence_model.resolve()' in hist


def test_log_lines_stay_out_of_the_predicts_file(tmp_path):
    t = li.TeeLogger(str(tmp_path / 'p.txt'))
    assert '[DEFENCE]' in t.skip_keywords and '[SHADOW R28]' in t.skip_keywords
    t.log.close()


# ── shadow matrices and seeded sims ─────────────────────────────────────────

def _matrix(fga, k):
    return {'fg2_pct': 0.52 + 0.01 * k, 'fg3_pct': 0.14 + 0.005 * k, 'ft_pct': 0.78, 'tov_rate': 0.13,
            'p_shoot_3': 0.40, 'fta_per_fga': 0.27, 'avg_fga': fga, 'avg_ast': 3.0 + k, 'avg_reb': 4.0 + k,
            'avg_stl': 1.0}


BASE_H = {f'H{k}': _matrix(10 + k, k) for k in range(5)}
BASE_A = {f'A{k}': _matrix(9 + k, k) for k in range(5)}
SYN = {**{f'H{k}': 0.94 + 0.02 * k for k in range(5)}, **{f'A{k}': 1.06 - 0.015 * k for k in range(4)}}
M_H, M_A = 0.95, 1.04   # what the home / away shooters face


def _build(cfg):
    """The live path's order: Synergy, other multiplicative steps, then the team multiplier."""
    out = []
    for base, m in ((BASE_H, M_H), (BASE_A, M_A)):
        mats = {}
        for p, row in base.items():
            r = dict(row)
            f = dm.synergy_factor(SYN.get(p, 1.0), cfg)
            r['fg2_pct'] *= f
            r['fg3_pct'] *= f
            r['fg2_pct'] *= 1.0125          # e.g. the injury matrix
            r['fg3_pct'] *= 0.97            # e.g. back-to-back
            t = dm.team_factor(m, cfg)
            r['fg2_pct'] *= t
            r['fg3_pct'] *= t
            mats[p] = r
        out.append(mats)
    return out


@pytest.mark.parametrize('live,shadow', [(FITTED, LEGACY), (LEGACY, FITTED)], ids=['fitted-live', 'legacy-live'])
def test_shadow_matrices_equal_a_build_with_the_other_defence(live, shadow):
    live_h, live_a = _build(live)
    want_h, want_a = _build(shadow)
    before = json.dumps([live_h, live_a], sort_keys=True)
    got_h, got_a = dm.shadow_matrices(live_h, live_a, SYN, M_H, M_A, live, shadow)
    for got, want in ((got_h, want_h), (got_a, want_a)):
        for p in want:
            for k in want[p]:
                assert got[p][k] == pytest.approx(want[p][k], rel=1e-13, abs=0)
    assert json.dumps([live_h, live_a], sort_keys=True) == before   # live matrices untouched


def _loop(home, away, seed, n, pace=90):
    """The live loop of process_live_game after random.seed(game_seed)."""
    from simulator.markov_engine import MarkovSimulator
    engine = MarkovSimulator(home, away, is_fast_pace=False)
    random.seed(seed)
    tracker = {p: {'PTS': [], 'REB': [], 'AST': [], 'FG3M': []} for p in list(home) + list(away)}
    hs, as_ = [], []
    for _ in range(n):
        r = engine.run_full_game(pace=pace)
        hs.append(r['home_score'])
        as_.append(r['away_score'])
        for p, st in r['player_stats'].items():
            for k in ('PTS', 'REB', 'AST', 'FG3M'):
                tracker[p][k].append(st[k])
    return tracker, hs, as_


def test_shadow_sim_equals_a_seeded_run_and_keeps_the_random_state():
    home, away = _build(LEGACY)
    seed = f'{SLATE}|AAA@HHH'
    random.seed(123)
    state = random.getstate()
    got = dm.simulate(home, away, False, 90, 60, seed)
    assert random.getstate() == state                       # caller's draws unchanged
    assert got == dm.simulate(home, away, False, 90, 60, seed)
    assert got == _loop(home, away, seed, 60)              # = a legacy run with the same seed
    other = dm.simulate(*_build(FITTED), False, 90, 60, seed)
    assert other[1] != got[1]                               # the defence changes the scores


def test_live_run_is_seeded_only_with_fitted_or_a_track():
    src = inspect.getsource(li.process_live_game)
    assert "if live_def['model'] != 'legacy' or shadow_def is not None:\n                _random.seed(game_seed)" in src
    assert 'game_seed = f"{CURRENT_GAME_DATE}|{away_team[\'teamTricode\']}@{home_team[\'teamTricode\']}"' in src
    gen = inspect.getsource(li.generate_todays_projections)
    assert 'if shadow_def is not None:\n        from ml.shadow_r28 import run_track' in gen


# ── the track's gates and files ──────────────────────────────────────────────

def _fake_parlays(picks, rejects):
    all_picks = [{'type': 'prop', 'player': p, 'stat_category': 'points', 'direction': d, 'line': l,
                  'odds': 1.9, 'game': 'A @ H', 'projection': l + 2, 'raw_sim_freq_pct': 70.0,
                  'cal_prob': 0.6, 'edge_pct': 5.0} for p, d, l in picks]
    all_picks.append({'type': 'total', 'pick': 'Over 220', 'player': None})
    shadow = [{'player': p, 'stat_category': 'REBOUNDS', 'direction': 'OVER', 'line': 7.5,
               'projection': 8, 'raw_sim_freq': 55.0, 'edge_pct': 1.0, 'ban_reason': r, 'matchup': 'A @ H'}
              for p, r in rejects]
    shadow.append({'player': 'H @ A', 'stat_category': 'SPREAD', 'direction': 'COVER', 'ban_reason': 'X'})
    return {'all_picks': all_picks, 'shadow_picks': shadow, 'parlay_2_3': all_picks[:1], 'parlay_4': []}


def test_candidate_rows_keep_props_only():
    rows = sr.candidate_rows(_fake_parlays([('H1', 'Over', 20.5), ('A2', 'Under', 11.5)], [('H3', 'MIN_GAP')]),
                             SLATE, 'shadow', 'fitted')
    assert [(r['player'], r['stat_category'], r['direction'], r['gate'], r['picked'], r['in_parlay'])
            for r in rows] == [('H1', 'POINTS', 'OVER', 'PICKED', 1, 1), ('A2', 'POINTS', 'UNDER', 'PICKED', 1, 0),
                               ('H3', 'REBOUNDS', 'OVER', 'MIN_GAP', 0, 0)]


def _shadow_payload(games=2):
    rows = []
    for g in range(games):
        rows += [{'matchup': f'G{g}', 'kind': 'TEAM', 'team': f'H{g}', 'opponent': f'A{g}', 'stat': 'PTS',
                  'mean': 110.0, 'median': 110, 'p10': 100, 'p90': 120, 'line': '', 'p_over': '', 'n_sims': 10},
                 {'matchup': f'G{g}', 'kind': 'PLAYER', 'team': f'H{g}', 'opponent': f'A{g}', 'player': f'P{g}',
                  'stat': 'PTS', 'mean': 20.0, 'median': 20, 'p10': 12, 'p90': 28, 'line': 19.5, 'p_over': 0.55,
                  'n_sims': 10}]
    return {'sim_results': [], 'prop_dists': {'P0': {'PTS': [1]}}, 'score_dists': {'e1': {'home': [1], 'away': [1]}},
            'rows': rows, 'errors': [], 'games': games}


def test_track_writes_both_files_and_a_log_line(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(sr, 'run_gates', lambda *a, **k: _fake_parlays([('H1', 'Over', 20.5), ('B9', 'Over', 9.5)],
                                                                       [('H3', 'MIN_GAP')]))
    live = _fake_parlays([('H1', 'Over', 20.5), ('A2', 'Under', 11.5)], [('H3', 'LOW_CONFIDENCE')])
    out = sr.run_track(SLATE, LEGACY, FITTED, _shadow_payload(2), live, all_historical_rates={}, n_games=2,
                       base_dir=str(tmp_path))
    assert out == {**out, 'games': 2, 'candidates': 3, 'picks': 2, 'live_picks': 2, 'both': 1}
    with open(sr.sim_path(SLATE, str(tmp_path)), newline='', encoding='utf-8') as f:
        sim = list(csv.DictReader(f))
    assert {r['matchup'] for r in sim} == {'G0', 'G1'} and all(r['game_date'] == SLATE for r in sim)
    assert os.path.dirname(sr.sim_path(SLATE, str(tmp_path))).endswith(os.path.join('december', 'shadow_r28'))
    cands = sr.read_candidates(SLATE, str(tmp_path))
    assert sorted({(r['role'], r['variant']) for r in cands}) == [('live', 'legacy'), ('shadow', 'fitted')]
    assert '[SHADOW R28] fitted track: 2 of 2 games, 3 candidates, 2 picks (live 2, in both 1)' in capsys.readouterr().out
    # a re-run is the record: the files are rewritten, not appended
    sr.run_track(SLATE, LEGACY, FITTED, _shadow_payload(1), live, all_historical_rates={}, n_games=1,
                 base_dir=str(tmp_path))
    assert len(sr.read_candidates(SLATE, str(tmp_path))) == len(cands)
    with open(sr.sim_path(SLATE, str(tmp_path)), newline='', encoding='utf-8') as f:
        assert {r['matchup'] for r in csv.DictReader(f)} == {'G0'}


def test_a_failing_track_is_a_warning_only(tmp_path, monkeypatch, alerts_dir):
    def boom(*a, **k):
        raise OSError('disk full')
    monkeypatch.setattr(sr, 'write_sim', boom)
    assert sr.run_track(SLATE, LEGACY, FITTED, _shadow_payload(), None, n_games=2, base_dir=str(tmp_path)) is None
    assert 'WARN' in _alerts(alerts_dir) and 'shadow track failed (disk full)' in _alerts(alerts_dir)
    p = _shadow_payload()
    p['games'], p['errors'] = 0, ['A @ H: boom']
    assert sr.run_track(SLATE, LEGACY, FITTED, p, None, n_games=2, base_dir=str(tmp_path)) is None
    assert 'no shadow sim for A @ H: boom' in _alerts(alerts_dir)
    assert '0 of 2 games simulated' in _alerts(alerts_dir)


def test_gates_run_without_saving(monkeypatch):
    from simulator import parlay_builder as pb
    calls = []

    def real_persist(legs, game_date):
        raise AssertionError('persist_parlay must not run on the shadow track')

    def fake_build(**kw):
        calls.append(kw)
        print('PICK VOLUME: muted')
        assert pb.bias_logger.disabled
        pb.persist_parlay([{'x': 1}], kw['game_date'])     # the patched one: returns None
        return {'all_picks': [], 'shadow_picks': []}

    monkeypatch.setattr(pb, 'persist_parlay', real_persist)
    monkeypatch.setattr(pb, 'build_parlays', fake_build)
    cap_before = settings.MAX_VALUABLE_PICKS_PER_DAY
    was = pb.bias_logger.disabled
    sh = _shadow_payload()
    sr.run_gates(SLATE, sh, {'e1': {}}, {'e1': {}}, {'P0': {}}, {'P0': {'mean': 30}})
    assert pb.bias_logger.disabled == was and settings.MAX_VALUABLE_PICKS_PER_DAY == cap_before
    kw = calls[0]
    assert kw['all_prop_distributions'] is sh['prop_dists'] and kw['all_score_distributions'] is sh['score_dists']
    assert kw['all_player_minutes'] == {'P0': {'mean': 30}} and kw['game_date'] == SLATE


def test_gates_write_no_database(tmp_path, monkeypatch):
    """The real build_parlays on a tiny slate, with every database path pointed at empty
    temporary files: none of them changes."""
    from simulator import parlay_builder as pb
    import etl.bet_tracker as bt
    db = tmp_path / 'bet_tracker.db'
    sqlite3.connect(db).close()
    before = db.read_bytes()
    monkeypatch.setattr(pb, 'persist_parlay', lambda legs, d: (_ for _ in ()).throw(AssertionError('saved')))
    if hasattr(bt, 'DB_PATH'):
        monkeypatch.setattr(bt, 'DB_PATH', str(db))
    random.seed(7)
    dists = {f'P{k}': {'PTS': [random.randint(5, 35) for _ in range(500)],
                       'REB': [random.randint(0, 12) for _ in range(500)],
                       'AST': [random.randint(0, 10) for _ in range(500)]} for k in range(4)}
    props = {'e1': {f'P{k}': {'points': {'line': 19.5, 'over_odds': 1.9, 'under_odds': 1.9, 'book': 'x'}}
                    for k in range(4)}}
    odds = {'e1': {'home_team': 'Home Team', 'away_team': 'Away Team'}}
    sh = {'sim_results': [], 'prop_dists': dists,
          'score_dists': {'e1': {'home': [110] * 500, 'away': [105] * 500}}}
    minutes = {f'P{k}': {'team': 'Home Team', 'mean': 30, 'std': 3, 'restriction': None, 'usage': 15,
                         'usage_boosted': False} for k in range(4)}
    out = sr.run_gates(SLATE, sh, odds, props, {}, minutes)
    assert 'all_picks' in out and 'shadow_picks' in out
    assert db.read_bytes() == before


# ── the [SHADOW R28] section of the daily metrics ────────────────────────────

def test_shadow_report_grades_both_sides(tmp_path, monkeypatch):
    from ml import sim_scoreboard as sb
    base = str(tmp_path)
    live = [{'game_date': SLATE, 'role': 'live', 'variant': 'legacy', 'player': 'P1', 'stat_category': 'POINTS',
             'direction': 'OVER', 'line': 19.5, 'picked': 1, 'gate': 'PICKED'},
            {'game_date': SLATE, 'role': 'live', 'variant': 'legacy', 'player': 'P2', 'stat_category': 'POINTS',
             'direction': 'UNDER', 'line': 10.5, 'picked': 1, 'gate': 'PICKED'}]
    shadow = [{**live[0], 'role': 'shadow', 'variant': 'fitted'},
              {**live[1], 'role': 'shadow', 'variant': 'fitted', 'direction': 'OVER'},
              {**live[1], 'role': 'shadow', 'variant': 'fitted', 'player': 'P3', 'picked': 0, 'gate': 'MIN_GAP'}]
    sr.write_candidates(live + shadow, SLATE, base)
    team = lambda mean: [{'matchup': 'G', 'kind': 'TEAM', 'team': t, 'opponent': o, 'stat': 'PTS', 'mean': mean,
                          'median': 0, 'p10': 0, 'p90': 0, 'line': '', 'p_over': '', 'n_sims': 1}
                         for t, o in (('HHH', 'AAA'), ('AAA', 'HHH'))] + \
        [{'matchup': 'G', 'kind': 'GAME', 'team': 'HHH', 'opponent': 'AAA', 'stat': 'TOTAL', 'mean': 2 * mean,
          'median': 0, 'p10': 0, 'p90': 0, 'line': 215.5, 'p_over': '', 'n_sims': 1}]
    prop = lambda p10, p90: [{'matchup': 'G', 'kind': 'PLAYER', 'team': 'HHH', 'opponent': 'AAA', 'player': 'P1',
                              'stat': 'PTS', 'mean': 20, 'median': 20, 'p10': p10, 'p90': p90, 'line': 19.5,
                              'p_over': 0.5, 'n_sims': 1}]
    sb.write_sim_file(team(112.0) + prop(15, 30), SLATE, base)
    sr.write_sim(team(109.0) + prop(10, 18), SLATE, base)
    box = {SLATE: {'teams': {'HHH': 110, 'AAA': 108},
                   'players': {'P1': {'POINTS': 25, 'REBOUNDS': 5, 'ASSISTS': 3, 'minutes': 30},
                               'P2': {'POINTS': 12, 'REBOUNDS': 2, 'ASSISTS': 1, 'minutes': 20}}}}
    monkeypatch.setattr(sb, 'load_box_window', lambda s, e, db=None, tc=None: box)
    lines, res = sr.shadow_report('2026-12-20', base_dir=base)
    latest = res['latest']
    assert latest['live'] == {'picks': 2, 'won': 1, 'lost': 1, 'push': 0, 'open': 0}
    assert latest['shadow'] == {'picks': 2, 'won': 2, 'lost': 0, 'push': 0, 'open': 0}
    assert latest['both'] == 1
    assert latest['team_err_live'] == pytest.approx(3.0) and latest['team_err_shadow'] == pytest.approx(0.0)
    assert latest['inside_live'] == 1.0 and latest['inside_shadow'] == 0.0
    text = '\n'.join(lines)
    assert ('[SHADOW R28] 2026-12-19: live (legacy) picks 2 (won 1, lost 1) | shadow (fitted) picks 2 (won 2, '
            'lost 0) | in both 1 | team error live +3.0, shadow +0.0 | inside 10-90% 100% vs 0%') in text
    assert res['windows'][7]['nights'] == 1


def test_shadow_report_without_files(tmp_path):
    assert sr.shadow_report(SLATE, base_dir=str(tmp_path)) == ([], {})


def test_daily_metrics_adds_the_section_after_the_scoreboard(tmp_path):
    import unittest.mock as um
    from ml import daily_metrics as dmx
    out = tmp_path / 'r.txt'
    argv = ['daily_metrics', '--date', SLATE, '--no-save', '--out', str(out)]
    with um.patch.object(sys, 'argv', argv), \
         um.patch.object(dmx, 'compute_daily_metrics', return_value={}), \
         um.patch.object(dmx, 'format_report', return_value='OLD'), \
         um.patch.object(dmx, '_scoreboard', return_value=(['', '  [SCOREBOARD] x'], {'a': 1})), \
         um.patch.object(sr, 'shadow_report', return_value=(['', '  [SHADOW R28] y'], {'b': 2})), \
         um.patch('builtins.print'):
        dmx.main()
    assert out.read_text(encoding='utf-8') == 'OLD\n\n  [SCOREBOARD] x\n\n  [SHADOW R28] y'


def test_shadow_sim_file_is_not_read_as_a_live_night(tmp_path):
    from ml import sim_scoreboard as sb
    sr.write_sim([{'matchup': 'G', 'kind': 'TEAM', 'team': 'HHH', 'opponent': 'AAA', 'stat': 'PTS', 'mean': 1,
                   'median': 1, 'p10': 1, 'p90': 1, 'line': '', 'p_over': '', 'n_sims': 1}], SLATE, str(tmp_path))
    assert sb.read_sim_file(SLATE, str(tmp_path)) is None
    assert sb.grade_night(SLATE, {}, str(tmp_path), folder='shadow_r28') is not None
    assert sb.grade_night('2026-12-18', {}, str(tmp_path), folder='shadow_r28') is None


# ── the fit's multiplier equals the engine's, on a made-up database ──────────

def _load_fit():
    spec = importlib.util.spec_from_file_location('fit_team_defence', os.path.join(MODEL_DIR, 'scripts', 'fit_team_defence.py'))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _box_db(path):
    cols = ('season, game_id, game_date, team_id, player_id, player_name, minutes, fgm, fga, fg3m, fg3a, ftm, fta, '
            'oreb, dreb, reb, ast, stl, blk, tov, pf, pts, plus_minus')
    rows, start = [], datetime(2026, 10, 20)
    pairs = [(1, 2), (1, 3), (2, 3)]
    for k in range(40):
        a, b = pairs[k % 3]
        gid = ('00126' if k < 3 else '00426' if k == 20 else '00226') + f'{k:05d}'   # preseason, a playoff game
        day = (start + timedelta(days=k)).strftime('%Y-%m-%dT00:00:00')
        for team, base in ((a, 0), (b, 3)):
            for j in range(3):
                pid = team * 10 + j
                fgm, fga = 4 + (k + j + base) % 5, 10 + (k * j + base) % 6
                fg3m, fg3a = 1 + (k + j) % 3, 4 + (k + base) % 3
                ftm, fta, oreb, tov = 2 + j % 2, 3 + (k + j) % 3, 1 + k % 2, 1 + (j + k) % 3
                pts = 2 * (fgm - fg3m) + 3 * fg3m + ftm
                mins = '0:00' if (k + j) % 11 == 0 else '30:00'
                rows.append(('2026-27', gid, day, team, pid, f'P{pid}', mins, fgm, fga, fg3m, fg3a, ftm, fta,
                             oreb, 3, oreb + 3, 3, 1, 0, tov, 2, pts, 0))
    c = sqlite3.connect(path)
    c.execute(f'CREATE TABLE box_scores (id INTEGER PRIMARY KEY AUTOINCREMENT, {cols})')
    c.executemany(f"INSERT INTO box_scores ({cols}) VALUES ({','.join('?' * 23)})", rows)
    c.commit()
    c.close()
    return path


@pytest.mark.parametrize('mode', ['on', 'off'])
def test_fit_multiplier_equals_get_team_efficiency(tmp_path, monkeypatch, mode):
    db = _box_db(str(tmp_path / 'nba.db'))
    fit = _load_fit()
    monkeypatch.setattr(fit, 'NBA_DB', db)
    monkeypatch.setattr(cb, 'DB_PATH', db)
    monkeypatch.setattr(settings, 'FORM_GAME_FILTER', mode)
    cb.league_avg_rating.cache_clear()
    try:
        df = fit.load()
        types = settings.FORM_GAME_TYPES if mode == 'on' else tuple(sorted(df.gtype.unique()))
        dates = ['2026-10-23', '2026-11-01', '2026-11-10', '2026-11-20', '2026-11-28']
        league = {d: cb.league_avg_rating(d) for d in dates}
        targets = [(t, d) for t in (1, 2, 3) for d in dates]
        got = fit.team_def_mult(df, types, targets, league)
        for t, d in targets:
            assert got[(t, d)] == pytest.approx(cb.get_team_efficiency(t, before_date=d)['def_multiplier'], abs=1e-9)
        assert len({round(v, 6) for v in got.values()}) > 3     # not all 1.0 or all clamped
    finally:
        cb.league_avg_rating.cache_clear()
