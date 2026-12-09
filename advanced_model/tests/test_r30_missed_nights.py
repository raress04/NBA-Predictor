"""
tests/test_r30_missed_nights.py
===============================
R30 (Plans/R30_MISSED_NIGHTS_AUDIT.md): a game day with no predictions (PC off at 21:00)
is reported once, on the next run, as a WARN; the night ends DEGRADED. Two chances a night
(18:00, then 21:00): the second start does nothing when the first already worked.

Nothing real is touched: predictions live under tmp_path, the box-score database is a temp
file, alerts go to tmp_path (PIPELINE_ALERTS_DIR) and pop-ups are off (PIPELINE_NOTIFY=0).
"""
import os
import sqlite3
import stat
import subprocess
import sys
from datetime import datetime
from zoneinfo import ZoneInfo

import pytest

MODEL_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if MODEL_DIR not in sys.path:
    sys.path.insert(0, MODEL_DIR)

from utils import run_alerts
from utils.missed_nights import (find_missed_nights, games_on, has_predictions,
                                 report_missed_nights)
from utils.prediction_paths import get_prediction_filepath

SLATE = '2026-12-06'


@pytest.fixture(autouse=True)
def alerts_dir(tmp_path, monkeypatch):
    d = tmp_path / 'scheduled'
    monkeypatch.setenv('PIPELINE_ALERTS_DIR', str(d))
    monkeypatch.setenv('PIPELINE_NOTIFY', '0')
    monkeypatch.setattr(run_alerts, '_slate', lambda: SLATE)
    return d


@pytest.fixture
def base(tmp_path):
    return str(tmp_path / 'model')


@pytest.fixture
def db(tmp_path):
    path = str(tmp_path / 'nba_data.db')
    c = sqlite3.connect(path)
    c.execute("CREATE TABLE box_scores (game_id TEXT, game_date TEXT, player_id INTEGER)")
    c.commit()
    c.close()
    return path


def _predicted(base, *dates, games=True):
    for d in dates:
        p = get_prediction_filepath(d, mode='live', ext='txt', base_dir=base)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        body = (f"[+] Execution mode: LIVE | Date: {d}\nMATCHUP: Boston Celtics @ Miami Heat\n"
                if games else
                f"[+] Execution mode: LIVE | Date: {d}\n"
                f"    [+] No NBA games on the ESPN scoreboard for {d}. Nothing to predict.\n")
        with open(p, 'w', encoding='utf-8') as f:
            f.write(body)


def _played(db, date, *game_ids, players=10):
    c = sqlite3.connect(db)
    for gid in game_ids:
        c.executemany("INSERT INTO box_scores VALUES (?, ?, ?)",
                      [(gid, f"{date}T00:00:00", i) for i in range(players)])
    c.commit()
    c.close()


def _alerts(alerts_dir, slate=SLATE):
    p = alerts_dir / f'alerts_{slate}.log'
    return p.read_text(encoding='utf-8') if p.exists() else ''


# ── finding missed nights ────────────────────────────────────────

def test_dec5_case_gap_with_games_is_missed(base, db):
    # Real case: run on Dec 4, PC off Dec 5 (2 games), catch-up on Dec 6.
    _predicted(base, '2026-11-30', '2026-12-01', '2026-12-02', '2026-12-03', '2026-12-04')
    _played(db, '2026-12-04', '0022600301', '0022600302')
    _played(db, '2026-12-05', '0022600303', '0022600304')
    missed, unknown = find_missed_nights('2026-12-06', base_dir=base, db_path=db)
    assert missed == [('2026-12-05', 2)]
    assert unknown == []


def test_missed_night_reported_once(base, db):
    _predicted(base, '2026-12-04', '2026-12-06')          # Dec 6 ran, so Dec 5 is behind it
    _played(db, '2026-12-05', '0022600303')
    assert find_missed_nights('2026-12-07', base_dir=base, db_path=db) == ([], [])


def test_no_game_day_in_gap_is_not_alerted(base, db, alerts_dir, capsys):
    _predicted(base, '2026-12-03')
    _played(db, '2026-12-05', '0022600303')                # Dec 4: no games, no box scores
    missed = report_missed_nights('2026-12-06', base_dir=base, db_path=db)
    assert missed == [('2026-12-05', 1)]
    out = capsys.readouterr().out
    assert '[MISSED] 2026-12-04: no predictions and no box scores' in out
    assert '2026-12-04' not in _alerts(alerts_dir)


def test_no_run_in_whole_window_reports_every_game_day(base, db):
    for d in ('2026-11-30', '2026-12-02', '2026-12-05'):
        _played(db, d, '00226' + d[-2:] + '001')
    missed, unknown = find_missed_nights('2026-12-06', base_dir=base, db_path=db)
    assert [d for d, _ in missed] == ['2026-11-30', '2026-12-02', '2026-12-05']
    assert unknown == ['2026-11-29', '2026-12-01', '2026-12-03', '2026-12-04']


def test_preseason_and_all_star_do_not_count(base, db):
    _predicted(base, '2026-12-03')
    _played(db, '2026-12-04', '0012600001')                # preseason
    _played(db, '2026-12-05', '0032600001')                # All-Star
    assert games_on('2026-12-04', db) == 0
    missed, _ = find_missed_nights('2026-12-06', base_dir=base, db_path=db)
    assert missed == []


def test_cup_final_and_playoffs_count(db):
    _played(db, '2026-12-11', '0062600001')                # NBA Cup final
    _played(db, '2027-04-20', '0042600101')                # playoffs
    assert games_on('2026-12-11', db) == 1
    assert games_on('2027-04-20', db) == 1


def test_tonight_is_never_counted(base, db):
    _predicted(base, '2026-12-05')
    _played(db, '2026-12-06', '0022600310')                # tonight: no file yet, half played
    assert find_missed_nights('2026-12-06', base_dir=base, db_path=db) == ([], [])


def test_no_game_night_file_counts_as_a_run(base, db):
    _predicted(base, '2026-12-09', games=False)            # like Dec 9: 0 games, file written
    assert has_predictions('2026-12-09', base)
    _played(db, '2026-12-08', '0022600350')
    assert find_missed_nights('2026-12-10', base_dir=base, db_path=db) == ([], [])


def test_lookback_is_limited(base, db):
    _played(db, '2026-11-20', '0022600200')                # 16 days before: outside 7 days
    missed, _ = find_missed_nights('2026-12-06', base_dir=base, db_path=db)
    assert missed == []


# ── reporting ────────────────────────────────────────────────────

def test_report_writes_warn_and_night_is_degraded(base, db, alerts_dir):
    run_alerts.start_run(SLATE)
    _predicted(base, '2026-12-04')
    _played(db, '2026-12-05', '0022600303', '0022600304')
    report_missed_nights(SLATE, base_dir=base, db_path=db)
    text = _alerts(alerts_dir)
    assert ('[ALERT WARN] missed_night: 2026-12-05 had 2 games but no predictions '
            '(no run that night; PC off?) -> that slate is lost, nothing to re-run') in text
    assert run_alerts.night_status(SLATE) == ('DEGRADED', 0, 1)


def test_one_game_is_singular(base, db, alerts_dir):
    _predicted(base, '2026-12-04')
    _played(db, '2026-12-05', '0022600303')
    report_missed_nights(SLATE, base_dir=base, db_path=db)
    assert '2026-12-05 had 1 game but' in _alerts(alerts_dir)


def test_dry_run_writes_no_alert(base, db, alerts_dir, capsys):
    _predicted(base, '2026-12-04')
    _played(db, '2026-12-05', '0022600303')
    assert report_missed_nights(SLATE, base_dir=base, db_path=db, dry_run=True) == [('2026-12-05', 1)]
    assert '[MISSED] (dry run) 2026-12-05 had 1 game' in capsys.readouterr().out
    assert _alerts(alerts_dir) == ''


def test_nothing_missed_prints_one_line(base, db, alerts_dir, capsys):
    _predicted(base, *[f'2026-11-{d}' for d in range(29, 31)],
               *[f'2026-12-0{d}' for d in range(1, 6)])
    assert report_missed_nights(SLATE, base_dir=base, db_path=db) == []
    assert '[MISSED] No missed game nights in the 7 days before 2026-12-06.' in capsys.readouterr().out
    assert _alerts(alerts_dir) == ''


def test_missing_database_is_safe_and_not_created(base, tmp_path):
    missing = str(tmp_path / 'nope' / 'nba_data.db')
    assert games_on('2026-12-05', missing) == 0
    assert not os.path.exists(missing)
    assert find_missed_nights(SLATE, base_dir=base, db_path=missing)[0] == []


def test_database_is_not_changed(base, db):
    _played(db, '2026-12-05', '0022600303')

    def state():
        with open(db, 'rb') as f:
            return os.path.getmtime(db), f.read()

    before = state()
    find_missed_nights(SLATE, base_dir=base, db_path=db)
    assert state() == before


# ── run_pipeline.sh: where the check runs, and a crash is only a WARN ──

STUB = r"""#!/bin/bash
echo "$*" >> "$STUB_CALLS"
case "$1 $2" in
  "-m utils.slate_date"|"-m utils.run_alerts") exec "$REAL_PY" "$@" ;;
  "-m utils.missed_nights") exit "${RC_MISSED:-0}" ;;
esac
exit 0
"""

bash_only = pytest.mark.skipif(sys.platform.startswith('win'), reason='needs bash (run in WSL)')


def _run_pipeline(tmp_path, **rc):
    bin_dir = tmp_path / 'bin'
    bin_dir.mkdir(exist_ok=True)
    for name, body in (('python3', STUB), ('sqlite3', '#!/bin/bash\nexit 0\n')):
        p = bin_dir / name
        p.write_text(body, encoding='utf-8', newline='\n')
        p.chmod(p.stat().st_mode | stat.S_IEXEC)
    calls = tmp_path / 'calls.txt'
    env = dict(os.environ, PATH=f"{bin_dir}:{os.environ.get('PATH', '')}", REAL_PY=sys.executable,
               STUB_CALLS=str(calls), PIPELINE_LOG_ROOT=str(tmp_path / 'logs'),
               PIPELINE_ALERTS_DIR=str(tmp_path / 'scheduled'), PIPELINE_NOTIFY='0',
               **{k: str(v) for k, v in rc.items()})
    r = subprocess.run(['bash', os.path.join(MODEL_DIR, 'scripts', 'run_pipeline.sh')],
                       env=env, capture_output=True, text=True, timeout=120)
    return r, (calls.read_text() if calls.exists() else '').splitlines()


def _index(calls, module):
    return next(i for i, c in enumerate(calls) if c.startswith(f'-m {module}'))


@bash_only
def test_pipeline_runs_check_after_grading_before_live(tmp_path):
    r, calls = _run_pipeline(tmp_path)
    assert r.returncode == 0, r.stdout + r.stderr
    assert _index(calls, 'etl.prepare_analyze') < _index(calls, 'utils.missed_nights') \
        < _index(calls, 'etl.live_ingestion')
    assert 'NIGHT STATUS: OK' in r.stdout


@bash_only
def test_pipeline_check_crash_is_warn_and_night_goes_on(tmp_path):
    r, calls = _run_pipeline(tmp_path, RC_MISSED=1)
    assert r.returncode == 0, r.stdout + r.stderr
    assert '[ALERT WARN] missed_nights: exited with code 1' in r.stdout
    assert any(c.startswith('-m etl.live_ingestion') for c in calls)
    assert 'NIGHT STATUS: DEGRADED (0 errors, 1 warning)' in r.stdout


# ── two chances a night: did an earlier run tonight already work? ──

def _local(slate, et_hour, et_min=0):
    """This machine's local 'YYYY-MM-DD HH:MM:SS' for a US-Eastern time on the slate day."""
    et = datetime.strptime(slate, '%Y-%m-%d').replace(hour=et_hour, minute=et_min,
                                                      tzinfo=ZoneInfo('America/New_York'))
    return et.astimezone().strftime('%Y-%m-%d %H:%M:%S')


def _night(alerts_dir, slate, *runs):
    """Write an alerts file. Each run: (start ET hour, alert lines, finish) where finish is
    None (did not finish) or (status, errors, warnings)."""
    alerts_dir.mkdir(parents=True, exist_ok=True)
    lines = []
    for hour, alerts, finish in runs:
        start = _local(slate, hour)
        lines.append(f"=== run started {start} ===")
        lines += [f"{start} {a}" for a in alerts]
        if finish:
            lines.append(f"=== run finished {start} status={finish[0]} errors={finish[1]} "
                         f"warnings={finish[2]} ===")
    (alerts_dir / f'alerts_{slate}.log').write_text('\n'.join(lines) + '\n', encoding='utf-8')


def test_summary_writes_finish_line(alerts_dir):
    run_alerts.start_run(SLATE)
    run_alerts.alert('WARN', 'missed_night', 'x', slate=SLATE)
    run_alerts.summarize(SLATE)
    assert '=== run finished ' in _alerts(alerts_dir)
    run = run_alerts.latest_run(SLATE)
    assert (run['status'], run['errors'], run['warnings']) == ('DEGRADED', 0, 1)
    assert run_alerts.night_status(SLATE) == ('DEGRADED', 0, 1)   # finish line is not an alert


def test_not_done_without_any_run(alerts_dir):
    assert run_alerts.done_tonight(SLATE) == (False, 'no run yet')


def test_not_done_when_run_did_not_finish(alerts_dir):
    _night(alerts_dir, SLATE, (12, [], None))                       # PC shut down mid-run
    done, why = run_alerts.done_tonight(SLATE)
    assert not done and 'did not finish' in why


def test_done_when_noon_run_finished_ok(alerts_dir):
    _night(alerts_dir, SLATE, (12, [], ('OK', 0, 0)))               # 18:00 CET = 12:00 ET
    done, why = run_alerts.done_tonight(SLATE)
    assert done, why


def test_done_with_harmless_warnings(alerts_dir):
    _night(alerts_dir, SLATE, (12, ['[ALERT WARN] missed_night: 2026-12-05 had 2 games ...',
                                    '[ALERT WARN] odds_api: 100 credits left (below 120)',
                                    '[ALERT WARN] monitoring: exited with code 2'],
                               ('DEGRADED', 0, 3)))
    assert run_alerts.done_tonight(SLATE)[0]


@pytest.mark.parametrize('finish', [('DEGRADED', 1, 0), ('FAILED', 1, 0), ('FAILED', 0, 0)])
def test_not_done_after_error_or_failed(alerts_dir, finish):
    _night(alerts_dir, SLATE, (12, ['[ALERT ERROR] cbs_injuries: down'], finish))
    assert not run_alerts.done_tonight(SLATE)[0]


def test_morning_catch_up_does_not_count(alerts_dir):
    _night(alerts_dir, SLATE, (8, [], ('OK', 0, 0)))                # like Dec 6, 14:03 CET
    done, why = run_alerts.done_tonight(SLATE)
    assert not done and 'too early' in why


@pytest.mark.parametrize('warn', [
    '[ALERT WARN] odds_api: no props for Boston Celtics @ Miami Heat: no event',
    '[ALERT WARN] espn: BOS @ MIA has no ESPN odds -> not simulated tonight',
    '[ALERT WARN] live_ingestion: 1 game(s) crashed in the worker -> no projections',
    '[ALERT WARN] live_ingestion: 1 ESPN game(s) matched no NBA team -> not simulated'])
def test_games_left_out_mean_run_again(alerts_dir, warn):
    _night(alerts_dir, SLATE, (12, [warn], ('DEGRADED', 0, 1)))
    done, why = run_alerts.done_tonight(SLATE)
    assert not done and 'without props or odds' in why


def test_only_the_latest_run_counts(alerts_dir):
    _night(alerts_dir, SLATE, (12, [], ('OK', 0, 0)), (14, [], None))
    assert not run_alerts.done_tonight(SLATE)[0]
    _night(alerts_dir, SLATE, (12, ['[ALERT ERROR] espn: down'], ('FAILED', 1, 0)),
           (15, [], ('OK', 0, 0)))
    assert run_alerts.done_tonight(SLATE)[0]


def test_redo_warning_texts_match_live_ingestion():
    with open(os.path.join(MODEL_DIR, 'etl', 'live_ingestion.py'), encoding='utf-8') as f:
        src = f.read()
    for text in run_alerts.REDO_WARNINGS:
        assert text in src, f"live_ingestion.py no longer says {text!r}; update REDO_WARNINGS"


def test_already_done_cli(alerts_dir, capsys):
    assert run_alerts.main(['--already-done']) == 1
    assert f'[RUN] {SLATE}: no run yet -> running now' in capsys.readouterr().out
    _night(alerts_dir, SLATE, (12, [], ('OK', 0, 0)))
    assert run_alerts.main(['--already-done']) == 0
    assert f'[SKIP] {SLATE}: an earlier run tonight already worked' in capsys.readouterr().out


def _tonight():
    from utils.slate_date import slate_date
    return slate_date()


@bash_only
def test_pipeline_second_start_skips_when_first_worked(tmp_path):
    slate = _tonight()
    _night(tmp_path / 'scheduled', slate, (12, [], ('OK', 0, 0)))
    r, calls = _run_pipeline(tmp_path, PIPELINE_SKIP_IF_DONE=1)
    assert r.returncode == 0, r.stdout + r.stderr
    assert f'[SKIP] {slate}' in r.stdout
    assert not any(c.startswith('-m etl.') for c in calls)
    assert 'NIGHT STATUS' not in r.stdout


@bash_only
def test_pipeline_second_start_runs_when_first_failed(tmp_path):
    slate = _tonight()
    _night(tmp_path / 'scheduled', slate, (12, ['[ALERT ERROR] espn: down'], ('FAILED', 1, 0)))
    r, calls = _run_pipeline(tmp_path, PIPELINE_SKIP_IF_DONE=1)
    assert r.returncode == 0, r.stdout + r.stderr
    assert f'[RUN] {slate}' in r.stdout
    assert any(c.startswith('-m etl.live_ingestion') for c in calls)
    assert 'NIGHT STATUS: OK' in r.stdout


@bash_only
def test_manual_run_ignores_earlier_run(tmp_path):
    slate = _tonight()
    _night(tmp_path / 'scheduled', slate, (12, [], ('OK', 0, 0)))
    r, calls = _run_pipeline(tmp_path)                             # no PIPELINE_SKIP_IF_DONE
    assert '[SKIP]' not in r.stdout
    assert any(c.startswith('-m etl.live_ingestion') for c in calls)
