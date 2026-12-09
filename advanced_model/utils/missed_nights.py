"""
utils/missed_nights.py
======================
R30 (Plans/R30_MISSED_NIGHTS_AUDIT.md): report game days that got no predictions.

The nightly task runs only while the PC is on. On Nov 27 and Dec 5, 2026 the PC was shut
down before 21:00, so those slates were never predicted, and nothing said so. A late
catch-up cannot save such a night: it runs the slate of the moment it starts.

Each nightly run calls this right after yesterday's grading (which fills the last 7 days
of box scores). It looks at the `days` slate dates before tonight:
  * last run = the latest of them with a live predictions file (a no-game night writes
               one too);
  * missed   = a later date with games in box_scores and no live predictions file.
Each missed date becomes one "[ALERT WARN] missed_night: ..." line, so the night ends
DEGRADED with a pop-up. The next run starts after tonight's file, so a date is reported
once. Read-only: nba_data.db is opened with mode=ro; only the alert lines are written.

CLI (scripts/run_pipeline.sh):
    python3 -m utils.missed_nights                              # tonight, 7 days back
    python3 -m utils.missed_nights --slate 2026-12-06 --dry-run  # print only, no alert
"""
import argparse
import os
import sqlite3
import sys
from datetime import datetime, timedelta
from urllib.request import pathname2url

MODEL_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if MODEL_DIR not in sys.path:
    sys.path.insert(0, MODEL_DIR)

from utils.prediction_paths import resolve_prediction_file

NBA_DB = os.path.join(MODEL_DIR, 'database', 'nba_data.db')
LOOKBACK_DAYS = 7
# game_id prefixes that are not a live slate: preseason (001) and All-Star (003)
SKIP_GAME_TYPES = ('001', '003')


def games_on(date: str, db_path: str = None) -> int:
    """Distinct games with box scores on `date`, preseason and All-Star left out.
    0 when the database does not exist (it is never created here)."""
    db = db_path or NBA_DB
    if not os.path.exists(db):
        return 0
    conn = sqlite3.connect(f"file:{pathname2url(os.path.abspath(db))}?mode=ro", uri=True)
    try:
        rows = conn.execute("SELECT DISTINCT game_id FROM box_scores WHERE game_date LIKE ?",
                            (f"{date}%",)).fetchall()
    finally:
        conn.close()
    return sum(1 for (gid,) in rows if not str(gid).startswith(SKIP_GAME_TYPES))


def has_predictions(date: str, base_dir: str = None) -> bool:
    """True when a live predictions file exists for `date` (valid or not: a no-game
    night's file still proves the run happened)."""
    return resolve_prediction_file(date, mode='live', base_dir=base_dir or MODEL_DIR,
                                   allow_legacy=True) is not None


def find_missed_nights(slate: str, days: int = LOOKBACK_DAYS, base_dir: str = None,
                       db_path: str = None):
    """Look at the `days` dates before `slate` (tonight is never counted).
    Returns (missed, unknown), oldest first, both limited to the dates after the last run:
      missed  = [(date, n_games)]: games were played, no predictions file;
      unknown = [date]: no predictions and no box scores (no games, or not fetched yet)."""
    end = datetime.strptime(slate, '%Y-%m-%d')
    window = [(end - timedelta(days=i)).strftime('%Y-%m-%d') for i in range(days, 0, -1)]
    ran = [d for d in window if has_predictions(d, base_dir)]
    gap = [d for d in window if d > ran[-1]] if ran else window
    missed, unknown = [], []
    for d in gap:
        n = games_on(d, db_path)
        if n:
            missed.append((d, n))
        else:
            unknown.append(d)
    return missed, unknown


def missed_message(date: str, n_games: int) -> str:
    games = f"{n_games} game{'s' if n_games != 1 else ''}"
    return (f"{date} had {games} but no predictions (no run that night; PC off?) "
            f"-> that slate is lost, nothing to re-run")


def report_missed_nights(slate: str = None, days: int = LOOKBACK_DAYS, base_dir: str = None,
                         db_path: str = None, dry_run: bool = False) -> list:
    """One WARN per missed night (only printed with dry_run). Returns the missed list."""
    from utils.slate_date import slate_date
    from utils.run_alerts import alert
    slate = slate or slate_date()
    missed, unknown = find_missed_nights(slate, days, base_dir, db_path)
    for d, n in missed:
        if dry_run:
            print(f"[MISSED] (dry run) {missed_message(d, n)}")
        else:
            alert('WARN', 'missed_night', missed_message(d, n), slate=slate)
    for d in unknown:
        print(f"[MISSED] {d}: no predictions and no box scores (no games, or box scores "
              f"not fetched) -> not alerted")
    if not missed:
        print(f"[MISSED] No missed game nights in the {days} days before {slate}.")
    return missed


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="R30: report game days that got no predictions.")
    p.add_argument('--slate', help="slate date YYYY-MM-DD (default: tonight, US-Eastern)")
    p.add_argument('--days', type=int, default=LOOKBACK_DAYS, help="days to look back (default 7)")
    p.add_argument('--dry-run', action='store_true', help="print only, write no alert")
    a = p.parse_args(argv)
    report_missed_nights(a.slate, a.days, dry_run=a.dry_run)
    return 0


if __name__ == '__main__':
    sys.exit(main())
