"""
etl/espn_rosters.py
===================
W8 (Plans/W8_ROSTERS_AUDIT.md): today's NBA rosters from ESPN, saved once a day.

database/rosters.csv was kept by hand (last edit 2026-10-22). A traded player stayed with
his old team in the simulation (Jalen Green, Phoenix -> New Orleans) and new players were
never simulated (Micah Peavy, OKC). The live run now reads ESPN's 30 rosters before the
simulations and saves them as database/cache/rosters/rosters_<slate>.csv.

Which file a run reads (resolve_roster_file, the same rule in every worker process):
    settings.ROSTER_SOURCE = 'espn' -> the newest saved day on or before the slate, at most
                                       ROSTER_MAX_AGE_DAYS old; else the hand-kept CSV
    settings.ROSTER_SOURCE = 'csv'  -> the hand-kept CSV (the ESPN file is still saved and
                                       its changes printed, for comparison)

Names are stored in our box-score spelling (the spelling of each player's most recent
games), so the minutes lookups find them.

CLI (dry run, writes only where --out points):
    python3 -m etl.espn_rosters --out /tmp/rosters
"""
import argparse
import os
import re
import sqlite3
import sys
import time
import unicodedata
from datetime import datetime, timedelta
from urllib.request import pathname2url

import pandas as pd

MODEL_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if MODEL_DIR not in sys.path:
    sys.path.insert(0, MODEL_DIR)

TEAMS_URL = 'https://site.api.espn.com/apis/site/v2/sports/basketball/nba/teams'
ROSTER_URL = 'https://site.api.espn.com/apis/site/v2/sports/basketball/nba/teams/{id}/roster'
ROSTER_DIR = os.path.join(MODEL_DIR, 'database', 'cache', 'rosters')
HAND_CSV = os.path.join(MODEL_DIR, 'database', 'rosters.csv')
NBA_DB = os.path.join(MODEL_DIR, 'database', 'nba_data.db')
MIN_PLAYERS_PER_TEAM = 12
COLUMNS = ['Team', 'Player', 'Position', 'ESPNName']
_FILE_RE = re.compile(r'^rosters_(\d{4}-\d{2}-\d{2})\.csv$')


# ── names ─────────────────────────────────────────────────────────

def name_key(name: str) -> str:
    """Comparison key: no accents, lower case, no dots/commas/apostrophes, no Jr./Sr./II-V.
    'Bobby Portis Jr.' == 'Bobby Portis', 'Ernest Udeh, Jr.' == 'Ernest Udeh Jr.'."""
    n = unicodedata.normalize('NFKD', name or '')
    n = ''.join(c for c in n if not unicodedata.combining(c)).lower()
    n = re.sub(r"[.,'’]", '', n)
    n = re.sub(r'\b(jr|sr|ii|iii|iv|v)\b', '', n)
    return re.sub(r'\s+', ' ', n).strip()


def season_spellings(db_path: str = None) -> dict:
    """{name_key: box-score name}. Where a player appears under two spellings (across
    seasons), the spelling of his most recent game wins. Read-only."""
    db = db_path or NBA_DB
    if not os.path.exists(db):
        return {}
    conn = sqlite3.connect(f"file:{pathname2url(os.path.abspath(db))}?mode=ro", uri=True)
    try:
        rows = conn.execute("SELECT player_name, MAX(game_date) FROM box_scores "
                            "WHERE player_name IS NOT NULL GROUP BY player_name").fetchall()
    finally:
        conn.close()
    best = {}
    for name, last in rows:
        k = name_key(name)
        if k and (k not in best or (last or '') > best[k][1]):
            best[k] = (name, last or '')
    return {k: v[0] for k, v in best.items()}


# ── ESPN ──────────────────────────────────────────────────────────

def _http_get(url: str, timeout: int = 15) -> dict:
    import requests
    last = None
    for attempt in range(2):          # one retry
        try:
            r = requests.get(url, timeout=timeout)
            r.raise_for_status()
            return r.json()
        except Exception as e:  # noqa: BLE001 - reported by the caller
            last = e
            if attempt == 0:
                time.sleep(2)
    raise last


def fetch_espn_rosters(get=_http_get) -> pd.DataFrame:
    """All ESPN rosters as rows (team, espn_name, position). Raises on any HTTP failure."""
    data = get(TEAMS_URL)
    teams = [t['team'] for t in data['sports'][0]['leagues'][0]['teams']]
    rows = []
    for t in teams:
        roster = get(ROSTER_URL.format(id=t['id']))
        for a in roster.get('athletes', []):
            name = (a.get('fullName') or a.get('displayName') or '').strip()
            if name:
                rows.append((t['displayName'], name, (a.get('position') or {}).get('abbreviation', '')))
    return pd.DataFrame(rows, columns=['team', 'espn_name', 'position'])


def check_rosters(df: pd.DataFrame, team_names) -> list:
    """Problems that make the fetch unusable (empty list = fine)."""
    team_names = set(team_names)
    problems = []
    got = set(df['team']) if len(df) else set()
    unknown = sorted(got - team_names)
    if unknown:
        problems.append(f"unknown team names {unknown}")
    missing = sorted(team_names - got)
    if missing:
        problems.append(f"{len(missing)} team(s) missing: {', '.join(missing)}")
    if len(df):
        sizes = df.groupby('team').size()
        small = sizes[sizes < MIN_PLAYERS_PER_TEAM]
        if len(small):
            problems.append("fewer than %d players: %s" % (
                MIN_PLAYERS_PER_TEAM, ', '.join(f"{t} ({n})" for t, n in small.items())))
    return problems


def to_snapshot(df: pd.DataFrame, spellings: dict) -> pd.DataFrame:
    """ESPN rows -> saved columns, names in box-score spelling where the player has played."""
    out = pd.DataFrame({
        'Team': df['team'],
        'Player': [spellings.get(name_key(n), n) for n in df['espn_name']],
        'Position': df['position'],
        'ESPNName': df['espn_name'],
    })
    return out.sort_values(['Team', 'Player']).reset_index(drop=True)


# ── saved days ────────────────────────────────────────────────────

def snapshot_path(day: str, out_dir: str = None) -> str:
    return os.path.join(out_dir or ROSTER_DIR, f'rosters_{day}.csv')


def saved_days(out_dir: str = None) -> list:
    folder = out_dir or ROSTER_DIR
    if not os.path.isdir(folder):
        return []
    return sorted(m.group(1) for m in map(_FILE_RE.match, os.listdir(folder)) if m)


def resolve_roster_file(slate: str, out_dir: str = None, hand_csv: str = None,
                        max_age_days: int = 7):
    """(path, kind, day): the newest saved ESPN day on or before `slate`, at most
    `max_age_days` old -> kind 'espn'; else the hand-kept CSV -> kind 'csv', day None."""
    oldest = (datetime.strptime(slate, '%Y-%m-%d') - timedelta(days=max_age_days)).strftime('%Y-%m-%d')
    days = [d for d in saved_days(out_dir) if oldest <= d <= slate]
    if days:
        return snapshot_path(days[-1], out_dir), 'espn', days[-1]
    return hand_csv or HAND_CSV, 'csv', None


def read_roster_file(path: str) -> pd.DataFrame:
    """Team/Player columns of a saved day or the hand CSV (column names any case)."""
    df = pd.read_csv(path)
    df.columns = [c.strip().lower() for c in df.columns]
    df['team'] = df['team'].astype(str).str.strip()
    df['player'] = df['player'].astype(str).str.strip()
    return df


def roster_changes(new: pd.DataFrame, old: pd.DataFrame) -> dict:
    """moved [(player, from, to)], added [(player, team)], removed [(player, team)],
    comparing players by name_key. Both frames have lower-case team/player columns."""
    new_t = {name_key(p): (p, t) for p, t in zip(new['player'], new['team'])}
    old_t = {name_key(p): (p, t) for p, t in zip(old['player'], old['team'])}
    moved = sorted((new_t[k][0], old_t[k][1], new_t[k][1]) for k in new_t.keys() & old_t.keys()
                   if new_t[k][1] != old_t[k][1])
    added = sorted((new_t[k][0], new_t[k][1]) for k in new_t.keys() - old_t.keys())
    removed = sorted((old_t[k][0], old_t[k][1]) for k in old_t.keys() - new_t.keys())
    return {'moved': moved, 'added': added, 'removed': removed}


def _write_atomic(df: pd.DataFrame, path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + '.tmp'
    df.to_csv(tmp, index=False, columns=COLUMNS)
    os.replace(tmp, path)


def refresh_rosters(slate: str, team_names, db_path: str = None, out_dir: str = None,
                    hand_csv: str = None, fetch=fetch_espn_rosters) -> dict:
    """Fetch, check and save today's ESPN rosters. Never raises.
    Returns {'ok', 'error', 'path', 'teams', 'players', 'no_games', 'changes', 'compared_to'}."""
    res = {'ok': False, 'error': None, 'path': None, 'teams': 0, 'players': 0,
           'no_games': [], 'changes': None, 'compared_to': None}
    try:
        raw = fetch()
    except Exception as e:  # noqa: BLE001
        res['error'] = f"ESPN request failed: {e}"
        return res
    problems = check_rosters(raw, team_names)
    if problems:
        res['error'] = 'ESPN rosters look wrong: ' + '; '.join(problems)
        return res
    spellings = season_spellings(db_path)
    snap = to_snapshot(raw, spellings)
    res['no_games'] = sorted(p for p in snap['Player'] if name_key(p) not in spellings)

    earlier = [d for d in saved_days(out_dir) if d < slate]
    prev_path = snapshot_path(earlier[-1], out_dir) if earlier else (hand_csv or HAND_CSV)
    if os.path.exists(prev_path):
        try:
            res['changes'] = roster_changes(snap.rename(columns=str.lower), read_roster_file(prev_path))
            res['compared_to'] = earlier[-1] if earlier else os.path.basename(prev_path)
        except Exception as e:  # noqa: BLE001 - the comparison is information only
            print(f"[ROSTER] could not compare with {prev_path}: {e}")

    path = snapshot_path(slate, out_dir)
    try:
        _write_atomic(snap, path)
    except OSError as e:
        res['error'] = f"could not save {path}: {e}"
        return res
    res.update(ok=True, path=path, teams=snap['Team'].nunique(), players=len(snap))
    return res


def _short(team: str) -> str:
    return team.split()[-1]


def print_refresh(res: dict, slate: str) -> None:
    if not res['ok']:
        print(f"[ROSTER] ESPN rosters for {slate} not saved: {res['error']}")
        return
    print(f"[ROSTER] ESPN rosters for {slate}: {res['teams']} teams, {res['players']} players "
          f"({len(res['no_games'])} without an NBA game yet) -> {res['path']}")
    ch = res['changes']
    if ch is None:
        return
    print(f"[ROSTER] changes vs {res['compared_to']}: {len(ch['moved'])} moved, "
          f"{len(ch['added'])} added, {len(ch['removed'])} removed")
    for p, a, b in ch['moved']:
        print(f"[ROSTER]   moved: {p}: {a} -> {b}")
    if ch['added']:
        print("[ROSTER]   added: " + ', '.join(f"{p} ({_short(t)})" for p, t in ch['added']))
    if ch['removed']:
        print("[ROSTER]   removed: " + ', '.join(f"{p} ({_short(t)})" for p, t in ch['removed']))


def prepare_rosters(slate: str, team_names, source: str, db_path: str = None,
                    out_dir: str = None, hand_csv: str = None, max_age_days: int = 7,
                    fetch=fetch_espn_rosters) -> tuple:
    """Live run, main process, before the simulations. Saves today's ESPN rosters and
    prints the changes. Returns (path, kind, day) the simulations will read.
    source 'espn': a failed fetch is a WARN naming the file used instead.
    source 'csv' : the hand CSV is used; a failed fetch is an info line only."""
    from utils.run_alerts import alert
    res = refresh_rosters(slate, team_names, db_path=db_path, out_dir=out_dir,
                          hand_csv=hand_csv, fetch=fetch)
    print_refresh(res, slate)
    if source != 'espn':
        print(f"[ROSTER] simulations read the hand-kept rosters.csv (ROSTER_SOURCE={source})")
        return hand_csv or HAND_CSV, 'csv', None
    path, kind, day = resolve_roster_file(slate, out_dir=out_dir, hand_csv=hand_csv,
                                          max_age_days=max_age_days)
    if not res['ok']:
        if kind == 'espn':
            age = (datetime.strptime(slate, '%Y-%m-%d') - datetime.strptime(day, '%Y-%m-%d')).days
            alert('WARN', 'rosters', f"{res['error']} -> using the ESPN rosters saved on {day} "
                                     f"({age} day{'s' if age != 1 else ''} old)")
        else:
            alert('WARN', 'rosters', f"{res['error']} -> no ESPN rosters saved in the last "
                                     f"{max_age_days} days; using the hand-kept rosters.csv")
    print(f"[ROSTER] simulations read {os.path.basename(path)}")
    return path, kind, day


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="W8: fetch ESPN rosters (dry run into --out).")
    p.add_argument('--out', required=True, help="folder for the rosters_<date>.csv file")
    p.add_argument('--slate', help="date for the file name (default: today, US-Eastern)")
    a = p.parse_args(argv)
    from utils.slate_date import slate_date
    from etl.live_ingestion import TEAM_ID_TO_NAME
    slate = a.slate or slate_date()
    res = refresh_rosters(slate, TEAM_ID_TO_NAME.values(), out_dir=a.out)
    print_refresh(res, slate)
    return 0 if res['ok'] else 1


if __name__ == '__main__':
    sys.exit(main())
