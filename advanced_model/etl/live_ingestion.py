import sys
import os
import io
import contextlib
from concurrent.futures import ProcessPoolExecutor, as_completed
import sqlite3
import time
import unicodedata
import pandas as pd
from datetime import datetime, timedelta
from typing import List

# Capture exact script start time at process launch
SCRIPT_START_TIME = datetime.now()

# Ensure the parent directory is in the path
MODEL_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(MODEL_DIR)

from utils.slate_date import to_eastern


def get_effective_date(dt: datetime = None) -> datetime:
    """
    Slate datetime of a run = the run time in US-Eastern time (America/New_York).

    2026-11-06 (CRITICAL_BUGS_FOUND_06.11, handoff "Prevention"): this used to be
    *local time - 2.5 h*, while the games themselves come from ESPN for the
    US-Eastern date (espn_odds.fetch_espn_odds). From Europe the two rules
    disagree, which mislabelled slates by a day. Both now use utils.slate_date,
    so the label always matches the games that were simulated.
    A naive `dt` is taken as this machine's local time.
    """
    return to_eastern(dt or SCRIPT_START_TIME)

CURRENT_GAME_DATE = get_effective_date().strftime('%Y-%m-%d')

from nba_api.live.nba.endpoints import scoreboard
from simulator.matrix_builder import get_player_stats_matrix, get_team_pace, get_team_efficiency, get_team_rebound_efficiency, get_player_historical_hit_rates
from simulator.markov_engine import MarkovSimulator
from etl.injury_scraper import get_injured_players, is_player_injured
from simulator.synergy_tracker import compute_matchup_multiplier

from etl.espn_odds import fetch_espn_odds, match_espn_odds_to_game
from etl.odds_fetcher import fetch_player_props, fetch_event_ids, match_event_id_to_game, get_credits_remaining
from utils.run_alerts import alert
from config.settings import (
    CATEGORY_PRIORS, get_prior, PROJECTION_TIERS, is_allowed,
    MAX_PROP_CONFIDENCE, B2B_SHOOTING_PENALTY, B2B_TOV_BOOST,
    CONFIDENCE_PRIOR_STRENGTH, BLOWOUT_SPREAD_THRESHOLD
)
import config.settings as settings  # Step 2 switches are read at call time
from utils import adjustments
from utils.bias import get_tiered_bias
from simulator.parlay_builder import (
    build_parlays, format_parlay_output, EDGE_THRESHOLDS,
    compute_spread_edge, compute_total_edge, compute_prop_edge
)
from simulator.markov_engine import compute_posterior_confidence
from etl.bet_tracker import ingest_shadow_picks
from ml.shadow_logger import log_ml_shadow_pick  # P1-3: ML shadow pipeline

DB_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'database', 'nba_data.db')

def get_connection():
    return sqlite3.connect(DB_PATH)

BET_TRACKER_DB = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'database', 'bet_tracker.db')

def log_live_projection(player: str, category: str, projected_value: float, bookmaker_line: float,
                        over_odds: float = 1.91, under_odds: float = 1.91, game_date: str = None,
                        matchup: str = None):
    """
    Log today's live projection to bet_tracker.db/projection_outcomes for Step 3.4 bias verification.
    actual_value and model_bias are set to 0.0 as placeholders — game not yet resolved.
    source_mode='live_pending' distinguishes these from retroactive resolved picks.

    W1 (Plans/W1_RERUN_AUDIT.md): a re-run of the slate flags the earlier run's row for the
    same (player, category) — and, for TOTAL rows, the same matchup — as superseded first.
    """
    if not game_date:
        game_date = CURRENT_GAME_DATE
    try:
        conn = sqlite3.connect(BET_TRACKER_DB, timeout=30)
        try:
            from utils.rerun import candidate_key, supersede_keys
            supersede_keys(conn, 'projection_outcomes', game_date,
                           [candidate_key(player, category, matchup)], category_col='category',
                           extra_where="AND source_mode = 'live_pending'")
            conn.execute("""
                INSERT OR IGNORE INTO projection_outcomes
                    (game_date, player, category, projected_value, bookmaker_line,
                     actual_value, model_bias, source_mode, source_file, matchup)
                VALUES (?, ?, ?, ?, ?, 0.0, 0.0, 'live_pending', ?, ?)
            """, (game_date, player, category, round(projected_value, 2),
                  bookmaker_line, f"predicts_{game_date}.txt", matchup))
        except sqlite3.OperationalError:
            # W1 columns missing (old schema): log as before rather than lose the row
            conn.rollback()
            conn.execute("""
                INSERT OR IGNORE INTO projection_outcomes
                    (game_date, player, category, projected_value, bookmaker_line,
                     actual_value, model_bias, source_mode, source_file)
                VALUES (?, ?, ?, ?, ?, 0.0, 0.0, 'live_pending', ?)
            """, (game_date, player, category, round(projected_value, 2),
                  bookmaker_line, f"predicts_{game_date}.txt"))
        conn.commit()
        conn.close()
    except Exception:
        pass  # Non-critical — don't crash the scraper over logging


def ensure_rerun_schema():
    """W1: add the superseded / matchup columns once, in the parent process, before the
    worker pool writes projections in parallel. Never fatal."""
    try:
        from database.bet_tracker_schema import ensure_rerun_columns
        conn = sqlite3.connect(BET_TRACKER_DB, timeout=30)
        added = ensure_rerun_columns(conn)
        conn.commit()
        conn.close()
        if added:
            print(f"[+] W1 schema: added {', '.join(added)}")
    except Exception as e:
        print(f"[-] W1 schema check failed (re-runs may duplicate rows): {e}")

def get_latest_season(conn) -> str:
    '''Auto-detect the latest season available in the database.'''
    try:
        c = conn.cursor()
        c.execute("SELECT MAX(season) FROM box_scores")
        row = c.fetchone()
        if row and row[0]:
            return row[0]
    except:
        pass
    return '2025-26'  # fallback

# Regular season start dates per season — used to exclude preseason games from baselines.
# Preseason games use irregular rotations and limited starters minutes, which would skew
# usage weights, pace, and shooting% baselines if included.
REGULAR_SEASON_STARTS = {
    '2026-27': '2026-10-20',
    '2025-26': '2025-10-22',
    '2024-25': '2024-10-22',
    '2023-24': '2023-10-24',
    '2022-23': '2022-10-18',
    '2021-22': '2021-10-19',
    '2020-21': '2020-12-22',
    '2019-20': '2019-10-22',
}

def get_season_start(season: str) -> str:
    '''Return the regular season start date for a given season string.
    Falls back to October 1 of the start year if season not in map.'''
    if season in REGULAR_SEASON_STARTS:
        return REGULAR_SEASON_STARTS[season]
    # Generic fallback: use Oct 1 of the first year in "YYYY-YY" format
    try:
        year = int(season.split('-')[0])
        return f'{year}-10-01'
    except Exception:
        return '2000-01-01'

def get_latest_season_before(conn, current_season: str) -> str:
    '''Return the most recent season in the DB that is before current_season.
    Used as fallback baseline when current season has too few regular season games.'''
    try:
        c = conn.cursor()
        c.execute("SELECT MAX(season) FROM box_scores WHERE season < ?", (current_season,))
        row = c.fetchone()
        if row and row[0]:
            return row[0]
    except:
        pass
    return '2025-26'  # hard fallback

ROSTER_CSV = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'database', 'rosters.csv')

# NBA team_id → full team name mapping
TEAM_ID_TO_NAME = {
    1610612737: 'Atlanta Hawks', 1610612738: 'Boston Celtics',
    1610612751: 'Brooklyn Nets', 1610612766: 'Charlotte Hornets',
    1610612741: 'Chicago Bulls', 1610612739: 'Cleveland Cavaliers',
    1610612742: 'Dallas Mavericks', 1610612743: 'Denver Nuggets',
    1610612765: 'Detroit Pistons', 1610612744: 'Golden State Warriors',
    1610612745: 'Houston Rockets', 1610612754: 'Indiana Pacers',
    1610612746: 'LA Clippers', 1610612747: 'Los Angeles Lakers',
    1610612763: 'Memphis Grizzlies', 1610612748: 'Miami Heat',
    1610612749: 'Milwaukee Bucks', 1610612750: 'Minnesota Timberwolves',
    1610612740: 'New Orleans Pelicans', 1610612752: 'New York Knicks',
    1610612760: 'Oklahoma City Thunder', 1610612753: 'Orlando Magic',
    1610612755: 'Philadelphia 76ers', 1610612756: 'Phoenix Suns',
    1610612757: 'Portland Trail Blazers', 1610612758: 'Sacramento Kings',
    1610612759: 'San Antonio Spurs', 1610612761: 'Toronto Raptors',
    1610612762: 'Utah Jazz', 1610612764: 'Washington Wizards',
}

def normalize_name(name: str) -> str:
    '''Strip diacriticals and lowercase for robust matching.'''
    if not name: return ""
    nfkd = unicodedata.normalize('NFKD', name)
    return ''.join(c for c in nfkd if not unicodedata.combining(c)).strip().lower()

# Cache: maps normalized_name -> db_name (built once per run)
_DB_NAME_MAP = {}

def _build_db_name_map():
    '''Build a lookup of normalize_name(db_name) -> db_name for all players in the DB.'''
    global _DB_NAME_MAP
    if _DB_NAME_MAP:
        return  # already built
    try:
        conn = get_connection()
        c = conn.cursor()
        c.execute("SELECT DISTINCT player_name FROM box_scores")
        for (name,) in c.fetchall():
            _DB_NAME_MAP[normalize_name(name)] = name
        conn.close()
    except Exception as e:
        print(f"    [!] Error building DB name map: {e}")


def csv_name_to_db_name(csv_name: str) -> str:
    '''Convert a CSV roster name to the matching DB name, handling diacriticals.'''
    _build_db_name_map()
    normalized = normalize_name(csv_name)
    return _DB_NAME_MAP.get(normalized, csv_name)  # fallback to CSV name if no match


def roster_file():
    '''
    W8: (path, kind) of the roster the simulations read tonight.
    ROSTER_SOURCE 'espn' -> newest saved ESPN day (database/cache/rosters/) on or before the
    slate, at most ROSTER_MAX_AGE_DAYS old, kind 'espn'; otherwise the hand-kept
    rosters.csv, kind 'csv'. Same rule in every worker process (read from disk).
    '''
    if getattr(settings, 'ROSTER_SOURCE', 'csv') == 'espn':
        from etl.espn_rosters import resolve_roster_file
        path, kind, _ = resolve_roster_file(CURRENT_GAME_DATE, hand_csv=ROSTER_CSV,
                                            max_age_days=getattr(settings, 'ROSTER_MAX_AGE_DAYS', 7))
        return path, kind
    return ROSTER_CSV, 'csv'


def get_active_roster(team_id: int) -> set:
    '''
    Reads the active roster: the hand-kept rosters.csv or, with ROSTER_SOURCE 'espn', the
    saved ESPN rosters (W8, roster_file()).
    CSV format: Team, Player, Position
    Maps numeric team_id to team name for lookup.
    Returns DB-formatted names (with diacriticals) for downstream matching.
    '''
    path, kind = roster_file()
    if not os.path.isfile(path):
        print(f"[-] Roster file not found: {path}")
        print(f"    Please create database/rosters.csv with columns: Team,Player,Position")
        return set()

    team_name = TEAM_ID_TO_NAME.get(team_id)
    if not team_name:
        print(f"[-] Unknown team_id: {team_id}")
        return set()

    try:
        df = pd.read_csv(path)
        df.columns = [c.strip().lower() for c in df.columns]

        if 'team' not in df.columns or 'player' not in df.columns:
            print(f"[-] {os.path.basename(path)} must have 'Team' and 'Player' columns.")
            print(f"    Found columns: {list(df.columns)}")
            return set()

        team_df = df[df['team'].str.strip() == team_name]
        csv_names = team_df['player'].dropna().str.strip().tolist()
        if kind == 'espn':
            return set(csv_names)   # saved in box-score spelling already (etl/espn_rosters.py)
        # Convert CSV names to DB names (handles diacriticals)
        db_names = set(csv_name_to_db_name(n) for n in csv_names)
        return db_names
    except Exception as e:
        print(f"[-] Error reading roster file {path} for team {team_id} ({team_name}): {e}")
        return set()


def get_expected_lineup(team_id: int, conn, injured_normalized: dict = None) -> List[str]:
    '''
    Retrieves the projected starting 5 + 6th man by calculating the players
    with the highest average minutes played for the team this season in the DB,
    filtered by the actual current active roster to handle trades properly.
    Uses fuzzy name matching for injuries to handle Jr./III suffix mismatches.
    '''
    if injured_normalized is None:
        injured_normalized = {}
        
    active_roster = get_active_roster(team_id)
    if not active_roster:
        print(f"[-] Could not get active roster for team {team_id}")
        return []
        
    healthy_roster = [
        p for p in active_roster
        if not is_player_injured(p, injured_normalized)
    ]
    if not healthy_roster:
        return []

    # Get the average minutes for these healthy players across their most recent games.
    # Exclude preseason games (irregular rotations/limited minutes skew baselines).
    # If current season has < 5 regular season games, fall back to previous season for baselines.
    latest_season = get_latest_season(conn)
    season_start = get_season_start(latest_season)
    placeholders = ','.join(['?'] * len(healthy_roster))

    reg_season_count = conn.execute(
        "SELECT COUNT(DISTINCT game_id) FROM box_scores WHERE season = ? AND game_date >= ?",
        (latest_season, season_start)
    ).fetchone()[0]

    if reg_season_count >= 5:
        # Enough regular season data — use current season, exclude preseason
        query = f"""SELECT player_name, minutes FROM box_scores
                    WHERE player_name IN ({placeholders})
                    AND season = ? AND game_date >= ?"""
        df = pd.read_sql_query(query, conn, params=healthy_roster + [latest_season, season_start])
    else:
        # Early season fallback: use previous season data for baselines
        prev_season = get_latest_season_before(conn, latest_season)
        query = f"""SELECT player_name, minutes FROM box_scores
                    WHERE player_name IN ({placeholders}) AND season = ?"""
        df = pd.read_sql_query(query, conn, params=healthy_roster + [prev_season])
    
    def parse_minutes(m):
        if pd.isna(m): return 0.0
        if isinstance(m, str) and ':' in m:
            parts = m.split(':')
            return float(parts[0]) + float(parts[1])/60.0
        try:
            return float(m)
        except:
            return 0.0

    if df.empty:
        return healthy_roster[:10]

    df['min_float'] = df['minutes'].apply(parse_minutes)
    
    avg_mins = df.groupby('player_name')['min_float'].mean().sort_values(ascending=False)
    
    sorted_players = avg_mins.index.tolist()
    
    # Some players might have 0 games this season if they are returning from long injury
    # Ensure they are added at the end
    missing = set(healthy_roster) - set(sorted_players)
    sorted_players.extend(list(missing))
    
    return sorted_players[:10]


def get_actual_lineup_from_boxscores(team_id: int, target_date: str, conn) -> List[str]:
    """
    For historical dates: return the players who actually logged minutes for a
    team on the given date, sorted by minutes played (desc).
    This avoids today's roster/injury guessing for past games.
    target_date: 'YYYY-MM-DD'
    """
    query = '''
        SELECT bs.player_name, bs.minutes
        FROM box_scores bs
        JOIN games g ON bs.game_id = g.game_id
        WHERE bs.team_id = ?
          AND g.game_date LIKE ?
          AND bs.minutes IS NOT NULL
          AND bs.minutes != '0:00'
          AND bs.minutes != '0'
    '''
    df = pd.read_sql_query(query, conn, params=(team_id, f"{target_date}%"))

    if df.empty:
        return []

    def parse_minutes(m):
        if pd.isna(m): return 0.0
        if isinstance(m, str) and ':' in m:
            parts = m.split(':')
            return float(parts[0]) + float(parts[1]) / 60.0
        try:
            return float(m)
        except:
            return 0.0

    df['min_float'] = df['minutes'].apply(parse_minutes)
    df = df[df['min_float'] >= 5.0]  # ignore garbage time DNPs / <5min
    df = df.sort_values('min_float', ascending=False)
    return df['player_name'].tolist()[:10]



def season_of(date_str: str) -> str:
    '''NBA season label for a YYYY-MM-DD date: Sep-Dec -> "YYYY-YY+1", Jan-Aug -> "YYYY-1-YY".'''
    y, m = int(date_str[:4]), int(date_str[5:7])
    start = y if m >= 9 else y - 1
    return f"{start}-{(start + 1) % 100:02d}"


def evaluate_returning_player(player_name: str, team_id: int, conn, game_date: str = None):
    '''
    Step 2 (§5.1 of Plans/STEP2_IMPLEMENTATION_AUDIT.md) — date-aware return detection.

    Looks only at the team's games BEFORE game_date in the season of game_date
    (preseason excluded). Walking back from the most recent team game:
      s = consecutive games the player played (0-2), then
      k = consecutive games he missed (played = minutes > 0).
    A return is k >= 1 and s <= 2; return_game = s + 1. Requires >= min_prior_games
    played for this team this season before the absence (else new arrival / early
    season -> None). baseline_min = mean minutes over his last <= 10 played games
    before the absence.

    Returns None or {'games_missed': k, 'return_game': 1..3, 'baseline_min': float}.
    '''
    game_date = (game_date or CURRENT_GAME_DATE)[:10]
    season = season_of(game_date)
    params = adjustments.load_params() or {}
    ret = params.get('returning', {})
    min_prior = int(ret.get('min_prior_games', 5))
    n_base = int(ret.get('baseline_games', 10))
    max_return_game = max(ret.get('return_games', [1, 2, 3]))

    team_games = conn.execute('''
        SELECT game_id, MIN(substr(game_date, 1, 10)) AS d
        FROM box_scores
        WHERE team_id = ? AND season = ? AND substr(game_date, 1, 10) < ?
          AND substr(game_id, 1, 3) <> '001'
        GROUP BY game_id
        ORDER BY d DESC, game_id DESC
    ''', (team_id, season, game_date)).fetchall()
    if not team_games:
        return None
    played = dict(conn.execute('''
        SELECT game_id, CAST(minutes AS REAL)
        FROM box_scores
        WHERE player_name = ? AND team_id = ? AND season = ? AND substr(game_date, 1, 10) < ?
          AND CAST(minutes AS REAL) > 0
    ''', (player_name, team_id, season, game_date)).fetchall())

    gids = [g[0] for g in team_games]
    i, s = 0, 0
    while i < len(gids) and gids[i] in played:
        s += 1
        i += 1
    if s >= max_return_game:
        return None
    k = 0
    while i < len(gids) and gids[i] not in played:
        k += 1
        i += 1
    if k == 0:
        return None
    prior = [played[g] for g in gids[i:] if g in played]   # most recent first
    if len(prior) < min_prior:
        return None
    base = prior[:n_base]
    return {'games_missed': k, 'return_game': s + 1, 'baseline_min': float(sum(base) / len(base))}


def legacy_returning_class(player_name: str, team_id: int, conn, game_date: str = None) -> str:
    '''
    Pre-Step-2 classification (STEP2_PROFILE=legacy), made date-aware: consecutive
    missed games counted back from the team's last 15 games BEFORE game_date.
    Returns RETURNING_EXTENDED (>=10), RETURNING_MODERATE (>=5), RETURNING_MINOR or None.
    '''
    game_date = (game_date or CURRENT_GAME_DATE)[:10]
    team_query = '''
        SELECT game_id, game_date
        FROM box_scores
        WHERE team_id = ? AND season = ? AND substr(game_date, 1, 10) < ?
        GROUP BY game_id
        ORDER BY game_date DESC
        LIMIT 15
    '''
    team_games = pd.read_sql_query(team_query, conn, params=(team_id, season_of(game_date), game_date))
    if team_games.empty:
        return None

    # Get player's games in the same period
    player_query = '''
        SELECT game_id
        FROM box_scores
        WHERE player_name = ? AND minutes IS NOT NULL AND minutes != '0:00'
    '''
    player_games = pd.read_sql_query(player_query, conn, params=(player_name,))
    played_game_ids = set(player_games['game_id'])

    # Count consecutive misses from most recent game backwards
    missed_consecutive = 0
    for gid in team_games['game_id']:
        if gid not in played_game_ids:
            missed_consecutive += 1
        else:
            break

    if missed_consecutive == 0:
        return None

    if missed_consecutive >= 10:
        return 'RETURNING_EXTENDED'
    elif missed_consecutive >= 5:
        return 'RETURNING_MODERATE'
    else:
        return 'RETURNING_MINOR'


def apply_returning_restrictions(matrix: dict, classification: str, is_b2b: bool = False, is_new_team: bool = False, is_surgical: bool = False) -> dict:
    '''
    Enforces hard minute ceilings and efficiency rust multipliers on returning players.
    Reduces the player's matrix statistical shares accordingly.
    '''
    if classification == 'RETURNING_EXTENDED':
        capped_mins = 18.0
        if is_surgical: capped_mins = min(capped_mins, 15.0)
        if is_b2b: capped_mins -= 3.0
        if is_new_team: capped_mins -= 3.0
        rust = 0.82
    elif classification == 'RETURNING_MODERATE':
        capped_mins = 24.0
        if is_b2b: capped_mins -= 3.0
        rust = 0.91
    elif classification == 'RETURNING_MINOR':
        capped_mins = 30.0
        rust = 0.97
    else:
        return matrix
        
    capped_mins = max(capped_mins, 5.0)
    season_mins = matrix.get('min_mean', 30.0)
    if season_mins <= 0: season_mins = capped_mins
    
    # Do not increase minutes if they normally play less than the cap
    actual_mins = min(capped_mins, season_mins)
    multiplier = (actual_mins / season_mins) * rust
    
    matrix['avg_fga'] *= multiplier
    matrix['avg_reb'] *= multiplier
    matrix['avg_ast'] *= multiplier
    matrix['avg_stl'] *= multiplier
    matrix['avg_blk'] *= multiplier
    matrix['avg_pts'] *= multiplier
    
    if is_new_team:
        matrix['avg_ast'] *= 0.88
        matrix['avg_fga'] *= 0.88
        
    matrix['minutes_restriction_flag'] = classification
    return matrix


# ── B2B Detection ────────────────────────────────────────────────

def is_back_to_back(team_id: int, conn, game_date: str = None) -> bool:
    '''
    True if the team played on the day before game_date (2nd night of a back-to-back).

    Step 2 fix: the old version compared 'YYYY-MM-DD' with the stored
    'YYYY-MM-DDT00:00:00' (never matched) and used the local clock (wrong in
    backtests). game_date = the slate date (live) or the backtest target date.
    If the DB has no box scores at all for the previous day (fetch missed), the
    status is unknown: a warning is printed and False is returned.
    '''
    game_date = (game_date or CURRENT_GAME_DATE)[:10]
    prev_day = (datetime.strptime(game_date, '%Y-%m-%d') - timedelta(days=1)).strftime('%Y-%m-%d')
    cur = conn.cursor()
    cur.execute(
        "SELECT COUNT(*) FROM box_scores WHERE team_id = ? AND substr(game_date, 1, 10) = ? "
        "AND substr(game_id, 1, 3) <> '001'",
        (team_id, prev_day))
    if cur.fetchone()[0] > 0:
        return True
    cur.execute("SELECT COUNT(*) FROM box_scores WHERE substr(game_date, 1, 10) = ?", (prev_day,))
    if cur.fetchone()[0] == 0:
        cur.execute("SELECT COUNT(*) FROM games WHERE substr(game_date, 1, 10) = ?", (prev_day,))
        if cur.fetchone()[0] > 0:
            print(f"  [B2B] no box scores for {prev_day} — back-to-back status unknown, assuming not B2B")
    return False


def adjust_player_matrix(matrix: dict, player_name: str, team_id: int, conn,
                         game_date: str, is_b2b: bool) -> dict:
    '''
    Step 2: returning-player and back-to-back adjustments for one player's matrix,
    shared by the live and backtest paths. Profile switches (config.settings):
      RETURNING_MODEL 'fitted' -> utils.adjustments table | 'legacy' -> 18/24/30 caps
      B2B_MODEL       'fitted' -> utils.adjustments effects | 'off' -> nothing
    Legacy returning uses is_b2b=False: before Step 2 B2B detection never fired.
    '''
    if settings.RETURNING_MODEL == 'fitted':
        info = evaluate_returning_player(player_name, team_id, conn, game_date)
        if info:
            if adjustments.load_params() is None:
                print(f"  [!] adjustment params missing ({settings.ADJUSTMENT_PARAMS_PATH}) — "
                      f"no returning adjustment for {player_name}")
            else:
                matrix = adjustments.apply_return_adjustment(matrix, info)
                ri = matrix.get('return_info', {})
                print(f"  ⚠️  [RETURNING] {player_name}: missed {info['games_missed']}, return game "
                      f"{info['return_game']}, expected {ri.get('expected_min', 0):.1f} min "
                      f"(pre-absence {info['baseline_min']:.1f})")
    else:
        ret_class = legacy_returning_class(player_name, team_id, conn, game_date)
        if ret_class:
            matrix = apply_returning_restrictions(matrix, classification=ret_class, is_b2b=False)
            print(f"  ⚠️  [MINUTES RESTRICTION] {player_name} classified as {ret_class}.")
    if is_b2b and settings.B2B_MODEL == 'fitted':
        matrix = adjustments.apply_b2b_adjustment(matrix)
    return matrix


def apply_b2b_fatigue(player_matrix: dict) -> dict:
    '''LEGACY, UNUSED since Step 2 (constants not supported by data). Kept for reference.'''
    player_matrix['fg2_pct'] *= B2B_SHOOTING_PENALTY
    player_matrix['fg3_pct'] *= B2B_SHOOTING_PENALTY
    player_matrix['tov_rate'] *= B2B_TOV_BOOST
    return player_matrix


# ── Dynamic Injury Matrix ──────────────────────────────────────────
def get_team_player_roles(team_id: int, conn, before_date: str = None) -> dict:
    from simulator.context_builder import form_games_sql
    gf = form_games_sql()   # W7: competitive games only (switch, default off)
    # Step 2 leak fix: with before_date (backtest), only games before it, in its season.
    if before_date:
        query = f'''
        SELECT player_name, pts, fga, minutes
        FROM box_scores
        WHERE team_id = ? AND minutes IS NOT NULL AND minutes != '0:00'
        AND season = ?
        AND game_id IN (
            SELECT DISTINCT game_id FROM box_scores WHERE team_id = ? AND game_date < ?{gf}
            ORDER BY game_date DESC LIMIT 15
        )
        '''
        df = pd.read_sql_query(query, conn, params=(team_id, season_of(before_date), team_id, before_date[:10]))
    else:
        query = f'''
        SELECT player_name, pts, fga, minutes
        FROM box_scores
        WHERE team_id = ? AND minutes IS NOT NULL AND minutes != '0:00'
        AND season = (SELECT MAX(season) FROM box_scores)
        AND game_id IN (
            SELECT DISTINCT game_id FROM box_scores WHERE team_id = ?{gf}
            ORDER BY game_date DESC LIMIT 15
        )
        '''
        df = pd.read_sql_query(query, conn, params=(team_id, team_id))
    if df.empty: return {}
    
    def parse_minutes(m):
        if pd.isna(m): return 0.0
        if isinstance(m, str) and ':' in m:
            parts = m.split(':')
            return float(parts[0]) + float(parts[1])/60.0
        try: return float(m)
        except: return 0.0
        
    df['min_float'] = df['minutes'].apply(parse_minutes)
    
    roles = {}
    for player, group in df.groupby('player_name'):
        avg_pts = group['pts'].mean()
        avg_fga = group['fga'].mean()
        min_mean = group['min_float'].mean()
        roles[player] = {'avg_pts': avg_pts, 'avg_fga': avg_fga, 'min_mean': min_mean, 'games': len(group)}
        
    return roles


_ENGINE_PENALTIES_CACHE = {'mtime': None, 'params': None}


def _engine_penalties():
    '''T2b fitted shooting penalties (config/engine_penalties.json), or None if missing.'''
    path = os.path.join(MODEL_DIR, 'config', 'engine_penalties.json')
    try:
        mtime = os.path.getmtime(path)
    except OSError:
        return None
    if _ENGINE_PENALTIES_CACHE['mtime'] != mtime:
        try:
            import json as _json
            with open(path, encoding='utf-8') as f:
                _ENGINE_PENALTIES_CACHE['params'] = _json.load(f)
        except (OSError, ValueError):
            _ENGINE_PENALTIES_CACHE['params'] = None
        _ENGINE_PENALTIES_CACHE['mtime'] = mtime
    return _ENGINE_PENALTIES_CACHE['params']


def missing_player_filter(candidates: list, team_id: int, team_tricode: str,
                          injured_normalized: dict) -> list:
    '''
    R35 (switch INJURY_MATRIX_FILTER, live runs only). The old missing list holds every
    player with 4+ of the team's last 15 games who is not in tonight's lineup, so traded,
    waived and healthy bench players count like injured ones. With the switch 'on' a
    player stays on the list only if he is on tonight's roster (the file the lineup uses)
    and on tonight's injury list (the list that keeps him out of the lineup).
    Prints the players the filter drops ('off': would drop). Returns the list to use.
    '''
    if not candidates:
        return candidates
    mode = getattr(settings, 'INJURY_MATRIX_FILTER', 'off')
    roster = get_active_roster(team_id)
    if not roster:
        print(f"  [INJURY MATRIX] {team_tricode} R35: no roster for tonight -> old missing rule")
        return candidates
    from etl.injury_scraper import _normalize
    on_roster = {_normalize(p) for p in roster}
    kept, dropped = [], []
    for p in candidates:
        if _normalize(p) not in on_roster:
            dropped.append(f"{p} (not on tonight's roster)")
        elif not is_player_injured(p, injured_normalized or {}):
            dropped.append(f"{p} (not on the injury list)")
        else:
            kept.append(p)
    if dropped:
        verb = "not counted as missing" if mode == 'on' else "would not count as missing (switch off)"
        print(f"  [INJURY MATRIX] {team_tricode} R35 filter {mode}: {verb}: {', '.join(dropped)}")
    return kept if mode == 'on' else candidates


def apply_dynamic_injury_matrix(team_matrix: dict, team_id: int, team_tricode: str, conn,
                                before_date: str = None, injured_normalized: dict = None):
    '''
    Calculates the Current Roster Rating penalties based on active roster.
    If Stars/Starters are missing, penalizes the team's efficiency natively in the matrix.
    If 3+ Starters are missing, triggers Synergy Collapse.
    before_date: backtest target date (Step 2 leak fix); None in live.
    injured_normalized: tonight's injury list (live only); with it, R35's filter decides
    who counts as missing (missing_player_filter, switch INJURY_MATRIX_FILTER).
    '''
    roles = get_team_player_roles(team_id, conn, before_date=before_date)
    if not roles: return False

    active_names = set(team_matrix.keys())
    missing_names = [p for p in roles.keys() if p not in active_names and roles[p]['games'] >= 4]
    if before_date is None and injured_normalized is not None:
        missing_names = missing_player_filter(missing_names, team_id, team_tricode, injured_normalized)

    sorted_by_pts = sorted(roles.keys(), key=lambda x: roles[x]['avg_pts'], reverse=True)
    top_2_scorers = set(sorted_by_pts[:2])
    
    total_fga = sum(r['avg_fga'] for r in roles.values())
    
    penalties = []
    missing_starters_count = 0
    
    for p in missing_names:
        role = roles[p]
        usage = role['avg_fga'] / total_fga if total_fga > 0 else 0
        is_star = (p in top_2_scorers) or (usage > 0.25)
        is_starter = role['min_mean'] >= 25.0 and not is_star
        is_role_player = role['min_mean'] >= 12.0 and role['min_mean'] < 25.0 and not is_star
        
        if is_star:
            penalties.append(0.94)
            missing_starters_count += 1
            print(f"  🚨 [INJURY MATRIX] {team_tricode} missing STAR: {p} (Tier 1 Penalty)")
        elif is_starter:
            penalties.append(0.97)
            missing_starters_count += 1
            print(f"  🚨 [INJURY MATRIX] {team_tricode} missing STARTER: {p} (Tier 2 Penalty)")
        elif is_role_player:
            penalties.append(0.99)
            print(f"  🚨 [INJURY MATRIX] {team_tricode} missing ROTATION: {p} (Tier 3 Penalty)")
            
    penalties.sort()
    final_penalty = 1.0
    for pen in penalties[:3]:
        final_penalty *= pen

    synergy_collapse = (missing_starters_count >= 3)
    if synergy_collapse:
        final_penalty *= 0.85
        print(f"  ⚠️  [SYNERGY COLLAPSE] {team_tricode} missing 3+ Core Players! Global 0.85x penalty applied to active roster.")

    ep = _engine_penalties() if settings.ENGINE_CALIBRATION == 'v2' else None
    if ep:
        # T2b: fitted effect of missing players on teammates' shooting (box scores
        # 2019-26, same role definitions). Legacy 0.94/0.97/0.99/x0.85 are not supported
        # by data (missing stars: no effect; starters/rotation: slightly positive).
        n_star = sum(1 for p in missing_names if (p in top_2_scorers) or
                     (roles[p]['avg_fga'] / total_fga if total_fga > 0 else 0) > 0.25)
        n_starter = sum(1 for pen in penalties if pen == 0.97)
        n_rot = sum(1 for pen in penalties if pen == 0.99)
        inj, efg = ep['injury'], ep['mean_baseline_efg']
        coef = lambda k: inj[k]['coef'] if inj[k]['significant'] else 0.0
        delta = (coef('star') * min(n_star, 3) + coef('starter') * min(n_starter, 3)
                 + coef('rotation') * min(n_rot, 3) + coef('collapse') * int(synergy_collapse))
        final_penalty = 1.0 + delta / efg
        if abs(final_penalty - 1.0) > 1e-9:
            print(f"  [INJURY MATRIX v2] {team_tricode} teammates' shooting x{final_penalty:.4f} (fitted)")
            for p in team_matrix:
                team_matrix[p]['fg2_pct'] *= final_penalty
                team_matrix[p]['fg3_pct'] *= final_penalty
        return synergy_collapse

    if final_penalty < 1.0:
        print(f"  📉 [CURRENT ROSTER RATING] {team_tricode} Offense collectively scaled to {final_penalty*100:.1f}% capacity.")
        for p in team_matrix:
            team_matrix[p]['fg2_pct'] *= final_penalty
            team_matrix[p]['fg3_pct'] *= final_penalty
            
    return synergy_collapse


# ── Usage Rate Redistribution ────────────────────────────────────
def get_team_historical_usage(team_id: int, conn, limit: int = 15, before_date: str = None) -> dict:
    '''
    Returns {player_name: avg_fga_per_game} for the CURRENT roster over the last N games.
    Only includes players on the active roster (from rosters.csv) to avoid
    counting traded players from old seasons.

    before_date (backtest, Step 2 leak fix): games before it in its season only, and
    no rosters.csv filter (that file is TODAY's roster); players are those who played
    for this team in those games.
    '''
    from simulator.context_builder import form_games_sql
    gf = form_games_sql()   # W7: competitive games only (switch, default off)
    if before_date:
        df = pd.read_sql_query(f'''
        SELECT player_name, AVG(fga) as avg_fga
        FROM box_scores
        WHERE team_id = ? AND minutes IS NOT NULL AND minutes != '0:00'
        AND season = ?
        AND game_id IN (
            SELECT DISTINCT game_id FROM box_scores WHERE team_id = ? AND game_date < ?{gf}
            ORDER BY game_date DESC LIMIT ?
        )
        GROUP BY player_name
        ''', conn, params=(team_id, season_of(before_date), team_id, before_date[:10], limit))
        return dict(zip(df['player_name'], df['avg_fga']))

    # Get current roster to filter
    current_roster = get_active_roster(team_id)

    query = f'''
    SELECT player_name, AVG(fga) as avg_fga
    FROM box_scores
    WHERE team_id = ? AND minutes IS NOT NULL AND minutes != '0:00'
    AND season = (SELECT MAX(season) FROM box_scores)
    AND game_id IN (
        SELECT DISTINCT game_id FROM box_scores WHERE team_id = ?{gf}
        ORDER BY game_date DESC LIMIT ?
    )
    GROUP BY player_name
    '''
    df = pd.read_sql_query(query, conn, params=(team_id, team_id, limit))
    usage = dict(zip(df['player_name'], df['avg_fga']))
    
    # Filter to only current roster players
    if current_roster:
        usage = {p: fga for p, fga in usage.items() if p in current_roster}
    
    return usage


def redistribute_usage(team_matrix: dict, full_roster_usage: dict, team_tricode: str) -> dict:
    '''
    When key players are missing, redistribute their FGA proportionally
    to the active players based on existing usage shares.
    '''
    active_names = set(team_matrix.keys())
    all_names = set(full_roster_usage.keys())
    missing_names = all_names - active_names

    # Total FGA missing from injured/resting players
    missing_fga = sum(full_roster_usage.get(p, 0) for p in missing_names)

    if missing_fga < 1.0:
        return team_matrix  # No significant usage to redistribute

    # Active players' current usage
    active_usage = {p: team_matrix[p].get('avg_fga', 1) for p in active_names}
    total_active_usage = sum(active_usage.values())

    if total_active_usage == 0:
        return team_matrix

    # Redistribute proportionally
    top_missing = sorted(missing_names, key=lambda p: full_roster_usage.get(p, 0), reverse=True)[:3]
    missing_names_str = ', '.join(top_missing)
    print(f"  📈 [USAGE BOOST] {team_tricode}: {missing_fga:.1f} extra FGA redistributed (missing: {missing_names_str})")

    for player in active_names:
        share = active_usage[player] / total_active_usage
        extra_fga = missing_fga * share
        old_fga = team_matrix[player].get('avg_fga', 0)
        team_matrix[player]['avg_fga'] = old_fga + extra_fga

        # Diminishing-returns penalty: extra volume reduces shooting efficiency.
        # For every 25% increase in FGA, reduce FG% by 3% (real-world bench players
        # can't maintain efficiency on inflated usage).
        if old_fga > 0:
            fga_increase_pct = extra_fga / old_fga
            # Flag as boosted if receiving > 1.5 extra FGA or > 15% usage increase
            if extra_fga >= 1.5 or fga_increase_pct >= 0.15:
                team_matrix[player]['usage_boosted'] = True
                
            ep = _engine_penalties() if settings.ENGINE_CALIBRATION == 'v2' else None
            if ep:
                # T2b: fitted (box scores 2019-26): shooting x (1 + coef/eFG * increase)
                ub = ep['usage_boost']
                b = ub['per_unit_fga_increase']['coef'] if ub['per_unit_fga_increase']['significant'] else 0.0
                efficiency_penalty = 1.0 + b / ep['mean_baseline_efg'] * min(fga_increase_pct, ub['inc_cap'])
            else:
                efficiency_penalty = 1.0 - (fga_increase_pct * 0.12)  # 0.12 = 3% per 25%
                efficiency_penalty = max(efficiency_penalty, 0.88)      # Floor at 12% penalty
            team_matrix[player]['fg2_pct'] *= efficiency_penalty
            team_matrix[player]['fg3_pct'] *= efficiency_penalty

    return team_matrix


def _write_step4_shadow(rows, game_date):
    """Write the step4 verdict for every prop candidate to
    logs/<month>/step4_shadow/step4_shadow_<date>.csv (overwritten on a re-run). Never fatal."""
    if not rows:
        return
    try:
        import csv
        from datetime import date as _date
        month = _date.fromisoformat(game_date).strftime('%B').lower()
        out_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                               'logs', month, 'step4_shadow')
        os.makedirs(out_dir, exist_ok=True)
        path = os.path.join(out_dir, f'step4_shadow_{game_date}.csv')
        cols = ['game_date', 'gate_model'] + list(rows[0].keys())
        with open(path, 'w', newline='', encoding='utf-8') as f:
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            for r in rows:
                w.writerow(dict(r, game_date=game_date, gate_model=settings.GATE_MODEL))
        n_pass = sum(1 for r in rows if r.get('passed'))
        print(f"[+] Step 4 verdicts: {n_pass} of {len(rows)} candidates pass -> {path}")
    except Exception as e:
        print(f"[-] Step 4 shadow log failed: {e}")


def _warm_synergy(game_date=None, as_of=None):
    """Step 4 P0: load the Synergy tables once (disk cache) before the worker pool starts,
    so the workers share them instead of each calling stats.nba.com. Never fatal.
    W6: the game date's season (live) or dated snapshots on or before as_of (backtest)."""
    try:
        from simulator.context_builder import warm_synergy_cache, league_avg_rating
        warm_synergy_cache(game_date=game_date, as_of=as_of)
        print(f"[+] League average rating: {league_avg_rating(as_of):.1f} per 100 possessions "
              f"(last 300 regular-season team-games{' before ' + as_of if as_of else ''}; was a fixed 112)")
    except Exception as e:
        print(f"[-] Synergy warm-up failed (workers will try themselves): {e}")


def process_hist_game(game, target_date, injured_normalized, n_sims: int = 5000,
                      seed=None, return_dists: bool = False):
    '''
    Backtest simulation of one game. Step 2 additions (defaults keep the old behaviour):
      n_sims       number of Monte Carlo games (default 5000, as live)
      seed         if given, random.seed(seed) before the sims (common random numbers
                   for the old-vs-new replay, scripts/replay_step2.py)
      return_dists add prop / score distributions, player minutes and prop lines to the
                   payload (as the live path does) so the replay can run build_parlays
    '''
    import io, contextlib, time, sqlite3 as _sqlite3
    import random as _random
    from simulator.markov_engine import MarkovSimulator
    from simulator.matrix_builder import get_player_stats_matrix, get_team_pace, get_team_efficiency, get_team_rebound_efficiency
    from simulator.synergy_tracker import compute_matchup_multiplier
    from simulator import defence_model
    hist_def = defence_model.resolve()   # R28: replays follow settings.DEFENCE_MODEL as live runs do

    output_buffer = io.StringIO()
    payload = {'game_logs': ''}

    with contextlib.redirect_stdout(output_buffer), contextlib.redirect_stderr(output_buffer):
        conn = get_connection()
        try:
            home_team = game['homeTeam']
            away_team = game['awayTeam']
            
            matchup_str = f"{away_team['teamCity']} {away_team['teamName']} @ {home_team['teamCity']} {home_team['teamName']}"
            print(f"\n{'='*60}")
            print(f" MATCHUP: {matchup_str}")
            print(f"{'='*60}")

            home_team_full = f"{home_team['teamCity']} {home_team['teamName']}"
            away_team_full = f"{away_team['teamCity']} {away_team['teamName']}"

            # 1. Get actual lineup from box scores (who really played that night)
            # This is 100% accurate — no live roster or injury guessing needed.
            home_lineup = get_actual_lineup_from_boxscores(home_team['teamId'], target_date, conn)
            away_lineup = get_actual_lineup_from_boxscores(away_team['teamId'], target_date, conn)

            if not home_lineup or not away_lineup:
                print("[-] No box score data found for this game. Run 'py etl/fetch_range_box_scores.py' first.")
                return payload

            # 2. Build the Matrices
            home_matrix = {}
            away_matrix = {}

            # Step 2: B2B relative to the backtest date (was: the local clock)
            home_b2b = is_back_to_back(home_team['teamId'], conn, target_date)
            away_b2b = is_back_to_back(away_team['teamId'], conn, target_date)
            if home_b2b:
                print(f"  ⚠️  [B2B] {home_team['teamTricode']} is on a BACK-TO-BACK (model: {settings.B2B_MODEL})")
            if away_b2b:
                print(f"  ⚠️  [B2B] {away_team['teamTricode']} is on a BACK-TO-BACK (model: {settings.B2B_MODEL})")

            for hp in home_lineup:
                try:
                    matrix = get_player_stats_matrix(hp, limit=15, before_date=target_date, current_team_id=home_team['teamId'])
                    modifier = compute_matchup_multiplier(hp, away_team_full, as_of=target_date)
                    if modifier != 1.0:
                        print(f"  [Synergy] {hp} vs {away_team_full}: {modifier:.3f}x Offense Modifier")
                    modifier = defence_model.synergy_factor(modifier, hist_def)   # R28: legacy = unchanged
                    matrix['fg2_pct'] *= modifier
                    matrix['fg3_pct'] *= modifier
                    matrix = adjust_player_matrix(matrix, hp, home_team['teamId'], conn, target_date, home_b2b)
                    home_matrix[hp] = matrix
                except ValueError:
                    pass

            for ap in away_lineup:
                try:
                    matrix = get_player_stats_matrix(ap, limit=15, before_date=target_date, current_team_id=away_team['teamId'])
                    modifier = compute_matchup_multiplier(ap, home_team_full, as_of=target_date)
                    if modifier != 1.0:
                        print(f"  [Synergy] {ap} vs {home_team_full}: {modifier:.3f}x Offense Modifier")
                    modifier = defence_model.synergy_factor(modifier, hist_def)   # R28: legacy = unchanged
                    matrix['fg2_pct'] *= modifier
                    matrix['fg3_pct'] *= modifier
                    matrix = adjust_player_matrix(matrix, ap, away_team['teamId'], conn, target_date, away_b2b)
                    away_matrix[ap] = matrix
                except ValueError:
                    pass

            if not home_matrix or not away_matrix:
                print("[-] Could not build player matrices from the database.")
                return payload

            # Usage Redistribution (Step 2 leak fix: games before target_date only)
            home_usage = get_team_historical_usage(home_team['teamId'], conn, before_date=target_date)
            away_usage = get_team_historical_usage(away_team['teamId'], conn, before_date=target_date)
            home_matrix = redistribute_usage(home_matrix, home_usage, home_team['teamTricode'])
            away_matrix = redistribute_usage(away_matrix, away_usage, away_team['teamTricode'])

            # Team Efficiency
            home_eff = get_team_efficiency(home_team['teamId'], before_date=target_date)
            away_eff = get_team_efficiency(away_team['teamId'], before_date=target_date)
            home_reb_eff = get_team_rebound_efficiency(home_team['teamId'], before_date=target_date)
            away_reb_eff = get_team_rebound_efficiency(away_team['teamId'], before_date=target_date)

            # Dynamic Injury Matrix (Step 2 leak fix: roles from games before target_date)
            home_collapse = apply_dynamic_injury_matrix(home_matrix, home_team['teamId'], home_team['teamTricode'], conn, before_date=target_date)
            away_collapse = apply_dynamic_injury_matrix(away_matrix, away_team['teamId'], away_team['teamTricode'], conn, before_date=target_date)

            print(f"  ⚡ [TEAM RATINGS] {home_team['teamTricode']}: OffRtg {home_eff.get('off_rtg', 112):.1f} | DefRtg {home_eff.get('def_rtg', 112):.1f}")
            print(f"  ⚡ [TEAM RATINGS] {away_team['teamTricode']}: OffRtg {away_eff.get('off_rtg', 112):.1f} | DefRtg {away_eff.get('def_rtg', 112):.1f}")

            # Apply defensive efficiency (R28: legacy in full, fitted def_multiplier ** b)
            _home_faces = defence_model.team_factor(away_eff['def_multiplier'], hist_def)
            _away_faces = defence_model.team_factor(home_eff['def_multiplier'], hist_def)
            for player in home_matrix:
                home_matrix[player]['fg2_pct'] *= _home_faces
                home_matrix[player]['fg3_pct'] *= _home_faces
                if 'avg_reb' in home_matrix[player]:
                    home_matrix[player]['avg_reb'] *= away_reb_eff['rebound_modifier']
            for player in away_matrix:
                away_matrix[player]['fg2_pct'] *= _away_faces
                away_matrix[player]['fg3_pct'] *= _away_faces
                if 'avg_reb' in away_matrix[player]:
                    away_matrix[player]['avg_reb'] *= home_reb_eff['rebound_modifier']

            # Pace
            home_pace = get_team_pace(home_team['teamId'], before_date=target_date)
            away_pace = get_team_pace(away_team['teamId'], before_date=target_date)
            expected_pace = int((home_pace + away_pace) / 2)
            print(f"  [Calculated Game Pace: ~{expected_pace} possessions per team]")
            is_fast_pace = expected_pace > 100.5

            # Run Monte Carlo Simulations
            engine = MarkovSimulator(home_matrix, away_matrix, is_fast_pace=is_fast_pace)
            simulations = n_sims
            if seed is not None:
                _random.seed(seed)
            aggregate_home_score = 0
            aggregate_away_score = 0

            prop_tracker = {player: {'PTS': [], 'REB': [], 'AST': [], 'FG3M': []}
                            for player in list(home_matrix.keys()) + list(away_matrix.keys())}
            home_scores_list, away_scores_list = [], []

            for i in range(simulations):
                result = engine.run_full_game(pace=expected_pace)
                aggregate_home_score += result['home_score']
                aggregate_away_score += result['away_score']
                home_scores_list.append(result['home_score'])
                away_scores_list.append(result['away_score'])

                for player, stats in result['player_stats'].items():
                    if player in prop_tracker:
                        prop_tracker[player]['PTS'].append(stats['PTS'])
                        prop_tracker[player]['REB'].append(stats['REB'])
                        prop_tracker[player]['AST'].append(stats['AST'])
                        prop_tracker[player]['FG3M'].append(stats['FG3M'])

            # Output Projections
            avg_home = aggregate_home_score / simulations
            avg_away = aggregate_away_score / simulations

            if return_dists:
                # Same shapes as the live path's payload (consumed by build_parlays)
                def _minutes_entry(m, team_full):
                    return {'team': team_full, 'mean': m.get('min_mean', 0), 'std': m.get('min_std', 0),
                            'restriction': m.get('minutes_restriction_flag', None),
                            'usage': m.get('avg_fga', 0), 'usage_boosted': m.get('usage_boosted', False),
                            'return_info': m.get('return_info'), 'b2b': m.get('b2b_adjustment')}
                payload.update({
                    'home_team_full': home_team_full, 'away_team_full': away_team_full,
                    'prop_dists': prop_tracker,
                    'score_dists': {'home': home_scores_list, 'away': away_scores_list},
                    'player_minutes': {**{p: _minutes_entry(m, home_team_full) for p, m in home_matrix.items()},
                                       **{p: _minutes_entry(m, away_team_full) for p, m in away_matrix.items()}},
                    'b2b': {'home': home_b2b, 'away': away_b2b},
                    'collapse': {'home': home_collapse, 'away': away_collapse},
                })

            print(f"PROJECTED TOTAL: {avg_home + avg_away:.1f}")
            print(f"PROJECTED SCORE: {home_team['teamTricode']} {avg_home:.1f} - {away_team['teamTricode']} {avg_away:.1f}")

            print("-" * 40)
            print("   TOP PLAYER PROP PROJECTIONS (MEDIAN)")
            print("-" * 40)

            # ── Load prop lines from historical_odds_cache (Action Network scrape) ──
            # Option A patch: replaced stale .cache/odds_api_events.json fallback
            # with a direct DB query so --date backtests use scraped odds.
            game_props = {}
            try:
                _cat_map = {'POINTS': 'points', 'REBOUNDS': 'rebounds', 'ASSISTS': 'assists'}
                _bt_db = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'database', 'bet_tracker.db')
                _bt_conn = _sqlite3.connect(_bt_db)
                _rows = _bt_conn.execute(
                    "SELECT player_name, stat_category, line, over_odds, under_odds "
                    "FROM historical_odds_cache WHERE date = ? "
                    "AND stat_category IN ('POINTS','REBOUNDS','ASSISTS')",
                    (target_date,)
                ).fetchall()
                _bt_conn.close()
                for _pname, _cat, _line, _over, _under in _rows:
                    if _pname not in game_props:
                        game_props[_pname] = {}
                    _sk = _cat_map.get(_cat)
                    if _sk:
                        game_props[_pname][_sk] = {
                            'line':       float(_line),
                            'over_odds':  float(_over  or 1.909),
                            'under_odds': float(_under or 1.909),
                        }
                if game_props:
                    print(f"    [+] Loaded {len(game_props)} player prop lines from historical_odds_cache for {target_date}")
                else:
                    print(f"    [!] No prop lines found in historical_odds_cache for {target_date} — projection-only mode")
            except Exception as _e:
                print(f"    [!] Could not load historical odds: {_e}")

            for team, lineup in [("HOME", home_lineup), ("AWAY", away_lineup)]:
                print(f"[{team} TEAM]")
                for p in lineup:
                    if p in prop_tracker:
                        pts = sorted(prop_tracker[p]['PTS'])
                        reb = sorted(prop_tracker[p]['REB'])
                        ast = sorted(prop_tracker[p]['AST'])
                        median_pts = pts[len(pts)//2]
                        median_reb = reb[len(reb)//2]
                        median_ast = ast[len(ast)//2]

                        props_str = ""
                        if game_props and p in game_props:
                            p_props = game_props[p]
                            prop_details = []
                            base_stats = [
                                ("points", "PTS", "points"),
                                ("rebounds", "REB", "rebounds"),
                                ("assists", "AST", "assists"),
                            ]
                            for stat_name, dict_key, stat_key in base_stats:
                                if stat_name in p_props:
                                    line = p_props[stat_name]['line']
                                    dist = sorted(prop_tracker[p][dict_key])
                                    edge_data = compute_prop_edge(dist, line, stat_key)
                                    if edge_data['valuable']:
                                        raw_conf = edge_data['confidence'] if edge_data['direction'] == "Over" else (100 - edge_data['confidence'])
                                        best_conf = min(raw_conf, MAX_PROP_CONFIDENCE)
                                        prop_details.append(f"O/U {line} {stat_name} VALUABLE: {edge_data['direction']} ({best_conf:.0f}% conf (raw: {raw_conf:.0f}%), {abs(edge_data['edge_pct']):.1f}% edge)")
                                    else:
                                        prop_details.append(f"O/U {line} {stat_name} ignore")
                            if prop_details:
                                props_str = " (" + ", ".join(prop_details) + ")"

                        # Check if this player has high trade uncertainty
                        _matrix_dict = home_matrix if team == "HOME" else away_matrix
                        _uncertain = _matrix_dict.get(p, {}).get('_high_uncertainty', False)
                        _uncertain_tag = " [HIGH_UNCERTAINTY]" if _uncertain else ""

                        print(f"  {p:20} -> {median_pts} PTS, {median_reb} REB, {median_ast} AST{props_str}{_uncertain_tag}")
                print("")

            # R5: the same scoreboard rows as the live path, for the W10 replay (no file here)
            try:
                from ml.sim_scoreboard import sim_rows
                payload['scoreboard_rows'] = sim_rows(
                    matchup_str, home_team['teamTricode'], away_team['teamTricode'],
                    home_scores_list, away_scores_list, prop_tracker,
                    {**{p: home_team['teamTricode'] for p in home_matrix},
                     **{p: away_team['teamTricode'] for p in away_matrix}},
                    minutes={p: m.get('min_mean') for p, m in {**home_matrix, **away_matrix}.items()},
                    props=game_props)
            except Exception as _sb_e:
                payload['scoreboard_error'] = f"{matchup_str}: {_sb_e}"


        finally:
            conn.close()
            payload['game_logs'] = output_buffer.getvalue()
    return payload

def generate_historical_projections(target_date: str):
    """
    Run the simulation pipeline for a historical date (YYYY-MM-DD).
    Sources matchups from the database instead of ESPN odds.
    Runs simulations without live odds/player props (projection-only mode).
    """
    from nba_api.stats.static import teams
    nba_teams = teams.get_teams()

    print(f"[+] HISTORICAL MODE: Generating projections for {target_date}")
    print(f"    (No live odds/props — simulation-only)")
    
    # Pre-fetch live injuries
    injured_raw, injured_normalized = get_injured_players()

    conn = get_connection()
    
    # Get games from the database for this date
    # The game_date column stores dates as 'YYYY-MM-DDT00:00:00' format
    cursor = conn.cursor()
    cursor.execute(
        "SELECT game_id, matchup FROM games WHERE game_date LIKE ?",
        (f"{target_date}%",)
    )
    db_games = cursor.fetchall()
    
    if not db_games:
        print(f"[!] No games found in database for {target_date}.")
        print(f"    Run 'py etl/fetch_range_box_scores.py' first to backfill the data.")
        conn.close()
        return

    print(f"    [+] Found {len(db_games)} games in database for {target_date}")
    
    # Parse matchups into home/away teams
    # DB format: "HOME vs. AWAY" (home perspective) or "AWAY @ HOME" (away perspective)
    # We only need one perspective per game, so deduplicate by game_id
    seen_game_ids = set()
    games = []
    
    # NBA team abbreviation → team data lookup
    abbrev_to_team = {t['abbreviation']: t for t in nba_teams}
    
    for game_id, matchup in db_games:
        if game_id in seen_game_ids:
            continue
        seen_game_ids.add(game_id)
        
        if ' vs. ' in matchup:
            home_abbr, away_abbr = matchup.split(' vs. ')
        elif ' @ ' in matchup:
            away_abbr, home_abbr = matchup.split(' @ ')
        else:
            continue
            
        home_abbr = home_abbr.strip()
        away_abbr = away_abbr.strip()
        
        h_data = abbrev_to_team.get(home_abbr)
        a_data = abbrev_to_team.get(away_abbr)
        
        if h_data and a_data:
            games.append({
                'homeTeam': {
                    'teamId': h_data['id'],
                    'teamName': h_data['nickname'],
                    'teamCity': h_data['city'],
                    'teamTricode': h_data['abbreviation']
                },
                'awayTeam': {
                    'teamId': a_data['id'],
                    'teamName': a_data['nickname'],
                    'teamCity': a_data['city'],
                    'teamTricode': a_data['abbreviation']
                }
            })
    
    if not games:
        print("[!] Could not parse any matchups from database.")
        conn.close()
        return

    print(f"    [+] Parsed {len(games)} unique matchups:")
    for g in games:
        print(f"        {g['awayTeam']['teamTricode']} @ {g['homeTeam']['teamTricode']}")


    _warm_synergy(as_of=target_date)
    print("\n[+] Commencing Parallel Historical Simulations...")
    with ProcessPoolExecutor(max_workers=os.cpu_count()) as executor:
        futures = [executor.submit(process_hist_game, game, target_date, injured_normalized) for game in games]
        
        for future in as_completed(futures):
            try:
                res = future.result()
                sys.stdout.write(res['game_logs'])
            except Exception as e:
                print(f"[-] Error processing hist game: {e}")

    conn.close()
    print(f"\n[+] Historical projections for {target_date} complete.")
    print(f"    Compare these against actual results in yesterday_results.txt")



def process_live_game(game, odds_available, all_game_odds, odds_api_events, injured_normalized,
                      defence=None):
    """defence: (live variant, shadow variant or None) from simulator.defence_model, made once
    by the main process (R28). None: resolved here from settings, without alerts."""
    import io, contextlib, time
    import random as _random
    from simulator import defence_model
    from simulator.markov_engine import MarkovSimulator
    from simulator.matrix_builder import get_player_stats_matrix, get_team_pace, get_team_efficiency, get_team_rebound_efficiency
    from simulator.synergy_tracker import compute_matchup_multiplier
    from etl.injury_scraper import is_player_injured
    
    # We will buffer output to avoid parallel print collisions
    output_buffer = io.StringIO()
    payload = {
        'game_logs': '',
        'sim_results': None,
        'cached_props': {},
        'score_dists': None,
        'prop_dists': {},
        'player_minutes': {},
        'matchup_rows': [],
        'event_id': None,
        'home_team_full': None,
        'away_team_full': None,
        'excluded': False,
        'props_status': 'not reached (game failed before the props fetch)',
        'props_http_status': None,
        'scoreboard_rows': [],     # R5: sim summary rows (ml/sim_scoreboard.py)
        'scoreboard_error': None,
        'shadow': None,            # R28 shadow track: the other defence (files only)
        'shadow_error': None,
    }
    if defence is None:
        _live_def = defence_model.resolve()
        defence = (_live_def, defence_model.shadow_cfg(_live_def))
    live_def, shadow_def = defence

    with contextlib.redirect_stdout(output_buffer), contextlib.redirect_stderr(output_buffer):
        conn = get_connection()
        try:
            home_team = game['homeTeam']
            away_team = game['awayTeam']
            syn_raw = {}   # R28: raw Synergy multiplier per player (for the shadow track)

            matchup_str = f"{away_team['teamCity']} {away_team['teamName']} @ {home_team['teamCity']} {home_team['teamName']}"
            print(f"\n{'='*60}")
            print(f" MATCHUP: {matchup_str}")
            print(f"{'='*60}")

            home_team_full = f"{home_team['teamCity']} {home_team['teamName']}"
            away_team_full = f"{away_team['teamCity']} {away_team['teamName']}"

            # ── Show sportsbook odds if available ──────────────────
            matched_event = match_espn_odds_to_game(all_game_odds, home_team_full, away_team_full) if odds_available else None
            event_id = matched_event[0] if matched_event else None
            game_odds = matched_event[1] if matched_event else None
            
            payload['event_id'] = event_id
            payload['home_team_full'] = home_team_full
            payload['away_team_full'] = away_team_full

            if game_odds:
                print(f"  📊 SPORTSBOOK ODDS:")
                if game_odds.get('h2h'):
                    h = game_odds['h2h']
                    print(f"     H2H:    {home_team['teamTricode']} {h['home_odds']:.2f} | {away_team['teamTricode']} {h['away_odds']:.2f}  ({h['book']})")
                if game_odds.get('spreads'):
                    s = game_odds['spreads']
                    print(f"     Spread: {home_team['teamTricode']} {s['home_spread']:+.1f} @ {s['home_odds']:.2f}  ({s['book']})")
                if game_odds.get('totals'):
                    t = game_odds['totals']
                    print(f"     Total:  O/U {t['total']} — Over {t['over_odds']:.2f} / Under {t['under_odds']:.2f}  ({t['book']})")

            # 1. Project Lineups dynamically based on season averages
            home_lineup = get_expected_lineup(home_team['teamId'], conn, injured_normalized)
            away_lineup = get_expected_lineup(away_team['teamId'], conn, injured_normalized)

            if not home_lineup or not away_lineup:
                print("[-] Insufficient historical data in local DB for these teams yet.")
                return payload  # Exited early

            # 2. Build the Matrices and apply Matchup Defensive Multipliers
            home_matrix = {}
            away_matrix = {}

            # ── B2B Detection (Step 2: relative to the slate date) ──────
            home_b2b = is_back_to_back(home_team['teamId'], conn, CURRENT_GAME_DATE)
            away_b2b = is_back_to_back(away_team['teamId'], conn, CURRENT_GAME_DATE)
            if home_b2b:
                print(f"  ⚠️  [B2B] {home_team['teamTricode']} is on a BACK-TO-BACK (model: {settings.B2B_MODEL})")
            if away_b2b:
                print(f"  ⚠️  [B2B] {away_team['teamTricode']} is on a BACK-TO-BACK (model: {settings.B2B_MODEL})")

            for hp in home_lineup:
                try:
                    matrix = get_player_stats_matrix(hp, limit=15, current_team_id=home_team['teamId'])
                    modifier = _live_matchup(hp, away_team_full, 'home', payload)
                    syn_raw[hp] = modifier
                    if modifier != 1.0:
                        print(f"  [Synergy] {hp} vs {away_team_full}: {modifier:.3f}x Offense Modifier"
                              + ('' if live_def['model'] == 'legacy' else
                                 f" (R28: applied x{defence_model.synergy_factor(modifier, live_def):.3f})"))
                    modifier = defence_model.synergy_factor(modifier, live_def)   # R28: legacy = unchanged
                    matrix['fg2_pct'] *= modifier
                    matrix['fg3_pct'] *= modifier
                    # Returning-player + B2B adjustments (Step 2)
                    matrix = adjust_player_matrix(matrix, hp, home_team['teamId'], conn, CURRENT_GAME_DATE, home_b2b)
                    home_matrix[hp] = matrix
                except ValueError:
                    pass

            for ap in away_lineup:
                try:
                    matrix = get_player_stats_matrix(ap, limit=15, current_team_id=away_team['teamId'])
                    modifier = _live_matchup(ap, home_team_full, 'away', payload)
                    syn_raw[ap] = modifier
                    if modifier != 1.0:
                        print(f"  [Synergy] {ap} vs {home_team_full}: {modifier:.3f}x Offense Modifier"
                              + ('' if live_def['model'] == 'legacy' else
                                 f" (R28: applied x{defence_model.synergy_factor(modifier, live_def):.3f})"))
                    modifier = defence_model.synergy_factor(modifier, live_def)   # R28: legacy = unchanged
                    matrix['fg2_pct'] *= modifier
                    matrix['fg3_pct'] *= modifier
                    # Returning-player + B2B adjustments (Step 2)
                    matrix = adjust_player_matrix(matrix, ap, away_team['teamId'], conn, CURRENT_GAME_DATE, away_b2b)
                    away_matrix[ap] = matrix
                except ValueError:
                    pass

            if not home_matrix or not away_matrix:
                print("[-] Could not build player matrices from the database.")
                return payload  # Exited early

            # ── Usage Redistribution (when stars are out) ──────────
            home_usage = get_team_historical_usage(home_team['teamId'], conn)
            away_usage = get_team_historical_usage(away_team['teamId'], conn)
            home_matrix = redistribute_usage(home_matrix, home_usage, home_team['teamTricode'])
            away_matrix = redistribute_usage(away_matrix, away_usage, away_team['teamTricode'])

            # ── Team Efficiency Ratings ──────────────────────────
            home_eff = get_team_efficiency(home_team['teamId'])
            away_eff = get_team_efficiency(away_team['teamId'])
            # W6 log: the team defensive multiplier also scales these shooters (double count, logged)
            for _row in payload.get('matchup_rows', []):
                _eff = away_eff if _row['side'] == 'home' else home_eff
                _row['team_def_mult'] = round(_eff.get('def_multiplier', 1.0), 4)
                _row['opp_def_rtg'] = round(_eff.get('def_rtg', 0.0) or 0.0, 2)
                _row['league_rtg'] = round(_eff.get('league_rtg', 0.0) or 0.0, 2)
            
            home_reb_eff = get_team_rebound_efficiency(home_team['teamId'])
            away_reb_eff = get_team_rebound_efficiency(away_team['teamId'])
            
            # ── Module 2: Dynamic Injury Matrix ──────────────────
            # R35: tonight's injury list decides who counts as missing (switch, default off)
            home_collapse = apply_dynamic_injury_matrix(home_matrix, home_team['teamId'], home_team['teamTricode'], conn,
                                                        injured_normalized=injured_normalized)
            away_collapse = apply_dynamic_injury_matrix(away_matrix, away_team['teamId'], away_team['teamTricode'], conn,
                                                        injured_normalized=injured_normalized)
            
            print(f"  ⚡ [TEAM RATINGS] {home_team['teamTricode']}: OffRtg {home_eff.get('off_rtg', 112):.1f} | DefRtg {home_eff.get('def_rtg', 112):.1f} | OREB% {home_reb_eff['oreb_pct']*100:.1f} DREB% {home_reb_eff['dreb_pct']*100:.1f}")
            print(f"  ⚡ [TEAM RATINGS] {away_team['teamTricode']}: OffRtg {away_eff.get('off_rtg', 112):.1f} | DefRtg {away_eff.get('def_rtg', 112):.1f} | OREB% {away_reb_eff['oreb_pct']*100:.1f} DREB% {away_reb_eff['dreb_pct']*100:.1f}")

            # Apply opponent's defensive efficiency to each team's shooting
            # If opponent has def_multiplier 0.94 (elite defense), our FG% gets scaled down 6%
            # R28: legacy applies it in full (unchanged); fitted applies def_multiplier ** b
            _home_faces = defence_model.team_factor(away_eff['def_multiplier'], live_def)
            _away_faces = defence_model.team_factor(home_eff['def_multiplier'], live_def)
            if live_def['model'] != 'legacy':
                print(f"  [DEFENCE] {home_team['teamTricode']} shooters x{_home_faces:.4f} "
                      f"(team x{away_eff['def_multiplier']:.4f}), {away_team['teamTricode']} shooters "
                      f"x{_away_faces:.4f} (team x{home_eff['def_multiplier']:.4f})")
            for player in home_matrix:
                home_matrix[player]['fg2_pct'] *= _home_faces
                home_matrix[player]['fg3_pct'] *= _home_faces
                if 'avg_reb' in home_matrix[player]:
                    home_matrix[player]['avg_reb'] *= away_reb_eff['rebound_modifier']
            for player in away_matrix:
                away_matrix[player]['fg2_pct'] *= _away_faces
                away_matrix[player]['fg3_pct'] *= _away_faces
                if 'avg_reb' in away_matrix[player]:
                    away_matrix[player]['avg_reb'] *= home_reb_eff['rebound_modifier']

            # 3. Calculate dynamic Game Pace
            home_pace = get_team_pace(home_team['teamId'])
            away_pace = get_team_pace(away_team['teamId'])
            expected_pace = int((home_pace + away_pace) / 2)
            print(f"  [Calculated Game Pace: ~{expected_pace} possessions per team]")
            is_fast_pace = expected_pace > 100.5
            
            # ── Module 1: Garbage Time Rebound Shift (Blowout Protocol) ──
            # ISSUE 3 FIX (Stage 0): Apply ONLY to the UNDERDOG team.
            # Favorite starters dominate Q1-Q3 and accumulate stats normally.
            # Underdog starters sit in garbage time -> bench gets usage.
            if game_odds and game_odds.get('spreads'):
                market_spread = abs(float(game_odds['spreads']['home_spread']))
                if market_spread > BLOWOUT_SPREAD_THRESHOLD:
                    home_spread_val = float(game_odds['spreads']['home_spread'])
                    # Negative home_spread = home team is favorite -> underdog is away
                    underdog_matrix = away_matrix if home_spread_val < 0 else home_matrix
                    underdog_name = away_team.get('teamName', 'Away') if home_spread_val < 0 else home_team.get('teamName', 'Home')
                    print(f"  \U0001f6a8 [BLOWOUT SHIFT] Spread={market_spread:.1f}. Shifting usage/rebounds to {underdog_name} bench only (underdog)...")
                    sorted_players = sorted(underdog_matrix.keys(), key=lambda p: underdog_matrix[p].get('avg_fga', 0), reverse=True)
                    if len(sorted_players) >= 6:
                        starters = sorted_players[:3]
                        bench = sorted_players[-3:]
                        fga_pool = 0.0
                        reb_pool = 0.0
                        
                        for s in starters:
                            if 'avg_fga' in underdog_matrix[s]:
                                reduction = underdog_matrix[s]['avg_fga'] * 0.15
                                underdog_matrix[s]['avg_fga'] -= reduction
                                fga_pool += reduction
                            if 'avg_reb' in underdog_matrix[s]:
                                reduction = underdog_matrix[s]['avg_reb'] * 0.15
                                underdog_matrix[s]['avg_reb'] -= reduction
                                reb_pool += reduction
                                
                        for b in bench:
                            if 'avg_fga' in underdog_matrix[b]: underdog_matrix[b]['avg_fga'] += fga_pool / len(bench)
                            if 'avg_reb' in underdog_matrix[b]: underdog_matrix[b]['avg_reb'] += reb_pool / len(bench)


            # 4. Feed the expected rosters into the Markov Simulator
            engine = MarkovSimulator(home_matrix, away_matrix, is_fast_pace=is_fast_pace)
            # R28: with the fitted defence or a shadow track, the live sims and the shadow sims
            # use the same seed per game, so their difference is the defence, not dice luck.
            # Legacy without a track draws as before (no seed).
            game_seed = f"{CURRENT_GAME_DATE}|{away_team['teamTricode']}@{home_team['teamTricode']}"
            if live_def['model'] != 'legacy' or shadow_def is not None:
                _random.seed(game_seed)
            # ── Start Monte Carlo Simulations ──────────────
            simulations = 5000
            aggregate_home_score = 0
            aggregate_away_score = 0
            
            # Track props for all active players (full distributions for parlay builder)
            prop_tracker = {player: {'PTS': [], 'REB': [], 'AST': [], 'FG3M': []} 
                            for player in list(home_matrix.keys()) + list(away_matrix.keys())}
            
            # Track score distributions for spread/total edge calculation
            home_scores_list = []
            away_scores_list = []
            
            for i in range(simulations):
                result = engine.run_full_game(pace=expected_pace)
                aggregate_home_score += result['home_score']
                aggregate_away_score += result['away_score']
                home_scores_list.append(result['home_score'])
                away_scores_list.append(result['away_score'])
                
                for player, stats in result['player_stats'].items():
                    if player in prop_tracker:
                        prop_tracker[player]['PTS'].append(stats['PTS'])
                        prop_tracker[player]['REB'].append(stats['REB'])
                        prop_tracker[player]['AST'].append(stats['AST'])
                        prop_tracker[player]['FG3M'].append(stats['FG3M'])
                        
            # ── Fetch player props via Odds API (props only) ─────────
            game_props = {}
            # W2: why a game ended without props, summed up after the pool (props_summary)
            if not event_id:
                payload['props_status'] = 'no ESPN odds for this game'
            elif not odds_api_events:
                payload['props_status'] = 'no Odds API event list'
            if event_id and odds_api_events:
                odds_api_eid = match_event_id_to_game(odds_api_events, home_team_full, away_team_full)
                if not odds_api_eid:
                    payload['props_status'] = 'game not found in the Odds API event list'
                if odds_api_eid:
                    try:
                        game_props = fetch_player_props(odds_api_eid)
                        if game_props:
                            payload['cached_props'] = game_props
                            payload['props_status'] = 'ok'
                        else:
                            payload['props_status'] = 'Odds API returned no props'
                        time.sleep(0.5)
                    except Exception as e:
                        print(f"    [!] Could not fetch player props: {e}")
                        payload['props_status'] = f'fetch failed: {e}'
                        payload['props_http_status'] = getattr(getattr(e, 'response', None), 'status_code', None)

            # 5. Output Projections
            avg_home = aggregate_home_score / simulations
            avg_away = aggregate_away_score / simulations
            
            print(f"PROJECTED TOTAL: {avg_home + avg_away:.1f}")
            print(f"PROJECTED SCORE: {home_team['teamTricode']} {avg_home:.1f} - {away_team['teamTricode']} {avg_away:.1f}")
            
            # ── Print Game Spread & Total Evaluation ──
            if event_id and event_id in all_game_odds:
                g_odds = all_game_odds[event_id]
                
                if g_odds.get('totals'):
                    t_data = g_odds['totals']
                    log_live_projection('Game Total', 'TOTAL', avg_home + avg_away, t_data['total'],
                                        over_odds=t_data.get('over_odds', 1.91),
                                        under_odds=t_data.get('under_odds', 1.91),
                                        matchup=matchup_str)
                    t_edge = compute_total_edge(home_scores_list, away_scores_list, t_data['total'])
                    if t_edge['valuable']:
                        raw_conf = t_edge['confidence_over'] if t_edge['direction'] == 'Over' else t_edge['confidence_under']
                        t_prior = get_prior('TOTAL', t_edge['direction'])
                        t_target_count = t_edge['over_count'] if t_edge['direction'] == 'Over' else t_edge['under_count']
                        t_post, _ = compute_posterior_confidence(t_target_count, t_edge['n_sim'], prior_mean=t_prior, prior_strength=CONFIDENCE_PRIOR_STRENGTH)
                        best_conf = min(t_post * 100.0, MAX_PROP_CONFIDENCE)
                        if not is_allowed('TOTAL', t_edge['direction']):
                            print(f"  -> GAME TOTAL: O/U {t_data['total']} ⛔ BANNED_CATEGORY")
                        else:
                            print(f"  -> GAME TOTAL: O/U {t_data['total']} VALUABLE: {t_edge['direction']} ({best_conf:.0f}% conf (raw: {raw_conf:.0f}%), {abs(t_edge['edge_pct']):.1f}% edge)")
                    else:
                        print(f"  -> GAME TOTAL: O/U {t_data['total']} ignore")
                
                if g_odds.get('spreads'):
                    s_data = g_odds['spreads']
                    s_thresh = EDGE_THRESHOLDS['spreads']
                    
                    h_edge = compute_spread_edge(home_scores_list, away_scores_list, s_data['home_spread'], is_home=True)
                    h_prior = get_prior('SPREAD', 'COVER')
                    h_post, _ = compute_posterior_confidence(h_edge['over_count'], h_edge['n_sim'], prior_mean=h_prior, prior_strength=CONFIDENCE_PRIOR_STRENGTH)
                    h_conf = min(h_post * 100.0, MAX_PROP_CONFIDENCE)
                    if h_conf >= s_thresh['min_prob'] and h_edge['edge_pct'] >= s_thresh['min_edge']:
                        if not is_allowed('SPREAD', 'COVER'):
                            print(f"  -> HOME SPREAD: {home_team['teamTricode']} {s_data['home_spread']:+.1f} ⛔ BANNED_CATEGORY")
                        else:
                            print(f"  -> HOME SPREAD: {home_team['teamTricode']} {s_data['home_spread']:+.1f} VALUABLE: Cover ({h_conf:.0f}% conf (raw: {h_edge['confidence']:.0f}%), {h_edge['edge_pct']:.1f}% edge)")
                    else:
                        print(f"  -> HOME SPREAD: {home_team['teamTricode']} {s_data['home_spread']:+.1f} ignore")
                        
                    a_edge = compute_spread_edge(home_scores_list, away_scores_list, s_data['away_spread'], is_home=False)
                    a_prior = get_prior('SPREAD', 'COVER')
                    a_post, _ = compute_posterior_confidence(a_edge['over_count'], a_edge['n_sim'], prior_mean=a_prior, prior_strength=CONFIDENCE_PRIOR_STRENGTH)
                    a_conf = min(a_post * 100.0, MAX_PROP_CONFIDENCE)
                    if a_conf >= s_thresh['min_prob'] and a_edge['edge_pct'] >= s_thresh['min_edge']:
                        if not is_allowed('SPREAD', 'COVER'):
                            print(f"  -> AWAY SPREAD: {away_team['teamTricode']} {s_data['away_spread']:+.1f} ⛔ BANNED_CATEGORY")
                        else:
                            print(f"  -> AWAY SPREAD: {away_team['teamTricode']} {s_data['away_spread']:+.1f} VALUABLE: Cover ({a_conf:.0f}% conf (raw: {a_edge['confidence']:.0f}%), {a_edge['edge_pct']:.1f}% edge)")
                    else:
                        print(f"  -> AWAY SPREAD: {away_team['teamTricode']} {s_data['away_spread']:+.1f} ignore")

            print("-" * 40)
            print("   TOP PLAYER PROP PROJECTIONS (MEDIAN)")
            print("-" * 40)
            
            # Sort and print median projection for all players
            for team, lineup in [("HOME", home_lineup), ("AWAY", away_lineup)]:
                print(f"[{team} TEAM]")
                for p in lineup: 
                    if p in prop_tracker:
                        pts = sorted(prop_tracker[p]['PTS'])
                        reb = sorted(prop_tracker[p]['REB'])
                        ast = sorted(prop_tracker[p]['AST'])
                        median_pts = pts[len(pts)//2]
                        median_reb = reb[len(reb)//2]
                        median_ast = ast[len(ast)//2]

                        props_str = ""
                        if game_props and p in game_props:
                            p_props = game_props[p]
                            prop_details = []
                            
                            # 1. Base Stats
                            base_stats = [
                                ("points", "PTS", "points"), 
                                ("rebounds", "REB", "rebounds"), 
                                ("assists", "AST", "assists")
                            ]
                            
                            for stat_name, dict_key, stat_key in base_stats:
                                if stat_name in p_props:
                                    line = p_props[stat_name]['line']
                                    dist = sorted(prop_tracker[p][dict_key])
                                    median_proj = dist[len(dist)//2]
                                    is_returning = bool(home_matrix.get(p, {}).get('minutes_restriction_flag', False) or away_matrix.get(p, {}).get('minutes_restriction_flag', False))
                                    edge_data = compute_prop_edge(dist, line, stat_key, is_returning=is_returning)
                                    
                                    # Log for Step 3.4 verification (POINTS/REBOUNDS/ASSISTS vs bookmaker line)
                                    log_live_projection(p, stat_key.upper(), median_proj, line,
                                                        matchup=matchup_str)
                                    
                                    if edge_data.get('returning_ban'):
                                        prop_details.append(f"O/U {line} {stat_name} \u26d4 DISQUALIFIED: MINUTES_RESTRICTION")
                                    elif edge_data['valuable']:
                                        raw_conf = edge_data['confidence'] if edge_data['direction'] == "Over" else (100 - edge_data['confidence'])
                                        p_prior = get_prior(stat_key, edge_data['direction'])
                                        target_count = edge_data['over_count'] if edge_data['direction'] == "Over" else (edge_data['n_sim'] - edge_data['over_count'])
                                        p_post, _ = compute_posterior_confidence(target_count, edge_data['n_sim'], prior_mean=p_prior, prior_strength=CONFIDENCE_PRIOR_STRENGTH)
                                        # Step 2 (B): display the number the stage-2 gate tests
                                        gate_conf = raw_conf if settings.CONFIDENCE_GATE == 'raw' else p_post * 100.0
                                        best_conf = min(gate_conf, MAX_PROP_CONFIDENCE)
                                        prop_details.append(f"O/U {line} {stat_name} VALUABLE: {edge_data['direction']} ({best_conf:.0f}% conf (raw: {raw_conf:.0f}%), {abs(edge_data['edge_pct']):.1f}% edge)")
                                    else:
                                        prop_details.append(f"O/U {line} {stat_name} ignore")

                                        
                            # 2. Combo Stats
                            combo_stats = [
                                ("points_rebounds", ["PTS", "REB"], "PR"),
                                ("points_assists", ["PTS", "AST"], "PA"),
                                ("rebounds_assists", ["REB", "AST"], "RA"),
                                ("points_rebounds_assists", ["PTS", "REB", "AST"], "PRA")
                            ]
                            
                            for combo_name, components, short_name in combo_stats:
                                if combo_name in p_props:
                                    line = p_props[combo_name]['line']
                                    # Synthesize the combo distribution by summing elements
                                    dist = [sum(prop_tracker[p][c][i] for c in components) for i in range(len(prop_tracker[p]['PTS']))]
                                    is_returning = bool(home_matrix.get(p, {}).get('minutes_restriction_flag', False) or away_matrix.get(p, {}).get('minutes_restriction_flag', False))
                                    edge_data = compute_prop_edge(dist, line, 'combo', is_returning=is_returning)
                                    
                                    if edge_data.get('returning_ban'):
                                        prop_details.append(f"O/U {line} {short_name} \u26d4 DISQUALIFIED: MINUTES_RESTRICTION")
                                    elif edge_data['valuable']:
                                        raw_conf = edge_data['confidence'] if edge_data['direction'] == "Over" else (100 - edge_data['confidence'])
                                        best_conf = min(raw_conf, MAX_PROP_CONFIDENCE)
                                        prop_details.append(f"O/U {line} {short_name} VALUABLE: {edge_data['direction']} ({best_conf:.0f}% conf (raw: {raw_conf:.0f}%), {abs(edge_data['edge_pct']):.1f}% edge)")
                                    else:
                                        prop_details.append(f"O/U {line} {short_name} ignore")
                                        
                            if prop_details:
                                props_str = " (" + ", ".join(prop_details) + ")"

                        # Check if this player has high trade uncertainty
                        _matrix_dict = home_matrix if team == "HOME" else away_matrix
                        _uncertain = _matrix_dict.get(p, {}).get('_high_uncertainty', False)
                        _uncertain_tag = " [HIGH_UNCERTAINTY]" if _uncertain else ""
                                
                        print(f"  {p:20} -> {median_pts} PTS, {median_reb} REB, {median_ast} AST{props_str}{_uncertain_tag}")
                print("")

            # ── R5 scoreboard (ml/sim_scoreboard.py): mean, median, p10, p90 and P(over) per
            # player, team score and game total, for the nightly sim file. Made after every
            # projection is printed; it prints nothing and draws no random numbers, so the
            # game log and the projections stay the same. A failure only costs the rows.
            try:
                from ml.sim_scoreboard import sim_rows
                _sb_total = None
                if event_id and event_id in all_game_odds:
                    _sb_total = (all_game_odds[event_id].get('totals') or {}).get('total')
                payload['scoreboard_rows'] = sim_rows(
                    matchup_str, home_team['teamTricode'], away_team['teamTricode'],
                    home_scores_list, away_scores_list, prop_tracker,
                    {**{p: home_team['teamTricode'] for p in home_matrix},
                     **{p: away_team['teamTricode'] for p in away_matrix}},
                    minutes={p: m.get('min_mean') for p, m in {**home_matrix, **away_matrix}.items()},
                    props=game_props, total_line=_sb_total)
            except Exception as _sb_e:
                payload['scoreboard_error'] = f"{matchup_str}: {_sb_e}"

            # ── R28 shadow track: the same game with the other defence, same seed. Files only;
            # the random state is put back, so nothing above or below changes. A failure only
            # costs the track (WARN in the main process). ──
            if shadow_def is not None:
                try:
                    from ml.sim_scoreboard import sim_rows
                    sh_home, sh_away = defence_model.shadow_matrices(
                        home_matrix, away_matrix, syn_raw, away_eff['def_multiplier'],
                        home_eff['def_multiplier'], live_def, shadow_def)
                    sh_tracker, sh_home_scores, sh_away_scores = defence_model.simulate(
                        sh_home, sh_away, is_fast_pace, expected_pace, simulations, game_seed)
                    _sh_total = None
                    if event_id and event_id in all_game_odds:
                        _sh_total = (all_game_odds[event_id].get('totals') or {}).get('total')
                    payload['shadow'] = {
                        'variant': shadow_def['model'],
                        'prop_dists': sh_tracker,
                        'score_dists': {'home': sh_home_scores, 'away': sh_away_scores},
                        'avg_home': sum(sh_home_scores) / simulations,
                        'avg_away': sum(sh_away_scores) / simulations,
                        'rows': sim_rows(
                            matchup_str, home_team['teamTricode'], away_team['teamTricode'],
                            sh_home_scores, sh_away_scores, sh_tracker,
                            {**{p: home_team['teamTricode'] for p in home_matrix},
                             **{p: away_team['teamTricode'] for p in away_matrix}},
                            minutes={p: m.get('min_mean') for p, m in {**home_matrix, **away_matrix}.items()},
                            props=game_props, total_line=_sh_total),
                    }
                except Exception as _sh_e:
                    payload['shadow'] = None
                    payload['shadow_error'] = f"{matchup_str}: {_sh_e}"

            # ── Issue 3 Fix: Skip unstable games from parlay pool ──────
            # If either team has a synergy collapse (3+ missing starters), the game is too
            # unpredictable for parlay inclusion. Projections are still displayed above.
            if home_collapse or away_collapse:
                collapse_team = home_team['teamTricode'] if home_collapse else away_team['teamTricode']
                print(f"  ⛔ [PARLAY EXCLUDED] {matchup_str} — {collapse_team} has Synergy Collapse. Too volatile for parlay picks.")
                payload['sim_results'] = {
                    'home_team': home_team_full,
                    'away_team': away_team_full,
                    'avg_home': avg_home,
                    'avg_away': avg_away,
                    'event_id': event_id,
                }
                payload['excluded'] = True
                return payload  # Exited early

            # ── Collect data for parlay builder ────────────────────
            if event_id:
                payload['score_dists'] = {
                    'home': home_scores_list,
                    'away': away_scores_list,
                }

            # Merge player distributions into global tracker
            for player, dists in prop_tracker.items():
                if player not in payload['prop_dists']:
                    payload['prop_dists'][player] = dists
                
                # Store minutes risk metrics
                if player in home_matrix:
                    payload['player_minutes'][player] = {
                        'team': home_team_full,
                        'mean': home_matrix[player].get('min_mean', 0), 
                        'std': home_matrix[player].get('min_std', 0),
                        'restriction': home_matrix[player].get('minutes_restriction_flag', None),
                        'usage': home_matrix[player].get('avg_fga', 0),
                        'usage_boosted': home_matrix[player].get('usage_boosted', False)
                    }
                elif player in away_matrix:
                    payload['player_minutes'][player] = {
                        'team': away_team_full,
                        'mean': away_matrix[player].get('min_mean', 0), 
                        'std': away_matrix[player].get('min_std', 0),
                        'restriction': away_matrix[player].get('minutes_restriction_flag', None),
                        'usage': away_matrix[player].get('avg_fga', 0),
                        'usage_boosted': away_matrix[player].get('usage_boosted', False)
                    }

            payload['sim_results'] = {
                'home_team': home_team_full,
                'away_team': away_team_full,
                'avg_home': avg_home,
                'avg_away': avg_away,
                'event_id': event_id,
            }

        finally:
            conn.close()
            payload['game_logs'] = output_buffer.getvalue()
            
    return payload

# ── W6: this season's matchup data, with the old value logged next to it ──

MATCHUP_LOG_FIELDS = ['game_date', 'player', 'opponent', 'side', 'season', 'mult', 'raw',
                      'old_mult', 'with_defender', 'w_team', 'tracked', 'clipped',
                      'team_def_mult', 'opp_def_rtg', 'league_rtg']


def _live_matchup(player, opponent_full, side, payload):
    """W6: matchup multiplier from this season's Synergy (blended under 15 games), and a
    log row next to the pre-W6 value (last season, team only). Returns the multiplier."""
    from simulator.context_builder import matchup_details, previous_season, season_of
    try:
        det = matchup_details(player, opponent_full, game_date=CURRENT_GAME_DATE)
        old = matchup_details(player, opponent_full, season=previous_season(season_of(CURRENT_GAME_DATE)))
    except Exception as e:   # never lose a game over the matchup layer
        print(f"[ALERT WARN] matchup: {player} vs {opponent_full} failed ({e}) -> neutral 1.0")
        return 1.0
    payload.setdefault('matchup_rows', []).append({
        'game_date': CURRENT_GAME_DATE, 'player': player, 'opponent': opponent_full, 'side': side,
        'season': det['season'], 'mult': round(det['mult'], 4), 'raw': round(det['raw'], 4),
        'old_mult': round(old['mult'], 4), 'with_defender': round(det['with_defender'], 4),
        'w_team': det['w_team'], 'tracked': round(det['tracked'], 3),
        'clipped': int(abs(det['raw'] - det['mult']) > 1e-9),
    })
    return det['mult']


def write_matchup_log(rows, game_date, base_dir=None):
    """W6: logs/<month>/matchup/matchup_<date>.csv, one row per simulated player. The
    latest run of a slate is the record (W1), so the file is rewritten. Never raises."""
    if not rows:
        return None
    import csv
    try:
        month = datetime.strptime(game_date, '%Y-%m-%d').strftime('%B').lower()
        folder = os.path.join(base_dir or os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                              'logs', month, 'matchup')
        os.makedirs(folder, exist_ok=True)
        path = os.path.join(folder, f'matchup_{game_date}.csv')
        with open(path, 'w', newline='', encoding='utf-8') as f:
            w = csv.DictWriter(f, fieldnames=MATCHUP_LOG_FIELDS, extrasaction='ignore')
            w.writeheader()
            w.writerows(rows)
        changed = sum(1 for r in rows if abs(r['mult'] - r['old_mult']) > 1e-9)
        clipped = sum(r.get('clipped', 0) for r in rows)
        print(f"[MATCHUP] {len(rows)} players: season {rows[0]['season']}, {changed} changed vs last season, "
              f"{clipped} clipped -> {path}")
        return path
    except Exception as e:
        alert('WARN', 'matchup_log', f"matchup log not written ({e}) -> predictions unaffected")
        return None


def write_scoreboard_file(rows, errors, game_date, base_dir=None):
    """R5: logs/<month>/scoreboard/sim_<date>.csv (ml/sim_scoreboard.py), one WARN per game
    whose rows failed in the worker. Never raises."""
    try:
        from ml.sim_scoreboard import write_sim_file
        for err in errors:
            alert('WARN', 'scoreboard', f"no sim rows for {str(err)[:200]} -> predictions unaffected")
        return write_sim_file(rows, game_date, base_dir)
    except Exception as e:
        alert('WARN', 'scoreboard', f"sim file not written ({e}) -> predictions unaffected")
        return None


def _init_worker(game_date):
    """R33: pool workers start fresh (Python 3.14 starts them with 'forkserver'), import this
    module themselves and so would take today's US-Eastern date, not the slate date the
    main program set (for example with --date). The pool calls this in every worker first."""
    global CURRENT_GAME_DATE
    CURRENT_GAME_DATE = game_date


def _worker_date():
    """R33: the slate date a worker uses (for the test)."""
    return CURRENT_GAME_DATE


def worker_pool(max_workers=None):
    """R33: the worker pool of the live run; every worker gets the main program's slate date."""
    return ProcessPoolExecutor(max_workers=max_workers or os.cpu_count(),
                               initializer=_init_worker, initargs=(CURRENT_GAME_DATE,))


FORM_TYPE_NAMES = {'001': 'preseason', '003': 'All-Star', '004': 'playoffs', '005': 'play-in',
                   '006': 'Cup final'}


def form_window_report(players, team_ids, game_date, limit=15, db_path=None):
    """W7: how many of tonight's simulated players and teams have games outside
    settings.FORM_GAME_TYPES among their last `limit` games, counted on the old (unfiltered)
    windows: player rows since 2024-25 with minutes (before the trade filter), team games
    in the last year. Prints one [FORM] line (scheduled log only). Read-only; never raises.
    Returns the counts."""
    try:
        keep = set(getattr(settings, 'FORM_GAME_TYPES', ('002', '006')))
        mode = getattr(settings, 'FORM_GAME_FILTER', 'off')
        names, teams = sorted(set(players)), sorted({int(t) for t in team_ids})
        since = (datetime.strptime(game_date[:10], '%Y-%m-%d') - timedelta(days=365)).strftime('%Y-%m-%d')
        conn = sqlite3.connect(f"file:{db_path or DB_PATH}?mode=ro", uri=True)
        try:
            p_rows = conn.execute(
                f"SELECT player_name, game_id, game_date FROM box_scores WHERE player_name IN "
                f"({','.join('?' * len(names))}) AND minutes IS NOT NULL AND minutes != '0:00' "
                f"AND season >= '2024-25' AND game_date < ?", (*names, game_date[:10])).fetchall() if names else []
            t_rows = conn.execute(
                f"SELECT team_id, game_id, MAX(game_date) FROM box_scores WHERE game_date >= ? "
                f"AND game_date < ? AND team_id IN ({','.join('?' * len(teams))}) GROUP BY team_id, game_id",
                (since, game_date[:10], *teams)).fetchall() if teams else []
        finally:
            conn.close()

        def windows(rows):
            by = {}
            for key, gid, d in rows:
                by.setdefault(key, []).append((str(d), str(gid)))
            return {k: [g for _, g in sorted(v, reverse=True)[:limit]] for k, v in by.items()}

        counts = {}
        p_hit = 0
        for gids in windows(p_rows).values():
            bad = [g[:3] for g in gids if g[:3] not in keep]
            p_hit += bool(bad)
            for t in bad:
                counts[t] = counts.get(t, 0) + 1
        t_hit = sum(1 for gids in windows(t_rows).values() if any(g[:3] not in keep for g in gids))
        kinds = ', '.join(f"{FORM_TYPE_NAMES.get(t, t)} {n}" for t, n in sorted(counts.items())) or 'none'
        action = 'filtered' if mode == 'on' else 'still counted (switch off)'
        print(f"[FORM] W7 filter {mode}: {p_hit} of {len(names)} simulated players and {t_hit} of "
              f"{len(teams)} teams have skipped game types in their last {limit} "
              f"(player-games: {kinds}) -> {action}")
        return {'players': p_hit, 'teams': t_hit, 'player_games': counts, 'mode': mode}
    except Exception as e:
        alert('WARN', 'form_windows', f"count of non-competitive window games failed ({e}) "
                                      f"-> predictions unaffected")
        return None


# ── W2: loud, non-fatal checks for the unattended run (utils/run_alerts.py) ──

def read_odds_credits():
    """Credits left on the Odds API key (free call), or None. Never raises."""
    try:
        remaining, _ = get_credits_remaining()
        return remaining
    except Exception as e:
        alert('WARN', 'odds_api', f"could not read credits left: {e}")
        return None


def report_odds_credits(start_remaining=None, n_games=0, warn_below=None):
    """One clear credits line per night, WARN below the threshold, ERROR at 0.
    Returns the credits left (None when unknown)."""
    if warn_below is None:
        import config.settings as _cfg
        warn_below = getattr(_cfg, 'ODDS_CREDITS_WARN', 120)
    remaining = read_odds_credits()
    if remaining is None:
        alert('WARN', 'odds_api', "credits left unknown (no header) -> check the key by hand")
        return None
    used = (start_remaining - remaining) if start_remaining is not None else None
    extra = f" (used tonight: {used}, {n_games} games)" if used is not None else ''
    print(f"[CREDITS] Odds API credits left: {remaining}{extra}")
    if remaining <= 0:
        alert('ERROR', 'odds_api', "0 credits left -> no props, so no prop picks, "
                                    "until the key is topped up or replaced")
    elif remaining < warn_below:
        nights = f", about {remaining // used} more night(s) at tonight's use" if used else ''
        alert('WARN', 'odds_api', f"{remaining} credits left (below {warn_below}){nights} "
                                  f"-> top up or replace the key soon")
    return remaining


def espn_status() -> dict:
    """Why the last ESPN fetch returned what it did (etl/espn_odds.LAST_FETCH_STATUS)."""
    from etl import espn_odds
    return dict(espn_odds.LAST_FETCH_STATUS or {})


def _espn_empty_outcome(st: dict) -> str:
    """ESPN gave no usable games: say why, loudly unless it is a real no-game day."""
    state = st.get('state')
    if state == 'fetch_failed':
        alert('ERROR', 'espn', f"scoreboard fetch failed ({st.get('error')}) -> no predictions tonight")
        return 'failed'
    if state == 'no_games':
        print(f"    [+] No NBA games on the ESPN scoreboard for {CURRENT_GAME_DATE}. Nothing to predict.")
        return 'no_games'
    if state == 'all_started':
        alert('WARN', 'espn', f"all {st.get('n_events')} games had already started -> "
                              f"run too late, no predictions tonight")
        return 'late'
    if state == 'no_odds':
        alert('ERROR', 'espn', f"{st.get('n_events')} games on the scoreboard but none has odds "
                               f"({st.get('n_started')} already started) -> no predictions tonight")
        return 'failed'
    alert('ERROR', 'espn', f"ESPN returned 0 usable games (state {state!r}) -> no predictions tonight")
    return 'failed'


def summarize_props(statuses, n_games):
    """statuses: [(matchup, props_status, http_status)] from the workers.
    Prints '[PROPS] ...' and raises alerts for games without props. Returns the ok count."""
    ok = sum(1 for _, s, _ in statuses if s == 'ok')
    print(f"[PROPS] Odds API props for {ok} of {n_games} games")
    missing = [(m, s, h) for m, s, h in statuses if s != 'ok']
    if any(h in (401, 429) for _, _, h in missing):
        alert('ERROR', 'odds_api', "props call refused (HTTP 401/429): credits used up, "
                                    "key invalid or rate limit -> those games have no props")
    if n_games and ok == 0:
        reasons = sorted({s for _, s, _ in missing}) or ['unknown']
        alert('ERROR', 'odds_api', f"no props for any of {n_games} games ({'; '.join(reasons)[:300]}) "
                                    f"-> no prop picks tonight")
    else:
        for m, s, _ in missing:
            alert('WARN', 'odds_api', f"no props for {m}: {s[:200]}")
    lost = n_games - len(statuses)
    if lost > 0:
        alert('WARN', 'live_ingestion', f"{lost} game(s) crashed in the worker -> "
                                        f"no projections or props for them")
    return ok


def generate_todays_projections(target_date: str = None):
    global CURRENT_GAME_DATE
    if target_date:
        CURRENT_GAME_DATE = target_date
    print(f"[+] Fetching Live Scoreboard/Odds for NBA Games (Slate: {CURRENT_GAME_DATE}) from ESPN...")
    
    # Pre-fetch live injuries — returns (raw_set, normalized_dict)
    injured_raw, injured_normalized = get_injured_players()

    # ── STEP 0: Fetch live odds from ESPN. THIS IS NOW OUR SOURCE OF TRUTH FOR MATCHUPS ──
    # W2: returns 'ok', 'no_games', 'late' (all games started) or 'failed' (no predictions
    # although games were on). main() exits 1 on 'failed' so the night is marked FAILED.
    all_game_odds = {}
    odds_available = False
    try:
        all_game_odds = fetch_espn_odds()
        odds_available = len(all_game_odds) > 0
        if odds_available:
            print(f"    [+] ESPN odds loaded for {len(all_game_odds)} events:")
            for eid, ev in all_game_odds.items():
                print(f"        {ev['away_team']} @ {ev['home_team']}")
            for m in espn_status().get('skipped_no_odds', []):
                alert('WARN', 'espn', f"{m} has no ESPN odds -> not simulated tonight")
        else:
            return _espn_empty_outcome(espn_status())
    except Exception as e:
        print(f"[!] Could not fetch ESPN odds: {e}")
        alert('ERROR', 'espn', f"could not load tonight's games ({e}) -> no predictions tonight")
        return 'failed'

    # Mock the `games` list format using ESPN odds so the rest of the script is unaffected
    from nba_api.stats.static import teams
    nba_teams = teams.get_teams()
    
    # ESPN sometimes uses shortened city names like "LA Clippers" / "LA Lakers"
    # which don't match the NBA API full names. This explicit map fixes those.
    ESPN_NAME_OVERRIDES = {
        'la clippers': 'Los Angeles Clippers',
        'la lakers': 'Los Angeles Lakers',
        'golden state': 'Golden State Warriors',
        'oklahoma city': 'Oklahoma City Thunder',
        'new orleans': 'New Orleans Pelicans',
        'new york': 'New York Knicks',
        'san antonio': 'San Antonio Spurs',
        'portland': 'Portland Trail Blazers',
        'utah': 'Utah Jazz',
        'memphis': 'Memphis Grizzlies',
        'charlotte': 'Charlotte Hornets',
    }
    
    def find_team_by_name(name):
        name_lower = name.lower().strip()
        
        # Step 0: Check explicit overrides for ESPN's non-standard names
        if name_lower in ESPN_NAME_OVERRIDES:
            canonical = ESPN_NAME_OVERRIDES[name_lower].lower()
            for t in nba_teams:
                if t['full_name'].lower() == canonical:
                    return t
        
        # Step 1: Exact full name or nickname match
        for t in nba_teams:
            if t['full_name'].lower() == name_lower or t['nickname'].lower() == name_lower:
                return t
        
        # Step 2: Whole-word match only (avoids "la" matching "atlanta")
        # Split both into word sets and require the NICKNAME to match exactly
        name_words = set(name_lower.split())
        for t in nba_teams:
            full_words = set(t['full_name'].lower().split())
            # Must match the team's NICKNAME word exactly (e.g. "clippers", "hawks")
            if t['nickname'].lower() in name_words:
                return t
            # Or the team's CITY word exactly in the query
            city_words = set(t['city'].lower().split())
            if city_words and city_words.issubset(name_words):
                return t
        
        return None

    games = []
    for odds_dict in all_game_odds.values():
        h_data = find_team_by_name(odds_dict['home_team'])
        a_data = find_team_by_name(odds_dict['away_team'])
        if h_data and a_data:
            games.append({
                'homeTeam': {
                    'teamId': h_data['id'],
                    'teamName': h_data['nickname'],
                    'teamCity': h_data['city'],
                    'teamTricode': h_data['abbreviation']
                },
                'awayTeam': {
                    'teamId': a_data['id'],
                    'teamName': a_data['nickname'],
                    'teamCity': a_data['city'],
                    'teamTricode': a_data['abbreviation']
                }
            })
            
    if not games:
        print("[!] No matched NBA games found between ESPN and local DB.")
        alert('ERROR', 'live_ingestion', f"none of the {len(all_game_odds)} ESPN games matched an NBA team "
                                         f"-> no predictions tonight")
        return 'failed'
    if len(games) < len(all_game_odds):
        alert('WARN', 'live_ingestion', f"{len(all_game_odds) - len(games)} ESPN game(s) matched no NBA team "
                                        f"-> not simulated")

    # ── W8: today's ESPN rosters, saved before the workers start (they read the file) ──
    try:
        from etl.espn_rosters import prepare_rosters
        prepare_rosters(CURRENT_GAME_DATE, TEAM_ID_TO_NAME.values(),
                        source=getattr(settings, 'ROSTER_SOURCE', 'csv'), hand_csv=ROSTER_CSV,
                        max_age_days=getattr(settings, 'ROSTER_MAX_AGE_DAYS', 7))
    except Exception as e:
        print(f"[!] Roster step failed: {e}")
        alert('WARN', 'rosters', f"roster step crashed ({e}) -> simulations read "
                                 f"{os.path.basename(roster_file()[0])}")

    # ── STEP 0b: Fetch Odds API event IDs for player prop lookups ────
    odds_api_events = {}
    start_credits = read_odds_credits()
    try:
        odds_api_events = fetch_event_ids()
    except Exception as e:
        print(f"[!] Could not fetch Odds API event list: {e}")
        print("    Player props will not be available.")
        alert('ERROR', 'odds_api', f"could not fetch the event list ({e}) -> no props tonight")

    conn = get_connection()

    # Accumulators for parlay builder (collected across ALL games)
    all_sim_results = []
    all_player_props = {}          # event_id -> player props
    all_prop_distributions = {}    # player_name -> {'PTS': [...], 'REB': [...], 'AST': [...]}
    all_score_distributions = {}   # event_id -> {'home': [...], 'away': [...]}
    all_player_minutes = {}        # player_name -> {'mean': X, 'std': Y}
    event_id_map = {}              # event_id -> game info for display


    # R28: the defence variant, decided once here (an unreadable params file is a WARN and
    # the night runs legacy), and the shadow track's variant (None = no track)
    from simulator import defence_model
    live_def = defence_model.resolve()
    if live_def['warn']:
        alert('WARN', 'defence', live_def['warn'])
    shadow_def = defence_model.shadow_cfg(live_def)
    print(defence_model.header_line(live_def))
    shadow = {'sim_results': [], 'prop_dists': {}, 'score_dists': {}, 'rows': [], 'errors': [],
              'games': 0}

    # Run in parallel
    _warm_synergy(game_date=CURRENT_GAME_DATE)
    ensure_rerun_schema()   # W1: columns exist before the workers write projections
    print("\n[+] Commencing Parallel Matchup Simulations...")
    props_statuses = []   # W2: (matchup, props_status, http_status) per game
    matchup_rows = []     # W6: per player, new vs old matchup multiplier
    scoreboard_rows = []  # R5: sim summary per player, team and game (ml/sim_scoreboard.py)
    scoreboard_errors = []
    with worker_pool() as executor:   # R33: workers get the slate date
        futures = [executor.submit(process_live_game, game, odds_available, all_game_odds, odds_api_events,
                                   injured_normalized, (live_def, shadow_def)) for game in games]
        
        for future in as_completed(futures):
            try:
                res = future.result()
                # Print the buffered output for this game
                sys.stdout.write(res['game_logs'])
                props_statuses.append((
                    f"{res.get('away_team_full')} @ {res.get('home_team_full')}",
                    res.get('props_status', 'unknown'), res.get('props_http_status')))

                # Merge accumulators
                if res['sim_results']:
                    all_sim_results.append(res['sim_results'])
                
                if res['event_id']:
                    event_id_map[res['event_id']] = {
                        'home_team': res['home_team_full'],
                        'away_team': res['away_team_full']
                    }
                    if res.get('score_dists'):
                        all_score_distributions[res['event_id']] = res['score_dists']
                    if res.get('cached_props'):
                        all_player_props[res['event_id']] = res['cached_props']
                        
                for p, dist in res['prop_dists'].items():
                    all_prop_distributions[p] = dist
                matchup_rows.extend(res.get('matchup_rows', []))
                scoreboard_rows.extend(res.get('scoreboard_rows') or [])
                if res.get('scoreboard_error'):
                    scoreboard_errors.append(res['scoreboard_error'])
                for p, min_data in res['player_minutes'].items():
                    all_player_minutes[p] = min_data
                # R28 shadow track: same merge as live (an excluded game gives no candidates)
                if res.get('shadow_error'):
                    shadow['errors'].append(res['shadow_error'])
                sh = res.get('shadow')
                if sh:
                    shadow['games'] += 1
                    shadow['rows'].extend(sh['rows'])
                    if res['sim_results']:
                        shadow['sim_results'].append({**res['sim_results'], 'avg_home': sh['avg_home'],
                                                      'avg_away': sh['avg_away']})
                    if not res.get('excluded'):
                        shadow['prop_dists'].update(sh['prop_dists'])
                        if res['event_id']:
                            shadow['score_dists'][res['event_id']] = sh['score_dists']
            except Exception as e:
                print(f"[-] Error parsing game from thread: {e}")
                import traceback
                traceback.print_exc()


    conn.close()

    write_matchup_log(matchup_rows, CURRENT_GAME_DATE)
    write_scoreboard_file(scoreboard_rows, scoreboard_errors, CURRENT_GAME_DATE)
    form_window_report({r['player'] for r in scoreboard_rows if r.get('kind') == 'PLAYER'},
                       [g[side]['teamId'] for g in games for side in ('homeTeam', 'awayTeam')],
                       CURRENT_GAME_DATE)

    # W2: how many games got props, and the credits left — one clear line each
    print("")
    summarize_props(props_statuses, len(games))
    report_odds_credits(start_credits, len(games))

    # ══════════════════════════════════════════════════════════════
    #  PARLAY GENERATION — After ALL simulations are complete
    # ══════════════════════════════════════════════════════════════
    all_historical_rates, parlays = None, None   # R28: the shadow track reuses both
    if odds_available and all_game_odds and all_score_distributions:
        print("\n" + "=" * 60)
        print("  🎯 GENERATING OPTIMAL PARLAYS...")
        print("=" * 60)

        try:
            # Compute historical hit rates for all players with prop lines
            all_historical_rates = {}
            for eid, props in all_player_props.items():
                for player_name, player_data in props.items():
                    if player_name in all_historical_rates:
                        continue
                    prop_lines = {}
                    stat_map = {'points': 'PTS', 'rebounds': 'REB', 'assists': 'AST'}
                    for stat_key, sim_key in stat_map.items():
                        if stat_key in player_data:
                            prop_lines[sim_key] = player_data[stat_key]['line']
                    if prop_lines:
                        all_historical_rates[player_name] = get_player_historical_hit_rates(
                            player_name, prop_lines, limit=20
                        )

            parlays = build_parlays(
                all_sim_results=all_sim_results,
                all_game_odds=all_game_odds,
                all_player_props=all_player_props,
                all_prop_distributions=all_prop_distributions,
                all_score_distributions=all_score_distributions,
                all_historical_rates=all_historical_rates,
                all_player_minutes=all_player_minutes,
                game_date=CURRENT_GAME_DATE,
            )

            # W1: this run's parlays are the record for the slate; flag earlier ones
            try:
                from etl.db_manager import _get_conn as _bt_conn
                from database.bet_tracker_schema import ensure_rerun_columns
                from utils.rerun import supersede_parlays
                _c = _bt_conn()
                ensure_rerun_columns(_c)
                _n = supersede_parlays(_c, CURRENT_GAME_DATE, parlays.get('parlay_ids', {}).values())
                _c.commit()
                _c.close()
                if _n:
                    print(f"[+] Re-run: {_n} earlier parlay(s) of {CURRENT_GAME_DATE} marked superseded.")
            except Exception as e:
                print(f"[-] Could not supersede earlier parlays: {e}")

            # Ingest shadow picks for research (Gate 4.C)
            shadow_data = parlays.get('shadow_picks', [])
            if shadow_data:
                game_date = CURRENT_GAME_DATE
                for sp in shadow_data:
                    sp['game_date'] = game_date
                n_shadow = ingest_shadow_picks(shadow_data)
                print(f"\n[+] Logged {n_shadow} filtered picks (REBOUNDS, Banned, Under-EV) to shadow_picks table.")

            # Step 4 (Plans/STEP4_GATES_AUDIT.md): what the cal_prob gate decided / would decide
            # on every prop candidate, for the forward check. CSV only, no DB change.
            _write_step4_shadow(parlays.get('step4_shadow', []), CURRENT_GAME_DATE)

            # P1-3: ML Shadow Pipeline — log XGB inference on every evaluated prop (all_picks + shadow_picks)
            # Runs when ENABLE_ML_SHADOW_TRACKING=True. USE_ML_CALIBRATION stays False.
            import config.settings as cfg_settings
            if getattr(cfg_settings, 'ENABLE_ML_SHADOW_TRACKING', False):
                _ml_log_date = CURRENT_GAME_DATE
                _ml_logged = 0
                # W1: a re-run replaces the earlier run's rows for the same candidates
                from ml.shadow_logger import supersede_ml_shadow
                supersede_ml_shadow(_ml_log_date, [
                    (_p.get('player'), _p.get('stat_category'))
                    for _p in parlays.get('all_picks', []) + parlays.get('shadow_picks', [])
                    if _p.get('type', 'prop') == 'prop'])
                # Log post-gate picks (selected cohort)
                for _p in parlays.get('all_picks', []):
                    if _p.get('type') == 'prop' and _p.get('player') and _p.get('stat_category'):
                        _logged = log_ml_shadow_pick(
                            game_date     = _ml_log_date,
                            player        = _p.get('player'),
                            stat_category = _p.get('stat_category'),
                            direction     = _p.get('direction', 'OVER'),
                            line          = _p.get('line'),
                            projection    = _p.get('projection'),
                            # Step 1: direction-specific raw sim frequency for every cohort
                            sim_confidence= _p.get('raw_sim_freq_pct'),
                            edge_pct      = _p.get('edge_pct'),
                            base_features = None,
                            cohort        = 'selected',
                            conf_stage    = 'raw_dir',
                        )
                        if _logged:
                            _ml_logged += 1
                # Log pre-gate rejects (shadow cohort)
                for _p in parlays.get('shadow_picks', []):
                    if _p.get('player') and _p.get('stat_category'):
                        _logged = log_ml_shadow_pick(
                            game_date     = _ml_log_date,
                            player        = _p.get('player'),
                            stat_category = _p.get('stat_category'),
                            direction     = _p.get('direction', 'OVER'),
                            line          = _p.get('line'),
                            projection    = _p.get('projection'),
                            # Step 1: was the legacy sim_confidence (raw P(OVER) for
                            # early rejects, i.e. wrong side for UNDERs). Use the
                            # direction-specific raw sim frequency instead.
                            sim_confidence= _p.get('raw_sim_freq'),
                            edge_pct      = _p.get('edge_pct'),
                            base_features = None,
                            cohort        = 'shadow',
                            conf_stage    = 'raw_dir',
                        )
                        if _logged:
                            _ml_logged += 1
                if _ml_logged:
                    print(f"\n[P1-3] ML shadow: logged {_ml_logged} picks to ml_shadow_picks.")

            output = format_parlay_output(parlays)
            print(output)

        except Exception as e:
            print(f"\n[!] Error generating parlays: {e}")
            import traceback
            traceback.print_exc()
            alert('ERROR', 'parlay_builder', f"parlay generation failed ({e}) -> no picks published tonight")
    elif not odds_available:
        if not all_game_odds:
            print("\n[!] Skipping parlay generation — Odds API returned no upcoming NBA events.")
            print("    This can happen when games are in progress or the key has no remaining credits.")
            print("    If you haven't set your key: create advanced_model/.env with ODDS_API_KEY=your_key")
        else:
            print("\n[!] Skipping parlay generation — no score distributions collected.")
    else:
        print("\n[!] No matched events found for parlay generation.")
        print(f"    Odds events: {list(all_game_odds.keys())[:3]}")
        print(f"    Sims collected for: {list(all_score_distributions.keys())[:3]}")

    # R28 shadow track: the real gates on the other defence's sims, nothing saved; two files
    # in logs/<month>/shadow_r28/. Never raises: a failure is a WARN, tonight's picks stand.
    if shadow_def is not None:
        from ml.shadow_r28 import run_track
        run_track(CURRENT_GAME_DATE, live_def, shadow_def, shadow, parlays,
                  all_game_odds=all_game_odds, all_player_props=all_player_props,
                  all_historical_rates=all_historical_rates, all_player_minutes=all_player_minutes,
                  n_games=len(games))
    if not all_sim_results:
        alert('ERROR', 'live_ingestion', f"0 of {len(games)} games simulated -> no predictions tonight")
        return 'failed'
    return 'ok'

class TeeLogger:
    def __init__(self, filename):
        self.terminal = sys.stdout
        self.log = open(filename, 'w', encoding='utf-8')
        self.buffer = ""
        self.skip_keywords = [
            "[Synergy]",
            "[MINUTES RESTRICTION]",
            "[B2B FATIGUE]",
            "[TEAM RATINGS]",
            "[Calculated Game Pace:",
            "[BLOWOUT SHIFT]",
            "[CURRENT ROSTER RATING]",
            "[USAGE BOOST]",
            "[INJURY MATRIX]",
            "[SYNERGY COLLAPSE]",
            "[PARLAY EXCLUDED]",
            "[SCOREBOARD]",       # R5: scheduled log only, so the predicts file is unchanged
            "[FORM]",             # W7: same
            "[DEFENCE]",          # R28: same
            "[SHADOW R28]",       # R28 shadow track: same
        ]

    def write(self, message):
        try:
            self.terminal.write(message)
        except UnicodeEncodeError:
            encoding = getattr(self.terminal, 'encoding', 'cp1252') or 'cp1252'
            safe_msg = message.encode(encoding, errors='replace').decode(encoding, errors='replace')
            self.terminal.write(safe_msg)
        self.buffer += message
        while '\n' in self.buffer:
            line, self.buffer = self.buffer.split('\n', 1)
            line_with_nl = line + '\n'
            if any(kw in line_with_nl for kw in self.skip_keywords):
                continue
            self.log.write(line_with_nl)

    def flush(self):
        self.terminal.flush()
        if self.buffer:
            if not any(kw in self.buffer for kw in self.skip_keywords):
                self.log.write(self.buffer)
            self.buffer = ""
        self.log.flush()

def compile_latex_to_pdf(tex_path: str, out_dir: str) -> bool:
    import subprocess
    import shutil
    tex_path = os.path.abspath(tex_path)
    out_dir = os.path.abspath(out_dir)
    stem = os.path.splitext(os.path.basename(tex_path))[0]
    pdf_path = os.path.join(out_dir, stem + '.pdf')

    cmd = None
    if shutil.which('pdflatex') is not None:
        cmd = ['pdflatex', '-interaction=nonstopmode', f'-output-directory={out_dir}', tex_path]
    else:
        try:
            wsl_check = subprocess.run(['wsl', 'which', 'pdflatex'], capture_output=True, text=True)
            if wsl_check.returncode == 0 and '/pdflatex' in wsl_check.stdout:
                def win_to_wsl(p):
                    drive, rest = os.path.splitdrive(p)
                    drive_letter = drive.replace(':', '').lower()
                    return f"/mnt/{drive_letter}" + rest.replace('\\', '/')
                cmd = ['wsl', 'pdflatex', '-interaction=nonstopmode',
                       f'-output-directory={win_to_wsl(out_dir)}', win_to_wsl(tex_path)]
        except Exception:
            pass

    if not cmd:
        print("    [!] pdflatex not found on Windows or WSL.")
        return False

    for _ in range(2):
        subprocess.run(cmd, check=False, capture_output=True)

    if os.path.exists(pdf_path):
        print(f"    [+] PDF compiled: {pdf_path}")
        for ext in ['.aux', '.log', '.tex']:
            f_clean = os.path.join(out_dir, stem + ext)
            if os.path.exists(f_clean):
                try:
                    os.remove(f_clean)
                except OSError:
                    pass
        print(f"    [+] Cleaned up auxiliary files ({stem}.aux, .log, .tex)")
        return True
    else:
        print(f"    [-] pdflatex ran but PDF not found: {pdf_path}")
        return False

def main():
    import argparse
    import config.settings as cfg_settings
    from utils.prediction_paths import get_prediction_filepath, get_prediction_dir
    import shutil
    import subprocess
    
    parser = argparse.ArgumentParser(description='NBA Projection Engine')
    parser.add_argument('--date', type=str, help='Date to simulate (YYYY-MM-DD).')
    parser.add_argument('--mode', choices=['live', 'backtest'], default=None,
                        help='Explicit mode: live or backtest. Required if --date is specified.')
    parser.add_argument('--shadow', action='store_true', help='[DEPRECATED] Formerly ran ML shadow mode. Now a no-op that exits with an error.')
    args = parser.parse_args()

    if args.shadow:
        print("[DEPRECATED] --shadow flag is no longer supported. ML shadow tracking runs automatically via ENABLE_ML_SHADOW_TRACKING=True in settings.py.")
        print("Remove '--shadow' from run_pipeline.sh. Exiting.")
        sys.exit(1)

    global CURRENT_GAME_DATE
    if args.date:
        if not args.mode:
            parser.error("--date requires explicit --mode live or --mode backtest to prevent ambiguous report routing.")
        exec_mode = args.mode
        date_str = args.date
    else:
        exec_mode = args.mode or 'live'
        # Slate date = US-Eastern date at script start (same rule ESPN uses to pick the games)
        date_str = get_effective_date(SCRIPT_START_TIME).strftime('%Y-%m-%d')

    CURRENT_GAME_DATE = date_str

    log_path = get_prediction_filepath(date_str, mode=exec_mode, ext='txt', base_dir=MODEL_DIR)
    out_dir  = get_prediction_dir(date_str, mode=exec_mode, base_dir=MODEL_DIR)
    os.makedirs(out_dir, exist_ok=True)
        
    sys.stdout = TeeLogger(log_path)
    print(f"[+] Execution mode: {exec_mode.upper()} | Date: {date_str}")
    print(f"[+] Script started: {SCRIPT_START_TIME.strftime('%Y-%m-%d %H:%M:%S')} | Slate date (US-Eastern): {date_str}")
    print(f"[+] Routing log to: {log_path}")

    run_outcome = None
    if exec_mode == 'backtest':
        generate_historical_projections(date_str)
    else:
        run_outcome = generate_todays_projections(target_date=date_str)
        if run_outcome == 'failed':
            # W2: no predictions although games were on -> exit 1, the night is marked FAILED
            print("[-] Live run produced no predictions (see the [ALERT ERROR] lines above).")
            sys.exit(1)

    # Fetch time and day when generating reports
    report_gen_time = datetime.now()
    report_gen_str = report_gen_time.strftime('%Y-%m-%d %H:%M:%S')
    print(f"\n[+] Generating {exec_mode} PDF report for {date_str} (Generated at: {report_gen_str})...")
    try:
        _tex_stem = f'predicts_report_{date_str}'
        _tex_path = os.path.join(out_dir, _tex_stem + '.tex')

        subprocess.run([
            sys.executable,
            os.path.join(os.path.dirname(os.path.abspath(__file__)), 'predicts_to_pdf.py'),
            '--input', log_path,
            '--output', _tex_path.replace('.tex', ''),
            '--date', date_str,
            '--generated-at', report_gen_str,
        ], check=True)
        print(f"    [+] LaTeX written to: {_tex_path}")

        compile_latex_to_pdf(_tex_path, out_dir)
    except Exception as e:
        print(f"    [-] Failed to generate PDF report: {e}")


if __name__ == '__main__':
    main()

