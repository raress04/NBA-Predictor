"""
context_builder.py
Merges matrix_builder.py and synergy_tracker.py
"""

import functools
import sqlite3
import pandas as pd
import numpy as np
import os
from config import settings

DB_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'database', 'nba_data.db')

# ── League-Average Priors (2024-25 season averages) ──────────────
# Used for Bayesian regression — small-sample player stats are pulled
# toward these values to reduce noise from hot/cold streaks.
LEAGUE_PRIORS = {
    'fg2_pct': 0.525,      # league-avg 2pt FG%
    'fg3_pct': 0.145,      # league-avg 3PM per total FGA (≈ 0.363 3PT% × 0.40 freq)
                           # NOTE: Markov engine stores fg3_pct as fg3m/fga, then divides
                           # by p_shoot_3 internally to get per-attempt probability
    'ft_pct':  0.782,      # league-avg FT%
    'tov_rate': 0.130,     # league-avg TOV rate per possession
    'p_shoot_3': 0.40,     # league-avg fraction of FGA that are 3s
    'fta_per_fga': 0.27,   # league-avg FTA / FGA ratio
}

# LEGACY ONLY (SHRINKAGE_MODEL='legacy'): the old code reused the PICK-CONFIDENCE prior
# (settings.CONFIDENCE_PRIOR_STRENGTH = 3000) as player shrinkage, counted in games —
# the T2 bug. Fitted mode uses config/shrinkage_params.json instead (see below).
PRIOR_STRENGTH = settings.CONFIDENCE_PRIOR_STRENGTH


def _bayesian_shrink(player_value: float, league_mean: float, n_games: int) -> float:
    """
    LEGACY shrinkage (settings.SHRINKAGE_MODEL == 'legacy'): pulls player_value toward
    league_mean with strength CONFIDENCE_PRIOR_STRENGTH counted in GAMES. With 3000 and
    <= 15 games the player's own number gets ~0.5% weight (T2 bug, 2026-11-06).
    """
    return (player_value * n_games + league_mean * PRIOR_STRENGTH) / (n_games + PRIOR_STRENGTH)


# ── T2 (2026-11-06): fitted, attempt-based shrinkage ─────────────
# rate = (made + prior * k) / (attempts + k), k in attempts of that stat.
# k and the league priors come from config/shrinkage_params.json
# (scripts/fit_shrinkage.py, re-run each season).
_SHRINK_CACHE = {'mtime': None, 'params': None}


def load_shrinkage_params() -> dict:
    """Fitted shrinkage params, or None if the file is missing/unreadable (cached by mtime)."""
    path = settings.SHRINKAGE_PARAMS_PATH
    try:
        mtime = os.path.getmtime(path)
    except OSError:
        return None
    if _SHRINK_CACHE['mtime'] != mtime:
        try:
            import json
            with open(path, encoding='utf-8') as f:
                _SHRINK_CACHE['params'] = json.load(f)['stats']
        except (OSError, ValueError, KeyError):
            _SHRINK_CACHE['params'] = None
        _SHRINK_CACHE['mtime'] = mtime
    return _SHRINK_CACHE['params']


def _shrink_counts(made: float, attempts: float, prior: float, k: float) -> float:
    den = attempts + k
    return (made + prior * k) / den if den > 0 else prior


def get_connection():
    return sqlite3.connect(DB_PATH)


def form_games_sql(column: str = 'game_id') -> str:
    """W7 (Plans/SIMULATION_FIX_PLAN.md step 1): SQL condition that keeps only the game
    types in settings.FORM_GAME_TYPES in a form window, e.g.
    " AND substr(game_id, 1, 3) IN ('002', '004', '005')". Empty when FORM_GAME_FILTER is
    'off' (old behaviour). Read at call time; goes inside the window query, before its LIMIT,
    so a filtered window reaches further back instead of holding fewer games."""
    if getattr(settings, 'FORM_GAME_FILTER', 'off') != 'on':
        return ''
    types = tuple(getattr(settings, 'FORM_GAME_TYPES', ()))
    if not types or not all(isinstance(t, str) and len(t) == 3 and t.isdigit() for t in types):
        raise ValueError(f"FORM_GAME_TYPES must be 3-digit game-id prefixes, got {types!r}")
    return f" AND substr({column}, 1, 3) IN ({', '.join(repr(t) for t in types)})"


def get_player_stats_matrix(player_name: str, limit: int = 82, before_date: str = None,
                             current_team_id: int = None) -> dict:
    '''
    Retrieves the last N games for a specific player and calculates their
    percentage weights for the Markov Simulation Engine.
    '''
    conn = get_connection()
    
    date_filter = "AND game_date < ?" if before_date else ""
    form_sql = form_games_sql()       # W7: competitive games only (switch, default off)
    date_filter += form_sql
    params = [player_name]
    if before_date: params.append(before_date)
    params.append(limit)

    # Phase 1: Try current + previous season (2024-25 onwards) for fresh data
    query = f'''
    SELECT
        fgm, fga, fg3m, fg3a, ftm, fta,
        oreb, dreb, ast, stl, blk, tov, pts, minutes,
        team_id, game_date
    FROM box_scores
    WHERE player_name = ? AND minutes IS NOT NULL AND minutes != '0:00'
    AND season >= '2024-25' {date_filter}
    ORDER BY game_date DESC
    LIMIT ?
    '''
    df = pd.read_sql_query(query, conn, params=params)
    
    # Phase 2: If insufficient data (<10 games), extend to 2023-24
    if len(df) < 10:
        query_fallback = f'''
        SELECT 
            fgm, fga, fg3m, fg3a, ftm, fta, 
            oreb, dreb, ast, stl, blk, tov, pts, minutes,
            team_id, game_date
        FROM box_scores
        WHERE player_name = ? AND minutes IS NOT NULL AND minutes != '0:00'
        AND season >= '2023-24' {date_filter}
        ORDER BY game_date DESC
        LIMIT ?
        '''
        df = pd.read_sql_query(query_fallback, conn, params=params)

    # W7: a player with no competitive game at all (a rookie in October has only preseason
    # games) keeps the old, unfiltered window instead of dropping out of the simulation
    form_fallback = False
    if df.empty and form_sql:
        df = pd.read_sql_query(query_fallback.replace(form_sql, ''), conn, params=params)
        form_fallback = not df.empty

    conn.close()

    if df.empty:
        raise ValueError(f"No stats found for {player_name} in the local database. Ensure backfiller has run.")

    from config.settings import TRADE_CONTEXT_MIN_GAMES, TRADE_CONTEXT_BLEND_GAMES, EWMA_SPAN

    # Sort ascending so EWMA sees oldest → newest
    df = df.sort_values('game_date').reset_index(drop=True)

    # ── Trade Context ─────────────────────────────────────────────
    # If current_team_id is provided, filter to post-trade games when possible.
    high_uncertainty = False
    if current_team_id is not None and 'team_id' in df.columns:
        post_trade = df[df['team_id'] == current_team_id]
        n_post = len(post_trade)
        if n_post >= TRADE_CONTEXT_MIN_GAMES:
            df = post_trade.reset_index(drop=True)
            high_uncertainty = (n_post < TRADE_CONTEXT_BLEND_GAMES)
        else:
            # Insufficient post-trade data — use full log but flag it
            high_uncertainty = True

    n_games = len(df)

    # ── EWMA Recency Weighting ────────────────────────────────────
    # Exponential weights replace the old linear 2.0→1.0 scheme.
    # span=EWMA_SPAN means the last ~10 games carry ~63% of total weight.
    # Values are per-game means from the EWMA tail (iloc[-1]).
    ewma_kw = dict(span=EWMA_SPAN, adjust=False)
    ewma_fgm  = df['fgm'].ewm(**ewma_kw).mean().iloc[-1]
    ewma_fga  = df['fga'].ewm(**ewma_kw).mean().iloc[-1]
    ewma_fg3m = df['fg3m'].ewm(**ewma_kw).mean().iloc[-1]
    ewma_fg3a = df['fg3a'].ewm(**ewma_kw).mean().iloc[-1]
    ewma_ftm  = df['ftm'].ewm(**ewma_kw).mean().iloc[-1]
    ewma_fta  = df['fta'].ewm(**ewma_kw).mean().iloc[-1]
    ewma_oreb = df['oreb'].ewm(**ewma_kw).mean().iloc[-1]
    ewma_dreb = df['dreb'].ewm(**ewma_kw).mean().iloc[-1]
    ewma_ast  = df['ast'].ewm(**ewma_kw).mean().iloc[-1]
    ewma_stl  = df['stl'].ewm(**ewma_kw).mean().iloc[-1]
    ewma_blk  = df['blk'].ewm(**ewma_kw).mean().iloc[-1]
    ewma_tov  = df['tov'].ewm(**ewma_kw).mean().iloc[-1]
    ewma_pts  = df['pts'].ewm(**ewma_kw).mean().iloc[-1]

    # Reconstruct totals dict scaled to n_games for Bayesian shrinkage downstream
    # (shrinkage uses n_games as the effective count, so totals = mean * n_games)
    totals = {
        'fgm':  ewma_fgm  * n_games,
        'fga':  ewma_fga  * n_games,
        'fg3m': ewma_fg3m * n_games,
        'fg3a': ewma_fg3a * n_games,
        'ftm':  ewma_ftm  * n_games,
        'fta':  ewma_fta  * n_games,
        'oreb': ewma_oreb * n_games,
        'dreb': ewma_dreb * n_games,
        'ast':  ewma_ast  * n_games,
        'stl':  ewma_stl  * n_games,
        'blk':  ewma_blk  * n_games,
        'tov':  ewma_tov  * n_games,
        'pts':  ewma_pts  * n_games,
    }
    weight_sum = n_games  # used downstream for avg_* division


    # Base Metrics (avoid divide by zero)
    total_fga = totals['fga'] if totals['fga'] > 0 else 1
    total_fg3a = totals['fg3a'] if totals['fg3a'] > 0 else 1
    total_fta = totals['fta'] if totals['fta'] > 0 else 1

    matrix = {}

    # 1. Shot Distribution
    raw_p_shoot_3 = totals['fg3a'] / total_fga
    matrix['p_shoot_3'] = _bayesian_shrink(raw_p_shoot_3, LEAGUE_PRIORS['p_shoot_3'], n_games)
    matrix['p_shoot_2'] = 1.0 - matrix['p_shoot_3']

    # 2. Shooting Percentages (Bayesian-regressed)
    raw_fg2 = (totals['fgm'] - totals['fg3m']) / (total_fga - totals['fg3a']) if (total_fga - totals['fg3a']) > 0 else 0.0
    # fg3_pct stored as fg3m/total_fga (NOT fg3m/fg3a) — this is what the Markov engine expects.
    # The engine divides by p_shoot_3 internally to get the per-attempt make probability.
    raw_fg3 = totals['fg3m'] / total_fga
    raw_ft  = totals['ftm'] / total_fta

    matrix['fg2_pct'] = _bayesian_shrink(raw_fg2, LEAGUE_PRIORS['fg2_pct'], n_games)
    matrix['fg3_pct'] = _bayesian_shrink(raw_fg3, LEAGUE_PRIORS['fg3_pct'], n_games)
    matrix['ft_pct']  = _bayesian_shrink(raw_ft,  LEAGUE_PRIORS['ft_pct'],  n_games)

    # 3. Aggressiveness (Bayesian-regressed)
    raw_fta_per_fga = total_fta / total_fga
    matrix['fta_per_fga'] = _bayesian_shrink(raw_fta_per_fga, LEAGUE_PRIORS['fta_per_fga'], n_games)

    # 4. Ball Security & Playmaking Rates
    possessions_used = total_fga + (0.44 * total_fta) + totals['tov']
    if possessions_used == 0:
        possessions_used = 1

    raw_tov_rate = totals['tov'] / possessions_used
    matrix['tov_rate'] = _bayesian_shrink(raw_tov_rate, LEAGUE_PRIORS['tov_rate'], n_games)
    matrix['_shrinkage'] = 'legacy'

    # T2: fitted attempt-based shrinkage replaces the legacy values above.
    if settings.SHRINKAGE_MODEL == 'fitted':
        sp = load_shrinkage_params()
        if sp is None:
            print("  [!] shrinkage_params.json missing — using LEGACY shrinkage (players ~league average)")
        else:
            fg2m = totals['fgm'] - totals['fg3m']
            fg2a = totals['fga'] - totals['fg3a']
            poss = totals['fga'] + 0.44 * totals['fta'] + totals['tov']
            s = lambda name, made, att: _shrink_counts(made, att, sp[name]['prior'], sp[name]['k'])
            matrix['p_shoot_3'] = s('p_shoot_3', totals['fg3a'], totals['fga'])
            matrix['p_shoot_2'] = 1.0 - matrix['p_shoot_3']
            matrix['fg2_pct'] = s('fg2_pct', fg2m, fg2a)
            # Engine contract unchanged: fg3_pct = 3PM per FGA; the engine divides by
            # p_shoot_3, so the per-attempt make chance it uses = the shrunk 3P%.
            matrix['fg3_pct'] = s('fg3_pct_att', totals['fg3m'], totals['fg3a']) * matrix['p_shoot_3']
            matrix['ft_pct'] = s('ft_pct', totals['ftm'], totals['fta'])
            matrix['fta_per_fga'] = s('fta_per_fga', totals['fta'], totals['fga'])
            matrix['tov_rate'] = s('tov_rate', totals['tov'], poss)
            matrix['_shrinkage'] = 'fitted'

    # 5. Per-game averages from EWMA (directly, not divided from totals)
    matrix['avg_reb'] = ewma_oreb + ewma_dreb
    matrix['avg_ast'] = ewma_ast
    matrix['avg_stl'] = ewma_stl
    matrix['avg_blk'] = ewma_blk
    matrix['avg_pts'] = ewma_pts
    matrix['avg_fga'] = ewma_fga

    # 6. Minutes variance
    def parse_minutes(m):
        if pd.isna(m): return 0.0
        if isinstance(m, str) and ':' in m:
            parts = m.split(':')
            return float(parts[0]) + float(parts[1])/60.0
        try:
            return float(m)
        except:
            return 0.0

    df['min_float'] = df['minutes'].apply(parse_minutes)
    matrix['min_std'] = df['min_float'].std() if n_games > 1 else 0.0
    matrix['min_mean'] = df['min_float'].mean()

    # Store metadata for downstream usage rate adjustment
    matrix['_n_games']           = n_games
    matrix['_high_uncertainty']  = high_uncertainty
    if form_fallback:
        matrix['_form_fallback'] = True   # W7: no competitive game, old window used

    return matrix

def get_team_pace(team_id: int, limit: int = 15, before_date: str = None) -> float:
    '''
    Calculates the average number of offensive possessions a team uses per game.
    Basic Formula: FGA + 0.44 * FTA + TOV - OREB
    '''
    conn = get_connection()
    date_filter = "AND game_date < ?" if before_date else ""
    date_filter += form_games_sql()   # W7: competitive games only (switch, default off)
    params = [team_id]
    if before_date: params.append(before_date)
    params.append(limit)

    query = f'''
    SELECT
        game_id,
        SUM(fga) as fga,
        SUM(fta) as fta,
        SUM(tov) as tov,
        SUM(oreb) as oreb
    FROM box_scores
    WHERE team_id = ? {date_filter}
    GROUP BY game_id
    ORDER BY game_date DESC
    LIMIT ?
    '''
    df = pd.read_sql_query(query, conn, params=params)
    conn.close()
    
    if df.empty:
        return 100.0 # Default fallback
        
    df['possessions'] = df['fga'] + (0.44 * df['fta']) + df['tov'] - df['oreb']
    return df['possessions'].mean()


LEAGUE_RTG_FALLBACK = 112.0
LEAGUE_RTG_TEAM_GAMES = 300   # ~150 games, about 10 days of a full schedule


@functools.lru_cache(maxsize=64)
def league_avg_rating(before_date: str = None) -> float:
    """W6: league average points per 100 possessions over the last LEAGUE_RTG_TEAM_GAMES
    regular-season team-games before `before_date` (all games when None), from our box
    scores. Same formula and same averaging (mean of per-game ratings) as the team
    ratings in get_team_efficiency, so the two are comparable. Early in October the
    window reaches back into last season by itself. Falls back to 112 with < 50 rows."""
    date_filter = "AND game_date < ?" if before_date else ""
    params = ([before_date] if before_date else []) + [LEAGUE_RTG_TEAM_GAMES]
    query = f'''
    SELECT SUM(pts) AS pts, SUM(fga) + 0.44 * SUM(fta) + SUM(tov) - SUM(oreb) AS poss
    FROM box_scores
    WHERE substr(game_id, 1, 3) = '002' AND minutes IS NOT NULL AND minutes != '0:00'
    {date_filter}
    GROUP BY game_id, team_id
    ORDER BY MAX(game_date) DESC
    LIMIT ?
    '''
    try:
        conn = get_connection()
        rows = conn.execute(query, params).fetchall()
        conn.close()
    except Exception as e:
        print(f"[-] League average rating not computed ({e}); using {LEAGUE_RTG_FALLBACK}")
        return LEAGUE_RTG_FALLBACK
    ratings = [100.0 * pts / poss for pts, poss in rows if pts is not None and poss and poss > 0]
    if len(ratings) < 50:
        return LEAGUE_RTG_FALLBACK
    return float(sum(ratings) / len(ratings))


def get_team_efficiency(team_id: int, limit: int = 15, before_date: str = None) -> dict:
    conn = get_connection()
    df_filter = "AND game_date < ?" if before_date else ""
    df_filter += form_games_sql()   # W7: competitive games only (switch, default off)
    params = [team_id]
    if before_date: params.append(before_date)
    params.append(limit)
    
    # Get team's points scored and possessions per game
    off_query = f'''
    SELECT 
        b.game_id,
        SUM(b.pts) as pts_scored,
        SUM(b.fga) as fga,
        SUM(b.fta) as fta,
        SUM(b.tov) as tov,
        SUM(b.oreb) as oreb
    FROM box_scores b
    WHERE b.team_id = ? AND b.minutes IS NOT NULL AND b.minutes != '0:00'
    {df_filter}
    GROUP BY b.game_id
    ORDER BY b.game_date DESC
    LIMIT ?
    '''
    off_df = pd.read_sql_query(off_query, conn, params=params)
    
    # Get opponent's points scored against this team
    def_query = f'''
    SELECT 
        b.game_id,
        SUM(b.pts) as pts_allowed,
        SUM(b.fga) as fga,
        SUM(b.fta) as fta,
        SUM(b.tov) as tov,
        SUM(b.oreb) as oreb
    FROM box_scores b
    WHERE b.game_id IN (
        SELECT DISTINCT game_id FROM box_scores WHERE team_id = ?
        {df_filter}
        ORDER BY game_date DESC LIMIT ?
    )
    AND b.team_id != ?
    AND b.minutes IS NOT NULL AND b.minutes != '0:00'
    GROUP BY b.game_id
    ORDER BY b.game_date DESC
    '''
    def_df = pd.read_sql_query(def_query, conn, params=(team_id, before_date, limit, team_id) if before_date else (team_id, limit, team_id))
    conn.close()
    
    result = {'off_multiplier': 1.0, 'def_multiplier': 1.0}
    
    if off_df.empty or def_df.empty:
        return result
    
    # Offensive rating: points per 100 possessions
    off_df['poss'] = off_df['fga'] + (0.44 * off_df['fta']) + off_df['tov'] - off_df['oreb']
    off_df['off_rtg'] = (off_df['pts_scored'] / off_df['poss']) * 100
    team_off_rtg = off_df['off_rtg'].mean()
    
    # Defensive rating: opponent points per 100 possessions
    def_df['poss'] = def_df['fga'] + (0.44 * def_df['fta']) + def_df['tov'] - def_df['oreb']
    def_df['def_rtg'] = (def_df['pts_allowed'] / def_df['poss']) * 100
    team_def_rtg = def_df['def_rtg'].mean()
    
    # W6: league average computed from our box scores (was a fixed 112.0)
    LEAGUE_AVG_RTG = league_avg_rating(before_date)

    raw_off = team_off_rtg / LEAGUE_AVG_RTG if LEAGUE_AVG_RTG > 0 else 1.0
    raw_def = team_def_rtg / LEAGUE_AVG_RTG if LEAGUE_AVG_RTG > 0 else 1.0
    
    # Clamp multipliers to prevent extreme inflation/deflation from outlier defensive ratings.
    # Without capping, a 119 DefRtg team yields 1.063x which compounds with pace to over-inflate totals.
    result['off_multiplier'] = max(0.93, min(1.07, raw_off))
    result['def_multiplier'] = max(0.93, min(1.07, raw_def))
    result['off_rtg'] = team_off_rtg
    result['def_rtg'] = team_def_rtg
    result['league_rtg'] = LEAGUE_AVG_RTG
    
    return result


def get_team_rebound_efficiency(team_id: int, limit: int = 15, before_date: str = None) -> dict:
    conn = get_connection()
    df_filter = "AND game_date < ?" if before_date else ""
    df_filter += form_games_sql()   # W7: competitive games only (switch, default off)
    
    query = f'''
    SELECT 
        b.team_id,
        SUM(b.dreb) * 1.0 / (SUM(b.dreb) + SUM(o.oreb)) as dreb_pct,
        SUM(b.oreb) * 1.0 / (SUM(b.oreb) + SUM(o.dreb)) as oreb_pct
    FROM box_scores b
    JOIN box_scores o ON b.game_id = o.game_id AND b.team_id != o.team_id
    WHERE b.game_id IN (
        SELECT DISTINCT game_id FROM box_scores WHERE team_id = ?
        {df_filter}
        ORDER BY game_date DESC LIMIT ?
    )
    GROUP BY b.team_id
    '''
    params = (team_id, before_date, limit) if before_date else (team_id, limit)
    df = pd.read_sql_query(query, conn, params=params)
    conn.close()
    
    if df.empty:
        return {'dreb_pct': 0.72, 'oreb_pct': 0.28, 'rebound_modifier': 1.0}
        
    target_row = df[df['team_id'] == team_id]
    if target_row.empty:
        return {'dreb_pct': 0.72, 'oreb_pct': 0.28, 'rebound_modifier': 1.0}
        
    team_dreb = target_row.iloc[0]['dreb_pct']
    team_oreb = target_row.iloc[0]['oreb_pct']
    
    # Calculate league averages roughly from current distribution
    league_dreb = df['dreb_pct'].mean() if len(df) > 1 else 0.72
    
    # Dynamic Scale: If the opponent grabs 76% of defensive rebounds (elite vs avg 72%),
    # the multiplier for our players becomes (1.0 - (0.76 - 0.72) * 2.5) ~ 0.90x
    # If the opponent grabs 68% of defensive rebounds (terrible),
    # the multiplier becomes (1.0 - (0.68 - 0.72) * 2.5) ~ 1.10x
    diff = team_dreb - league_dreb
    modifier = 1.0 - (diff * 2.5)
    
    # Clip extreme values to keep simulation stable
    modifier = float(np.clip(modifier, 0.85, 1.15))
    
    return {
        'dreb_pct': team_dreb,
        'oreb_pct': team_oreb,
        'rebound_modifier': modifier
    }


def get_player_historical_hit_rates(player_name: str, lines: dict, limit: int = 20,
                                    before_date: str = None) -> dict:
    '''
    Given a player name and a dict of prop lines like {'PTS': 25.5, 'REB': 7.5, 'AST': 5.5},
    query the last N games from the CURRENT SEASON and return split-window hit rates.

    Returns per stat:
        hit:        hits over last 20 games
        total:      total games in window
        pct:        hit% over last 20 games (extended)
        recent_hit: hits over last 10 games
        recent_total: games in recent window
        recent_pct: hit% over last 10 games
    Falls back to include previous season if current season has <10 games.

    before_date (Step 2, backtest/replay): only games before it, "current season" =
    the season of before_date. None (live) keeps the original behaviour.
    '''
    conn = get_connection()

    if before_date:
        y, m = int(before_date[:4]), int(before_date[5:7])
        start = y if m >= 9 else y - 1
        season_sql, season_params = "season = ? AND game_date < ?", [f"{start}-{(start + 1) % 100:02d}", before_date[:10]]
        fb_sql, fb_params = "season >= '2023-24' AND game_date < ?", [before_date[:10]]
    else:
        season_sql, season_params = "season = (SELECT MAX(season) FROM box_scores)", []
        fb_sql, fb_params = "season >= '2023-24'", []

    gf = form_games_sql()   # W7: competitive games only (switch, default off)

    def _fetch(lim):
        q = f'''
        SELECT pts, reb, ast, oreb + dreb as total_reb
        FROM box_scores
        WHERE player_name = ? AND minutes IS NOT NULL AND minutes != '0:00'
        AND {season_sql}{gf}
        ORDER BY game_date DESC
        LIMIT ?
        '''
        result = pd.read_sql_query(q, conn, params=[player_name, *season_params, lim])
        if len(result) < 5:
            # Fallback to include previous season
            q_fb = f'''
            SELECT pts, reb, ast, oreb + dreb as total_reb
            FROM box_scores
            WHERE player_name = ? AND minutes IS NOT NULL AND minutes != '0:00'
            AND {fb_sql}{gf}
            ORDER BY game_date DESC
            LIMIT ?
            '''
            result = pd.read_sql_query(q_fb, conn, params=[player_name, *fb_params, lim])
        return result

    df_extended = _fetch(limit)          # last 20 games
    df_recent   = _fetch(min(10, limit)) # last 10 games
    conn.close()

    if df_extended.empty:
        return {}

    stat_col_map = {'PTS': 'pts', 'REB': 'total_reb', 'AST': 'ast'}
    results = {}

    for stat_key, line_val in lines.items():
        col = stat_col_map.get(stat_key)
        if col is None or col not in df_extended.columns:
            continue

        # Extended window (last 20)
        total_ext   = len(df_extended)
        hit_ext     = int((df_extended[col] > line_val).sum())
        pct_ext     = (hit_ext / total_ext * 100) if total_ext > 0 else 0.0

        # Recent window (last 10)
        total_rec   = len(df_recent)
        hit_rec     = int((df_recent[col] > line_val).sum()) if not df_recent.empty else 0
        pct_rec     = (hit_rec / total_rec * 100) if total_rec > 0 else pct_ext

        results[stat_key] = {
            'hit':          hit_ext,
            'total':        total_ext,
            'pct':          pct_ext,       # extended (last 20)
            'recent_hit':   hit_rec,
            'recent_total': total_rec,
            'recent_pct':   pct_rec,       # recent (last 10)
        }

    return results


if __name__ == '__main__':
    try:
        jayson_tatum = get_player_stats_matrix('Jayson Tatum', limit=15)
        print("--- Jayson Tatum Matrix (Last 15 Games) ---")
        for k, v in jayson_tatum.items():
            print(f"{k}: {v:.3f}")
    except ValueError as e:
        print(f"Test failed: {e}")




# --- SYNERGY TRACKER MERGE ---

from nba_api.stats.endpoints import synergyplaytypes
from functools import lru_cache
import pandas as pd
import numpy as np
import time
import random

# ── Synergy fetch with retries (2026-11-18) ──────────────────────
# Each game runs in its own worker process and fetches these tables itself, so
# stats.nba.com gets bursts and single calls time out. Before, one try and a silent
# generic fallback. Now: a few tries with jittered backoff, and after
# SYNERGY_MAX_FAILED_TABLES tables fail every try in this process, the rest are
# skipped (the API is down; waiting on each would add many minutes per worker).
SYNERGY_TRIES = 3
SYNERGY_BACKOFF_S = (5, 15)          # wait before try 2 and try 3 (+ up to 50% jitter)
SYNERGY_TIMEOUT_S = 60
SYNERGY_MAX_FAILED_TABLES = 2
SYNERGY_POLITE_PAUSE_S = 1
_synergy_failed_tables = 0           # per process


def _synergy_cache_path(**kwargs):
    key = '_'.join(str(kwargs.get(k, '')) for k in
                   ('season', 'player_or_team_abbreviation', 'type_grouping_nullable', 'play_type_nullable'))
    return os.path.join(settings.SYNERGY_CACHE_DIR, f"{key}.pkl")


# ── W6 (2026-12-09, Plans/W6_MATCHUP_SEASON_AUDIT.md): the game date's season ──────
# Synergy used to be read for the fixed season '2025-26' all of 2026-27. Now: the season
# of the game date, blended with last season while a team/player has fewer than
# BLEND_FULL_GAMES games. Synergy only serves season-to-date totals, so backtests and
# replays read a dated snapshot taken on or before the game date, or last season only.
BLEND_FULL_GAMES = 15


def season_of(date_str=None) -> str:
    """NBA season ('2026-27') of a 'YYYY-MM-DD' date; default: today's US-Eastern slate.
    October-December belong to the season starting that year, January-September to the
    one that started the year before."""
    if not date_str:
        from utils.slate_date import slate_date
        date_str = slate_date()
    year, month = int(str(date_str)[:4]), int(str(date_str)[5:7])
    start = year if month >= 10 else year - 1
    return f"{start}-{str(start + 1)[2:]}"


def previous_season(season: str) -> str:
    start = int(season[:4]) - 1
    return f"{start}-{str(start + 1)[2:]}"


def _snapshot_root() -> str:
    return os.path.join(settings.SYNERGY_CACHE_DIR, 'snapshots')


def _save_snapshot(path, df, day) -> None:
    """Keep the first copy of a current-season table seen on `day` (slate date), so later
    replays of that date can use what was known then. Never raises."""
    dest = os.path.join(_snapshot_root(), day, os.path.basename(path))
    if os.path.exists(dest):
        return
    try:
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        tmp = f"{dest}.{os.getpid()}.tmp"
        df.to_pickle(tmp)
        os.replace(tmp, dest)
    except Exception as e:
        print(f"[-] Synergy snapshot not saved ({os.path.basename(dest)}): {e}")


def _load_snapshot(key_file, season, as_of):
    """Newest snapshot of `key_file` taken on or before `as_of` within `season`, or None."""
    root = _snapshot_root()
    if not os.path.isdir(root):
        return None
    days = sorted(d for d in os.listdir(root)
                  if len(d) == 10 and d <= as_of and season_of(d) == season
                  and os.path.exists(os.path.join(root, d, key_file)))
    if not days:
        return None
    try:
        return pd.read_pickle(os.path.join(root, days[-1], key_file))
    except Exception as e:
        print(f"[-] Synergy snapshot unreadable ({days[-1]}/{key_file}): {e}")
        return None


def _fetch_synergy(label, sleep=None, as_of=None, **kwargs):
    """One SynergyPlayTypes table, through the disk cache (settings.SYNERGY_CACHE, P0 of
    Plans/STEP4_GATES_AUDIT.md). A fresh cached file is used as is; otherwise the API is
    called (with retries) and a good result is saved. If the API fails, an older cached
    file is used before giving up. Returns the DataFrame or None.

    W6: `as_of` (backtests/replays) reads the newest dated snapshot on or before that date
    for its own season, never the live table (season-to-date totals would leak later
    games); None when there is no such snapshot. A completed season's table is final, so
    its cached copy is used whatever its age. A current-season table is also snapshotted
    under today's slate date."""
    season = kwargs.get('season')
    path = _synergy_cache_path(**kwargs)
    if as_of and season == season_of(as_of):
        return _load_snapshot(os.path.basename(path), season, as_of)
    mode = getattr(settings, 'SYNERGY_CACHE', 'off')
    if mode == 'off':
        return _fetch_synergy_api(label, sleep=sleep, **kwargs)
    today = None
    current = False
    if season:
        from utils.slate_date import slate_date
        today = slate_date()
        current = season >= season_of(today)
    cached = None
    if os.path.exists(path):
        age_h = (time.time() - os.path.getmtime(path)) / 3600.0
        try:
            cached = pd.read_pickle(path)
        except Exception as e:
            print(f"[-] Synergy cache unreadable ({os.path.basename(path)}): {e}")
        if cached is not None and (mode == 'frozen' or (season and not current)
                                   or age_h < settings.SYNERGY_CACHE_MAX_AGE_H):
            if current and mode == 'daily':
                _save_snapshot(path, cached, today)
            return cached
    df = _fetch_synergy_api(label, sleep=sleep, **kwargs)
    if df is not None:
        try:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            tmp = f"{path}.{os.getpid()}.tmp"
            df.to_pickle(tmp)
            os.replace(tmp, path)          # atomic: parallel workers never read half a file
        except Exception as e:
            print(f"[-] Synergy cache not saved ({os.path.basename(path)}): {e}")
        if current and mode == 'daily':
            _save_snapshot(path, df, today)
        return df
    if cached is not None:
        print(f"[SYNERGY FALLBACK] {label}: API failed, using the cached copy from "
              f"{time.strftime('%Y-%m-%d %H:%M', time.localtime(os.path.getmtime(path)))}.")
        return cached
    return None


def warm_synergy_cache(game_date=None, as_of=None):
    """Load the Synergy tables once in the parent process, before the worker pool starts,
    so the workers read the same files instead of each calling the API.
    W6: the game date's season (or as_of's, for replays) and the season before it."""
    season = season_of(as_of or game_date)
    for s, a in ((season, as_of), (previous_season(season), None)):
        get_league_defensive_data(s, a)
        get_league_offensive_data(s, a)
        get_player_defensive_data(s, a)
    print(f"[+] Synergy season: {season} (blended with {previous_season(season)} under "
          f"{BLEND_FULL_GAMES} games){' as of ' + as_of if as_of else ''}")


def _fetch_synergy_api(label, sleep=None, **kwargs):
    """One SynergyPlayTypes table from the API with retries. Returns the DataFrame, or None
    after every try failed (or the API was already given up on in this process)."""
    global _synergy_failed_tables
    sleep = sleep or time.sleep
    if _synergy_failed_tables >= SYNERGY_MAX_FAILED_TABLES:
        return None
    last_err = None
    for attempt in range(1, SYNERGY_TRIES + 1):
        try:
            df = synergyplaytypes.SynergyPlayTypes(
                per_mode_simple='PerGame', timeout=SYNERGY_TIMEOUT_S, **kwargs
            ).get_data_frames()[0]
            if attempt > 1:
                print(f"[+] Synergy {label}: OK on try {attempt}/{SYNERGY_TRIES}")
            time.sleep(SYNERGY_POLITE_PAUSE_S)   # be nice to the API (only after a real call)
            return df
        except Exception as e:
            last_err = e
            if attempt < SYNERGY_TRIES:
                base = SYNERGY_BACKOFF_S[min(attempt - 1, len(SYNERGY_BACKOFF_S) - 1)]
                print(f"[-] Synergy {label}: try {attempt}/{SYNERGY_TRIES} failed ({type(e).__name__}); retrying")
                sleep(base * (1 + 0.5 * random.random()))
    _synergy_failed_tables += 1
    print(f"[-] Synergy {label}: all {SYNERGY_TRIES} tries failed: {last_err}")
    if _synergy_failed_tables >= SYNERGY_MAX_FAILED_TABLES:
        print(f"[SYNERGY FALLBACK] {_synergy_failed_tables} tables failed in this process; "
              f"skipping the remaining Synergy calls (fallback values used).")
    return None


# Cache defensive and league average stats to avoid slow redundant API calls during simulations
SYNERGY_PLAY_TYPES = ['Isolation', 'PRBallHandler', 'Spotup', 'Transition', 'Handoff']
DEFENDER_MIN_POSS = 50     # W6: total possessions (per game x games), not per game


@lru_cache(maxsize=8)
def get_league_defensive_data(season=None, as_of=None):
    """Team defence by play type: ({team: {play_type: PPP, '_GP': games}}, {play_type: league PPP})."""
    season = season or season_of()
    play_types = SYNERGY_PLAY_TYPES
    team_defense = {}
    league_averages = {}
    fell_back = []

    print(f"[+] Caching NBA Synergy Defensive Play Types ({season})...")
    for pt in play_types:
        try:
            df = _fetch_synergy(f"team defense {pt}", as_of=as_of, player_or_team_abbreviation='T',
                                play_type_nullable=pt, type_grouping_nullable='defensive',
                                season=season)
            if df is None:
                raise RuntimeError("no data after retries" if not as_of else f"no snapshot on or before {as_of}")

            # PPP (Points Per Possession) is our primary defensive metric
            df = df.dropna(subset=['PPP'])

            league_avg_ppp = df['PPP'].mean()
            league_averages[pt] = league_avg_ppp

            # Map Team Name -> PPP for easy lookup
            for _, row in df.iterrows():
                team_name = row['TEAM_NAME']
                if team_name not in team_defense:
                    team_defense[team_name] = {}
                team_defense[team_name][pt] = row['PPP']
                if 'GP' in row and pd.notna(row['GP']):
                    team_defense[team_name]['_GP'] = max(team_defense[team_name].get('_GP', 0), row['GP'])

        except Exception as e:
            print(f"[-] Error tracking Synergy for {pt}: {e}")
            league_averages[pt] = 0.95 # Generic baseline if API fails
            fell_back.append(pt)

    if fell_back:
        print(f"[SYNERGY FALLBACK] team defense: {', '.join(fell_back)} have no team PPP, so the "
              f"matchup multiplier skips them ({len(play_types) - len(fell_back)}/{len(play_types)} play types loaded).")
    return team_defense, league_averages

@lru_cache(maxsize=8)
def get_league_offensive_data(season=None, as_of=None):
    season = season or season_of()
    play_types = SYNERGY_PLAY_TYPES
    league_offense = {}
    fell_back = []

    print(f"[+] Caching NBA Synergy Offensive Play Types (League-wide, {season})...")
    for pt in play_types:
        try:
            df = _fetch_synergy(f"player offense {pt}", as_of=as_of, player_or_team_abbreviation='P',
                                play_type_nullable=pt, type_grouping_nullable='offensive',
                                season=season)
            if df is None:
                raise RuntimeError("no data after retries" if not as_of else f"no snapshot on or before {as_of}")
            league_offense[pt] = df
        except Exception as e:
            print(f"[-] Error caching {pt} offense: {e}")
            league_offense[pt] = pd.DataFrame()
            fell_back.append(pt)

    if fell_back:
        print(f"[SYNERGY FALLBACK] player offense: {', '.join(fell_back)} empty, so the matchup "
              f"multiplier skips them ({len(play_types) - len(fell_back)}/{len(play_types)} play types loaded).")
    return league_offense


# ── Enhancement 7: Individual Defender Tracking ──────────────────
@lru_cache(maxsize=8)
def get_player_defensive_data(season=None, as_of=None):
    """
    Fetches individual player defensive PPP per play type.
    Returns: {player_name|team_name: {play_type: PPP}}
    W6: the old filter kept players with POSS >= 20, but POSS is per game (max ~12), so it
    kept nobody. Now total possessions (POSS x GP) >= DEFENDER_MIN_POSS.
    """
    season = season or season_of()
    play_types = ['Isolation', 'PRBallHandler', 'Spotup']  # Focus on most impactful
    player_defense = {}
    fell_back = []

    print(f"[+] Caching NBA Synergy Individual Defensive Data ({season})...")
    for pt in play_types:
        try:
            df = _fetch_synergy(f"player defense {pt}", as_of=as_of, player_or_team_abbreviation='P',
                                play_type_nullable=pt, type_grouping_nullable='defensive',
                                season=season)
            if df is None:
                raise RuntimeError("no data after retries" if not as_of else f"no snapshot on or before {as_of}")

            df = df.dropna(subset=['PPP'])
            # Only keep players with enough possessions to be meaningful (season totals)
            if 'POSS' in df.columns:
                total = df['POSS'] * (df['GP'] if 'GP' in df.columns else 1)
                df = df[total >= DEFENDER_MIN_POSS]

            for _, row in df.iterrows():
                pname = row.get('PLAYER_NAME', '')
                tname = row.get('TEAM_NAME', '')
                if not pname:
                    continue
                key = f"{pname}|{tname}"
                if key not in player_defense:
                    player_defense[key] = {}
                player_defense[key][pt] = row['PPP']

        except Exception as e:
            print(f"[-] Error fetching individual defensive synergy for {pt}: {e}")
            fell_back.append(pt)

    if fell_back:
        print(f"[SYNERGY FALLBACK] player defense: {', '.join(fell_back)} not loaded "
              f"(team-level defense only for those).")
    print(f"    Loaded individual defensive data for {len(player_defense)} player-team combos.")
    return player_defense


def _get_best_defender_ppp(opponent_team_name, play_type, player_defense):
    """
    Find the best individual defender on the opponent team for a specific play type.
    Returns their PPP if found, else None.
    """
    best_ppp = None
    for key, pt_data in player_defense.items():
        pname, tname = key.split('|', 1)
        if tname.lower() == opponent_team_name.lower() and play_type in pt_data:
            ppp = pt_data[play_type]
            if best_ppp is None or ppp < best_ppp:
                best_ppp = ppp
    return best_ppp


TEAM_WEIGHT = settings.TEAM_WEIGHT     # Weight for team-level defense
PLAYER_WEIGHT = settings.PLAYER_WEIGHT  # Weight for individual defender (W6: 0.0, logged only)
MATCHUP_CLIP = (0.80, 1.25)
_LOG_TEAM_W, _LOG_PLAYER_W = 0.70, 0.30   # the old 70/30 blend, kept for the log column only


def _blend_weight(games) -> float:
    """Weight on this season: games / BLEND_FULL_GAMES, capped at 1 (0 when unknown)."""
    try:
        g = float(games)
    except (TypeError, ValueError):
        return 0.0
    if g != g:   # NaN
        return 0.0
    return max(0.0, min(1.0, g / BLEND_FULL_GAMES))


def _player_share(league_offense, pt, player_name):
    """(POSS_PCT, GP) of a player in one play type, or (None, None)."""
    res = league_offense.get(pt, pd.DataFrame())
    if res is None or res.empty or 'PLAYER_NAME' not in res.columns:
        return None, None
    hit = res[res['PLAYER_NAME'].str.lower() == player_name.lower()]
    if hit.empty:
        return None, None
    row = hit.iloc[0]
    return float(row['POSS_PCT']), row.get('GP')


def _team_mult(team_defense, league_averages, team, pt):
    """(opponent PPP / league PPP, games) for one play type, or (None, None)."""
    td = team_defense.get(team)
    avg = league_averages.get(pt)
    if not td or pt not in td or not avg or avg <= 0:
        return None, None
    return td[pt] / avg, td.get('_GP')


def _mix(cur, old, w):
    """Blend this season (cur, weight w) with last season (old); either may be missing."""
    if cur is None:
        return old
    if old is None or w >= 1.0:
        return cur
    return w * cur + (1.0 - w) * old


@lru_cache(maxsize=4000)
def matchup_details(player_name, opponent_team_name, season=None, game_date=None, as_of=None):
    '''
    Matchup multiplier for one shooter against one opponent, with the parts behind it.
    For each play type: the opponent's PPP allowed / league PPP, weighted by how often the
    player uses that play type; clipped to MATCHUP_CLIP. It scales his 2P% and 3P%.

    W6: `season` given = that season only, no blend (the pre-W6 behaviour when it is
    '2025-26'). Otherwise the season of `as_of or game_date`, blended with the season
    before while the team/player has fewer than BLEND_FULL_GAMES games. `as_of` (replays)
    reads dated snapshots only (see _fetch_synergy).
    Returns {'mult', 'raw', 'team_only', 'with_defender', 'season', 'w_team', 'tracked'}.
    '''
    neutral = {'mult': 1.0, 'raw': 1.0, 'team_only': 1.0, 'with_defender': 1.0,
               'season': season, 'w_team': None, 'tracked': 0.0}
    if season:
        cur_season, prev = season, None
    else:
        cur_season = season_of(as_of or game_date)
        prev = previous_season(cur_season)
    neutral['season'] = cur_season

    cur_def, cur_avg = get_league_defensive_data(cur_season, as_of)
    cur_off = get_league_offensive_data(cur_season, as_of)
    cur_pdef = get_player_defensive_data(cur_season, as_of)
    if prev:
        old_def, old_avg = get_league_defensive_data(prev, None)
        old_off = get_league_offensive_data(prev, None)
    else:
        old_def, old_avg, old_off = {}, {}, {}

    if opponent_team_name not in cur_def and opponent_team_name not in old_def:
        return neutral  # Cannot calculate, neutral multiplier

    total = total_team = total_def = 0.0
    tracked = 0.0
    w_team_seen = None
    try:
        for pt in SYNERGY_PLAY_TYPES:
            f_cur, gp_cur = _player_share(cur_off, pt, player_name)
            f_old, _ = _player_share(old_off, pt, player_name) if prev else (None, None)
            freq = _mix(f_cur, f_old, _blend_weight(gp_cur) if prev else 1.0)
            if not freq or freq <= 0:
                continue
            m_cur, gp_team = _team_mult(cur_def, cur_avg, opponent_team_name, pt)
            m_old, _ = _team_mult(old_def, old_avg, opponent_team_name, pt) if prev else (None, None)
            w_team = _blend_weight(gp_team) if prev else 1.0
            team_mult = _mix(m_cur, m_old, w_team)
            if team_mult is None:
                continue
            if m_cur is not None:
                w_team_seen = w_team

            defender_ppp = _get_best_defender_ppp(opponent_team_name, pt, cur_pdef)
            avg = cur_avg.get(pt)
            if defender_ppp is not None and avg and avg > 0:
                player_mult = defender_ppp / avg
                logged = _LOG_TEAM_W * team_mult + _LOG_PLAYER_W * player_mult
                weights = TEAM_WEIGHT + PLAYER_WEIGHT
                used = ((TEAM_WEIGHT * team_mult + PLAYER_WEIGHT * player_mult) / weights
                        if PLAYER_WEIGHT > 0 and weights > 0 else team_mult)
            else:
                logged = used = team_mult

            total += used * freq
            total_team += team_mult * freq
            total_def += logged * freq
            tracked += freq
    except Exception as e:
        print(f"[-] Error fetching Offensive Synergy for {player_name}: {e}")
        return neutral

    if tracked <= 0:
        return neutral
    # Normalize back up to 1.0 for untracked play types (putbacks, cuts, etc.) and cap
    raw = total / tracked
    clip = lambda v: float(np.clip(v, *MATCHUP_CLIP))
    return {'mult': clip(raw), 'raw': float(raw), 'team_only': clip(total_team / tracked),
            'with_defender': clip(total_def / tracked), 'season': cur_season,
            'w_team': w_team_seen, 'tracked': float(tracked)}


def compute_matchup_multiplier(player_name, opponent_team_name, season=None, game_date=None, as_of=None):
    '''
    Returns a float multiplier (e.g., 0.92 for a tough defensive matchup, 1.08 for a weak one)
    Calculated by matching the player's offensive play-type payload against the opponent's
    specific defensive PPP in those identical play sets. See matchup_details (W6).
    '''
    return matchup_details(player_name, opponent_team_name, season, game_date, as_of)['mult']

if __name__ == '__main__':
    # Test Jayson Tatum vs a good defense (Thunder) vs bad defense
    print(f"Jayson Tatum vs Oklahoma City Thunder: {compute_matchup_multiplier('Jayson Tatum', 'Oklahoma City Thunder'):.3f}x Metric")
    print(f"Jayson Tatum vs Charlotte Hornets: {compute_matchup_multiplier('Jayson Tatum', 'Charlotte Hornets'):.3f}x Metric")

