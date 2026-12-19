import os

# Stat-specific weights for blending Simulation Confidence and Player History DB Confidence.
# Assists are noisy, so we trust historical hit rate equal to the sim.
# Points and Totals are more reliable in Sims, so we weight Sim higher.
SIM_DB_WEIGHTS = {
    'assists': (0.50, 0.50),
    'rebounds': (0.60, 0.40),
    'points': (0.80, 0.20),
    'totals': (0.80, 0.20),
    'combo': (0.70, 0.30)
}

# ── Banned Combinations ──────────────────────────────────────────
# ISSUE 4 FIX (Stage 0): Reduced from 5 to 2 bans.
# Only keep categories with VERIFIED losing win rates over n>=20 picks.
# REBOUNDS UNDER, POINTS UNDER, TOTAL UNDER removed — premature bans on
# tiny sample sizes that froze the learning loop entirely.
BANNED_COMBINATIONS = {
    # REBOUNDS ban LIFTED 2026-04-07 — 55.1% win rate across 9,291 picks (Jan-Mar 2026)
    # Re-ban if live win rate drops below 52% over next 30 days
    ("SPREAD",   "COVER"),  # 38.5% verified win rate (n=1,204) — confirmed dead weight
}

# ── Per-Category Priors ──────────────────────────────────────────
# Priors derived from real observed win rates in March live data.
# Used for Phase 2.A Beta-posterior confidence calculations.
CATEGORY_PRIORS = {
    "TOTAL_OVER":      0.53,  # updated — 83 picks, 53.0%
    "ASSISTS_OVER":    0.56,  # updated — 9,157 picks, 55.7%
    "ASSISTS_UNDER":   0.56,  # updated — same pool
    "POINTS_OVER":     0.55,  # updated — 9,346 picks, 54.5%
    "POINTS_UNDER":    0.55,  # updated — same pool
    "REBOUNDS_OVER":   0.55,  # updated — 9,291 picks, 55.1% (ban lifted)
    "REBOUNDS_UNDER":  0.55,  # updated — same pool (ban lifted)
    "SPREAD_COVER":    0.38,  # unchanged — banned, kept for logging only
    "DEFAULT":         0.54,  # unchanged
}

# ── Tiered Bias Correction Config (Phase 4.A) ─────────────────────
# Projection value thresholds that separate bench players from starters
PROJECTION_TIERS = {
    "POINTS":   10.0,   # < 10.0 = bench tier, >= 10.0 = starter tier
    "REBOUNDS":  4.0,   # < 4.0  = bench tier, >= 4.0  = starter tier
    "ASSISTS":   3.0,   # < 3.0  = bench tier, >= 3.0  = starter tier
}

# TIERED_BIAS_CORRECTIONS — recomputed 2026-04-07
# Source: retrospective_db.db — retroactive_live (n=8,937+ rows, Jan 1–Mar 24, 2026)
# Previous values (rollback reference):
#   POINTS bench=+1.10, POINTS starter=-0.67
#   REBOUNDS bench=+0.77, REBOUNDS starter=+0.38
#   ASSISTS bench=+0.27, ASSISTS starter=-0.17
#   TOTAL: not previously set
# TIERED_BIAS_CORRECTIONS — recomputed 2026-04-07 from bias_corrections_computed.json
# Source: retrospective_db.db — 29,081 picks Jan–Mar 2026
# TOTAL_high zeroed per spec: negative correction contradicts expected pattern,
#   likely reflects missing injury data in retroactive high-scoring games.
#   Revisit after full injury matrix re-run.
# NOTE (2026-11-06): DEAD CONFIG — nothing reads this dict. Runtime bias came from
# utils/bias.load_all_bias_corrections (projection_outcomes) and is off since Step 2
# (USE_RUNTIME_BIAS). Kept for reference only.
TIERED_BIAS_CORRECTIONS = {
    ('POINTS',   'bench'):   +0.63,    # n=3,811  — computed (JSON)
    ('POINTS',   'starter'): +0.28,    # n=5,889  — computed (JSON)
    ('REBOUNDS', 'bench'):   +0.22,    # n=4,654  — computed (JSON)
    ('REBOUNDS', 'starter'): +0.18,    # n=5,024  — computed (JSON)
    ('ASSISTS',  'bench'):   +0.13,    # n=5,864  — computed (JSON)
    ('ASSISTS',  'starter'): +0.39,    # n=3,635  — computed (JSON)
    ('TOTAL',    'high'):    +0.00,    # n=32  — ZEROED (negative raw: -5.51, spec rule applied)
    ('TOTAL',    'medium'):  +3.39,    # n=41  — computed (JSON, valid)
    ('TOTAL',    'low'):     +10.00,   # n=10  — spec fallback (insufficient data)
}

# ── Confidence Parameters ────────────────────────────────────────
# Updated 2026-04-07 per decision: prior_strength=150 for stronger pull
# toward category priors across 5k simulations.
# Previous: 50 → now 150 (plan item #4)
CONFIDENCE_PRIOR_STRENGTH = 3000  # Multi-objective calibration (ECE, Brier, Var, AUC) on Jan-Mar 2026 retro.
# Baseline: prior=100 -> ECE=0.03470, Brier=0.24814, Var=0.001030, AUC=0.48806
# Selected: prior=3000 -> ECE=0.01549, Brier=0.24678, Var=0.000138, AUC=0.47619
# Rule: smallest prior_strength where ECE/Brier improve AND Var/AUC stay informative.

# Max valuable picks surfaced per day (caps pick volume, improves selectivity)
# Previous: no explicit cap → now 15 (plan item #4)
MAX_VALUABLE_PICKS_PER_DAY = 15

# ── Min Gap Noise Gate (Task P.2) ────────────────────────────
# Reject picks where projection is too close to the bookmaker line.
# Prevents low-conviction noise from entering the live pipeline.
LIVE_MIN_GAP = {
    'POINTS':   2.0,
    'REBOUNDS': 1.8,
    'ASSISTS':  1.5,
    'TOTAL':    5.0,
}

# ── TOTAL Parlay Gate ─────────────────────────────────────────────
# Do NOT use TOTAL as a parlay leg until sample size and MAE thresholds are met.
# Plan item #5: gate lifted when n > 200 AND MAE < 8.0
TOTAL_MIN_PICKS_FOR_PARLAY = 200   # current: ~83 picks — gate CLOSED
TOTAL_MAX_MAE_FOR_PARLAY   = 8.0   # current: ~15.2 MAE — gate CLOSED

# Minimum edge percentage required per category to consider a pick valuable
# (replaces the old flat MIN_EDGE = 2.0 which was not granular enough)
MIN_EDGE = 2.0
EDGE_THRESHOLDS = {
    'POINTS':   3.0,
    'REBOUNDS': 2.5,
    'ASSISTS':  2.0,
    'TOTAL':    3.0,
}

# Max prop confidence cap — raised from 78.0 based on n=29,081 retroactive ml.
MAX_PROP_CONFIDENCE = 82.0

# ── Trade Context + EWMA (Issue 5) ───────────────────────────────
# Minimum post-trade games before switching to new-team-only stats.
# Below this threshold, full career log is used but high_uncertainty=True.
TRADE_CONTEXT_MIN_GAMES   = 5
# After this many games on new team, new-team stats are used exclusively
# with no uncertainty flag.
TRADE_CONTEXT_BLEND_GAMES = 25
# EWMA span: exponential recency weight applied to last N games.
# span=10 means the 10 most recent games carry ~63% of total weight.
EWMA_SPAN = 10

# ── ML Integration Flags (Phase 8 - ML.5) ─────────────────────────
USE_ML_RESIDUAL_CORRECTION = False
USE_ML_CALIBRATION = False
# ML Shadow Tracking switch — enables passive XGB inference logging during normal live run.
# Independent of USE_ML_CALIBRATION. Set True to collect paired (baseline, ML) observations.
ENABLE_ML_SHADOW_TRACKING = True
ML_MODEL_PATH = 'models/'

# ── Parlay / Bankroll Management ─────────────────────────────────
BLOWOUT_SPREAD_THRESHOLD = 9.5  # Ignore picks when estimated spread > 9.5 (garbage time risk)
SPREAD_SAFETY_MARGIN = 3.0       # Safety margin added/subtracted to bookmaker line
LINE_MOVEMENT_BONUS = 5.0        # Max +/-5% confidence adjustment for line movement
USE_KELLY = False                 # Use Kelly criterion for stake sizing
FLAT_STAKE_PCT = 0.002           # 0.2% of bankroll per parlay (used when USE_KELLY=False)
KELLY_FRACTION = 0.25            # Quarter Kelly (fractional)
BANKROLL_HARD_CAP = 0.01         # Max 1% of bankroll per parlay

# ── Synergy Matchup Weighting ────────────────────────────────────
TEAM_WEIGHT = 0.70    # Weight for team-level defense in matchup multiplier
# W6 (2026-12-09): 0.0. The defender part never ran before W6 (its filter kept nobody), and
# "the opponent's lowest PPP" mostly picks a lucky small sample (council, Plans/council/).
# The defender-blended value is still computed and logged (matchup CSV, 'with_defender').
# Weights are normalised, so with 0.0 the multiplier is team-only.
PLAYER_WEIGHT = 0.0   # Weight for individual defender in matchup multiplier

# ── Back-to-Back Fatigue Adjustments ─────────────────────────────
# LEGACY REFERENCE, UNUSED since Step 2 (2026-11-06). These were never applied in
# practice (B2B detection never matched the stored date format) and the data does
# not support them (no shooting drop on B2B — Season-Updates entry 39).
# B2B effects now come from config/adjustment_params.json (see B2B_MODEL below).
B2B_SHOOTING_PENALTY = 0.96
B2B_TOV_BOOST = 1.02

# ── Step 2 switches (Plans/STEP2_IMPLEMENTATION_AUDIT.md) ─────────
# STEP2_PROFILE can be overridden with the environment variable of the same name:
#   'step2'  (default) — new behaviour
#   'legacy'           — pre-Step-2 behaviour, for A/B replays and rollback
# Code must read these as settings.<NAME> at call time (not `from ... import`),
# so a profile switch in tests / the replay harness takes effect.
STEP2_PROFILE = os.environ.get('STEP2_PROFILE', 'step2').strip().lower()
if STEP2_PROFILE not in ('step2', 'legacy'):
    raise ValueError(f"STEP2_PROFILE must be 'step2' or 'legacy', got {STEP2_PROFILE!r}")
_STEP2_LEGACY = (STEP2_PROFILE == 'legacy')

# A — runtime tiered bias (utils/bias.py). Legacy = the Mar 8-14 2026 offsets.
USE_RUNTIME_BIAS = _STEP2_LEGACY
# B — stage-2 prop gate scale: 'raw' tests the raw direction-specific sim share
#     (same number as stage 1); 'legacy' tests the prior-3000 posterior + 75% rule.
CONFIDENCE_GATE = 'legacy' if _STEP2_LEGACY else 'raw'
# C — back-to-back: 'fitted' (measured role effects) or 'off' (legacy reality: never fired).
B2B_MODEL = 'off' if _STEP2_LEGACY else 'fitted'
# D — returning players: 'fitted' (minutes table) or 'legacy' (18/24/30 caps + rust).
RETURNING_MODEL = 'legacy' if _STEP2_LEGACY else 'fitted'
# Fitted parameters written by scripts/fit_adjustments.py
ADJUSTMENT_PARAMS_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'adjustment_params.json')
# Stamped on shadow_picks rows so analyses can split pre/post Step 2.
SHADOW_MODEL_VERSION = 'ERA_3' if _STEP2_LEGACY else 'ERA_3_STEP2'

# ── T2 (Plans/T2_T3_IMPLEMENTATION_AUDIT.md): player rate shrinkage ──
# 'fitted' — attempt-based shrinkage from config/shrinkage_params.json (scripts/fit_shrinkage.py)
# 'legacy' — old formula: CONFIDENCE_PRIOR_STRENGTH (3000) counted in games -> every
#            player ~league average. Env override SHRINKAGE_MODEL; STEP2_PROFILE=legacy forces it.
SHRINKAGE_MODEL = 'legacy' if _STEP2_LEGACY else os.environ.get('SHRINKAGE_MODEL', 'fitted').strip().lower()
if SHRINKAGE_MODEL not in ('fitted', 'legacy'):
    raise ValueError(f"SHRINKAGE_MODEL must be 'fitted' or 'legacy', got {SHRINKAGE_MODEL!r}")
SHRINKAGE_PARAMS_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'shrinkage_params.json')

# ── T2b: engine calibration (free-throw rule + fitted shooting penalties) ──
# Follows SHRINKAGE_MODEL unless ENGINE_CALIBRATION is set: the legacy engine errors
# offset the legacy (league-average) shrinkage, so the two must move together.
#   'v2'     — FT rule matches each player's FTA/FGA; fitted usage/injury penalties
#   'legacy' — old FT rule (foul chance = fta_per_fga on every miss) and old penalties
ENGINE_CALIBRATION = os.environ.get('ENGINE_CALIBRATION',
                                    'v2' if SHRINKAGE_MODEL == 'fitted' else 'legacy').strip().lower()
if ENGINE_CALIBRATION not in ('v2', 'legacy'):
    raise ValueError(f"ENGINE_CALIBRATION must be 'v2' or 'legacy', got {ENGINE_CALIBRATION!r}")

# ── Step 3: probability calibration (Plans/STEP3_CALIBRATION_AUDIT.md) ──
# Turns the raw sim share into a calibrated win probability (cal_prob, model M4,
# config/prob_calibration.json, fitted by scripts/fit_calibration.py).
#   'off'    — exactly as before Step 3
#   'shadow' — cal_prob computed and logged on every prop candidate; decisions unchanged
#   'on'     — EV edge and parlay ranking use cal_prob; the stale category penalty
#              (get_category_calibration, last season's picks) is switched off
# Owner (2026-11-10): shadow until 2026-11-17 inclusive, then owner decides 'on'.
PROB_CALIBRATION = 'off' if _STEP2_LEGACY else os.environ.get('PROB_CALIBRATION', 'shadow').strip().lower()
if PROB_CALIBRATION not in ('off', 'shadow', 'on'):
    raise ValueError(f"PROB_CALIBRATION must be 'off', 'shadow' or 'on', got {PROB_CALIBRATION!r}")
PROB_CALIBRATION_PATH = os.environ.get(
    'PROB_CALIBRATION_PATH',   # override only for out-of-sample replays
    os.path.join(os.path.dirname(os.path.abspath(__file__)), 'prob_calibration.json'))

# ── Synergy cache (Plans/STEP4_GATES_AUDIT.md P0) ─────────────────
# Synergy tables came from stats.nba.com on every run and in every worker, so a replay of
# the same date gave different sims depending on whether the API answered (F9).
#   daily  : read database/cache/synergy/; refresh a table only if its file is > 24 h old (live default)
#   frozen : always use the cached file when one exists (replays: same input every run)
#   off    : old behaviour, always call the API
SYNERGY_CACHE = os.environ.get('SYNERGY_CACHE', 'daily').strip().lower()
if SYNERGY_CACHE not in ('daily', 'frozen', 'off'):
    raise ValueError(f"SYNERGY_CACHE must be 'daily', 'frozen' or 'off', got {SYNERGY_CACHE!r}")
SYNERGY_CACHE_DIR = os.environ.get(
    'SYNERGY_CACHE_DIR',
    os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'database', 'cache', 'synergy'))
SYNERGY_CACHE_MAX_AGE_H = 24

# ── W8: rosters (Plans/W8_ROSTERS_AUDIT.md, etl/espn_rosters.py) ──
# Every live run saves ESPN's 30 rosters as database/cache/rosters/rosters_<slate>.csv and
# prints what changed. Which roster the simulations read:
#   espn : the newest saved ESPN day, at most ROSTER_MAX_AGE_DAYS old; else the hand CSV
#          (live default since 10.12, owner approved)
#   csv  : the hand-kept database/rosters.csv (old behaviour; ESPN still saved for comparison)
ROSTER_SOURCE = os.environ.get('ROSTER_SOURCE', 'espn').strip().lower()
if ROSTER_SOURCE not in ('csv', 'espn'):
    raise ValueError(f"ROSTER_SOURCE must be 'csv' or 'espn', got {ROSTER_SOURCE!r}")
ROSTER_MAX_AGE_DAYS = 7

# ── W7: only competitive games in the form windows (Plans/SIMULATION_FIX_PLAN.md step 1) ──
# The last-15-game windows (player form, team pace, efficiency, rebounds, roles, usage) and
# the hit-rate windows:
#   off : old behaviour, every game in box_scores counts (preseason 001, All-Star 003,
#         playoffs 004, play-in 005, NBA Cup final 006 included)
#   on  : only the game types in FORM_GAME_TYPES count; the window reaches further back
#         (default since the Dec 19 run, owner 19.12; rollback: set the default to 'off')
FORM_GAME_FILTER = os.environ.get('FORM_GAME_FILTER', 'on').strip().lower()
if FORM_GAME_FILTER not in ('off', 'on'):
    raise ValueError(f"FORM_GAME_FILTER must be 'off' or 'on', got {FORM_GAME_FILTER!r}")
# 002 regular season, 006 NBA Cup final (owner 19.12: it counts). Left out: preseason 001,
# All-Star 003, playoffs 004 and play-in 005 (owner 19.12: playoffs are a different game;
# the play-in is treated like the playoffs).
FORM_GAME_TYPES = ('002', '006')

# ── R28: opponent defence counted once (Plans/R28_DEFENCE_FIT_AUDIT.md, plan step 3) ──
# Two multipliers scale every shooter's 2P% and 3P%: the opponent's team defence
# (get_team_efficiency, clamp 0.93-1.07) and the Synergy matchup multiplier.
#   legacy : old behaviour, both at full strength
#   fitted : team multiplier ** b (b from config/team_defence_params.json, written by
#            scripts/fit_team_defence.py) and Synergy multiplier ** DEFENCE_SYNERGY_WEIGHT
#            (0, owner 19.12: choice A; the W6 matchup log still writes the raw value)
# If the params file cannot be read, the run uses legacy and writes an [ALERT WARN] line.
DEFENCE_MODEL = os.environ.get('DEFENCE_MODEL', 'legacy').strip().lower()
if DEFENCE_MODEL not in ('legacy', 'fitted'):
    raise ValueError(f"DEFENCE_MODEL must be 'legacy' or 'fitted', got {DEFENCE_MODEL!r}")
DEFENCE_SYNERGY_WEIGHT = 0.0
DEFENCE_PARAMS_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'team_defence_params.json')
# R28 shadow track: every live game is simulated a second time with the other defence
# (same seed), the real gates run on it without saving, and the result goes to
# logs/<month>/shadow_r28/ (files only, never the database).
#   auto : only while DEFENCE_MODEL is fitted (the track is then Synergy on, the old defence)
#   on   : always (with legacy live, the track is the fitted defence). Default from the
#          Dec 19 re-run (owner 19.12: the fitted defence picks in shadow next to the live engine)
#   off  : never
DEFENCE_SHADOW = os.environ.get('DEFENCE_SHADOW', 'on').strip().lower()
if DEFENCE_SHADOW not in ('auto', 'on', 'off'):
    raise ValueError(f"DEFENCE_SHADOW must be 'auto', 'on' or 'off', got {DEFENCE_SHADOW!r}")

# ── R35: who counts as "missing" in the injury matrix (Plans/R35_INJURY_MATRIX_AUDIT.md) ──
# The missing list feeds the synergy-collapse rule (3+ stars or starters missing -> no picks)
# and the fitted shooting adjustment. Live runs only; replays keep the old rule.
#   off : old behaviour, every player with 4+ of the team's last 15 games who is not in
#         tonight's lineup (traded, waived and healthy bench players included)
#   on  : only players on tonight's roster who are on tonight's injury list
#         (live default from the Dec 13 run, owner approved 13.12)
INJURY_MATRIX_FILTER = os.environ.get('INJURY_MATRIX_FILTER', 'on').strip().lower()
if INJURY_MATRIX_FILTER not in ('off', 'on'):
    raise ValueError(f"INJURY_MATRIX_FILTER must be 'off' or 'on', got {INJURY_MATRIX_FILTER!r}")

# ── Step 4: pick filters on cal_prob (Plans/STEP4_GATES_AUDIT.md) ──
#   raw   : today's gate chain (default)
#   step4 : bet a prop only if cal_prob beats break-even by the fitted margin, plus the
#           filters kept by scripts/fit_gates.py; ranked by EV (config/gate_params.json)
# In 'raw' mode the step4 verdict is still computed and logged for every candidate
# (STEP4_SHADOW), so it can be judged on live slates before it is switched on.
GATE_MODEL = os.environ.get('GATE_MODEL', 'raw').strip().lower()
if GATE_MODEL not in ('raw', 'step4'):
    raise ValueError(f"GATE_MODEL must be 'raw' or 'step4', got {GATE_MODEL!r}")
if GATE_MODEL == 'step4' and PROB_CALIBRATION == 'off':
    raise ValueError("GATE_MODEL=step4 needs PROB_CALIBRATION 'shadow' or 'on' (it gates on cal_prob)")
GATE_PARAMS_PATH = os.environ.get(
    'GATE_PARAMS_PATH', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'gate_params.json'))
STEP4_SHADOW = os.environ.get('STEP4_SHADOW', '1') != '0'

# W2 (2026-11-25): warn when the Odds API key has fewer credits left than this.
# 120 = about 2 full nights at the old 6 credits per game, ~5 nights at 3 per game ('eu' only).
ODDS_CREDITS_WARN = int(os.environ.get('ODDS_CREDITS_WARN', '120'))
# W2: prepare_analyze grades recent live nights whose grading failed, but only from this
# slate date on. Older gaps (Nov 19, Nov 21) are a one-off data change for the owner to approve.
GRADING_CATCHUP_FROM = os.environ.get('GRADING_CATCHUP_FROM', '2026-11-25')

def is_allowed(category: str, direction: str) -> bool:
    """Returns True if the category/direction combination is not banned."""
    return (category.upper(), direction.upper()) not in BANNED_COMBINATIONS

def get_prior(category: str, direction: str) -> float:
    """Returns the prior_mean for a specific category/direction."""
    key = f"{category.upper()}_{direction.upper()}"
    return CATEGORY_PRIORS.get(key, CATEGORY_PRIORS["DEFAULT"])
