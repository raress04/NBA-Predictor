"""R28: how strongly the opponent's defence scales a shooter's 2P% and 3P%
(Plans/R28_DEFENCE_FIT_AUDIT.md, step 3 of Plans/SIMULATION_FIX_PLAN.md).

Two multipliers act on the same make rates:
  - team defence: get_team_efficiency()['def_multiplier'] (clamp 0.93-1.07)
  - Synergy matchup: the W6 multiplier (_live_matchup / compute_matchup_multiplier)

settings.DEFENCE_MODEL:
  legacy  both at full strength (old behaviour; the factors are returned unchanged)
  fitted  team ** b (b from config/team_defence_params.json) and Synergy ** w
          (w = settings.DEFENCE_SYNERGY_WEIGHT, 0 by owner decision 19.12)

The shadow track (settings.DEFENCE_SHADOW) simulates each live game a second time with
the other variant. shadow_matrices() turns the live matrices into the other variant's by
swapping the defence factors; every other step on 2P%/3P% is a plain multiplication, so
the result equals building the matrices with the other variant (to rounding, 1e-15).
"""
import copy
import json
import random

import config.settings as settings


def load_params(path=None) -> dict:
    """The fit's output. Raises when the file is missing, unreadable or b is not plausible."""
    path = path or settings.DEFENCE_PARAMS_PATH
    with open(path, encoding='utf-8') as f:
        d = json.load(f)
    b = float(d['b'])
    if not 0.0 <= b <= 1.5:
        raise ValueError(f"b = {b} outside 0..1.5")
    return d


def legacy_cfg() -> dict:
    return {'model': 'legacy', 'b': 1.0, 'w': 1.0, 'warn': None, 'source': None}


def resolve(model=None, path=None) -> dict:
    """The defence variant to use: {'model', 'b', 'w', 'warn', 'source'}. 'fitted' with a
    missing or bad params file falls back to legacy and sets 'warn' (the caller alerts)."""
    model = (model or settings.DEFENCE_MODEL).strip().lower()
    if model == 'legacy':
        return legacy_cfg()
    if model != 'fitted':
        raise ValueError(f"DEFENCE_MODEL must be 'legacy' or 'fitted', got {model!r}")
    return fitted_cfg(path)


def fitted_cfg(path=None) -> dict:
    path = path or settings.DEFENCE_PARAMS_PATH
    try:
        d = load_params(path)
    except Exception as e:
        cfg = legacy_cfg()
        cfg['warn'] = f"DEFENCE_MODEL=fitted but {path} could not be read ({e}) -> legacy defence tonight"
        return cfg
    seasons = (d.get('data') or {}).get('seasons') or []
    span = f"{seasons[0][:4]}-{seasons[-1][-2:]} fit" if seasons else 'fit'
    return {'model': 'fitted', 'b': float(d['b']), 'w': float(settings.DEFENCE_SYNERGY_WEIGHT),
            'warn': None, 'source': span}


def team_factor(m: float, cfg: dict) -> float:
    """The opponent team multiplier as applied. legacy returns m itself (bit for bit)."""
    return m if cfg['model'] == 'legacy' else m ** cfg['b']


def synergy_factor(s: float, cfg: dict) -> float:
    """The Synergy multiplier as applied. legacy returns s itself; weight 0 gives 1.0."""
    return s if cfg['model'] == 'legacy' else s ** cfg['w']


def header_line(cfg: dict) -> str:
    if cfg['model'] == 'legacy':
        return "[DEFENCE] R28 legacy: team multiplier and Synergy at full strength"
    syn = 'Synergy weight 0 (logged only)' if cfg['w'] == 0 else f"Synergy multiplier ^{cfg['w']:g}"
    return f"[DEFENCE] R28 fitted: team multiplier ^{cfg['b']:.3f} ({cfg['source']}), {syn}"


def shadow_cfg(live: dict, mode=None, path=None):
    """The variant the shadow track simulates, or None when no track runs.
    auto: only while the live run is fitted (the track is legacy, Synergy on).
    on:   always; with a legacy live run the track is the fitted defence (None if the
          params file cannot be read). off: never."""
    mode = (mode or settings.DEFENCE_SHADOW).strip().lower()
    if mode == 'off':
        return None
    if live['model'] == 'fitted':
        return legacy_cfg()
    if mode == 'on':
        cfg = fitted_cfg(path)
        return cfg if cfg['model'] == 'fitted' else None
    return None


def shadow_matrices(home_matrix: dict, away_matrix: dict, syn_raw: dict, home_opp_m: float,
                    away_opp_m: float, live: dict, shadow: dict):
    """Deep copies of the live matrices with the shadow variant's defence instead of the
    live one. syn_raw: {player: raw Synergy multiplier} (1.0 when missing). home_opp_m is
    the multiplier of the team the home players face (the away team's def_multiplier)."""
    out = []
    for matrix, opp_m in ((home_matrix, home_opp_m), (away_matrix, away_opp_m)):
        new = copy.deepcopy(matrix)
        for p, row in new.items():
            s = syn_raw.get(p, 1.0)
            ratio = ((synergy_factor(s, shadow) * team_factor(opp_m, shadow)) /
                     (synergy_factor(s, live) * team_factor(opp_m, live)))
            row['fg2_pct'] *= ratio
            row['fg3_pct'] *= ratio
        out.append(new)
    return out[0], out[1]


def simulate(home_matrix: dict, away_matrix: dict, is_fast_pace: bool, pace: int, n: int, seed):
    """n games with the given seed; the random state is put back afterwards, so the caller's
    draws do not change. Returns (prop_tracker, home_scores, away_scores), the same lists the
    live loop builds."""
    from simulator.markov_engine import MarkovSimulator
    state = random.getstate()
    try:
        random.seed(seed)
        engine = MarkovSimulator(home_matrix, away_matrix, is_fast_pace=is_fast_pace)
        tracker = {p: {'PTS': [], 'REB': [], 'AST': [], 'FG3M': []}
                   for p in list(home_matrix) + list(away_matrix)}
        home_scores, away_scores = [], []
        for _ in range(n):
            result = engine.run_full_game(pace=pace)
            home_scores.append(result['home_score'])
            away_scores.append(result['away_score'])
            for p, stats in result['player_stats'].items():
                if p in tracker:
                    for k in ('PTS', 'REB', 'AST', 'FG3M'):
                        tracker[p][k].append(stats[k])
        return tracker, home_scores, away_scores
    finally:
        random.setstate(state)
