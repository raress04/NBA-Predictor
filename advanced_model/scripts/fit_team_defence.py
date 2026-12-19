"""
R28 (Plans/R28_DEFENCE_FIT_AUDIT.md, step 3 of Plans/SIMULATION_FIX_PLAN.md): how strongly
does the opponent's team defence really move a shooter's make rate?

Model, per player-game and shot type (2P, 3P):
    makes ~ Binomial(attempts, c[season, type] * p * m ** b)
  p  the engine's own make rate for the player before the game: his last 15 games of the
     form types (settings.FORM_GAME_TYPES), EWMA span 10, fitted shrinkage, as
     context_builder.get_player_stats_matrix computes it
  m  the opponent's team defensive multiplier on that date, as
     context_builder.get_team_efficiency(team, before_date=date) computes it (clamped)
  b  the strength: b = 1 is today's engine, b = 0 means no team defence
  c  a level per season and shot type. It keeps each season's league shooting out of b
     and does NOT go into the engine (the scoring level is plan step 4).

Left out on purpose (they don't depend on the opponent): the trade filter, back-to-back,
returning-player, injury and usage adjustments, and the Synergy multiplier.

Rows: regular season and NBA Cup final player-games (the form types) with 15+ minutes
and 5+ earlier games in the window. Fit on 2019-20 .. 2025-26; each season is also held
out once (b from the other six, the held-out season's level re-fitted for every b), and
2026-27 to date is a last out-of-sample check.

Reads database/nba_data.db read-only. Prints a report; writes
config/team_defence_params.json only with --write (an older file goes to config/archive/).

Run from advanced_model/:
    python3 -m scripts.fit_team_defence            # report only
    python3 -m scripts.fit_team_defence --write
"""

import argparse
import json
import multiprocessing
import os
import shutil
import sqlite3
import sys
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from scipy.optimize import minimize

MODEL_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if MODEL_DIR not in sys.path:
    sys.path.insert(0, MODEL_DIR)

import config.settings as settings  # noqa: E402
from simulator import context_builder as cb  # noqa: E402

NBA_DB = os.path.join(MODEL_DIR, 'database', 'nba_data.db')
OUT_PATH = os.path.join(MODEL_DIR, 'config', 'team_defence_params.json')
FIT_SEASONS = ['2019-20', '2020-21', '2021-22', '2022-23', '2023-24', '2024-25', '2025-26']
CHECK_SEASON = '2026-27'
WINDOW = 15                 # get_player_stats_matrix limit=15, get_team_efficiency limit=15
MIN_WINDOW = 5              # earlier games needed for a row
MIN_MINUTES = 15.0
CLAMP = (0.93, 1.07)        # get_team_efficiency
STATS = ('fgm', 'fga', 'fg3m', 'fg3a', 'ftm', 'fta', 'oreb', 'tov', 'pts')
TYPE_NAMES = ('2P', '3P')


def ro_connect():
    return sqlite3.connect(f"file:{NBA_DB}?mode=ro", uri=True)


def load() -> pd.DataFrame:
    conn = ro_connect()
    df = pd.read_sql("SELECT season, game_id, game_date, team_id, player_name, minutes, "
                     + ', '.join(STATS) + " FROM box_scores", conn)
    conn.close()
    df['gtype'] = df.game_id.str[:3]
    df['d'] = df.game_date.str[:10]
    # engine filter for form windows: minutes IS NOT NULL AND minutes != '0:00'
    df['played'] = df.minutes.notna() & (df.minutes != '0:00')
    df['min_num'] = pd.to_numeric(df.minutes, errors='coerce')
    nulls = int(df.loc[df.played, list(STATS)].isna().sum().sum())
    for c in STATS:
        df[c] = pd.to_numeric(df[c], errors='coerce').fillna(0.0)
    df.attrs['null_stats_in_played_rows'] = nulls
    return df


# ── league average rating: the engine's own function, one call per date ────────────────
def _league(d):
    return d, cb.league_avg_rating(d)


def league_by_date(dates, workers):
    ctx = multiprocessing.get_context('fork')   # workers keep the read-only connection patch
    with ctx.Pool(workers) as pool:
        return dict(pool.map(_league, sorted(dates), chunksize=8))


# ── team defensive multiplier m(team, date), as get_team_efficiency(before_date=date) ──
def team_def_mult(df, types, targets, league):
    """targets: iterable of (team_id, date). Returns {(team_id, date): m}."""
    typed = df[df.gtype.isin(types)]
    games = (typed.sort_values('game_date')
             .drop_duplicates(['team_id', 'game_id'])[['team_id', 'game_id', 'd']])
    pl = typed[typed.played]
    own = pl.groupby(['game_id', 'team_id'])[['pts', 'fga', 'fta', 'tov', 'oreb']].sum()
    own['rows'] = pl.groupby(['game_id', 'team_id']).size()
    tot = own.groupby(level='game_id').sum()
    g = games.join(own, on=['game_id', 'team_id']).fillna({'rows': 0, 'pts': 0, 'fga': 0,
                                                            'fta': 0, 'tov': 0, 'oreb': 0})
    t = tot.reindex(g.game_id.values)
    opp = {c: t[c].to_numpy() - g[c].to_numpy() for c in ('pts', 'fga', 'fta', 'tov', 'oreb', 'rows')}
    poss = opp['fga'] + 0.44 * opp['fta'] + opp['tov'] - opp['oreb']
    with np.errstate(divide='ignore', invalid='ignore'):
        rtg = np.where(opp['rows'] > 0, opp['pts'] / poss * 100.0, np.nan)
    g = g.assign(def_rtg=rtg, own_rows=g['rows'].to_numpy()).sort_values(['team_id', 'd'])

    out = {}
    by_team = {tid: (grp.d.to_numpy(), grp.def_rtg.to_numpy(), grp.own_rows.to_numpy())
               for tid, grp in g.groupby('team_id')}
    for tid, d in targets:
        dates, rtgs, own_rows = by_team.get(tid, (np.array([]), np.array([]), np.array([])))
        i = int(np.searchsorted(dates, d, side='left'))
        win = rtgs[max(0, i - WINDOW):i]
        win = win[~np.isnan(win)]
        has_off = (own_rows[:i] > 0).any() if i else False
        if not has_off or win.size == 0:
            out[(tid, d)] = 1.0
            continue
        lg = league[d]
        raw = win.mean() / lg if lg > 0 else 1.0
        out[(tid, d)] = float(min(CLAMP[1], max(CLAMP[0], raw)))
    return out


# ── player baseline p, as get_player_stats_matrix (EWMA span 10, fitted shrinkage) ─────
def ewma_weight_table(span=None):
    a = 2.0 / ((span or settings.EWMA_SPAN) + 1.0)
    w = np.zeros((WINDOW + 1, WINDOW))
    for n in range(1, WINDOW + 1):
        for lag in range(1, n + 1):   # lag 1 = newest game
            w[n, lag - 1] = (1 - a) ** (n - 1) if lag == n else a * (1 - a) ** (lag - 1)
    return w


def player_baseline(df, types):
    """Rows of played games of the window types, with n (games in the window before this
    game), p2 (2P%) and p3 (3P% per attempt) as the engine would compute them."""
    sp = cb.load_shrinkage_params()
    pr2, k2 = sp['fg2_pct']['prior'], sp['fg2_pct']['k']
    pr3, k3 = sp['fg3_pct_att']['prior'], sp['fg3_pct_att']['k']
    pl = df[df.gtype.isin(types) & df.played].sort_values(['player_name', 'game_date', 'game_id'])
    pl = pl.reset_index(drop=True)
    grp = pl.groupby('player_name', sort=False)
    lags = {c: np.column_stack([grp[c].shift(k).to_numpy() for k in range(1, WINDOW + 1)])
            for c in ('fgm', 'fga', 'fg3m', 'fg3a')}
    oldest_season = np.column_stack([grp['season'].shift(k).to_numpy() for k in range(1, WINDOW + 1)])
    n = (~np.isnan(lags['fga'])).sum(axis=1)
    w = ewma_weight_table()[n]
    ew = {c: np.nansum(lags[c] * w, axis=1) for c in lags}
    fg2m = (ew['fgm'] - ew['fg3m']) * n
    fg2a = (ew['fga'] - ew['fg3a']) * n
    fg3m, fg3a = ew['fg3m'] * n, ew['fg3a'] * n
    den2, den3 = fg2a + k2, fg3a + k3
    pl['n'] = n
    pl['p2'] = np.where(den2 > 0, (fg2m + pr2 * k2) / np.where(den2 > 0, den2, 1), pr2)
    pl['p3'] = np.where(den3 > 0, (fg3m + pr3 * k3) / np.where(den3 > 0, den3, 1), pr3)
    pl['window_oldest_season'] = [row[k - 1] if k else None for row, k in zip(oldest_season, n)]
    return pl


def opponents(df):
    """{(game_id, team_id): opponent team_id} for games with exactly two teams."""
    t = df[['game_id', 'team_id']].drop_duplicates()
    two = t.groupby('game_id').team_id.agg(list)
    two = two[two.map(len) == 2]
    out = {}
    for gid, (a, b) in two.items():
        out[(gid, a)], out[(gid, b)] = b, a
    return out


def build_obs(base, opp_map, mults, seasons):
    rows = base[base.gtype.isin(settings.FORM_GAME_TYPES) & base.season.isin(seasons)
                & (base.min_num >= MIN_MINUTES) & (base.n >= MIN_WINDOW)].copy()
    rows['opp'] = [opp_map.get((g, t)) for g, t in zip(rows.game_id, rows.team_id)]
    rows = rows[rows.opp.notna()]
    rows['m'] = [mults[(int(o), d)] for o, d in zip(rows.opp, rows.d)]
    two = pd.DataFrame({'season': rows.season, 'game_id': rows.game_id, 'type': 0,
                        'y': rows.fgm - rows.fg3m, 'n': rows.fga - rows.fg3a, 'p': rows.p2, 'm': rows.m})
    three = pd.DataFrame({'season': rows.season, 'game_id': rows.game_id, 'type': 1,
                          'y': rows.fg3m, 'n': rows.fg3a, 'p': rows.p3, 'm': rows.m})
    obs = pd.concat([two, three], ignore_index=True)
    obs = obs[(obs.n > 0) & (obs.p > 0) & (obs.p < 1)].reset_index(drop=True)
    return obs, rows


# ── the binomial fit ────────────────────────────────────────────────────────────────────
class Fit:
    """makes ~ Binomial(n, exp(lc[group] + log p + b[type] * log m)); group = season x type."""

    def __init__(self, obs, shared=True):
        self.y, self.n = obs.y.to_numpy(float), obs.n.to_numpy(float)
        self.off, self.lm = np.log(obs.p.to_numpy(float)), np.log(obs.m.to_numpy(float))
        keys = obs.season.astype(str) + '|' + obs.type.astype(str)
        self.groups, self.g = np.unique(keys, return_inverse=True)
        self.t = np.zeros(len(obs), int) if shared else obs.type.to_numpy(int)
        self.nb = 1 if shared else 2
        self.clusters = obs.game_id.to_numpy()

    def _eta(self, lc, b):
        return lc[self.g] + self.off + b[self.t] * self.lm

    def nll(self, lc, b):
        q = np.clip(np.exp(self._eta(lc, b)), 1e-12, 1 - 1e-12)
        return float(-(self.y * np.log(q) + (self.n - self.y) * np.log1p(-q)).sum())

    def fit(self, fixed_b=None):
        """(lc, b, total negative log-likelihood). The optimiser works on the log-loss per
        attempt (scaled), so its tolerances mean the same for every data size."""
        G = len(self.groups)
        s = 1.0 / self.n.sum()
        opts = {'ftol': 1e-14, 'gtol': 1e-10, 'maxiter': 2000}
        lc0 = np.log(np.bincount(self.g, self.y, G) / np.bincount(self.g, self.n * np.exp(self.off), G))
        if fixed_b is not None:
            b = np.full(self.nb, float(fixed_b))

            def f(x):
                q = np.clip(np.exp(self._eta(x, b)), 1e-12, 1 - 1e-12)
                r = self.y - (self.n - self.y) * q / (1 - q)
                return self.nll(x, b) * s, -np.bincount(self.g, r, G) * s
            res = minimize(f, lc0, jac=True, method='L-BFGS-B', options=opts)
            return res.x, b, self.nll(res.x, b)

        def f(x):
            lc, b = x[:G], x[G:]
            q = np.clip(np.exp(self._eta(lc, b)), 1e-12, 1 - 1e-12)
            r = self.y - (self.n - self.y) * q / (1 - q)
            return self.nll(lc, b) * s, np.concatenate([-np.bincount(self.g, r, G),
                                                        -np.bincount(self.t, r * self.lm, self.nb)]) * s
        res = minimize(f, np.concatenate([lc0, np.full(self.nb, 0.5)]), jac=True, method='L-BFGS-B',
                       options=opts)
        return res.x[:G], res.x[G:], self.nll(res.x[:G], res.x[G:])

    def se_b(self, lc, b):
        """Model SE and game-clustered (sandwich) SE of b."""
        G = len(self.groups)
        q = np.clip(np.exp(self._eta(lc, b)), 1e-12, 1 - 1e-12)
        r = self.y - (self.n - self.y) * q / (1 - q)
        w = (self.n - self.y) * q / (1 - q) ** 2
        X = np.zeros((len(q), G + self.nb))
        X[np.arange(len(q)), self.g] = 1.0
        X[np.arange(len(q)), G + self.t] = self.lm
        H = X.T @ (X * w[:, None])
        Hi = np.linalg.inv(H)
        S = pd.DataFrame(X * r[:, None]).groupby(self.clusters).sum().to_numpy()
        V = Hi @ (S.T @ S) @ Hi
        return np.sqrt(np.diag(Hi)[G:]), np.sqrt(np.diag(V)[G:])


def held_out(obs, seasons, shared=True):
    """Leave one season out: b from the other seasons; on the held-out season the level
    (lc) is re-fitted for b = 0, 1 and the trained b. Returns rows of log-loss per attempt."""
    out = []
    for s in seasons:
        train, test = obs[obs.season != s], obs[obs.season == s]
        _, b_tr, _ = Fit(train, shared).fit()
        ft = Fit(test, shared)
        att = test.n.sum()
        row = {'season': s, 'b_train': [round(float(x), 4) for x in b_tr], 'attempts': int(att)}
        for label, bb in (('b0', 0.0), ('b1', 1.0)):
            row[label] = ft.fit(fixed_b=bb)[2] / att
        if shared:
            row['fitted'] = ft.fit(fixed_b=float(b_tr[0]))[2] / att
        out.append(row)
    return out


# ── team-level cross-check ──────────────────────────────────────────────────────────────
def team_level_b(df, opp_map, mults):
    typed = df[df.gtype.isin(settings.FORM_GAME_TYPES) & df.played]
    tg = typed.groupby(['team_id', 'game_id'], as_index=False).agg(
        d=('d', 'first'), game_date=('game_date', 'first'), season=('season', 'first'),
        fgm=('fgm', 'sum'), fga=('fga', 'sum'), fg3m=('fg3m', 'sum'), fg3a=('fg3a', 'sum'))
    tg = tg.sort_values(['team_id', 'game_date', 'game_id']).reset_index(drop=True)
    tg['fg2m'], tg['fg2a'] = tg.fgm - tg.fg3m, tg.fga - tg.fg3a
    grp = tg.groupby('team_id', sort=False)
    for c in ('fg2m', 'fg2a', 'fg3m', 'fg3a'):
        tg[c + '_w'] = grp[c].transform(lambda s: s.shift(1).rolling(WINDOW, min_periods=MIN_WINDOW).sum())
    tg = tg[tg.season.isin(FIT_SEASONS) & tg.fg2a_w.notna()].copy()
    tg['opp'] = [opp_map.get((g, t)) for g, t in zip(tg.game_id, tg.team_id)]
    tg = tg[tg.opp.notna()]
    tg['m'] = [mults.get((int(o), d), np.nan) for o, d in zip(tg.opp, tg.d)]
    tg = tg[tg.m.notna()]
    obs = pd.concat([
        pd.DataFrame({'season': tg.season, 'game_id': tg.game_id, 'type': 0, 'y': tg.fg2m, 'n': tg.fg2a,
                      'p': tg.fg2m_w / tg.fg2a_w, 'm': tg.m}),
        pd.DataFrame({'season': tg.season, 'game_id': tg.game_id, 'type': 1, 'y': tg.fg3m, 'n': tg.fg3a,
                      'p': tg.fg3m_w / tg.fg3a_w, 'm': tg.m})], ignore_index=True)
    obs = obs[(obs.n > 0) & (obs.p > 0) & (obs.p < 1)]
    _, b, _ = Fit(obs, True).fit()
    return float(b[0]), int(len(tg))


# ── checks against the engine's own functions ───────────────────────────────────────────
def _real_m(args):
    tid, d = args
    return tid, d, float(cb.get_team_efficiency(int(tid), before_date=d)['def_multiplier'])


def _real_p(args):
    name, d = args
    m = cb.get_player_stats_matrix(name, limit=WINDOW, before_date=d)
    p3 = m['fg3_pct'] / m['p_shoot_3'] if m['p_shoot_3'] > 0 else float('nan')
    return name, d, float(m['fg2_pct']), float(p3), int(m['_n_games'])


def check_against_engine(mults, base, targets, workers, n_check, seed=0):
    rng = np.random.default_rng(seed)
    tl = sorted(targets)
    pick = [tl[i] for i in rng.choice(len(tl), size=min(n_check, len(tl)), replace=False)]
    ctx = multiprocessing.get_context('fork')
    with ctx.Pool(workers) as pool:
        real = pool.map(_real_m, pick)
    m_diff = max(abs(m - mults[(tid, d)]) for tid, d, m in real)
    # player check: 2026-27 rows whose 15-game window lies inside 2024-25 onwards, the
    # range get_player_stats_matrix reads first (its "season >= '2024-25'" query)
    cand = base[(base.season == CHECK_SEASON) & (base.n == WINDOW)
                & (base.window_oldest_season.astype(str) >= '2024-25')]
    cand = cand.drop_duplicates(['player_name', 'd'])
    rows = cand.iloc[rng.choice(len(cand), size=min(n_check, len(cand)), replace=False)]
    with ctx.Pool(workers) as pool:
        real_p = pool.map(_real_p, list(zip(rows.player_name, rows.d)))
    mine = {(r.player_name, r.d): (r.p2, r.p3) for r in rows.itertuples()}
    p_diff = max(max(abs(p2 - mine[(nm, d)][0]), abs(p3 - mine[(nm, d)][1])) for nm, d, p2, p3, _ in real_p)
    return {'m_pairs': len(real), 'm_max_diff': m_diff, 'p_rows': len(real_p), 'p_max_diff': p_diff}


# ── main ────────────────────────────────────────────────────────────────────────────────
def run(types, df, opp_map, league, label):
    base = player_baseline(df, types)
    fit_rows = base[base.gtype.isin(settings.FORM_GAME_TYPES)
                    & base.season.isin(FIT_SEASONS + [CHECK_SEASON])
                    & (base.min_num >= MIN_MINUTES) & (base.n >= MIN_WINDOW)]
    targets = {(int(opp_map[(g, t)]), d) for g, t, d in zip(fit_rows.game_id, fit_rows.team_id, fit_rows.d)
               if (g, t) in opp_map}
    mults = team_def_mult(df, types, targets, league)
    obs_fit, rows_fit = build_obs(base, opp_map, mults, FIT_SEASONS)
    obs_chk, _ = build_obs(base, opp_map, mults, [CHECK_SEASON])
    return {'label': label, 'base': base, 'targets': targets, 'mults': mults,
            'obs_fit': obs_fit, 'rows_fit': rows_fit, 'obs_chk': obs_chk}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--write', action='store_true', help='write config/team_defence_params.json')
    ap.add_argument('--workers', type=int, default=os.cpu_count())
    ap.add_argument('--check', type=int, default=200, help='pairs checked against the engine')
    args = ap.parse_args()

    cb.get_connection = ro_connect            # every engine call below reads read-only
    settings.FORM_GAME_FILTER = 'on'
    types_on = tuple(settings.FORM_GAME_TYPES)

    df = load()
    print(f"[R28 FIT] box_scores rows {len(df):,}; played rows with a NULL stat: "
          f"{df.attrs['null_stats_in_played_rows']}; window types {types_on}")
    opp_map = opponents(df[df.gtype.isin(types_on)])
    dates = set(df.loc[df.season.isin(FIT_SEASONS + [CHECK_SEASON]), 'd'])
    league = league_by_date(dates, args.workers)

    on = run(types_on, df, opp_map, league, 'W7 on')
    all_types = tuple(sorted(df.gtype.unique()))
    off = run(all_types, df, opp_map, league, 'W7 off')

    chk = check_against_engine(on['mults'], on['base'], on['targets'], args.workers, args.check)
    obs = on['obs_fit']
    print(f"[R28 FIT] rows {len(on['rows_fit']):,} player-games ({FIT_SEASONS[0]} .. {FIT_SEASONS[-1]}), "
          f"{len(obs):,} shot-type rows, {int(obs.n.sum()):,} attempts")
    print(f"  m checked on {chk['m_pairs']} (team, date) pairs against get_team_efficiency: "
          f"max diff {chk['m_max_diff']:.2e}")
    print(f"  p checked on {chk['p_rows']} player-games against get_player_stats_matrix: "
          f"max diff {chk['p_max_diff']:.2e}")
    m = obs.drop_duplicates(['game_id', 'season', 'm']).m
    print(f"  opponent multiplier m: p5 {m.quantile(.05):.3f}, p95 {m.quantile(.95):.3f}, "
          f"at the clamp {(m.isin(CLAMP)).mean():.1%}")

    fs = Fit(obs, shared=False)
    lc2, b2, _ = fs.fit()
    se2_model, se2_clu = fs.se_b(lc2, b2)
    f1 = Fit(obs, shared=True)
    lc1, b1, _ = f1.fit()
    se1_model, se1_clu = f1.se_b(lc1, b1)
    for i, name in enumerate(TYPE_NAMES):
        print(f"  {name}     b = {b2[i]:.3f} (95% CI {b2[i] - 1.96 * se2_clu[i]:.3f} .. "
              f"{b2[i] + 1.96 * se2_clu[i]:.3f}, game-clustered)")
    b = float(b1[0])
    ci = (b - 1.96 * se1_clu[0], b + 1.96 * se1_clu[0])
    print(f"  shared b = {b:.3f} (95% CI {ci[0]:.3f} .. {ci[1]:.3f}, game-clustered; "
          f"model-only SE {se1_model[0]:.3f})")

    ho = held_out(obs, FIT_SEASONS)
    tot = {k: sum(r[k] * r['attempts'] for r in ho) / sum(r['attempts'] for r in ho) for k in ('b0', 'b1', 'fitted')}
    beats0 = sum(r['fitted'] < r['b0'] for r in ho)
    beats1 = sum(r['fitted'] < r['b1'] for r in ho)
    pass_ho = tot['fitted'] < tot['b0'] and tot['fitted'] < tot['b1']
    print(f"  held-out log-loss per attempt, {len(ho)} seasons: b=0 {tot['b0']:.6f} | b=1 {tot['b1']:.6f} | "
          f"fitted {tot['fitted']:.6f} -> {'PASS' if pass_ho else 'FAIL'}")
    print(f"  per season: fitted beats b=0 in {beats0} of {len(ho)}, b=1 in {beats1} of {len(ho)}")
    for r in ho:
        print(f"    {r['season']}: b from the other seasons {r['b_train'][0]:.3f} | b=0 {r['b0']:.6f} "
              f"b=1 {r['b1']:.6f} fitted {r['fitted']:.6f}")

    oc = on['obs_chk']
    fc = Fit(oc, shared=True)
    att = oc.n.sum()
    chk_ll = {k: fc.fit(fixed_b=bb)[2] / att for k, bb in (('b0', 0.0), ('b1', 1.0), ('fitted', b))}
    pass_chk = chk_ll['fitted'] < chk_ll['b0'] and chk_ll['fitted'] < chk_ll['b1']
    print(f"  {CHECK_SEASON} to {df.d.max()} ({len(oc):,} shot-type rows): b=0 {chk_ll['b0']:.6f} | "
          f"b=1 {chk_ll['b1']:.6f} | fitted {chk_ll['fitted']:.6f} -> {'PASS' if pass_chk else 'FAIL'}")

    b_team, n_team = team_level_b(df, opp_map, on['mults'])
    print(f"  team-level cross-check ({n_team:,} team-games): shared b = {b_team:.3f}")
    b_off = float(Fit(off['obs_fit'], True).fit()[1][0])
    print(f"  with the W7-off windows: shared b = {b_off:.3f}")
    verdict = 'PASS' if pass_ho and pass_chk else 'FAIL'
    print(f"[R28 FIT] pass rule 1 (held-out seasons and {CHECK_SEASON}): {verdict}")

    if args.write:
        out = {
            'computed_at': datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
            'source': 'scripts/fit_team_defence.py (Plans/R28_DEFENCE_FIT_AUDIT.md)',
            'model': 'makes ~ Binomial(attempts, c[season, type] * p * m ** b); c not used at runtime',
            'b': round(b, 4), 'b_ci95_clustered': [round(ci[0], 4), round(ci[1], 4)],
            'b_by_type': {n: round(float(b2[i]), 4) for i, n in enumerate(TYPE_NAMES)},
            'data': {'seasons': [FIT_SEASONS[0], FIT_SEASONS[-1]], 'window_types': list(types_on),
                     'player_games': int(len(on['rows_fit'])), 'min_minutes': MIN_MINUTES,
                     'min_window_games': MIN_WINDOW, 'window_games': WINDOW},
            'checks': {'m_vs_engine_max_diff': chk['m_max_diff'], 'p_vs_engine_max_diff': chk['p_max_diff'],
                       'held_out': ho, 'held_out_total': tot, 'check_season': CHECK_SEASON,
                       'check_season_logloss': chk_ll, 'team_level_b': round(b_team, 4),
                       'b_w7_off': round(b_off, 4), 'verdict': verdict},
        }
        if os.path.exists(OUT_PATH):
            arch = os.path.join(MODEL_DIR, 'config', 'archive')
            os.makedirs(arch, exist_ok=True)
            shutil.copy2(OUT_PATH, os.path.join(arch, f"team_defence_params_{datetime.now():%Y%m%d_%H%M%S}.json"))
        with open(OUT_PATH, 'w', encoding='utf-8') as f:
            json.dump(out, f, indent=2)
        print(f"[R28 FIT] written -> {OUT_PATH}")


if __name__ == '__main__':
    main()
