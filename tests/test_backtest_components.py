"""Tests for the component points model (model "components") in scripts/analysis/ml_backtest.py."""
import numpy as np
import pandas as pd

from scripts.analysis import ml_backtest as mb


def test_component_points_follow_fpl_rules():
    units = {"goals": [1, 1, 1, 1], "assists": [1, 0, 0, 0], "cs": [1, 1, 1, 1], "gc2": [1, 1, 1, 1],
             "saves3": [2, 0, 0, 0], "bonus": [3, 0, 0, 0], "dcp": [0, 2, 2, 2]}
    pos = np.array(["GK", "DEF", "MID", "FWD"])
    new = mb.component_points(units, pos, np.array(["2025-26"] * 4))
    # GK: goal 6 + assist 3 + CS 4 - 1 + saves 2 + bonus 3; DEF: 6 + 4 - 1 + DC 2; MID: 5 + 1 + 2; FWD: 4 + 2
    assert new.tolist() == [17, 11, 8, 6]
    old = mb.component_points(units, pos, np.array(["2024-25"] * 4))
    assert old.tolist() == [17, 9, 6, 4]                       # no DC points before 2025-26


def _frame(n=2500, seed=0, season="2025-26"):
    rng = np.random.default_rng(seed)
    pos = rng.choice(["GK", "DEF", "MID", "FWD"], size=n, p=[0.1, 0.35, 0.4, 0.15])
    att = rng.normal(size=n)
    minutes = np.where(rng.uniform(size=n) < 0.7, 90, np.where(rng.uniform(size=n) < 0.5, 20, 0)).astype(float)
    played = minutes > 0
    goals = (rng.uniform(size=n) < np.clip(0.15 + 0.1 * att, 0, 1)) * played
    df = pd.DataFrame({"att": att, "position": pos, "season": season, "minutes": minutes,
                       "goals_scored": goals.astype(float), "assists": ((rng.uniform(size=n) < 0.1) * played).astype(float),
                       "bonus": ((rng.uniform(size=n) < 0.1) * played * 2).astype(float),
                       "clean_sheets": ((rng.uniform(size=n) < 0.3) * (minutes >= 60)).astype(float),
                       "goals_conceded": (rng.poisson(1.2, size=n) * played).astype(float),
                       "saves": np.where(pos == "GK", rng.poisson(3, size=n) * played, 0).astype(float),
                       "defensive_contribution": np.where(pos == "GK", 0, rng.poisson(8, size=n) * played).astype(float)})
    df["total_points"] = np.round(
        mb.component_points(mb.component_targets(df), df["position"].to_numpy(), df["season"].to_numpy())
        + mb._appearance_actual(df))
    for p_ in ("GK", "DEF", "MID", "FWD"):
        df[f"pos_{p_}"] = (df["position"] == p_).astype(float)
    return df


COLS = ["att", "pos_GK", "pos_DEF", "pos_MID", "pos_FWD"]


def test_the_component_fold_runs_and_attackers_rank_by_goal_threat():
    tr, va, te = _frame(seed=1), _frame(seed=2), _frame(seed=3)
    pe, pr, info = mb._comp_fold(tr, va, te, pd.concat([tr, va]), COLS, {**mb.P}, {"tree_frac": 0.5})
    assert len(pe) == len(pr) == len(te) and np.isfinite(pe).all() and np.isfinite(pr).all()
    assert {"cls", "goals", "assists", "dcp"} <= set(info["comp_trees"])
    fwd = te["position"].to_numpy() == "FWD"
    assert np.corrcoef(te.loc[fwd, "att"], pe[fwd])[0, 1] > 0.3
    assert abs(pe.mean() - te["total_points"].mean()) < 0.6


def test_poisson_objectives_per_component():
    spec = {"comp_objective": "poisson", "comp_params": {"min_child_weight": 10}}
    goals = mb._comp_params({**mb.P}, "goals", spec)
    assert goals["objective"] == "count:poisson" and goals["eval_metric"] == "poisson-nloglik"
    assert goals["min_child_weight"] == 10
    assert mb._comp_params({**mb.P}, "cs", spec)["objective"] == "binary:logistic"
    assert mb._comp_params({**mb.P}, "goals")["objective"] == mb.P["objective"]   # no spec: squared error
    assert set(mb.COMP_OBJECTIVES["poisson"]) == set(mb.COMP_POINTS)


def test_the_poisson_component_fold_runs_and_keeps_the_level():
    tr, va, te = _frame(seed=1), _frame(seed=2), _frame(seed=3)
    spec = {"tree_frac": 0.5, "comp_objective": "poisson"}
    pe, pr, info = mb._comp_fold(tr, va, te, pd.concat([tr, va]), COLS, {**mb.P}, spec)
    assert np.isfinite(pe).all() and np.isfinite(pr).all() and (pe >= 0).all()
    fwd = te["position"].to_numpy() == "FWD"
    assert np.corrcoef(te.loc[fwd, "att"], pe[fwd])[0, 1] > 0.3
    assert abs(pe.mean() - te["total_points"].mean()) < 0.6


def test_dc_fallback_fits_the_dc_model_from_the_refit_rows():
    """Early-stopping seasons without DC counts (as in every backtest fold): the DC model used to be
    skipped; with dc_fallback the refit fits it from the DC rows it holds (here the validation
    season's), which adds about the training rate of DC points to outfield players only."""
    tr, va, te = _frame(seed=1, season="2023-24"), _frame(seed=2, season="2025-26"), _frame(seed=3, season="2026-27")
    tr["defensive_contribution"] = np.nan
    for f in (tr, va, te):
        f["GW"] = np.arange(len(f)) % 38 + 1
    both = pd.concat([tr, va], ignore_index=True)
    spec = {"tree_frac": 0.5, "comp_objective": "poisson"}
    pe_off, pr_off, info_off = mb._comp_fold(tr, va, te, both, COLS, {**mb.P}, spec)
    pe_on, pr_on, info_on = mb._comp_fold(tr, va, te, both, COLS, {**mb.P}, {**spec, "dc_fallback": True})
    assert "dcp" not in info_off["comp_refit_trees"] and info_on["comp_refit_trees"]["dcp"] >= 1
    assert np.allclose(pe_on, pe_off)          # the early-stopped model saw no DC rows either way
    outfield = te["position"].to_numpy() != "GK"
    rate = mb.dc_points_raw(va)[va["position"] != "GK"].mean()
    gain = (pr_on - pr_off)[outfield].mean()
    assert 0.6 * rate < gain < 1.4 * rate, (gain, rate)
    assert np.allclose(pr_on[~outfield], pr_off[~outfield])


def test_dc_trees_needs_enough_gameweeks():
    df = _frame(seed=4, season="2025-26")
    df["GW"] = 1 + (np.arange(len(df)) % 3)            # 3 gameweeks: too few
    assert mb._dc_trees(df, COLS, {**mb.P}, {"comp_objective": "poisson"}) is None
    df["GW"] = 1 + (np.arange(len(df)) % 8)
    assert mb._dc_trees(df, COLS, {**mb.P}, {"comp_objective": "poisson"}, 0.5) >= 1
