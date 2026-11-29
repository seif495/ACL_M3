"""Tests for the haul-weighted training and per-position model variants in scripts/analysis/ml_backtest.py."""
import numpy as np
import pandas as pd

from scripts.analysis import ml_backtest as mb


def _frame(n=1200, seed=0, season="2023-24"):
    rng = np.random.default_rng(seed)
    pos = rng.choice(["GK", "DEF", "MID", "FWD"], size=n, p=[0.1, 0.35, 0.4, 0.15])
    x = rng.normal(size=n)
    # each position responds to the feature differently, so separate models can help
    slope = pd.Series(pos).map({"GK": 0.2, "DEF": 0.5, "MID": 1.5, "FWD": 3.0}).to_numpy()
    y = np.clip(np.round(2 + slope * x + rng.normal(scale=1.0, size=n)), 0, 20)
    df = pd.DataFrame({"f1": x, "total_points": y, "position": pos, "season": season})
    for p_ in ("GK", "DEF", "MID", "FWD"):
        df[f"pos_{p_}__v4"] = (df["position"] == p_).astype(float)
    return df


COLS = ["f1", "pos_GK__v4", "pos_DEF__v4", "pos_MID__v4", "pos_FWD__v4"]


def test_haul_weights_favour_big_returns_and_average_one():
    df = _frame()
    w = mb.haul_weights(df, "balanced")
    assert abs(w.mean() - 1.0) < 1e-9
    zeros = df["total_points"] == 0
    hauls = df["total_points"] >= 9
    assert w[hauls.to_numpy()].mean() > w[zeros.to_numpy()].mean()
    soft = mb.haul_weights(df, "sqrt")
    assert soft.max() / soft.min() < w.max() / w.min()                # the square root is milder
    assert mb._weights(df, {}) is None
    both = mb._weights(df.assign(season=np.where(np.arange(len(df)) % 2, "2023-24", "2022-23")),
                       {"haul": "sqrt", "halflife": 1.0})
    assert both is not None and abs(both.mean() - 1.0) < 1e-9


def test_per_position_regressor_routes_rows_and_pools_the_curve():
    tr, va = _frame(seed=1), _frame(seed=2)
    p = {k: v for k, v in mb.P.items() if k not in ("n_estimators",)}
    m = mb.PerPositionRegressor(n_estimators=60, early_stopping_rounds=10, **p)
    m.fit(tr[COLS], tr["total_points"], eval_set=[(va[COLS], va["total_points"])])
    assert set(m.models) == {"GK", "DEF", "MID", "FWD"}
    curve = m.evals_result()["validation_0"]["rmse"]
    assert len(curve) >= 10 and isinstance(m.best_iteration, int)
    pred = m.predict(va[COLS], iteration_range=(0, m.best_iteration + 1))
    assert pred.shape == (len(va),) and np.isfinite(pred).all()
    # forwards respond most strongly to f1 in the data; their model should too
    fwd = va["position"].to_numpy() == "FWD"
    gk = va["position"].to_numpy() == "GK"
    slope = lambda mask: np.polyfit(va.loc[mask, "f1"], pred[mask], 1)[0]
    assert slope(fwd) > slope(gk)
    assert m.get_booster().get_score(importance_type="gain")


def test_the_training_fold_runs_with_both_new_variants():
    tr, va, te = _frame(seed=3, season="2021-22"), _frame(seed=4, season="2022-23"), _frame(seed=5, season="2023-24")
    both = pd.concat([tr, va])
    p = {**mb.P}
    for spec in ({"per_position": True}, {"haul": "sqrt"}, {"per_position": True, "haul": "balanced"}):
        pe, pr, info = mb._xgb_fold(tr, va, te, both, COLS, p, spec, curve=False)
        assert len(pe) == len(te) == len(pr) and np.isfinite(pe).all() and np.isfinite(pr).all()
        assert info["used_trees"] >= 1
