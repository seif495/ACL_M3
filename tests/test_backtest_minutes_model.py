"""Tests for the expected-minutes decomposition (model "mins3") in scripts/analysis/ml_backtest.py."""
import numpy as np
import pandas as pd

from scripts.analysis import ml_backtest as mb


def _frame(n=3000, seed=0, season="2023-24"):
    rng = np.random.default_rng(seed)
    nailed = rng.uniform(size=n)                      # how often the player starts
    quality = rng.normal(size=n)
    u = rng.uniform(size=n)
    minutes = np.where(u < nailed * 0.85, 90, np.where(u < nailed * 0.85 + 0.1, 25, 0))
    pts = np.where(minutes >= 60, np.clip(np.round(3 + 2 * quality + rng.normal(size=n)), 1, 20),
                   np.where(minutes > 0, np.clip(np.round(1 + 0.5 * quality), 1, 5), 0))
    return pd.DataFrame({"nailed": nailed, "quality": quality, "minutes": minutes.astype(float),
                         "total_points": pts.astype(float), "season": season})


COLS = ["nailed", "quality"]


def test_minutes_classes():
    df = pd.DataFrame({"minutes": [0, 1, 59, 60, 90]})
    assert mb._minutes_class(df).tolist() == [0, 1, 1, 2, 2]


def test_the_minutes_decomposition_runs_and_separates_starters_from_bench():
    tr, va, te = _frame(seed=1, season="2021-22"), _frame(seed=2, season="2022-23"), _frame(seed=3)
    both = pd.concat([tr, va])
    pe, pr, info = mb._mins_fold(tr, va, te, both, COLS, {**mb.P}, {"tree_frac": 0.5})
    assert len(pe) == len(pr) == len(te) and np.isfinite(pe).all() and np.isfinite(pr).all()
    assert set(info["mins_trees"]) == {"cls", "sub", "full"}
    good = te["quality"] > 0.5
    starter, benchwarmer = good & (te["nailed"] > 0.9), good & (te["nailed"] < 0.1)
    assert pe[starter.to_numpy()].mean() > 2 * pe[benchwarmer.to_numpy()].mean()
    # the prediction is the probability-weighted mix: never above the 60+ expectation
    models, counts = mb._mins_es(tr, va, COLS, {**mb.P})
    mix = mb._mins_predict(models, te, COLS)
    full = models["full"].predict(te[COLS])
    assert (mix <= np.maximum(full, 0) + 1e-6).mean() > 0.99
    assert "v4_mins3" in mb.VARIANTS and mb.VARIANTS["v4_mins3"]["model"] == "mins3"
