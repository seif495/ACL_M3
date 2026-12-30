"""The backtest's training-seasons variants: which rows they train on, their weights, and the older
seasons' and 2022-23's data they add."""
import numpy as np
import pandas as pd
import pytest

from scripts.analysis import ml_backtest as bt
from scripts.data import fetch_older_seasons as older


def test_training_seasons():
    pool = ["2020-21", "2021-22", "2022-23", "2023-24", "2024-25"]
    assert bt._training_seasons(pool, {}) == pool
    assert bt._training_seasons(pool, bt.VARIANTS["v4_no2021"]) == pool[1:]
    assert bt._training_seasons(pool, bt.VARIANTS["v4_last3"]) == pool[-3:]


def test_weights():
    df = pd.DataFrame({"season": ["2018-19", "2024-25", "2026-27", "2026-27"]})
    assert bt._weights(df, None) is None
    half = bt._weights(df, 2.0)
    assert half.mean() == pytest.approx(1) and half[1] / half[2] == pytest.approx(0.5) and half[0] / half[2] == pytest.approx(1 / 16)
    rules = bt._weights(df, None, ("2025-26", 3.0))
    assert rules[2] / rules[0] == pytest.approx(3) and rules[0] == rules[1]


def test_only_older_variants_use_the_older_rows():
    with_older = {k for k, v in bt.VARIANTS.items() if v.get("older")}
    assert with_older == {"v4_old", "v4_old_hl4"}
    assert bt.VARIANTS["v4_home21"]["features"].count(bt.HOME_MASKED) == 1
    assert "was_home__v4" not in bt.VARIANTS["v4_home21"]["features"]


def test_missing_xg_fills_only_2022_23(tmp_path):
    h = pd.DataFrame({"season": ["2021-22", "2022-23", "2022-23"], "element": [1.0, 1.0, 2.0], "fixture": [5, 5, 6],
                      "expected_goals": [np.nan] * 3, "starts": [np.nan] * 3})
    path = tmp_path / "xg.csv"
    pd.DataFrame({"element": [1], "fixture": [5], "GW": [20], "expected_goals": [0.7], "starts": [1]}).to_csv(path, index=False)
    out = bt.with_missing_xg(h, str(path))
    assert out["expected_goals"].tolist()[1] == 0.7 and out["expected_goals"].isna().tolist() == [True, False, True]
    assert h["expected_goals"].isna().all()


def test_own_team_comes_from_the_fixture():
    gw = pd.DataFrame({"fixture": [1, 1, 1], "was_home": [True, True, False], "opponent_team": [7, 7, 3]})
    assert older.own_teams(gw).tolist() == [3, 3, 7]


def test_older_rows_keep_column_types():
    feats = pd.DataFrame({"season": ["2020-21"], "GW": [1], "row_id": [0], "euro_club": [True], "x": [1.5]})
    out = bt.add_older_rows(feats, pd.DataFrame({"season": ["2016-17"], "GW": [3]}))
    assert out["season"].tolist() == ["2016-17", "2020-21"]
    assert out["euro_club"].dtype == bool and out["euro_club"].tolist() == [False, True]
    assert pd.api.types.is_integer_dtype(out["row_id"]) and out["x"].isna().tolist() == [True, False]


def test_each_variant_trains_on_its_seasons(monkeypatch):
    seasons = bt.OLDER_SEASONS + bt.SEASONS
    feats = pd.DataFrame({"season": seasons, "GW": 1})
    seen = {}

    def fold(tr, va, te, both, cols, p, spec, curve, adjust=None):
        seen[te["season"].iloc[0]] = (sorted(tr["season"]), va["season"].tolist())
        return np.zeros(len(te)), np.zeros(len(te)), {}

    monkeypatch.setattr(bt, "_xgb_fold", fold)
    monkeypatch.setattr(bt, "_post", lambda te, pred, spec, fit=None: pred)
    monkeypatch.setattr(bt, "score_unit", lambda *a, **k: ({}, {}))
    monkeypatch.setattr(bt, "_seed_line", lambda *a: "")
    monkeypatch.setattr(bt, "SEEDS", (0,))
    monkeypatch.setattr(bt, "INSEASON", ())
    monkeypatch.setattr(bt, "TEST_SEASONS", ["2022-23", "2024-25"])

    def run(name):
        seen.clear()
        bt.run_variant(feats, name, bt.VARIANTS[name])
        return dict(seen)

    assert run("v4_trees05")["2024-25"] == (["2020-21", "2021-22", "2022-23"], ["2023-24"])
    assert run("v4_no2021") == {"2024-25": (["2021-22", "2022-23"], ["2023-24"])}
    assert run("v4_last3")["2024-25"] == (["2021-22", "2022-23"], ["2023-24"])
    assert run("v4_old")["2024-25"] == (bt.OLDER_SEASONS + ["2020-21", "2021-22", "2022-23"], ["2023-24"])
    assert run("v4_old_feats")["2024-25"][0][0] == "2020-21"
