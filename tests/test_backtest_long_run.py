"""The backtest's long-run scoring features read earlier gameweeks only."""
import numpy as np
import pandas as pd
import pytest

from scripts.analysis import ml_backtest as bt


def _history():
    rng = np.random.default_rng(0)
    rows = []
    for season in ("2020-21", "2021-22", "2022-23"):
        for gw in range(1, 7):
            for p in range(8):
                if p == 7 and season != "2022-23":
                    continue                                   # a newcomer with no earlier season
                rows += [dict(season=season, GW=gw, player=f"P{p}", position=("DEF", "MID")[p % 2],
                              minutes=int(rng.choice([0, 30, 90])), total_points=int(rng.integers(0, 12)),
                              threat=float(rng.integers(0, 60)), creativity=float(rng.integers(0, 60)),
                              goals_scored=int(rng.integers(0, 2)), assists=int(rng.integers(0, 2)))
                         for _ in range(2 if gw == 3 else 1)]  # GW3 is a double
    h = pd.DataFrame(rows)
    h["row_id"] = np.arange(len(h))
    return h


def test_only_earlier_gameweeks_count():
    h = _history()
    base = bt.long_run_features(h, h["player"])
    changed = h.copy()
    late = (h.season == "2022-23") & (h.GW >= 3)
    changed.loc[late, ["total_points", "threat", "creativity", "goals_scored", "minutes"]] = 90
    new = bt.long_run_features(changed, h["player"])
    seen = (h.season != "2022-23") | (h.GW <= 3)               # GW3's own rows, both fixtures, too
    pd.testing.assert_frame_equal(base[seen.to_numpy()], new[seen.to_numpy()])
    assert not np.allclose(base["lr_pts"][~seen.to_numpy()], new["lr_pts"][~seen.to_numpy()])


def test_values():
    h = _history()
    f = bt.long_run_features(h, h["player"]).set_index(pd.MultiIndex.from_frame(h[["player", "season", "GW"]]))
    full = h[h.minutes >= 60]
    prior = full[(full.season == "2020-21") & (full.position == "MID")].total_points.mean()
    mine = full[full.player == "P1"]
    earlier = mine[mine.season < "2022-23"]
    so_far = pd.concat([earlier, mine[(mine.season == "2022-23") & (mine.GW < 5)]])
    row = f.loc[("P1", "2022-23", 5)].iloc[0]
    k = bt.LONG_RUN_K
    assert row.lr_pts == pytest.approx((so_far.total_points.sum() + k * prior) / (len(so_far) + k))
    assert row.lr_pts_prev == pytest.approx((earlier.total_points.sum() + k * prior) / (len(earlier) + k))
    last = mine[mine.season == "2021-22"]
    assert row.lr_pts_last == pytest.approx((last.total_points.sum() + k * prior) / (len(last) + k))
    every = h[(h.player == "P1") & (h.season < "2022-23")]
    assert row.lr_season_total == pytest.approx(every.total_points.sum() / 2)
    new = f.loc[("P7", "2022-23", 1)].iloc[0]
    assert np.isnan(new.lr_season_total) and new.lr_apps == 0 and new.lr_pts == pytest.approx(prior)
