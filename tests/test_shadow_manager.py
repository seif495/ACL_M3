"""The shadow ML manager (beta): the skilled managers' panel and their teams, the ownership bonus, its
own cycle beside the ML manager (whose files must never change), its page data and its ledger. No
network: FPL's API is a stand-in; the real planner runs on the small pool of test_ml_manager_pipeline."""
import json
import os

import numpy as np
import pandas as pd
import pytest

from pipeline import shadow_manager as sh
from pipeline import skilled_managers as sm
from pipeline.fpl_api import FPLApiError
from scripts.analysis import skilled_ledger as ledger
from services import fpl_manager as fm
from services import season_service as ss
from services import shadow_manager as view
from tests.test_ml_manager_pipeline import SEASON, after, before, live, run, write_meta, write_results  # noqa: F401

OWNED = 24          # a forward nobody owns in the ML manager's team, projected level with FWD 23


class FakeClient:
    """entry/{id}/event/{gw}/picks/: every manager owns players 1-14 and OWNED; `missing` managers 404,
    `down` ones fail, `free_hit` ones play another team on a free hit."""
    delay, workers = 0.0, 2

    def __init__(self, missing=(), down=(), free_hit=()):
        self.missing, self.down, self.free_hit, self.paths = set(missing), set(down), set(free_hit), []

    def get(self, path):
        self.paths.append(path)
        manager = int(path.split("/")[2])
        if manager in self.missing:
            raise FPLApiError(f"GET {path} -> HTTP 404")
        if manager in self.down:
            raise FPLApiError(f"GET {path} failed after 3 attempts: HTTP 503")
        chip = "freehit" if manager in self.free_hit else None
        team = list(range(101, 116)) if chip else list(range(1, 15)) + [OWNED]
        return {"active_chip": chip, "picks": [{"element": e, "is_captain": e == team[-1]} for e in team]}


def write_panel(live, ids=range(1, 21)):  # noqa: F811
    path = live / sm.PANEL_DIR / SEASON / sm.PANEL_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"season": SEASON, "managers": list(ids)}), encoding="utf-8")


def files(folder):
    return {str(p.relative_to(folder)): p.read_bytes() for p in folder.rglob("*") if p.is_file()}


def run_shadow(live, now, client=None):  # noqa: F811
    return sh.run(str(live), client=client or FakeClient(), now=now,
                  fpl_context=lambda client: (fm.DEFAULT_RULES, lambda gw: {}))


# ------------------------------------------------------------------ the panel and its teams

def test_the_panel_rule_only_counts_top_finishes_in_the_last_five_seasons():
    assert sm.previous_seasons("2026-27") == ["2021/22", "2022/23", "2023/24", "2024/25", "2025/26"]
    season = lambda name, rank: {"season_name": name, "rank": rank}  # noqa: E731
    assert sm.is_skilled([season("2021/22", 100_000), season("2025/26", 5)], SEASON)
    assert not sm.is_skilled([season("2020/21", 10), season("2025/26", 5)], SEASON)          # one is too old
    assert not sm.is_skilled([season("2024/25", 100_001), season("2025/26", 5)], SEASON)
    assert not sm.is_skilled([season("2024/25", None), season("2025/26", 5)], SEASON)


def test_teams_become_ownership_shares_without_the_free_hits(live):  # noqa: F811
    write_meta(live, 10)
    write_panel(live)
    summary = sm.run(str(live), FakeClient(missing=[1], free_hit=[2, 3]), after(9), SEASON)
    assert summary["saved"] == [9] and summary["failed"] == {}
    saved = sm.load_gameweek(str(live), SEASON, 9)
    assert (saved["panel"], saved["teams_collected"], saved["teams_counted"]) == (20, 19, 17)
    assert saved["chips"] == {"freehit": 2} and saved["captaincy"] == {str(OWNED): 1.0}
    owned = sm.ownership(str(live), SEASON, 9)
    assert owned[OWNED] == 1.0 and 101 not in owned and len(owned) == 15
    client = FakeClient()
    assert sm.run(str(live), client, after(9), SEASON)["saved"] == [] and client.paths == []   # once a gameweek


def test_an_incomplete_gameweek_is_not_saved_and_is_tried_again(live):  # noqa: F811
    write_meta(live, 10)
    write_panel(live)
    for client in (FakeClient(missing=range(1, 6)), FakeClient(down=range(1, 21))):   # not out yet; FPL is down
        summary = sm.run(str(live), client, after(9), SEASON)
        assert summary["saved"] == [] and 9 in summary["failed"]
        assert sm.ownership(str(live), SEASON, 9) == {}
    assert len(client.paths) < 20                                                   # it stops asking when FPL is down
    assert sm.run(str(live), FakeClient(), after(9), SEASON)["saved"] == [9]
    assert sm.run(str(live), FakeClient(), before(9), "2030-31")["status"].startswith("skipped: no panel")


def test_the_bonus_fades_out_for_players_with_little_to_expect():
    projections = pd.DataFrame({"element": [1, 2, 3, 4], "predicted_points": [4.0, 1.0, 0.0, 4.0]})
    out = sh.add_ownership(projections, {1: 0.5, 2: 0.5, 3: 1.0}, strength=2.0)
    assert out["predicted_points"].tolist() == [5.0, 1.5, 0.0, 4.0]
    assert projections["predicted_points"].tolist() == [4.0, 1.0, 0.0, 4.0]


# ------------------------------------------------------------------ the cycle

@pytest.fixture
def started(live):  # noqa: F811
    """GW9 locked and GW10 planned by the ML manager; the shadow has just started in GW10."""
    projections = pd.read_csv(live / "projections.csv")
    projections.loc[projections["element"] == OWNED, "predicted_points"] = 5.5    # below FWD 25's 6.0
    projections.to_csv(live / "projections.csv", index=False)
    write_meta(live, 9)
    run(live, before(9))
    write_meta(live, 10)
    run(live, after(9))
    write_panel(live)
    ours = files(live / "ml_manager")
    summary = run_shadow(live, after(9))
    return live, ours, summary


def test_it_starts_level_and_follows_the_skilled_managers(started):
    live, ours, summary = started  # noqa: F811
    assert summary["fork"] == 10 and summary["plan"]["status"] == "planned", summary
    folder = view.shadow_dir(str(live))
    assert fm.load_entry(folder, SEASON, 9) == fm.load_entry(str(live), SEASON, 9)
    mine, theirs = (fm.load_entry(d, SEASON, 10) for d in (str(live), folder))
    moves = [[(t["out"]["element"], t["in"]["element"]) for t in e["transfers"]] for e in (mine, theirs)]
    assert moves == [[(23, 25)], [(23, OWNED)]]          # the bonus makes the owned forward the better buy
    assert files(live / "ml_manager") == ours            # the ML manager's own files are untouched
    # The points shown are the model's own, with the bonus only in the decisions
    bought = next(p for p in theirs["squad"] if p["element"] == OWNED)
    assert bought["predicted_points"] == 5.5 and bought["skilled_share"] == 1.0
    boosted = theirs["chip"] == fm.BBOOST                 # the bonus counts towards the chip rules too
    starters = sum(p["predicted_points"] for p in theirs["squad"] if p["role"] == "starter" or boosted)
    captain = next(p["predicted_points"] for p in theirs["squad"] if p["captain"])
    assert theirs["projected_points"] == pytest.approx(starters + captain - theirs["hit_cost"])
    assert theirs["skilled_managers"] == {"ownership_gameweek": 9, "strength": sh.STRENGTH, "teams": 20}
    assert [h["gameweek"] for h in theirs["horizon"]] == [10]


def test_without_the_teams_it_plans_like_the_ml_manager(live):  # noqa: F811
    write_meta(live, 9)
    run(live, before(9))
    write_meta(live, 10)
    run(live, after(9))
    write_panel(live)
    summary = run_shadow(live, after(9), FakeClient(missing=range(1, 21)))
    assert summary["plan"]["status"] == "planned" and summary["plan"]["ownership_gameweek"] is None
    mine, theirs = (fm.load_entry(d, SEASON, 10) for d in (str(live), view.shadow_dir(str(live))))
    for key in ("transfers", "chip", "projected_points", "hit_cost", "bank_after"):
        assert mine[key] == theirs[key], key
    # The teams come out later: the next run plans again with them
    assert run_shadow(live, after(9))["plan"]["ownership_gameweek"] == 9


def test_its_season_and_page(started, monkeypatch):
    live, _, _ = started  # noqa: F811
    with pytest.raises(fm.NoEntryError):
        view.get_shadow_view(SEASON, now=after(9), gameweek=9)        # the copied gameweek isn't its own
    write_meta(live, 11, finished={9, 10})
    write_results(live, [9, 10])
    season = pd.read_csv(live / "FPL_2026_2027.csv")
    season.loc[(season["element"] == OWNED) & (season["GW"] == 10), "total_points"] = 12
    season.to_csv(live / "FPL_2026_2027.csv", index=False)
    run(live, after(10))
    ours = files(live / "ml_manager")
    summary = run_shadow(live, after(10))
    assert summary["score"]["scored"] == [9, 10] and summary["plan"]["gameweek"] == 11
    assert files(live / "ml_manager") == ours

    mine = fm.load_entry(str(live), SEASON, 10)["result"]["points"]
    page = view.get_shadow_view(SEASON, now=after(10), gameweek=10)
    json.dumps(page, allow_nan=False)
    own = page["current"]["result"]["points"]
    assert own > mine
    assert [g["gameweek"] for g in page["gameweeks"]] == [10, 11] and page["start_gameweek"] == 10
    assert [(h["gameweek"], h["total"]) for h in page["history"]] == [(10, own)]
    assert page["totals"]["points"] == own and page["totals"]["league"] is None      # GW9's points aren't its own
    assert page["shadow"]["beta"] is True and page["shadow"]["managers"] == 20
    assert page["shadow"]["versus"] == {"gameweeks": [{"gameweek": 10, "ml_manager": mine, "shadow": own}],
                                        "ml_manager": mine, "shadow": own, "difference": own - mine}
    assert "shadow" not in fm.get_manager_view(SEASON, now=after(10))                # the original page is as before

    rows = ledger.team_rows(str(live), SEASON, 10)
    assert [(r["gameweek"], r["difference"], r["ownership_used"]) for r in rows] == [(10, own - mine, True)]


def test_it_never_raises_and_needs_a_panel(live, monkeypatch):  # noqa: F811
    write_meta(live, 10)
    assert run_shadow(live, after(9))["status"].startswith("skipped: no panel")
    assert not os.path.exists(view.shadow_dir(str(live)))
    with pytest.raises(ss.NotFoundError):
        view.get_shadow_view(SEASON)
    write_panel(live)
    assert "isn't locked yet" in run_shadow(live, after(9))["status"]                # no ML manager to copy
    assert view.load_fork(str(live), SEASON) is None


def test_the_route(monkeypatch):
    from fastapi.testclient import TestClient

    import api_main

    calls = []

    def fake(**kwargs):
        calls.append(kwargs["gameweek"])
        if kwargs["gameweek"] == 5:
            raise ss.NotFoundError("no team")
        return {"shadow": {"beta": True}}

    monkeypatch.setattr(view, "get_shadow_view", fake)
    client = TestClient(api_main.app)
    assert client.get("/api/ml-manager/shadow").json() == {"shadow": {"beta": True}}
    assert client.get("/api/ml-manager/shadow?gameweek=5").status_code == 404
    assert client.get("/api/ml-manager/shadow?gameweek=99").status_code == 422
    assert calls == [None, 5]


# ------------------------------------------------------------------ the ledger

def test_the_player_test_finds_a_known_ownership_effect():
    rng = np.random.default_rng(1)
    rows = pd.DataFrame([{"gameweek": gw, "position": pos, "element": i, "own": rng.random(),
                          "predicted_points": 2 + 4 * rng.random()}
                         for gw in range(19, 31) for pos in ("DEF", "MID", "FWD") for i in range(30)])
    noise = rng.normal(0, 1, len(rows))
    rows["points"] = rows["predicted_points"] + 1.5 * rows["own"] + noise + rows["gameweek"] % 3
    effect = ledger.ownership_effect(rows, n_boot=300)
    assert effect["gameweeks"] == 12 and effect["own"] == pytest.approx(1.5, abs=0.3)
    assert effect["lo"] < effect["own"] < effect["hi"]
    empty = ledger.ownership_effect(rows.iloc[:0])
    assert empty["own"] is None and empty["gameweeks"] == 0
    report = ledger.format_report({"gameweek": 19, "strength": 2.0}, [], ledger.bootstrap_ci([]), empty)
    assert "no gameweek scored for both yet" in report
