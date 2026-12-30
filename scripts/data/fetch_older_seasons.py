"""
Older FPL seasons and the expected goals our history lacks, for the backtest's training-seasons
variants (scripts/analysis/ml_backtest.py, v4_old* and v4_xg22). Not used in production.

    python -m scripts.data.fetch_older_seasons [--out-dir data/older_seasons]

Writes, from vaastav/Fantasy-Premier-League (MIT):
  older.csv        2016-17 .. 2019-20, one row per player per fixture in the history CSV's columns
                   (no expected stats, starts or xP: FPL had none)
  older_codes.csv  (season, element, code) for those seasons
  xg_2022_23.csv   2022-23's expected stats and starts from GW16, when FPL began publishing them;
                   the history CSV has none for that season
"""
import argparse
import io
import os
import sys
import urllib.request

import pandas as pd

BASE_URL = "https://raw.githubusercontent.com/vaastav/Fantasy-Premier-League/master/data"
OLDER = ["2016-17", "2017-18", "2018-19", "2019-20"]
OUT_DIR = os.path.join("data", "older_seasons")
POSITION = {1: "GK", 2: "DEF", 3: "MID", 4: "FWD"}
TEAM = {"Hull": "Hull City"}          # the graph's names, where vaastav's differ
XG_FIRST_GW = 16
XG_COLUMNS = ["expected_goals", "expected_assists", "expected_goal_involvements", "expected_goals_conceded", "starts"]


def _read(path: str) -> pd.DataFrame:
    req = urllib.request.Request(f"{BASE_URL}/{path}", headers={"User-Agent": "pitch-me-backtest"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        body = resp.read()
    try:
        return pd.read_csv(io.BytesIO(body), encoding="utf-8", low_memory=False)
    except UnicodeDecodeError:
        return pd.read_csv(io.BytesIO(body), encoding="latin-1", low_memory=False)


def own_teams(gw: pd.DataFrame) -> pd.Series:
    """Each row's own club id: the opponent of the other side's players in the fixture. (The player
    list only has the club at the season's end, wrong for anyone who moved in January.)"""
    side = gw.groupby(["fixture", "was_home"])["opponent_team"].agg(lambda s: s.mode().iloc[0])
    other = pd.MultiIndex.from_arrays([gw["fixture"], ~gw["was_home"].astype(bool)])
    return pd.Series(side.reindex(other).to_numpy(), index=gw.index)


def older_season(season: str, teams: pd.DataFrame) -> tuple:
    gw = _read(f"{season}/gws/merged_gw.csv").drop_duplicates(["element", "fixture"])
    players = _read(f"{season}/players_raw.csv").set_index("id")
    names = teams[teams["season"] == season].set_index("team")["team_name"].replace(TEAM)
    gw["season"] = season
    gw["name"] = gw["element"].map(players["first_name"] + " " + players["second_name"])
    gw["position"] = gw["element"].map(players["element_type"]).map(POSITION)
    gw["team"] = own_teams(gw).map(names)
    if gw[["name", "position", "team"]].isna().any().any():
        raise ValueError(f"{season}: rows without a name, position or club")
    if (gw.groupby("fixture")["team"].nunique() != 2).any():
        raise ValueError(f"{season}: a fixture without exactly two clubs")
    codes = players["code"].rename_axis("element").reset_index().assign(season=season)
    return gw, codes[["season", "element", "code"]]


def main() -> int:
    from ml.points_model import HISTORY_COLUMNS
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument("--out-dir", default=OUT_DIR)
    out_dir = parser.parse_args().out_dir
    os.makedirs(out_dir, exist_ok=True)
    teams = _read("master_team_list.csv")
    got = [older_season(s, teams) for s in OLDER]
    older = pd.concat([g for g, _ in got], ignore_index=True)
    older = older.reindex(columns=HISTORY_COLUMNS)
    older.to_csv(os.path.join(out_dir, "older.csv"), index=False)
    pd.concat([c for _, c in got]).to_csv(os.path.join(out_dir, "older_codes.csv"), index=False)
    print(older.groupby("season").agg(rows=("name", "size"), clubs=("team", "nunique"), fixtures=("fixture", "nunique")))
    xg = _read("2022-23/gws/merged_gw.csv").drop_duplicates(["element", "fixture"])
    xg = xg[xg["GW"] >= XG_FIRST_GW][["element", "fixture", "GW", *XG_COLUMNS]]
    xg.to_csv(os.path.join(out_dir, "xg_2022_23.csv"), index=False)
    print(f"2022-23 expected stats: {len(xg)} rows from GW{XG_FIRST_GW}, {xg['expected_goals'].sum():.0f} xG")
    return 0


if __name__ == "__main__":
    sys.exit(main())
