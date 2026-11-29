"""OpenFPL's inputs (github.com/daniegr/OpenFPL, arXiv 2508.09992) rebuilt from our history CSV and
vaastav's Understat files, for scoring OpenFPL's released models on our backtest's rows.

What the paper and the repo's samples.csv say, and how it's read here:
- every input is a mean over the player's last 1/3/5/10/38 rows (FPL's per-fixture rows, so a
  match he didn't play counts with zeros), keyed by name as in vaastav's data, across seasons;
- "relevant" FPL points: the same over his rows at the upcoming match's venue;
- team inputs: the same window over the player's rows, his club's numbers in each of them;
- opponent inputs: the opponent club's last N Premier League matches;
- Understat inputs (shots, xG, xGChain, xGBuildup, key passes, xA) are 0 for a row he didn't play;
  club inputs from Understat's per-match team data (xG, xGA, deep, deep allowed, PPDA att/def and
  PPDA allowed att/def as Understat's raw counts);
- player availability: FPL's chance of playing at the deadline on a 0-1 scale (1 when unflagged);
- every window ends before the gameweek (both fixtures of a double share it).
League-rank inputs are only used by OpenFPL's assistant-manager model, so they're left NaN.

Understat has been offline since 2026-11-03 and vaastav's files end on 2025-04-07, so later seasons
use (--archive) Understat's league data as the Wayback Machine kept it (every club's per-match xG,
xGA, deep and PPDA, complete for 2024-25 and 2025-26) and (--standin) stand-ins for the per-match
player numbers: per position, a linear fit of each Understat number on FPL's own per-match stats
(minutes, expected goals and assists, threat, creativity, influence, BPS, goals, assists), fitted
on 2023-24 (the first season with FPL's expected stats) and used for every row from 2023-24 on.

    python openfpl_features.py <understat data dir> <out.parquet> [--seasons 2024-25,2025-26]
        [--archive league_2024.json ...] [--standin] [--check samples.csv]
"""
import argparse
import glob
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.environ.get("REPO_ROOT") or os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from utils.text import normalize_name  # noqa: E402

HISTORY_CSV = os.path.join(ROOT, "data", "cleaned_merged_seasons_cleaned.csv")
WINDOWS = (1, 3, 5, 10, 38)

# FPL column -> OpenFPL name (player inputs from FPL)
PLAYER_FPL = {
    "total_points": "fpl points", "minutes": "minutes played", "influence": "influence",
    "creativity": "creativity", "threat": "threat", "goals_scored": "goals scored",
    "penalties_missed": "penalties missed", "assists": "assists", "goals_conceded": "goals conceded",
    "own_goals": "own goals", "saves": "saves", "penalties_saved": "penalties saved",
    "yellow_cards": "yellow cards", "red_cards": "red cards", "bps": "bps", "bonus": "fpl bonus points",
}
# Understat per-match player column -> OpenFPL name
PLAYER_US = {"shots": "shots", "xG": "xg", "xGChain": "xgchain", "xGBuildup": "xgbuildup",
             "key_passes": "key passes", "xA": "xa"}
# club inputs: our team-match column -> OpenFPL name, in samples.csv's order
TEAM_FPL = {"gs": "goals scored", "gc": "goals conceded"}
TEAM_US = {"t_xG": "xg", "t_deep_allowed": "deep allowed", "t_ppda_allowed_att": "ppda allowed att",
           "t_ppda_allowed_def": "ppda allowed def", "t_xGA": "xga", "t_deep": "deep", "t_ppda_att": "ppda att",
           "t_ppda_def": "ppda def"}

STANDIN_X = ["expected_goals", "expected_assists", "threat", "creativity", "influence", "bps", "goals_scored",
             "assists"]
STANDIN_FIT = "2023-24"

US_TEAM = {"Manchester City": "Man City", "Manchester United": "Man Utd", "Newcastle United": "Newcastle",
           "Nottingham Forest": "Nott'm Forest", "Tottenham": "Spurs", "Wolverhampton Wanderers": "Wolves",
           "Sheffield United": "Sheffield Utd", "West Bromwich Albion": "West Brom", "Leeds": "Leeds",
           "Luton": "Luton", "Ipswich": "Ipswich", "Leicester": "Leicester", "Norwich": "Norwich",
           "Watford": "Watford", "Sunderland": "Sunderland", "Burnley": "Burnley"}


def us_team(name: str) -> str:
    return US_TEAM.get(name, name)


# --------------------------------------------------------------------------- data

def load_history(path=HISTORY_CSV) -> pd.DataFrame:
    cols = ["season_x", "name", "position", "team_x", "opp_team_name", "element", "fixture", "kickoff_time", "GW",
            "was_home", "team_h_score", "team_a_score", "expected_goals", "expected_assists"] + list(PLAYER_FPL)
    df = pd.read_csv(path, usecols=cols, low_memory=False).rename(columns={"season_x": "season", "team_x": "team"})
    df["kickoff"] = pd.to_datetime(df["kickoff_time"], utc=True)
    df["date"] = df["kickoff"].dt.strftime("%Y-%m-%d")
    df["was_home"] = df["was_home"].astype(str).str.lower().isin(["true", "1"])
    hs, as_ = pd.to_numeric(df["team_h_score"], errors="coerce"), pd.to_numeric(df["team_a_score"], errors="coerce")
    df["gs"] = np.where(df["was_home"], hs, as_)
    df["gc"] = np.where(df["was_home"], as_, hs)
    for c in list(PLAYER_FPL) + ["expected_goals", "expected_assists"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    seasons = sorted(df["season"].unique())
    df["gwkey"] = df["season"].map({s: i for i, s in enumerate(seasons)}) * 100 + df["GW"].astype(int)
    return df


def load_archive(paths) -> pd.DataFrame:
    """Club match rows from Understat getLeagueData JSON files (gzip or plain), as the team CSVs."""
    import gzip
    import json
    rows = []
    for path in paths or []:
        raw = open(path, "rb").read()
        if raw[:2] == b"\x1f\x8b":
            raw = gzip.decompress(raw)
        for team in json.loads(raw.decode("utf-8"))["teams"].values():
            for h in team["history"]:
                rows.append({"team": us_team(team["title"]), "date": h["date"], "xG": h["xG"], "xGA": h["xGA"],
                             "deep": h["deep"], "deep_allowed": h["deep_allowed"],
                             "ppda": str(h["ppda"]), "ppda_allowed": str(h["ppda_allowed"])})
    return pd.DataFrame(rows)


def load_understat(us_dir: str, archives=None):
    """(player match rows, team match rows) from every season folder under us_dir/<season>/understat,
    plus club rows from archived league data (vaastav's rows win where both have a match)."""
    pfiles, tfiles = [], []
    for f in glob.glob(os.path.join(us_dir, "*", "understat", "*.csv")):
        b = os.path.basename(f)
        if b == "understat_player.csv":
            continue
        (tfiles if b.startswith("understat_") else pfiles).append(f)
    prow = []
    for f in pfiles:
        b = os.path.basename(f)[:-4]
        name, uid = b.rsplit("_", 1)
        d = pd.read_csv(f)
        d["uid"], d["us_name"] = int(uid), name.replace("_", " ")
        prow.append(d)
    p = pd.concat(prow, ignore_index=True)
    p["date"] = pd.to_datetime(p["date"]).dt.strftime("%Y-%m-%d")
    p = p.drop_duplicates(["uid", "date"])
    trow = []
    for f in tfiles:
        d = pd.read_csv(f)
        d["team"] = us_team(os.path.basename(f)[len("understat_"):-4].replace("_", " "))
        trow.append(d)
    arch = load_archive(archives)
    if len(arch):
        trow.append(arch)
    t = pd.concat(trow, ignore_index=True)
    t["date"] = pd.to_datetime(t["date"]).dt.strftime("%Y-%m-%d")
    for side in ("ppda", "ppda_allowed"):
        parsed = t[side].astype(str).str.extract(r"'att':\s*([\d.]+),\s*'def':\s*([\d.]+)").astype(float)
        t[f"{side}_att"], t[f"{side}_def"] = parsed[0], parsed[1]
    t = t.drop_duplicates(["team", "date"])
    t = t.rename(columns={c: "t_" + c for c in ["xG", "xGA", "deep", "deep_allowed", "ppda_att", "ppda_def",
                                                 "ppda_allowed_att", "ppda_allowed_def"]})
    return p, t[["team", "date"] + list(TEAM_US)]


def _tokens(name: str) -> set:
    return set(normalize_name(str(name)).split())


def match_understat(df: pd.DataFrame, p: pd.DataFrame) -> pd.DataFrame:
    """Understat player match rows joined to our rows: an Understat player is the one of our players
    on the same date for the same club (playing time within 2 minutes) who shares a name word, and
    the pairing with the most such matches wins, one Understat player per name. Returns our rows'
    index with PLAYER_US columns (NaN where unmatched)."""
    played = df[df["minutes"] > 0][["season", "name", "team", "opp_team_name", "date", "minutes"]].reset_index()
    pu = p[["uid", "us_name", "date", "time", "h_team", "a_team"]].copy()
    pu["h_team"], pu["a_team"] = pu["h_team"].map(us_team), pu["a_team"].map(us_team)
    pairs = played.merge(pu, on="date")
    pairs = pairs[((pairs["team"] == pairs["h_team"]) | (pairs["team"] == pairs["a_team"]))
                  & ((pairs["minutes"] - pairs["time"]).abs() <= 2)]
    names = pairs[["name", "us_name"]].drop_duplicates()
    names["share"] = [len(_tokens(a) & _tokens(b)) > 0 for a, b in zip(names["name"], names["us_name"])]
    pairs = pairs.merge(names, on=["name", "us_name"])
    pairs = pairs[pairs["share"]]
    score = pairs.groupby(["season", "name", "uid"]).size().rename("n").reset_index() \
        .sort_values("n", ascending=False, kind="mergesort")
    best = score.drop_duplicates(["season", "name"])    # each of our names to its best Understat player
    best = best.drop_duplicates(["season", "uid"])      # and each Understat player to one name, per season
    m = played.merge(best[["season", "name", "uid"]], on=["season", "name"]).merge(
        p[["uid", "date"] + list(PLAYER_US)], on=["uid", "date"], how="left")
    return m.set_index("index")[list(PLAYER_US)]


# --------------------------------------------------------------------------- windows

def _window_means(frame: pd.DataFrame, group: list, block: list, cols: list, prefix: str, zero_fill: bool):
    """For every row of `frame` (sorted within group by time), the mean of each column over the
    group's last N rows before the row's block (the rows sharing `block` with it), for N in WINDOWS.
    zero_fill: NaN counts as 0; else NaN rows are left out of the mean."""
    n = len(frame)
    pos = np.arange(n)
    start = frame.groupby(group, sort=False).cumcount().to_numpy()
    start = pos - start                                             # first row of the group
    first = pos - frame.groupby(group + block, sort=False).cumcount().to_numpy()   # first row of the block
    out = {}
    for c in cols:
        x = frame[c].to_numpy(dtype=float)
        ok = ~np.isnan(x)
        cs = np.concatenate([[0.0], np.cumsum(np.where(ok, x, 0.0))])
        cn = np.concatenate([[0], np.cumsum(np.ones(n) if zero_fill else ok.astype(float))])
        for w in WINDOWS:
            lo = np.maximum(start, first - w)
            if zero_fill:
                cnt = (first - lo).astype(float)
            else:
                # the last w rows, then the non-NaN ones among them
                cnt = cn[first] - cn[lo]
            s = cs[first] - cs[lo]
            with np.errstate(invalid="ignore", divide="ignore"):
                out[f"{prefix} {c} {w}"] = np.where(cnt > 0, s / np.where(cnt > 0, cnt, 1), np.nan)
    return pd.DataFrame(out, index=frame.index)


def team_matches(df: pd.DataFrame, t: pd.DataFrame) -> pd.DataFrame:
    """One row per club per fixture: goals for and against plus Understat's team numbers."""
    tm = df.drop_duplicates(["season", "fixture", "team"])[["season", "fixture", "team", "date", "kickoff", "gwkey",
                                                           "gs", "gc"]]
    return tm.merge(t, on=["team", "date"], how="left")


def standin(df: pd.DataFrame, us: pd.DataFrame) -> pd.DataFrame:
    """`us` with every played row from STANDIN_FIT on replaced by its stand-in (see the module doc);
    rows before keep their real Understat numbers."""
    played = df["minutes"] > 0

    def design(f):
        m = f["minutes"].to_numpy(float)
        return np.column_stack([np.ones(len(f)), m / 90, (m >= 60).astype(float)]
                               + [f[c].fillna(0).to_numpy(float) for c in STANDIN_X])

    real = df.loc[played].join(us, how="inner").dropna(subset=list(PLAYER_US))
    fit = real[real["season"] == STANDIN_FIT]
    target = df[played & (df["season"] >= STANDIN_FIT)]
    out = us.reindex(df.index[played]).copy()
    for c in PLAYER_US:
        pred = pd.Series(np.nan, index=target.index)
        for pos in ["GK", "DEF", "MID", "FWD"]:
            a, b = fit[fit["position"] == pos], target[target["position"] == pos]
            if a.empty or b.empty:
                continue
            coef, *_ = np.linalg.lstsq(design(a), a[c].to_numpy(float), rcond=None)
            pred[b.index] = np.clip(design(b) @ coef, 0, None)
        out.loc[target.index, c] = pred.to_numpy()
        chk = real[real["season"] > STANDIN_FIT]
        if len(chk):
            print(f"stand-in {c}: corr with Understat after {STANDIN_FIT} "
                  f"{np.corrcoef(chk[c], out.loc[chk.index, c])[0, 1]:.3f} ({len(chk)} matches)")
    return out


def build(df: pd.DataFrame, us_p: pd.DataFrame, us_t: pd.DataFrame, avail: pd.Series = None,
          use_standin: bool = False, key: pd.Series = None) -> pd.DataFrame:
    """OpenFPL's input columns for every row of df (index kept). `key` groups a player's rows
    (default his name, as OpenFPL's samples do; code_key gives one key per FPL code)."""
    us = match_understat(df, us_p)
    if use_standin:
        us = standin(df, us)
    d = df.copy()
    for c in PLAYER_US:
        d[c] = 0.0
        d.loc[us.index, c] = us[c].fillna(0.0).to_numpy()
    tm = team_matches(df, us_t)
    d = d.merge(tm[["season", "fixture", "team"] + list(TEAM_US)], on=["season", "fixture", "team"], how="left") \
        .set_index(df.index)
    d["pkey"] = d["name"] if key is None else key.reindex(df.index).to_numpy()
    d = d.sort_values(["pkey", "gwkey", "kickoff"], kind="mergesort")
    pcols = list(PLAYER_FPL) + list(PLAYER_US)
    feats = [_window_means(d, ["pkey"], ["gwkey"], pcols, "player", True)]
    # the venue's rows only
    rel = []
    season_no = d["gwkey"] // 100
    for home in (True, False):
        for sn in sorted(season_no.unique()):
            sub = d[(d["was_home"] == home) & season_no.between(sn - 1, sn)]
            r = _window_means(sub, ["pkey"], ["gwkey"], ["total_points"], "player relevant", True)
            rel.append(r[(season_no.loc[r.index] == sn).to_numpy()])
    feats.append(pd.concat(rel))
    feats.append(_window_means(d, ["pkey"], ["gwkey"], list(TEAM_FPL) + list(TEAM_US), "team", False))
    f = pd.concat(feats, axis=1)

    # opponent: the club's own last N matches
    tm = tm.sort_values(["team", "gwkey", "kickoff"], kind="mergesort")
    of = _window_means(tm, ["team"], ["gwkey"], list(TEAM_FPL) + list(TEAM_US), "opponent", False)
    of[["season", "fixture", "team"]] = tm[["season", "fixture", "team"]]
    opp = df[["season", "fixture", "opp_team_name"]].rename(columns={"opp_team_name": "team"}).reset_index()
    opp = opp.merge(of, on=["season", "fixture", "team"], how="left").set_index("index")

    out = {}
    for c, nm in PLAYER_FPL.items():
        for w in WINDOWS:
            out[f"player {nm} {w}"] = f[f"player {c} {w}"]
        if c == "total_points":
            for w in WINDOWS:
                out[f"player relevant fpl points {w}"] = f[f"player relevant total_points {w}"]
    for c, nm in PLAYER_US.items():
        for w in WINDOWS:
            out[f"player {nm} {w}"] = f[f"player {c} {w}"]
    for c, nm in TEAM_FPL.items():
        for w in WINDOWS:
            out[f"team {nm} {w}"] = f[f"team {c} {w}"]
    for w in WINDOWS:
        out[f"team league rank {w}"] = np.nan
    for w in WINDOWS:
        out[f"team opponent league rank {w}"] = np.nan
    for c, nm in TEAM_US.items():
        for w in WINDOWS:
            out[f"team {nm} {w}"] = f[f"team {c} {w}"]
    for c, nm in {**TEAM_FPL, **TEAM_US}.items():
        for w in WINDOWS:
            out[f"opponent {nm} {w}"] = opp[f"opponent {c} {w}"]
    out["status player availability"] = 1.0 if avail is None else avail.reindex(df.index).fillna(1.0)
    out["status team league rank"] = np.nan
    out["status opponent league rank"] = np.nan
    out = pd.DataFrame({k: (v if np.isscalar(v) else pd.Series(v).reindex(df.index)) for k, v in out.items()},
                       index=df.index)
    meta = df[["season", "GW", "fixture", "name", "team", "position", "element", "total_points", "minutes"]]
    return pd.concat([meta, out], axis=1), us


def code_key(df: pd.DataFrame) -> pd.Series:
    """One key per player across seasons from his FPL code (data/player_codes.csv), as production
    keys its history; rows without a code keep their name."""
    codes = pd.read_csv(os.path.join(ROOT, "data", "player_codes.csv"))[["season", "element", "code"]]
    left = df[["season", "element", "name"]].assign(element=pd.to_numeric(df["element"], errors="coerce"))
    k = left.merge(codes.assign(element=pd.to_numeric(codes["element"], errors="coerce")).dropna(subset=["element"]),
                   on=["season", "element"], how="left")
    k.index = df.index
    out = k["name"].astype(str)
    has = k["code"].notna()
    out[has] = "code:" + k.loc[has, "code"].astype(int).astype(str)
    return out


def availability(df: pd.DataFrame) -> pd.Series:
    """FPL's chance of playing at the deadline on 0..1 (ml.snapshots' cop_factor), 1 without a snapshot."""
    from ml import snapshots as ss
    snaps = ss.load_snapshots()
    rows = df[["season", "GW", "element", "kickoff_time"]]
    return ss.snapshot_features(rows, snaps)[ss.COP]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("us_dir")
    ap.add_argument("out")
    ap.add_argument("--seasons", default="2024-25")
    ap.add_argument("--archive", nargs="*", default=[])
    ap.add_argument("--standin", action="store_true")
    ap.add_argument("--key", choices=["name", "code"], default="name")
    ap.add_argument("--check", help="OpenFPL's data/samples.csv: compare its GK/DEF/MID/FWD rows")
    a = ap.parse_args()
    seasons = a.seasons.split(",")
    df = load_history()
    us_p, us_t = load_understat(a.us_dir, a.archive)
    df = df[df["season"] <= max(seasons)]
    key = code_key(df) if a.key == "code" else None
    if key is not None:
        print(f"code-keyed history: {key.str.startswith('code:').mean():.3f} of rows have an FPL code")
    feats, us = build(df, us_p, us_t, availability(df), a.standin, key)
    print("club Understat rows per season: " + ", ".join(
        f"{s} {feats.loc[df['season'] == s, 'opponent xg 1'].notna().mean():.3f}" for s in seasons))
    played = df["minutes"] > 0
    cover = pd.Series(df.loc[played].index.isin(us.dropna(how="all").index), index=df.index[played])
    tgt = df["season"].isin(seasons)
    last = us_p["date"].max()
    inside = df.loc[played, "date"] <= last
    print(f"Understat player rows matched (matches up to {last}): " + ", ".join(
        f"{s} {cover[inside & (df.loc[played, 'season'] == s)].mean():.3f}" for s in sorted(df["season"].unique())))
    out = feats[tgt].reset_index(drop=True)
    out.to_parquet(a.out, index=False)
    print(f"{len(out)} rows, {out.shape[1]} columns -> {a.out}")
    if a.check:
        check(feats[df["season"] == "2024-25"], a.check)


def check(feats: pd.DataFrame, samples_csv: str):
    s = pd.read_csv(samples_csv)
    s = s[s["position"] != "AM"]
    for _, r in s.iterrows():
        mine = feats[(feats["season"] == r["season"]) & (feats["GW"] == r["gw"]) & (feats["name"] == r["player"])]
        if mine.empty:
            print("missing", r["player"])
            continue
        m = mine.iloc[0]
        bad = []
        for c in s.columns[7:]:
            a, b = r[c], m.get(c, np.nan)
            if pd.isna(a) and pd.isna(b):
                continue
            if pd.isna(a) or pd.isna(b) or abs(float(a) - float(b)) > 1e-4 * max(1, abs(float(a))):
                bad.append((c, a, b))
        print(f"{r['position']} {r['player']}: {len(s.columns) - 7 - len(bad)} match, {len(bad)} differ")
        for c, a, b in bad[:60]:
            print(f"    {c}: openfpl {a} | ours {b}")


if __name__ == "__main__":
    main()
